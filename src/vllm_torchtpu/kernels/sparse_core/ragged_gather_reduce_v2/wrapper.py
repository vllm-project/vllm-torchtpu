# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import functools

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    config,
    kernel,
    memory_ref,
)


def _fallback_implementation(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
) -> jax.Array:
    out = x[indices] * topk_weights[:, None].astype(jnp.float32)
    out = jnp.where(valid_rows_mask[:, None], out, 0)
    out = out.reshape(-1, reduce_group_size, out.shape[-1])
    out = jnp.sum(out, axis=1).astype(jnp.bfloat16)
    return out


def _preprocess_scalar_data(
    indices: jax.Array,
    valid_rows_mask: jax.Array,
    cfg: config.Config,
) -> tuple[memory_ref.IndexRef, jax.Array]:
    """Splits the valid source rows into row partitions of equal size.

    A row partition is one subcore's share of the rows: the kernel ends when
    the fullest one does. Cutting the input into equal slot ranges gives each
    the same share only when valid rows spread evenly over the slots; under
    EP, a rank's valid rows cluster where tokens route to its experts. So the
    partitions are cut in equal shares of the valid rows instead, each cut
    moved to the next reduce-group start (a group never spans two partitions,
    which keeps one writer per output row).

    Args:
      indices: Indices for gather.
      valid_rows_mask: Mask indicating valid rows.
      cfg: Ragged gather reduce config.

    Returns:
      sorted_by_validity: per partition, the input index of each of its valid
        rows in input order, padded to ``row_partition_capacity_padded``.
      num_src_rows_per_row_partition: valid row count per partition, padded to
        ``num_simd_lanes`` so the kernel can load it as a single vector.
      mask: per output group, whether the group has any valid source row.
    """
    num_simd_lanes = cfg.sc_info.num_lanes
    num_partitions = cfg.num_row_partitions
    group_size = cfg.reduce_group_size
    input_size = valid_rows_mask.shape[0]

    group_valid = valid_rows_mask.reshape(-1, group_size)
    rows_per_group = jnp.sum(group_valid, axis=-1, dtype=jnp.int32)
    # rows_before[g]: valid rows in groups [0, g), for g up to the group count.
    rows_before = jnp.concatenate(
        [jnp.zeros((1,), jnp.int32), jnp.cumsum(rows_per_group, dtype=jnp.int32)]
    )
    total_rows = rows_before[-1]
    targets = (
        jnp.arange(num_partitions + 1, dtype=jnp.int32) * total_rows
    ) // num_partitions
    # Partition p starts at the first group with at least targets[p] valid
    # rows ahead of it; partition_rows_before[p] is that count.
    first_group = jnp.sum(
        rows_before[None, :-1] < targets[:, None], axis=-1, dtype=jnp.int32
    )
    partition_rows_before = rows_before[first_group]

    # Stable partition of all input indices, valid first: the valid rows of
    # partition p are then compact[partition_rows_before[p]:][:count].
    position = jnp.arange(input_size, dtype=jnp.int32)
    position_bits = max(1, (input_size - 1).bit_length())
    if position_bits < 31:
        # One sort of (invalid, position) packed in an int32: unique keys, so
        # an unstable sort orders them as a stable argsort would.
        packed = jnp.left_shift((~valid_rows_mask).astype(jnp.int32), position_bits)
        compact = jnp.bitwise_and(
            jax.lax.sort(packed | position, is_stable=False),
            (1 << position_bits) - 1,
        )
    else:
        compact = jnp.argsort(~valid_rows_mask, stable=True).astype(jnp.int32)
    # Each partition's rows laid out at its fixed offset, as the kernel reads
    # them. Rows past a partition's count are never written out; the clip
    # keeps their gathered indices in range.
    capacity = cfg.row_partition_capacity_padded
    gather_at = (
        partition_rows_before[:num_partitions, None]
        + jnp.arange(capacity, dtype=jnp.int32)[None, :]
    )
    sorted_by_validity = jnp.take(compact, gather_at.reshape(-1), mode="clip")

    num_src_rows_per_row_partition = jnp.pad(
        partition_rows_before[1:] - partition_rows_before[:-1],
        (0, max(0, num_simd_lanes - num_partitions)),
    )
    mask = jnp.any(group_valid, axis=-1)
    scalar = memory_ref.IndexRef(
        indices=indices,
        sorted_by_validity=sorted_by_validity,
        num_src_rows_per_row_partition=num_src_rows_per_row_partition,
    )
    return scalar, mask


def main_kernel(
    scalar_ref: memory_ref.IndexRef,
    in_hbm_ref: jax.Ref,
    topk_weights_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    scratch_ref: memory_ref.ScratchRef,
    *,
    cfg: config.Config,
):
    # Step 1: Resolve this core's row/column partition and its column slice.
    core_id = jax.lax.axis_index((cfg.core_axis_name, cfg.subcore_axis_name))
    row_partition_id = core_id // cfg.num_column_partitions
    col_partition_id = core_id % cfg.num_column_partitions

    col_start = col_partition_id * cfg.col_size

    refs = memory_ref.KernelRefs.create(
        scalar_ref=scalar_ref,
        in_hbm_ref=in_hbm_ref,
        topk_weights_hbm_ref=topk_weights_hbm_ref,
        out_hbm_ref=out_hbm_ref,
        scratch_ref=scratch_ref,
    )

    # Step 2: Stage this partition's row count (the sort permutation is streamed
    # one window at a time in call_kernel_pipeline, bounding the resident scratch).
    recv_sem = refs.scratch.sem.at[0]
    num_rows_dma = pltpu.make_async_copy(
        refs.index.num_src_rows_per_row_partition,
        refs.scratch.num_rows_per_row_partition_vmem,
        recv_sem,
    )
    num_rows_dma.start()
    num_rows_dma.wait()

    kernel.call_kernel_pipeline(
        row_partition_id=row_partition_id,
        refs=refs,
        col_start=col_start,
        cfg=cfg,
    )


@jax.jit(static_argnames=("reduce_group_size", "row_splits"))
def ragged_gather_reduce_v2(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
    row_splits: int = 1,
) -> jax.Array | tuple[jax.Array, ...]:
    """Gathers ``x`` by ``indices``, weights and masks, then reduces by group.

    Args:
      x: 2-D input features, ``(num_rows, hidden_size)``.
      indices: 1-D gather indices, ``(input_size,)``.
      topk_weights: 1-D per-row weights, ``(input_size,)``.
      valid_rows_mask: 1-D bool mask of valid gathered rows, ``(input_size,)``.
      reduce_group_size: number of consecutive rows summed into one output row.
      row_splits: return the output as this many equal row blocks.

    Returns:
      Reduced output, ``(input_size // reduce_group_size, hidden_size)``, or
      its ``row_splits`` row blocks.
    """
    # Step 1: Create config object.
    cfg = config.Config(
        input_size=indices.size,
        hidden_size=x.shape[-1],
        source_rows=x.shape[0],
        reduce_group_size=reduce_group_size,
        in_dtype=x.dtype,
        core_axis_name="core",
        subcore_axis_name="subcore",
        tpu_info=pltpu.get_tpu_info(),
    )

    # Step 2: Fallback to compiler version if needed.
    if cfg.output_size % row_splits:
        raise ValueError(f"{cfg.output_size} rows do not split in {row_splits} blocks")
    if cfg.should_fallback:
        out = _fallback_implementation(
            x, indices, topk_weights, valid_rows_mask, reduce_group_size
        )
        return out if row_splits == 1 else tuple(jnp.split(out, row_splits))

    # Step 3: Pre-process inputs (weights, padding, sort by validity).
    # Simplify topk gather by using fp32 and ensure data is always word aligned.
    topk_weights_f32 = topk_weights.astype(jnp.float32)

    # Pad the input to whole reduce groups, a multiple of num_row_partitions
    # of them (row_partition_size and the partition capacity derive from it).
    valid_rows_mask = jnp.pad(
        valid_rows_mask,
        (0, cfg.padded_input_size - cfg.input_size),
        constant_values=False,
    )

    scalar, mask = _preprocess_scalar_data(indices, valid_rows_mask, cfg)

    # Step 4: Launch the SparseCore kernel.
    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=cfg.sc_info.num_cores,
        num_subcores=cfg.sc_info.num_subcores,
        core_axis_name=cfg.core_axis_name,
        subcore_axis_name=cfg.subcore_axis_name,
    )

    # The output gets one extra row per row partition: the kernel's garbage
    # scatter destinations.
    out = core_map_helper.kernel(
        functools.partial(main_kernel, cfg=cfg),
        out_type=jax.ShapeDtypeStruct(
            (
                cfg.output_rows + cfg.num_row_partitions,
                cfg.aligned_hidden_size,
            ),
            jnp.float32,
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            disable_bounds_checks=True,
            needs_layout_passes=False,
        ),
        scratch_types=(memory_ref.ScratchRef.create_scratch_types(cfg),),
        mesh=vector_mesh,
        name="sc_ragged_gather_reduce_v2",
    )(scalar, x, topk_weights_f32)

    # Step 5: Post-process the output (drop padding, zero empty groups, cast).
    def finish(raw: jax.Array, rows: slice) -> jax.Array:
        out = raw[rows, : cfg.hidden_size]
        # TODO(kyuyeunk): Use zero initialization instead of masking.
        out = jnp.where(mask[rows, None], out, jnp.zeros_like(out))
        return out.astype(x.dtype)

    if row_splits == 1:
        return finish(out, slice(0, cfg.output_size))
    # One handle of the kernel's output per row block, so that each block's
    # post-processing fuses into that block's consumer: XLA would otherwise
    # sink the blocks' slices and post-process every row in one op ahead of
    # all of them.
    step = cfg.output_size // row_splits
    handles = jax.lax.optimization_barrier((out,) * row_splits)
    return tuple(
        finish(raw, slice(k * step, (k + 1) * step)) for k, raw in enumerate(handles)
    )
