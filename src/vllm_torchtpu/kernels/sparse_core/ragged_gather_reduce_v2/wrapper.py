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
import dataclasses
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
    word_major_config,
    word_major_kernel,
    word_major_refs,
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


def _split_runs(unit_cost: jax.Array, cfg: config.Config) -> jax.Array:
    """Splits units (word rows or tile groups) into one run per row partition.

    The kernel's time is its most loaded partition's, so the runs have
    near-equal SparseCore cost instead of equal lengths, whose cost follows the
    routing.

    Returns:
      Per row partition, [first | end] unit of its run, each half padded to the
      SIMD lanes.
    """
    num_parts = cfg.num_row_partitions
    cost_through = jnp.cumsum(unit_cost)
    targets = (
        jnp.arange(1, num_parts, dtype=jnp.int32) * cost_through[-1]
    ) // num_parts
    # A run ends after the units whose cost so far is within its target.
    run_ends = jnp.sum(cost_through[None, :] <= targets[:, None], axis=-1)
    pad = (0, cfg.sc_info.num_lanes - num_parts)
    num_units = jnp.full((1,), unit_cost.size)
    return jnp.concatenate(
        [
            jnp.pad(jnp.concatenate([jnp.zeros((1,), jnp.int32), run_ends]), pad),
            jnp.pad(jnp.concatenate([run_ends, num_units]), pad),
        ]
    ).astype(jnp.int32)


def _masked_indices(
    indices: jax.Array, valid_rows_mask: jax.Array, cfg: config.Config
) -> jax.Array:
    """The gather indices padded to the padded input size, -1 for invalid rows."""
    indices = jnp.pad(
        indices.astype(jnp.int32),
        (0, cfg.padded_input_size - indices.size),
    )
    return jnp.where(valid_rows_mask, indices, -1)


def _preprocess_scalar_data(
    indices: jax.Array,
    valid_rows_mask: jax.Array,
    cfg: config.Config,
) -> memory_ref.IndexRef:
    """Splits the output word rows into one run per row partition.

    The runs have near-equal SparseCore cost (``config.WordCost``: valid rows
    to reduce, empty word rows to zero). Each partition compacts its run's
    valid rows itself.

    Args:
      indices: Indices for gather.
      valid_rows_mask: Mask indicating valid rows, padded to the partitions.
      cfg: Ragged gather reduce config.

    Returns:
      The kernel's index refs: the runs' word-row bounds, the gather indices
      with invalid rows marked -1, and the empty word rows' indices (others -1).
    """
    word_rows = jnp.sum(
        valid_rows_mask.reshape(cfg.num_words, cfg.out_word_group_size),
        axis=-1,
        dtype=jnp.int32,
    )
    word_partitions = _split_runs(
        jnp.where(
            word_rows > 0, word_rows * config.WordCost.ROW, config.WordCost.EMPTY
        ),
        cfg,
    )
    masked_indices = _masked_indices(indices, valid_rows_mask, cfg)
    empty_words = jnp.where(
        word_rows == 0, jnp.arange(cfg.num_words, dtype=jnp.int32), -1
    )
    return memory_ref.IndexRef(
        word_partitions=word_partitions,
        indices=jnp.pad(masked_indices, (0, cfg.index_padding), constant_values=-1),
        empty_words=jnp.pad(empty_words, (0, cfg.index_padding), constant_values=-1),
    )


def main_kernel(
    scalar_ref: memory_ref.IndexRef,
    in_hbm_ref: jax.Ref,
    topk_weights_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    row_list_hbm_ref: jax.Ref,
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
        row_list_hbm_ref=row_list_hbm_ref,
        scratch_ref=scratch_ref,
    )

    # Step 2: Stage the row partitions' word-row runs.
    partitions_dma = pltpu.make_async_copy(
        refs.index.word_partitions,
        refs.scratch.partitions_vmem,
        refs.scratch.sem.at[0],
    )
    partitions_dma.start()
    partitions_dma.wait()

    kernel.call_kernel_pipeline(
        core_id=core_id,
        row_partition_id=row_partition_id,
        refs=refs,
        col_start=col_start,
        cfg=cfg,
    )


def _preprocess_word_major(
    indices: jax.Array,
    valid_rows_mask: jax.Array,
    cfg: word_major_config.WordMajorConfig,
) -> word_major_refs.IndexRef:
    """Splits the output tile groups into one run per row partition.

    The runs have near-equal SparseCore cost
    (``word_major_config.TileGroupCost``).

    Args:
      indices: Indices for gather.
      valid_rows_mask: Mask indicating valid rows, padded to whole tile groups.
      cfg: Word-major kernel config.

    Returns:
      The kernel's index refs: the runs' tile-group bounds and the gather
      indices with invalid rows marked -1.
    """
    cost = word_major_config.TileGroupCost
    group_rows = jnp.sum(
        valid_rows_mask.reshape(cfg.num_tile_groups, -1), axis=-1, dtype=jnp.int32
    )
    group_partitions = _split_runs(group_rows * cost.ROW + cost.GROUP, cfg)
    masked_indices = _masked_indices(indices, valid_rows_mask, cfg)
    return word_major_refs.IndexRef(
        group_partitions=group_partitions,
        indices=jnp.pad(masked_indices, (0, cfg.index_padding), constant_values=-1),
    )


def word_major_plan_kernel(
    scalar_ref: word_major_refs.IndexRef,
    topk_weights_hbm_ref: jax.Ref,
    row_slots_hbm_ref: jax.Ref,
    row_sources_hbm_ref: jax.Ref,
    row_weights_hbm_ref: jax.Ref,
    counts_hbm_ref: jax.Ref,
    scratch_ref: word_major_refs.ScratchRef,
    *,
    cfg: word_major_config.WordMajorConfig,
):
    """Each subcore compacts its run's rows to its HBM row list."""
    core_id = jax.lax.axis_index((cfg.core_axis_name, cfg.subcore_axis_name))
    refs = word_major_refs.KernelRefs(
        index=scalar_ref,
        data=word_major_refs.DataRef(
            source=None,
            topk_weights=topk_weights_hbm_ref,
            out=None,
            row_slots=row_slots_hbm_ref,
            row_sources=row_sources_hbm_ref,
            row_weights=row_weights_hbm_ref,
        ),
        scratch=scratch_ref,
    )
    _stage_partitions(refs)
    word_major_kernel.call_plan_pipeline(
        core_id=core_id,
        row_partition_id=core_id // cfg.num_column_partitions,
        refs=refs,
        counts_hbm_ref=counts_hbm_ref,
        cfg=cfg,
    )


def word_major_planned_kernel(
    scalar_ref: word_major_refs.IndexRef,
    in_hbm_ref: jax.Ref,
    row_slots_hbm_ref: jax.Ref,
    row_sources_hbm_ref: jax.Ref,
    row_weights_hbm_ref: jax.Ref,
    counts_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    scratch_ref: word_major_refs.ScratchRef,
    *,
    cfg: word_major_config.WordMajorConfig,
):
    """Each subcore gathers and reduces the row list word_major_plan_kernel
    wrote for it."""
    core_id = jax.lax.axis_index((cfg.core_axis_name, cfg.subcore_axis_name))
    refs = word_major_refs.KernelRefs(
        index=scalar_ref,
        data=word_major_refs.DataRef(
            source=in_hbm_ref,
            topk_weights=None,
            out=out_hbm_ref,
            row_slots=row_slots_hbm_ref,
            row_sources=row_sources_hbm_ref,
            row_weights=row_weights_hbm_ref,
        ),
        scratch=scratch_ref,
    )
    _stage_partitions(refs)
    word_major_kernel.call_planned_pipeline(
        core_id=core_id,
        row_partition_id=core_id // cfg.num_column_partitions,
        refs=refs,
        counts_hbm_ref=counts_hbm_ref,
        col_start=(core_id % cfg.num_column_partitions) * cfg.col_size,
        cfg=cfg,
    )


def _stage_partitions(refs: word_major_refs.KernelRefs):
    copy = pltpu.make_async_copy(
        refs.index.group_partitions,
        refs.scratch.partitions_vmem,
        refs.scratch.sem.at[0],
    )
    copy.start()
    copy.wait()


def _ragged_gather_reduce_word_major(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    cfg: word_major_config.WordMajorConfig,
) -> jax.Array:
    """The SparseCore gather-reduce with word-major reduction (see
    ``word_major_kernel``)."""
    padding = cfg.padded_input_size - cfg.input_size
    topk_weights_f32 = jnp.pad(
        topk_weights.astype(jnp.float32), (0, padding + cfg.index_padding)
    )
    valid_rows_mask = jnp.pad(valid_rows_mask, (0, padding), constant_values=False)
    scalar = _preprocess_word_major(indices, valid_rows_mask, cfg)

    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=cfg.sc_info.num_cores,
        num_subcores=cfg.sc_info.num_subcores,
        core_axis_name=cfg.core_axis_name,
        subcore_axis_name=cfg.subcore_axis_name,
    )
    row_list = cfg.num_tot_cores * cfg.row_list_region_size
    kernel_call = functools.partial(
        core_map_helper.kernel,
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            disable_bounds_checks=True,
            needs_layout_passes=False,
        ),
        scratch_types=(word_major_refs.ScratchRef.create_scratch_types(cfg),),
        mesh=vector_mesh,
    )
    # The rows are compacted by a call of their own, which needs only the
    # routing: it runs on the SparseCore while the TensorCore still computes
    # x, and the combine call starts at its gathers.
    row_lists = kernel_call(
        functools.partial(word_major_plan_kernel, cfg=cfg),
        out_type=(
            jax.ShapeDtypeStruct((row_list,), jnp.int32),
            jax.ShapeDtypeStruct((row_list,), jnp.int32),
            jax.ShapeDtypeStruct((row_list,), jnp.float32),
            jax.ShapeDtypeStruct(
                (cfg.num_tot_cores * cfg.sc_info.num_lanes,), jnp.int32
            ),
        ),
        name="sc_ragged_gather_reduce_v2_plan",
    )(scalar, topk_weights_f32)
    out = kernel_call(
        functools.partial(word_major_planned_kernel, cfg=cfg),
        out_type=jax.ShapeDtypeStruct(
            (cfg.padded_input_size // cfg.reduce_group_size, cfg.aligned_hidden_size),
            cfg.in_dtype,
        ),
        name="sc_ragged_gather_reduce_v2",
    )(scalar, x, *row_lists)
    return out[: cfg.output_size, : cfg.hidden_size]


def _config(
    input_size: int,
    hidden_size: int,
    source_rows: int,
    reduce_group_size: int,
    in_dtype,
) -> config.Config:
    return config.Config(
        input_size=input_size,
        hidden_size=hidden_size,
        source_rows=source_rows,
        reduce_group_size=reduce_group_size,
        in_dtype=in_dtype,
        core_axis_name="core",
        subcore_axis_name="subcore",
        tpu_info=pltpu.get_tpu_info(),
    )


def _word_major_config(cfg: config.Config, column_packed: bool):
    return word_major_config.WordMajorConfig(
        **{f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)},
        column_packed=column_packed,
    )


def column_pair_period(
    source_rows: int, hidden_size: int, input_size: int, reduce_group_size: int
) -> int | None:
    """The column-pair period ``ragged_gather_reduce_v2_column_packed`` reads, or
    None when it does not serve the call (its bfloat16 word-major kernel does
    not).

    Halving the gathered bytes is the point: x's bfloat16 rows are packed in
    pairs per 32-bit word, so each gathered row also reads its neighbour.
    """
    cfg = _config(input_size, hidden_size, source_rows, reduce_group_size, jnp.bfloat16)
    if cfg.should_fallback or not word_major_config.is_supported(cfg):
        return None
    period = _word_major_config(cfg, column_packed=True).col_chunk_size
    # Each half of a period is whole lanes wide (gmm_v2 packs lane-aligned
    # halves); a column chunk is only a lane multiple.
    if period % (2 * cfg.tpu_info.num_lanes):
        return None
    return period


@jax.jit(static_argnames=("reduce_group_size",))
def ragged_gather_reduce_v2_column_packed(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
) -> jax.Array:
    """``ragged_gather_reduce_v2`` of a bfloat16 source held as column pairs.

    Args:
      x: uint32 ``(num_rows, hidden_size // 2)``: the bfloat16 source in the
        column pairs of gmm_v2's ``out_column_pair_period``, with the period
        ``column_pair_period`` returns.
      indices, topk_weights, valid_rows_mask, reduce_group_size: as for
        ``ragged_gather_reduce_v2``.

    Returns:
      The bfloat16 reduced output, ``(input_size // reduce_group_size,
      hidden_size)``, bitwise equal to ``ragged_gather_reduce_v2`` of the
      unpacked source.
    """
    assert x.dtype == jnp.uint32, x.dtype
    cfg = _config(
        indices.size, 2 * x.shape[-1], x.shape[0], reduce_group_size, jnp.bfloat16
    )
    assert not cfg.should_fallback and word_major_config.is_supported(cfg), (
        "no column-packed kernel for this call: check column_pair_period first"
    )
    return _ragged_gather_reduce_word_major(
        x,
        indices,
        topk_weights,
        valid_rows_mask,
        _word_major_config(cfg, column_packed=True),
    )


@jax.jit(static_argnames=("reduce_group_size",))
def ragged_gather_reduce_v2(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
) -> jax.Array:
    """Gathers ``x`` by ``indices``, weights and masks, then reduces by group.

    Args:
      x: 2-D input features, ``(num_rows, hidden_size)``.
      indices: 1-D gather indices, ``(input_size,)``.
      topk_weights: 1-D per-row weights, ``(input_size,)``.
      valid_rows_mask: 1-D bool mask of valid gathered rows, ``(input_size,)``.
      reduce_group_size: number of consecutive rows summed into one output row.

    Returns:
      Reduced output, ``(input_size // reduce_group_size, hidden_size)``.
    """
    # Step 1: Create config object.
    cfg = _config(indices.size, x.shape[-1], x.shape[0], reduce_group_size, x.dtype)

    # Step 2: Fallback to compiler version if needed.
    if cfg.should_fallback:
        return _fallback_implementation(
            x, indices, topk_weights, valid_rows_mask, reduce_group_size
        )
    if word_major_config.is_supported(cfg):
        return _ragged_gather_reduce_word_major(
            x,
            indices,
            topk_weights,
            valid_rows_mask,
            _word_major_config(cfg, column_packed=False),
        )

    # Step 3: Pre-process inputs (weights, padding, row partitions).
    # Simplify topk gather by using fp32 and ensure data is always word aligned.
    topk_weights_f32 = topk_weights.astype(jnp.float32)

    # Pad the input so each row partition holds a whole number of reduce
    # groups; no group is then split across two physical cores.
    valid_rows_mask = jnp.pad(
        valid_rows_mask,
        (0, cfg.padded_input_size - cfg.input_size),
        constant_values=False,
    )

    scalar = _preprocess_scalar_data(indices, valid_rows_mask, cfg)

    # Step 4: Launch the SparseCore kernel.
    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=cfg.sc_info.num_cores,
        num_subcores=cfg.sc_info.num_subcores,
        core_axis_name=cfg.core_axis_name,
        subcore_axis_name=cfg.subcore_axis_name,
    )

    out, _ = core_map_helper.kernel(
        functools.partial(main_kernel, cfg=cfg),
        out_type=(
            jax.ShapeDtypeStruct(
                (cfg.padded_input_size // reduce_group_size, cfg.aligned_hidden_size),
                x.dtype,
            ),
            jax.ShapeDtypeStruct(
                (cfg.num_tot_cores * cfg.row_list_region_size,), jnp.int32
            ),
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

    # Step 5: Drop the padding (a no-op at aligned shapes).
    return out[: cfg.output_size, : cfg.hidden_size]
