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
"""SparseCore ragged_gather_reduce_v2 for hidden sizes of an odd lane-tile count.

Nemotron-3-Nano's hidden size 2688 = 21 x 128 has no power-of-two column split
that divides it, so the shared v2 config ends with more row partitions than
SIMD lanes. `Config.num_column_partitions` and `ragged_gather_reduce_v2` are
copied from `kernels/sparse_core/ragged_gather_reduce_v2/` (config.py and
wrapper.py) at 498a0df735; changes: the legal-partitioning loop drops its
lane-alignment condition, a hidden size that needs padding pads to a width
with few column chunks (`aligned_hidden_size`), the wrapper pads x's columns
to that width, and the column chunk and its compute loop are sized for this
model (`max_col_chunk_size`, `col_loop_unroll`, `skip_garbage_writes`). A
column partition gathered in one chunk (hidden 2688) runs the SparseCore body
`ragged_gather_reduce_v2_pipeline`, which computes the shared kernel's values
in one software pipeline per subcore over `window_size`-row windows; any
other runs the shared body.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    config,
    memory_ref,
    wrapper,
)
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels import (
    ragged_gather_reduce_v2_pipeline as pipeline,
)


class Config(config.Config):
    # A whole column partition (2 x 1408 at hidden 2688) is one chunk, so each
    # reduced row leaves in one scatter DMA instead of one per chunk, and the
    # unrolled compute loop overlaps its rows' loads.
    @property
    def max_col_chunk_size(self) -> int:
        return 1536

    @property
    def col_loop_unroll(self) -> int:
        return 4

    # On the shared body, rows whose group is not final in their sub-chunk
    # (about a quarter of the routed rows at EP8, more under skewed routing)
    # would all scatter to the one garbage row; their DMAs contend on it.
    @property
    def skip_garbage_writes(self) -> bool:
        return True

    @property
    def pipelined(self) -> bool:
        """Whether the combine runs the pipelined body (one column chunk)."""
        return self.num_col_chunks == 1

    @property
    def max_window(self) -> int:
        """Blocks per window that fit the running body's scratch: of
        `row_chunk_size` rows on the shared body, `INDEX_ROWS` on the
        pipelined one."""
        if not self.pipelined:
            return super().max_window
        rows = pipeline.window_rows_capacity(self)
        max_blocks = pl.cdiv(self.row_partition_size, pipeline.INDEX_ROWS)
        return max(1, min(rows // pipeline.INDEX_ROWS, max_blocks))

    @property
    def window_size(self) -> int:
        if not self.pipelined:
            return super().window_size
        return self.max_window * pipeline.INDEX_ROWS

    @property
    def num_column_partitions(self) -> int:
        """Calculates the number of row partitions."""
        # DMA constraint requires column partition to be multiple of lane size.
        # Prefer to use a large number of column partitions, as long as each
        # partition's size is not too small for DMA pipeline efficiency and each
        # partition's size can divide the hidden size.
        # Each column partition will do DMA pipelining on col_size.
        num_lanes = self.tpu_info.num_lanes
        num_simd_lanes = self.sc_info.num_lanes
        preferred_num_stages = 4
        num_column_partitions = 1
        while (
            self.num_tot_cores % (num_column_partitions * 2) == 0
            and self.hidden_size % (num_lanes * num_column_partitions * 2) == 0
            and self.hidden_size // (num_column_partitions * 2 * num_lanes)
            >= preferred_num_stages
        ):
            next_candidate = num_column_partitions * 2
            next_row_partitions = self.num_tot_cores // next_candidate

            # Calculate exactly how many pipeline invocations (outer loop).
            row_chunk_size = self.get_row_chunk_size(next_row_partitions)
            num_iterations = self.input_size // (row_chunk_size * next_row_partitions)

            # Too many row partitions for the SIMD lanes: split the columns
            # further before weighing the iteration count.
            if self.num_tot_cores // num_column_partitions > num_simd_lanes:
                num_column_partitions = next_candidate
                continue

            # Too many iterations cause high cumulative pipeline overhead. Set
            # the limit based on empirical data.
            if num_iterations > config._CostModelConstants.MAX_ITERATIONS:
                break

            num_column_partitions = next_candidate
        # A hidden size too narrow for the preferred pipeline depth per column
        # partition (e.g. a 768-wide latent MoE), or one whose count of lane
        # tiles is odd (e.g. 2688 = 21 x 128), stops the loop above while
        # every SparseCore subcore is still its own row partition, more than
        # there are SIMD lanes. Give up pipeline depth for a legal
        # partitioning: keep halving each column partition's width (doubling
        # the partition count). A hidden size the partitions do not divide is
        # padded to `aligned_hidden_size`.
        while (
            self.num_tot_cores // num_column_partitions > num_simd_lanes
            and self.num_tot_cores % (num_column_partitions * 2) == 0
        ):
            num_column_partitions *= 2
        return num_column_partitions

    # How much wider than lane alignment a padded column partition may get.
    MAX_PAD_FRACTION = 0.25

    @property
    def aligned_hidden_size(self) -> int:
        """Pads to whole lane tiles per column partition and, when that pads,
        on to the width (at most `MAX_PAD_FRACTION` wider) whose config gathers
        each partition in the fewest column chunks, narrowest first.

        Each column chunk is one gather pipeline pass, and a partition width
        with no large lane-multiple divisor under `max_col_chunk_size` runs
        many small ones (at a 1024 cap: 1408 = 11 x 128 columns in 11 chunks
        of 128, 1536 in 2 of 768).
        """
        num_lanes = self.tpu_info.num_lanes
        num_partitions = self.num_column_partitions
        col_size = pl.cdiv(self.hidden_size, num_lanes * num_partitions) * num_lanes
        if col_size * num_partitions == self.hidden_size:
            return self.hidden_size
        max_col_size = int(col_size * (1 + self.MAX_PAD_FRACTION))

        def num_col_chunks(width: int) -> int:
            # The config the combine builds for an x this wide.
            cfg = dataclasses.replace(self, hidden_size=width)
            return cfg.num_col_chunks

        widths = range(
            col_size * num_partitions,
            max_col_size * num_partitions + 1,
            num_lanes * num_partitions,
        )
        return min(widths, key=lambda width: (num_col_chunks(width), width))


def unpadded_input_width(hidden_size: int, input_size: int, dtype: jnp.dtype) -> int:
    """Smallest width >= ``hidden_size`` of an ``x`` the combine takes unpadded.

    For ``input_size`` rows of ``dtype``; columns past ``hidden_size`` then only
    reach output columns that the caller slices off. ``hidden_size`` itself on
    a chip whose SparseCore these kernels do not run on.
    """
    tpu_info = pltpu.get_tpu_info()
    if get_sparse_core_info(tpu_info) is None:
        return hidden_size

    def config(width: int) -> Config:
        return Config(
            input_size=input_size,
            hidden_size=width,
            source_rows=input_size,
            reduce_group_size=1,
            in_dtype=dtype,
            core_axis_name="core",
            subcore_axis_name="subcore",
            tpu_info=tpu_info,
        )

    width = hidden_size
    while (aligned := config(width).aligned_hidden_size) != width:
        width = aligned
    return width


def _config(x: jax.Array, indices: jax.Array, reduce_group_size: int) -> Config:
    return Config(
        input_size=indices.size,
        hidden_size=x.shape[-1],
        source_rows=x.shape[0],
        reduce_group_size=reduce_group_size,
        in_dtype=x.dtype,
        core_axis_name="core",
        subcore_axis_name="subcore",
        tpu_info=pltpu.get_tpu_info(),
    )


def _kernel_inputs(x, indices, topk_weights, valid_rows_mask, cfg: Config):
    """The SparseCore kernel's operands, and per output group whether any of
    its rows is valid."""
    # Simplify topk gather by using fp32 and ensure data is always word aligned.
    topk_weights_f32 = topk_weights.astype(jnp.float32)

    # Pad the input so each row partition holds a whole number of reduce
    # groups; no group is then split across two physical cores.
    valid_rows_mask = jnp.pad(
        valid_rows_mask,
        (0, cfg.padded_input_size - cfg.input_size),
        constant_values=False,
    )

    scalar, mask = wrapper._preprocess_scalar_data(indices, valid_rows_mask, cfg)

    # Every column partition gathers whole `col_size` columns, and the kernel
    # runs without bounds checks: pad x's columns to the partitioned width.
    if cfg.aligned_hidden_size != cfg.hidden_size:
        x = jnp.pad(x, ((0, 0), (0, cfg.aligned_hidden_size - cfg.hidden_size)))
    return (scalar, x, topk_weights_f32), mask


def _vector_mesh(cfg: Config):
    return plsc.VectorSubcoreMesh(
        num_cores=cfg.sc_info.num_cores,
        num_subcores=cfg.sc_info.num_subcores,
        core_axis_name=cfg.core_axis_name,
        subcore_axis_name=cfg.subcore_axis_name,
    )


_COMPILER_PARAMS = pltpu.CompilerParams(
    use_tc_tiling_on_sc=True,
    disable_bounds_checks=True,
    needs_layout_passes=False,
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
    cfg = _config(x, indices, reduce_group_size)

    # Step 2: Fallback to compiler version if needed.
    if cfg.should_fallback:
        return wrapper._fallback_implementation(
            x, indices, topk_weights, valid_rows_mask, reduce_group_size
        )

    # Step 3: Pre-process inputs (weights, padding, sort by validity).
    operands, mask = _kernel_inputs(x, indices, topk_weights, valid_rows_mask, cfg)

    # Step 4: Launch the SparseCore kernel.
    if cfg.pipelined:
        body = pipeline.main_kernel
        scratch = pipeline.Scratch.create_scratch_types(cfg)
        out_rows = cfg.padded_input_size // reduce_group_size
    else:
        # The shared body's garbage scatter destination is one extra row.
        body = wrapper.main_kernel
        scratch = memory_ref.ScratchRef.create_scratch_types(cfg)
        out_rows = cfg.padded_input_size // reduce_group_size + 1
    out = core_map_helper.kernel(
        functools.partial(body, cfg=cfg),
        out_type=jax.ShapeDtypeStruct((out_rows, cfg.aligned_hidden_size), jnp.float32),
        compiler_params=_COMPILER_PARAMS,
        scratch_types=(scratch,),
        mesh=_vector_mesh(cfg),
        name="sc_ragged_gather_reduce_v2",
    )(*operands)

    # Step 5: Post-process the output (zero empty groups, cast, drop padding).
    # Rows are dropped last, so a caller that slices x's own padding columns
    # off the result fuses both slices into this pass.
    # TODO: Use zero initialization instead of masking.
    mask = jnp.pad(mask[: cfg.output_size], (0, out.shape[0] - cfg.output_size))
    out = jnp.where(mask[:, None], out, jnp.zeros_like(out)).astype(x.dtype)
    return out[: cfg.output_size, : cfg.hidden_size]


def scale_bf16(out: jax.Array, scale: float) -> jax.Array:
    """bf16(scale * out) of a bfloat16 ``out``: a bfloat16 MoE output's
    ``routed * scale`` joined to a zero shared partial, as XLA compiles
    `adapter.split_dense.combine` with a zero shared partial (``0 + x`` folds
    to ``x``)."""
    scaled = lax.reduce_precision(
        out.astype(jnp.float32) * scale, exponent_bits=8, mantissa_bits=7
    )
    return scaled.astype(out.dtype)


@jax.jit(static_argnames=("reduce_group_size", "scale", "hidden_size"))
def ragged_gather_reduce_v2_scaled(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
    *,
    scale: float,
    hidden_size: int,
) -> jax.Array:
    """``scale_bf16(ragged_gather_reduce_v2(...)[:, :hidden_size], scale)``
    of a bfloat16 ``x`` (``hidden_size`` <= its width), bit for bit as one
    jitted program computes it: XLA fuses that pass and rounds the float32
    sums to bfloat16 once, after the scale.

    On the pipelined body the SparseCore kernel writes this bfloat16 output
    itself (`pipeline.PackedOut`), so the float32 sums never reach HBM and no
    TensorCore pass masks, slices and scales them. Other shapes take
    `ragged_gather_reduce_v2` and that pass.
    """
    cfg = _config(x, indices, reduce_group_size)
    packed = (
        not cfg.should_fallback
        and cfg.pipelined
        and x.dtype == jnp.bfloat16
        and hidden_size <= x.shape[-1]
        and (cfg.row_partition_size // reduce_group_size) % 2 == 0
        and all(
            pipeline.PackedOut(scale, hidden_size).partition_width(cfg, p) > 0
            for p in range(cfg.num_column_partitions)
        )
        and pipeline.window_rows_capacity(cfg, packed=True) >= cfg.window_size
    )
    if not packed:
        out = ragged_gather_reduce_v2(
            x, indices, topk_weights, valid_rows_mask, reduce_group_size
        )
        return scale_bf16(out[:, :hidden_size], scale)

    operands, _ = _kernel_inputs(x, indices, topk_weights, valid_rows_mask, cfg)
    out_rows = cfg.padded_input_size // reduce_group_size
    out = core_map_helper.kernel(
        functools.partial(
            pipeline.main_kernel,
            cfg=cfg,
            packed=pipeline.PackedOut(scale=scale, width=hidden_size),
        ),
        out_type=jax.ShapeDtypeStruct((out_rows, hidden_size), jnp.bfloat16),
        compiler_params=_COMPILER_PARAMS,
        scratch_types=(pipeline.Scratch.create_scratch_types(cfg, packed=True),),
        mesh=_vector_mesh(cfg),
        name="sc_ragged_gather_reduce_v2_scaled",
    )(*operands)
    return out[: cfg.output_size]
