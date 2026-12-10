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
"""Fused gate/up and down MoE MLP Pallas kernel built on ``gmm_v2`` primitives.

Each expert's weights stream through VMEM slots via explicit asynchronous DMAs:
gate/up weights in ``up_parts`` column parts, then down weights in
``down_parts`` column parts. Each slot is refilled with the next expert's
weights once the matmul reading it completes, overlapping copies with the other
parts' matmuls while keeping intermediate activations in VMEM. Every row
follows the arithmetic of ``gmm_v2`` gate/up (fused activation) followed by
``gmm_v2`` down: matching generation matmul column blocks, block-scale
multiplies, and fp32 accumulation order.

Provenance: adapted from vllm-project/vllm-torchtpu#2821 (Yin Lin).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING, ClassVar, Protocol, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    DEFAULT_GMM_VMEM_FRACTION,
    GmmConfigs,
    MetadataRef,
    _get_lhs_sublane_size,
    align_to,
    apply_act_fn,
    calculate_tiling,
    fill_metadata,
    get_cost_estimate,
    get_packing_factor,
    interleave_lane,
    is_valid_fuse_act,
    make_gmm_configs,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

_LHS_NDIM: int = 2
_WEIGHT_NDIM: int = 3
_BLOCK_SCALE_NDIM: int = 4
_GATE_UP_FACTOR: int = 2
_DOUBLE_BUFFER: int = 2
_BITS_PER_BYTE: int = 8
# Default admission VMEM cap matches gmm_v2 (0.90), while the compiler ceiling
# sits at 0.96 to reserve 6% stack headroom and stay 4% below physical VMEM.
_MLP_VMEM_LIMIT_FRACTION: float = DEFAULT_GMM_VMEM_FRACTION
_MLP_COMPILER_VMEM_FRACTION: float = 0.96

_ArrayOrStruct = jax.Array | jax.ShapeDtypeStruct


class _AsyncCopy(Protocol):
    """Structural interface for Pallas asynchronous DMA copy descriptors."""

    def start(self) -> None:
        """Start the asynchronous DMA transfer."""

    def wait(self) -> None:
        """Wait for the asynchronous DMA transfer to complete."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MlpWeights:
    """Gate/up and down weights plus optional scales for ``gmm_v2_mlp``.

    Attributes:
        w1: Gate/up projection weights ``[size_group, size_k, 2 * size_inter]``.
        w2: Down projection weights ``[size_group, size_inter, size_n]``.
        w1_scale: Optional gate/up 4-D FP32 block scales.
        w2_scale: Optional down 4-D FP32 block scales.
    """

    w1: _ArrayOrStruct
    w2: _ArrayOrStruct
    w1_scale: _ArrayOrStruct | None = None
    w2_scale: _ArrayOrStruct | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class MlpOptions:
    """Static execution and tiling options for ``gmm_v2_mlp``.

    Provisional defaults are chosen from the decode cost model and will be
    tuned per TPU generation before enabling this path by default:
    - ``DEFAULT_TILE_ROWS = 64`` matches ``gmm_v2``'s 4-bit base row tile
      (``128 // 2``), reusing resident expert weights across tiles past 64 rows.
    - ``DEFAULT_BUCKETS = (32, 64)`` covers half-tile and full-tile expert
      groups without instruction-memory bloat.
    - ``up_parts = 2`` overlaps DMA prefetch of gate/up part ``i + 1`` with MXU
      compute on part ``i``; ``down_parts = 1`` keeps down weights resident.

    Attributes:
        fuse_act: Name of the fused gate/up activation function, or None.
        up_parts: Number of column parts for gate/up weights per expert.
        down_parts: Number of column parts for down weights per expert.
        buckets: Optional ascending row bucket sizes below ``tile_rows``.
        tile_rows: Optional maximum rows per gm tile.
        vmem_limit_bytes: Optional compiler VMEM budget in bytes.
        maybe_quantize_lhs: Whether on-the-fly LHS quantization is requested.
        rhs_quant_dtype: Optional logical dtype for packed RHS carriers.
    """

    DEFAULT_BUCKETS: ClassVar[tuple[int, ...]] = (32, 64)
    DEFAULT_TILE_ROWS: ClassVar[int] = 64

    fuse_act: str | None = None
    up_parts: int = 2
    down_parts: int = 1
    buckets: tuple[int, ...] | None = None
    tile_rows: int | None = None
    vmem_limit_bytes: int | None = None
    maybe_quantize_lhs: bool = False
    rhs_quant_dtype: jnp.dtype | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class MlpConfigs:
    """Static tiling and partitioning config for the fused ``gmm_v2_mlp`` kernel.

    Attributes:
        up: Gate/up projection config with fused activation.
        down: Down projection config.
        up_parts: Number of column parts for gate/up weights per expert.
        down_parts: Number of column parts for down weights per expert.
        bucket_sizes: Ascending row bucket sizes ending with ``tile_m``.
        tile_m: Rows per gm tile in the fused kernel.
    """

    up: GmmConfigs
    down: GmmConfigs
    up_parts: int
    down_parts: int
    bucket_sizes: tuple[int, ...]
    tile_m: int

    @property
    def size_inter(self) -> int:
        """Return the intermediate MLP width after gate/up activation."""
        return self.up.out_size_n

    @property
    def up_part_size(self) -> int:
        """Return the column width of each gate/up weight part."""
        return self.size_inter // self.up_parts

    @property
    def down_part_size(self) -> int:
        """Return the column width of each down-projection weight part."""
        return self.down.dims.size_n // self.down_parts


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _MlpScalarRefs:
    """SMEM scalar-prefetch references for ``_mlp_kernel_main``."""

    group_sizes: jax.Array
    group_offset: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _MlpInputRefs:
    """HBM input references for ``_mlp_kernel_main``."""

    lhs: jax.Array
    w1: jax.Array
    w1_scale: jax.Array
    w2: jax.Array
    w2_scale: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _MlpScratchRefs:
    """VMEM/SMEM scratch and DMA semaphore references for ``_mlp_kernel_main``."""

    w1_gate_slots: jax.Array
    w1_up_slots: jax.Array
    w1_gate_scale_slots: jax.Array
    w1_up_scale_slots: jax.Array
    w2_slots: jax.Array
    w2_scale_slots: jax.Array
    inter: jax.Array
    partial_out: jax.Array | None
    metadata: MetadataRef
    semaphores: jax.Array


def _packing_factor_or_none(
    storage_dtype: jnp.dtype,
    quant_dtype: jnp.dtype | None,
) -> int | None:
    """Return the RHS packing factor, or None when dtypes are incompatible."""
    if quant_dtype is None or quant_dtype == storage_dtype:
        return 1
    storage_bits = jax.dtypes.itemsize_bits(storage_dtype)
    quant_bits = jax.dtypes.itemsize_bits(quant_dtype)
    if quant_bits <= 0 or storage_bits < quant_bits or storage_bits % quant_bits != 0:
        return None
    return get_packing_factor(storage_dtype, quant_dtype)


def _mlp_gmm_config_supported(cfg: GmmConfigs) -> bool:
    """Return whether one projection's ``GmmConfigs`` fits ``gmm_v2_mlp``."""
    n_factor = _GATE_UP_FACTOR if cfg.fuse_act else 1
    return not (
        cfg.rhs_cfgs.should_unpack
        or cfg.rhs_cfgs.has_bias
        or cfg.rhs_cfgs.has_global_scale
        or cfg.rhs_cfgs.has_compact_scale
        or not cfg.rhs_cfgs.should_dequantize_after_matmul
        or cfg.lhs_cfgs.should_quantize
        or cfg.tiles.tile_k != cfg.dims.size_k
        or cfg.tiles.tile_n * n_factor != cfg.dims.size_n
    )


def _mlp_layout_supported(
    cfgs: MlpConfigs,
    *,
    num_lanes: int,
    matmul_col_size: int,
) -> bool:
    """Return whether ``cfgs`` satisfies column-part, K-block, and bucket alignment."""
    up, down = cfgs.up, cfgs.down
    return not (
        down.dims.size_k != up.out_size_n
        or up.out_size_n % cfgs.up_parts != 0
        or down.dims.size_n % cfgs.down_parts != 0
        # Each gate/up part holds whole interleaved matmul column blocks.
        or (_GATE_UP_FACTOR * cfgs.up_part_size) % matmul_col_size != 0
        or cfgs.up_part_size % num_lanes != 0
        or cfgs.down_part_size % matmul_col_size != 0
        or up.rhs_cfgs.quant_block_size % num_lanes != 0
        or down.rhs_cfgs.quant_block_size % num_lanes != 0
        or any(
            bucket <= 0 or bucket % up.dims.size_lhs_sublane != 0
            for bucket in cfgs.bucket_sizes
        )
    )


def _mlp_options_valid(options: MlpOptions) -> bool:
    """Return whether static ``MlpOptions`` fields are valid."""
    return not (
        options.fuse_act is None
        or not is_valid_fuse_act(options.fuse_act)
        or options.up_parts <= 0
        or options.down_parts <= 0
        or (options.tile_rows is not None and options.tile_rows <= 0)
        or (options.vmem_limit_bytes is not None and options.vmem_limit_bytes <= 0)
    )


def _mlp_shapes_valid(
    lhs: _ArrayOrStruct,
    weights: MlpWeights,
    group_sizes: _ArrayOrStruct,
    options: MlpOptions,
) -> bool:
    """Validate tensor ranks, dtypes, positive dims, and block-scale shapes."""
    if (
        weights.w1_scale is None
        or weights.w2_scale is None
        or lhs.ndim != _LHS_NDIM
        or weights.w1.ndim != _WEIGHT_NDIM
        or weights.w2.ndim != _WEIGHT_NDIM
        or weights.w1_scale.ndim != _BLOCK_SCALE_NDIM
        or weights.w2_scale.ndim != _BLOCK_SCALE_NDIM
        or group_sizes.ndim != 1
    ):
        return False
    if (
        weights.w1_scale.dtype != jnp.float32
        or weights.w2_scale.dtype != jnp.float32
        or group_sizes.dtype != jnp.int32
    ):
        return False
    size_m, size_k = lhs.shape
    size_group, w1_rows, w1_cols = weights.w1.shape
    w2_groups, w2_rows, size_n = weights.w2.shape
    if (
        size_m <= 0
        or size_k <= 0
        or size_group <= 0
        or w1_rows <= 0
        or w1_cols <= 0
        or w2_rows <= 0
        or size_n <= 0
        or size_group != w2_groups
        or size_group > group_sizes.shape[0]
    ):
        return False
    w1_packing = _packing_factor_or_none(weights.w1.dtype, options.rhs_quant_dtype)
    w2_packing = _packing_factor_or_none(weights.w2.dtype, options.rhs_quant_dtype)
    if w1_packing is None or w2_packing is None:
        return False
    w1_k = w1_rows * w1_packing
    w2_k = w2_rows * w2_packing
    w1_num_blocks = weights.w1_scale.shape[1]
    w2_num_blocks = weights.w2_scale.shape[1]
    return (
        size_k == w1_k
        and w1_cols == _GATE_UP_FACTOR * w2_k
        and w1_num_blocks > 0
        and w2_num_blocks > 0
        and w1_k % w1_num_blocks == 0
        and w2_k % w2_num_blocks == 0
        and weights.w1_scale.shape == (size_group, w1_num_blocks, 1, w1_cols)
        and weights.w2_scale.shape == (size_group, w2_num_blocks, 1, size_n)
    )


def _mlp_vmem_limit_bytes(options: MlpOptions, vmem_capacity_bytes: int) -> int:
    """Resolve the admission VMEM budget in bytes for ``gmm_v2_mlp``."""
    if options.vmem_limit_bytes is not None:
        return options.vmem_limit_bytes
    return int(vmem_capacity_bytes * _MLP_VMEM_LIMIT_FRACTION)


def _mlp_compiler_vmem_limit_bytes(
    options: MlpOptions, vmem_capacity_bytes: int
) -> int:
    """Resolve the compiler VMEM ceiling in bytes for ``gmm_v2_mlp``."""
    if options.vmem_limit_bytes is not None:
        return options.vmem_limit_bytes
    return int(vmem_capacity_bytes * _MLP_COMPILER_VMEM_FRACTION)


def _mlp_vmem_bytes(
    cfgs: MlpConfigs,
    w1_num_blocks: int,
    w2_num_blocks: int,
    *,
    scale_sublane_tiling: int,
    stage_rows: int | None = None,
) -> int:
    """Estimate combined VMEM bytes for ``gmm_v2_mlp`` or ``gmm_v2_mlp_scatter``.

    Includes sublane padding on the rank-4 FP32 scale slots (whose singleton
    axis ``-2`` pads up to ``scale_sublane_tiling`` sublanes in VMEM) and the
    streamed FP32 matmul block accumulator scratch. When ``stage_rows`` is
    provided, replaces ``partial_out`` and the pipeline output tile buffers
    with the double-buffered scatter/owner-tail stage and accounts for the
    concatenated output staging buffer.

    Args:
        cfgs: Candidate fused MLP configuration.
        w1_num_blocks: Number of block-scale groups along ``w1`` K.
        w2_num_blocks: Number of block-scale groups along ``w2`` K.
        scale_sublane_tiling: Hardware VMEM sublane tiling for FP32 arrays.
        stage_rows: Optional rows per double-buffered scatter stage slot.

    Returns:
        Combined VMEM allocation footprint in bytes.
    """
    up, down = cfgs.up, cfgs.down
    dims = up.dims
    size_lhs_sublane = dims.size_lhs_sublane
    size_n = down.dims.size_n
    w1_bits = jax.dtypes.itemsize_bits(up.rhs_cfgs.dtype)
    w2_bits = jax.dtypes.itemsize_bits(down.rhs_cfgs.dtype)
    fp32_bytes = jnp.dtype(jnp.float32).itemsize
    scale_sublanes = align_to(1, scale_sublane_tiling)

    w1_slots_bytes = (
        _GATE_UP_FACTOR
        * cfgs.up_parts
        * dims.size_k
        * cfgs.up_part_size
        * w1_bits
        // _BITS_PER_BYTE
    )
    w1_scale_slots_bytes = (
        _GATE_UP_FACTOR
        * cfgs.up_parts
        * w1_num_blocks
        * scale_sublanes
        * cfgs.up_part_size
        * fp32_bytes
    )
    w2_slots_bytes = (
        cfgs.down_parts
        * cfgs.size_inter
        * cfgs.down_part_size
        * w2_bits
        // _BITS_PER_BYTE
    )
    w2_scale_slots_bytes = (
        cfgs.down_parts
        * w2_num_blocks
        * scale_sublanes
        * cfgs.down_part_size
        * fp32_bytes
    )
    tpu_info = pltpu.get_tpu_info()
    stream_cols = max(_GATE_UP_FACTOR * tpu_info.num_lanes, tpu_info.mxu_column_size)
    acc_bytes = cfgs.tile_m * stream_cols * fp32_bytes
    inter_bytes = cfgs.tile_m * cfgs.size_inter * up.out_dtype.itemsize
    lhs_tile_bytes = (
        _DOUBLE_BUFFER * cfgs.tile_m * dims.size_k * up.lhs_cfgs.dtype.itemsize
    )
    if stage_rows is not None:
        acc_bytes = max(acc_bytes, cfgs.tile_m * size_n * down.out_dtype.itemsize)
        output_bytes = _DOUBLE_BUFFER * stage_rows * size_n * down.out_dtype.itemsize
    else:
        partial_out_bytes = size_lhs_sublane * size_n * down.out_dtype.itemsize
        out_tile_bytes = _DOUBLE_BUFFER * cfgs.tile_m * size_n * down.out_dtype.itemsize
        output_bytes = partial_out_bytes + out_tile_bytes
    return (
        w1_slots_bytes
        + w1_scale_slots_bytes
        + w2_slots_bytes
        + w2_scale_slots_bytes
        + acc_bytes
        + inter_bytes
        + lhs_tile_bytes
        + output_bytes
    )


def _build_mlp_configs(
    lhs: _ArrayOrStruct,
    weights: MlpWeights,
    group_sizes: _ArrayOrStruct,
    group_offset: _ArrayOrStruct,
    options: MlpOptions,
) -> MlpConfigs | None:
    """Build and layout-validate ``MlpConfigs`` before VMEM budget admission."""
    if (
        not _mlp_options_valid(options)
        or not _mlp_shapes_valid(lhs, weights, group_sizes, options)
        or group_offset.shape != (1,)
        or group_offset.dtype != jnp.int32
        or weights.w1_scale is None
        or weights.w2_scale is None
    ):
        return None

    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    matmul_col_size = tpu_info.mxu_column_size
    if (
        options.vmem_limit_bytes is not None
        and options.vmem_limit_bytes > tpu_info.vmem_capacity_bytes
    ) or weights.w1.shape[-1] % (_GATE_UP_FACTOR * num_lanes) != 0:
        return None

    size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, lhs.shape[0])
    padded_size_m = align_to(lhs.shape[0], size_lhs_sublane)
    padded_lhs = jax.ShapeDtypeStruct((padded_size_m, lhs.shape[1]), lhs.dtype)

    # Tile both projections with gmm_v2's default VMEM fraction.
    vmem_limit_bytes = int(tpu_info.vmem_capacity_bytes * DEFAULT_GMM_VMEM_FRACTION)
    up = make_gmm_configs(
        cast("jax.Array", padded_lhs),
        cast("jax.Array", weights.w1),
        cast("jax.Array", weights.w1_scale),
        None,
        cast("jax.Array", group_sizes),
        cast("jax.Array", group_offset),
        tile_info=calculate_tiling,
        vmem_limit_bytes=vmem_limit_bytes,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=options.maybe_quantize_lhs,
        zero_initialize=False,
        fuse_act=options.fuse_act,
        rhs_quant_dtype=options.rhs_quant_dtype,
    )
    inter = jax.ShapeDtypeStruct((padded_size_m, up.out_size_n), up.out_dtype)
    down = make_gmm_configs(
        cast("jax.Array", inter),
        cast("jax.Array", weights.w2),
        cast("jax.Array", weights.w2_scale),
        None,
        cast("jax.Array", group_sizes),
        cast("jax.Array", group_offset),
        tile_info=calculate_tiling,
        vmem_limit_bytes=vmem_limit_bytes,
        out_dtype=lhs.dtype,
        acc_dtype=None,
        maybe_quantize_lhs=options.maybe_quantize_lhs,
        zero_initialize=False,
        fuse_act=None,
        rhs_quant_dtype=options.rhs_quant_dtype,
    )
    if not (_mlp_gmm_config_supported(up) and _mlp_gmm_config_supported(down)):
        return None

    requested_tile = (
        MlpOptions.DEFAULT_TILE_ROWS if options.tile_rows is None else options.tile_rows
    )
    tile_m = min(requested_tile, up.tiles.tile_m)
    raw_buckets = (
        MlpOptions.DEFAULT_BUCKETS if options.buckets is None else options.buckets
    )
    # Buckets at or above tile_m collapse into the tile itself.
    resolved_buckets = (
        *sorted({bucket for bucket in raw_buckets if bucket < tile_m}),
        tile_m,
    )
    cfgs = MlpConfigs(
        up=up,
        down=down,
        up_parts=options.up_parts,
        down_parts=options.down_parts,
        bucket_sizes=resolved_buckets,
        tile_m=tile_m,
    )
    if not _mlp_layout_supported(
        cfgs, num_lanes=num_lanes, matmul_col_size=matmul_col_size
    ):
        return None
    return cfgs


def make_mlp_configs(
    lhs: _ArrayOrStruct,
    weights: MlpWeights,
    group_sizes: _ArrayOrStruct,
    group_offset: _ArrayOrStruct,
    options: MlpOptions,
) -> MlpConfigs | None:
    """Build configs for ``gmm_v2_mlp``, or return None if unsupported.

    Unpadded activation row counts are aligned to the LHS sublane block size
    internally so ``make_mlp_configs`` and ``mlp_supported`` agree on every
    input shape. Both projections keep the tiles ``gmm_v2`` picks for them; the
    fused kernel requires a single K and N tile for each projection, block
    scales applied after matmul, unquantized activations, no bias, no global
    scale, no packed RHS unpacking, and a combined scratch + tile VMEM
    footprint within the effective VMEM budget.

    Args:
        lhs: Routed activations or shape/dtype spec ``[size_m, size_k]``.
        weights: Gate/up and down weights with 4-D FP32 block scales.
        group_sizes: Group sizes array or spec ``[size_lhs_group]``.
        group_offset: Starting group offset array or spec ``[1]``.
        options: Static execution, partitioning, and tiling options.

    Returns:
        A validated ``MlpConfigs`` instance, or None when unsupported.
    """
    cfgs = _build_mlp_configs(lhs, weights, group_sizes, group_offset, options)
    if cfgs is None or weights.w1_scale is None or weights.w2_scale is None:
        return None
    tpu_info = pltpu.get_tpu_info()
    effective_vmem_limit = _mlp_vmem_limit_bytes(options, tpu_info.vmem_capacity_bytes)
    scale_sublane_tiling = tpu_info.get_sublane_tiling(jnp.float32)
    required_vmem = _mlp_vmem_bytes(
        cfgs,
        weights.w1_scale.shape[1],
        weights.w2_scale.shape[1],
        scale_sublane_tiling=scale_sublane_tiling,
    )
    return cfgs if required_vmem <= effective_vmem_limit else None


@dataclasses.dataclass(frozen=True, slots=True)
class _MlpTransferRefs:
    """Paired HBM input refs and VMEM scratch refs for weight DMA helpers."""

    inputs: _MlpInputRefs
    scratch: _MlpScratchRefs


@dataclasses.dataclass(frozen=True, slots=True)
class _MlpTileWindow:
    """Local row window coordinates within one gm tile."""

    m_start_local: jax.Array
    m_end_local: jax.Array


@dataclasses.dataclass(frozen=True, slots=True)
class _MlpGroupFlow:
    """Group transition flags and IDs for pipelined weight prefetching."""

    group_id: jax.Array
    next_group_id: jax.Array
    is_new_group: jax.Array
    fetch_next: jax.Array


@dataclasses.dataclass(frozen=True, slots=True)
class _MlpStepContext:
    """Trace-time bundle shared by gate/up and down part helpers."""

    refs: _MlpTransferRefs
    window: _MlpTileWindow
    cfgs: MlpConfigs


@dataclasses.dataclass(frozen=True, slots=True)
class _MlpBlockSlice:
    """Row bucket and column bounds for one streamed VMEM matmul block."""

    bucket_m: int
    col_start: int
    col_end: int


def _run_async_copies(copies: Sequence[_AsyncCopy], *, start: bool) -> None:
    """Start or wait on every asynchronous DMA descriptor in ``copies``."""
    for copy in copies:
        if start:
            copy.start()
        else:
            copy.wait()


def _mlp_up_copies(
    refs: _MlpTransferRefs,
    part_idx: int,
    group_id: jax.Array,
    cfgs: MlpConfigs,
) -> tuple[_AsyncCopy, ...]:
    """Build gate/up weight and scale DMA descriptors for ``part_idx``."""
    up_part = cfgs.up_part_size
    size_inter = cfgs.size_inter
    col_start = part_idx * up_part
    sem = refs.scratch.semaphores.at[part_idx]
    return (
        pltpu.make_async_copy(
            refs.inputs.w1.at[group_id, :, pl.ds(col_start, up_part)],
            refs.scratch.w1_gate_slots.at[part_idx],
            sem,
        ),
        pltpu.make_async_copy(
            refs.inputs.w1.at[group_id, :, pl.ds(size_inter + col_start, up_part)],
            refs.scratch.w1_up_slots.at[part_idx],
            sem,
        ),
        pltpu.make_async_copy(
            refs.inputs.w1_scale.at[group_id, :, :, pl.ds(col_start, up_part)],
            refs.scratch.w1_gate_scale_slots.at[part_idx],
            sem,
        ),
        pltpu.make_async_copy(
            refs.inputs.w1_scale.at[
                group_id, :, :, pl.ds(size_inter + col_start, up_part)
            ],
            refs.scratch.w1_up_scale_slots.at[part_idx],
            sem,
        ),
    )


def _mlp_down_copies(
    refs: _MlpTransferRefs,
    part_idx: int,
    group_id: jax.Array,
    cfgs: MlpConfigs,
) -> tuple[_AsyncCopy, ...]:
    """Build down-projection weight and scale DMA descriptors for ``part_idx``."""
    down_part = cfgs.down_part_size
    col_start = part_idx * down_part
    sem = refs.scratch.semaphores.at[cfgs.up_parts + part_idx]
    return (
        pltpu.make_async_copy(
            refs.inputs.w2.at[group_id, :, pl.ds(col_start, down_part)],
            refs.scratch.w2_slots.at[part_idx],
            sem,
        ),
        pltpu.make_async_copy(
            refs.inputs.w2_scale.at[group_id, :, :, pl.ds(col_start, down_part)],
            refs.scratch.w2_scale_slots.at[part_idx],
            sem,
        ),
    )


def _mlp_transfer_up(
    refs: _MlpTransferRefs,
    part_idx: int,
    group_id: jax.Array,
    cfgs: MlpConfigs,
    *,
    start: bool,
) -> None:
    """Start or wait on gate/up DMA copies for ``part_idx`` and ``group_id``."""
    _run_async_copies(_mlp_up_copies(refs, part_idx, group_id, cfgs), start=start)


def _mlp_transfer_down(
    refs: _MlpTransferRefs,
    part_idx: int,
    group_id: jax.Array,
    cfgs: MlpConfigs,
    *,
    start: bool,
) -> None:
    """Start or wait on down-projection DMA copies for ``part_idx`` and ``group_id``."""
    _run_async_copies(_mlp_down_copies(refs, part_idx, group_id, cfgs), start=start)


def _mlp_find_first_group(
    lhs_group_sizes_ref: jax.Array,
    group_offset: jax.Array,
    max_num_group: jax.Array,
) -> jax.Array:
    """Return the first global group index in range with a positive row count."""

    def _is_empty(lhs_group_id: jax.Array) -> jax.Array:
        """Check whether ``lhs_group_id`` is in range and has zero rows."""
        clamped = jnp.minimum(lhs_group_id, max_num_group - 1)
        size = lhs_group_sizes_ref[clamped]
        return jnp.logical_and(lhs_group_id < max_num_group, size <= 0)

    def _next_group(lhs_group_id: jax.Array) -> jax.Array:
        """Advance the group search index by one."""
        return lhs_group_id + 1

    return lax.while_loop(_is_empty, _next_group, group_offset)


def _mlp_prefetch_first_group(
    refs: _MlpTransferRefs,
    first_lhs_group: jax.Array,
    group_offset: jax.Array,
    cfgs: MlpConfigs,
) -> None:
    """Launch weight DMAs for the first non-empty local group before tile 0."""
    max_num_group = group_offset + cfgs.up.dims.size_group

    def _launch_all() -> None:
        """Start every gate/up and down part DMA for the first active expert."""
        group_id = first_lhs_group - group_offset
        for part_idx in range(cfgs.up_parts):
            _mlp_transfer_up(refs, part_idx, group_id, cfgs, start=True)
        for part_idx in range(cfgs.down_parts):
            _mlp_transfer_down(refs, part_idx, group_id, cfgs, start=True)

    pl.when(first_lhs_group < max_num_group)(_launch_all)


def _mlp_accumulate_block(
    tiled_lhs_2d: jax.Array,
    weight_ref: jax.Array,
    scale_ref: jax.Array,
    cfg: GmmConfigs,
    block: _MlpBlockSlice,
) -> jax.Array:
    """Accumulate one block-scaled matmul column block directly from VMEM refs."""
    bucket_m, col_start, col_end = block.bucket_m, block.col_start, block.col_end
    rhs_qbs = cfg.rhs_cfgs.quant_block_size
    acc_dtype = cfg.acc_dtype
    # Slice columns first so the zero-stride scale load starts at column 0.
    scale_col_ref = cast("jax.Array", scale_ref.at[:, :, col_start:col_end])
    acc = jnp.zeros((bucket_m, col_end - col_start), dtype=acc_dtype)
    for start_k in range(0, cfg.tiles.tile_k, rhs_qbs):
        end_k = start_k + rhs_qbs
        block_acc = jnp.matmul(
            tiled_lhs_2d[:bucket_m, start_k:end_k],
            weight_ref[start_k:end_k, col_start:col_end],
            preferred_element_type=jnp.float32,
        ).astype(acc_dtype)
        block_id = start_k // rhs_qbs
        scale = scale_col_ref[block_id, pl.ds(0, bucket_m, 0), :]
        block_acc *= scale.astype(acc_dtype)
        acc += block_acc
    return acc


def _mlp_accumulate_fused_pair(
    tiled_lhs_2d: jax.Array,
    w_pair_refs: tuple[jax.Array, jax.Array],
    s_pair_refs: tuple[jax.Array, jax.Array],
    cfg: GmmConfigs,
    block: _MlpBlockSlice,
) -> jax.Array:
    """Accumulate one lane-interleaved gate/up column block from VMEM refs."""
    bucket_m, col_start, col_end = block.bucket_m, block.col_start, block.col_end
    w_gate_ref, w_up_ref = w_pair_refs
    s_gate_ref, s_up_ref = s_pair_refs
    s_gate_col_ref = cast("jax.Array", s_gate_ref.at[:, :, col_start:col_end])
    s_up_col_ref = cast("jax.Array", s_up_ref.at[:, :, col_start:col_end])
    rhs_qbs = cfg.rhs_cfgs.quant_block_size
    acc_dtype = cfg.acc_dtype
    acc = jnp.zeros(
        (bucket_m, _GATE_UP_FACTOR * (col_end - col_start)), dtype=acc_dtype
    )
    for start_k in range(0, cfg.tiles.tile_k, rhs_qbs):
        end_k = start_k + rhs_qbs
        w_pair = interleave_lane(
            w_gate_ref[start_k:end_k, col_start:col_end],
            w_up_ref[start_k:end_k, col_start:col_end],
        )
        block_acc = jnp.matmul(
            tiled_lhs_2d[:bucket_m, start_k:end_k],
            w_pair,
            preferred_element_type=jnp.float32,
        ).astype(acc_dtype)
        block_id = start_k // rhs_qbs
        s_pair = interleave_lane(
            s_gate_col_ref[block_id, pl.ds(0, bucket_m, 0), :],
            s_up_col_ref[block_id, pl.ds(0, bucket_m, 0), :],
        )
        block_acc *= s_pair.astype(acc_dtype)
        acc += block_acc
    return acc


def _mlp_row_mask(shape: tuple[int, ...], window: _MlpTileWindow) -> jax.Array:
    """Build the active row mask ``[m_start_local, m_end_local)`` for a tile."""
    iota = lax.broadcasted_iota(jnp.int32, shape, 0)
    return jnp.logical_and(window.m_start_local <= iota, iota < window.m_end_local)


def _mlp_compute_bucket_idx(
    m_end_local: jax.Array,
    bucket_sizes: tuple[int, ...],
) -> jax.Array:
    """Select the smallest row bucket index covering ``m_end_local``."""
    bucket_idx = jnp.int32(0)
    for bucket_m in bucket_sizes[:-1]:
        bucket_idx = bucket_idx + (m_end_local > bucket_m).astype(jnp.int32)
    return bucket_idx


def _mlp_up_part(
    tiled_lhs_ref: jax.Array,
    inter_ref: jax.Array,
    ctx: _MlpStepContext,
    part_idx: int,
    bucket_m: int,
) -> None:
    """Compute one gate/up column part with fused activation into ``inter_ref``."""
    cfgs = ctx.cfgs
    scratch = ctx.refs.scratch
    tpu_info = pltpu.get_tpu_info()
    step_inter = max(tpu_info.num_lanes, tpu_info.mxu_column_size // _GATE_UP_FACTOR)
    pair_cols = _GATE_UP_FACTOR * step_inter
    tiled_lhs_2d = tiled_lhs_ref.reshape(-1, cfgs.up.dims.size_k)
    inter_2d = inter_ref.reshape(-1, cfgs.size_inter)
    w_gate_ref = cast("jax.Array", scratch.w1_gate_slots.at[part_idx])
    w_up_ref = cast("jax.Array", scratch.w1_up_slots.at[part_idx])
    s_gate_ref = cast("jax.Array", scratch.w1_gate_scale_slots.at[part_idx])
    s_up_ref = cast("jax.Array", scratch.w1_up_scale_slots.at[part_idx])
    up_part = cfgs.up_part_size
    out_col_base = part_idx * up_part
    row_mask = _mlp_row_mask((bucket_m, step_inter), ctx.window)
    for start_inter in range(0, up_part, step_inter):
        block = _MlpBlockSlice(bucket_m, start_inter, start_inter + step_inter)
        if tpu_info.mxu_column_size < pair_cols:
            acc_gate = _mlp_accumulate_block(
                tiled_lhs_2d, w_gate_ref, s_gate_ref, cfgs.up, block
            )
            acc_up = _mlp_accumulate_block(
                tiled_lhs_2d, w_up_ref, s_up_ref, cfgs.up, block
            )
            acc_pair = interleave_lane(acc_gate, acc_up)
        else:
            acc_pair = _mlp_accumulate_fused_pair(
                tiled_lhs_2d,
                (w_gate_ref, w_up_ref),
                (s_gate_ref, s_up_ref),
                cfgs.up,
                block,
            )
        act = apply_act_fn(acc_pair, cfgs.up.fuse_act)
        act_masked = jnp.where(row_mask, act, 0)
        inter_2d[
            :bucket_m,
            out_col_base + start_inter : out_col_base + start_inter + step_inter,
        ] = act_masked.astype(inter_ref.dtype)


def _mlp_down_part(
    inter_ref: jax.Array,
    tiled_out_ref: jax.Array,
    ctx: _MlpStepContext,
    part_idx: int,
    bucket_m: int,
) -> None:
    """Compute one down-projection column part into ``tiled_out_ref``."""
    cfgs = ctx.cfgs
    scratch = ctx.refs.scratch
    matmul_col_size = pltpu.get_tpu_info().mxu_column_size
    tiled_lhs_2d = inter_ref.reshape(-1, cfgs.size_inter)
    tiled_out_2d = tiled_out_ref.reshape(-1, cfgs.down.dims.size_n)
    w_ref = cast("jax.Array", scratch.w2_slots.at[part_idx])
    s_ref = cast("jax.Array", scratch.w2_scale_slots.at[part_idx])
    down_part = cfgs.down_part_size
    out_col_base = part_idx * down_part
    row_mask = _mlp_row_mask((bucket_m, matmul_col_size), ctx.window)
    for start_n in range(0, down_part, matmul_col_size):
        end_n = start_n + matmul_col_size
        block = _MlpBlockSlice(bucket_m, start_n, end_n)
        acc_n = _mlp_accumulate_block(tiled_lhs_2d, w_ref, s_ref, cfgs.down, block)
        acc_masked = jnp.where(row_mask, acc_n, 0)
        tiled_out_2d[:bucket_m, out_col_base + start_n : out_col_base + end_n] = (
            acc_masked.astype(tiled_out_ref.dtype)
        )


def _mlp_run_up_parts(
    tiled_lhs_ref: jax.Array,
    inter_ref: jax.Array,
    ctx: _MlpStepContext,
    bucket_idx: jax.Array,
    group_flow: _MlpGroupFlow,
) -> None:
    """Execute all gate/up parts with pipelined weight wait and next prefetch."""
    cfgs = ctx.cfgs
    refs = ctx.refs
    for part_idx in range(cfgs.up_parts):
        with jax.named_scope(f"mlp_wait_up{part_idx}"):
            pl.when(group_flow.is_new_group)(
                functools.partial(
                    _mlp_transfer_up,
                    refs,
                    part_idx,
                    group_flow.group_id,
                    cfgs,
                    start=False,
                )
            )
        with jax.named_scope(f"mlp_up{part_idx}"):
            lax.switch(
                bucket_idx,
                [
                    functools.partial(
                        _mlp_up_part,
                        tiled_lhs_ref,
                        inter_ref,
                        ctx,
                        part_idx,
                        bucket_m,
                    )
                    for bucket_m in cfgs.bucket_sizes
                ],
            )
        pl.when(group_flow.fetch_next)(
            functools.partial(
                _mlp_transfer_up,
                refs,
                part_idx,
                group_flow.next_group_id,
                cfgs,
                start=True,
            )
        )


def _mlp_run_down_parts(
    inter_ref: jax.Array,
    tiled_out_ref: jax.Array,
    ctx: _MlpStepContext,
    bucket_idx: jax.Array,
    group_flow: _MlpGroupFlow,
) -> None:
    """Execute all down-projection parts with pipelined wait and next prefetch."""
    cfgs = ctx.cfgs
    refs = ctx.refs
    for part_idx in range(cfgs.down_parts):
        with jax.named_scope(f"mlp_wait_down{part_idx}"):
            pl.when(group_flow.is_new_group)(
                functools.partial(
                    _mlp_transfer_down,
                    refs,
                    part_idx,
                    group_flow.group_id,
                    cfgs,
                    start=False,
                )
            )
        with jax.named_scope(f"mlp_down{part_idx}"):
            lax.switch(
                bucket_idx,
                [
                    functools.partial(
                        _mlp_down_part,
                        inter_ref,
                        tiled_out_ref,
                        ctx,
                        part_idx,
                        bucket_m,
                    )
                    for bucket_m in cfgs.bucket_sizes
                ],
            )
        pl.when(group_flow.fetch_next)(
            functools.partial(
                _mlp_transfer_down,
                refs,
                part_idx,
                group_flow.next_group_id,
                cfgs,
                start=True,
            )
        )


def _mlp_finalize_out_sublanes(
    tiled_out_ref: jax.Array,
    partial_out_ref: jax.Array,
    gm_id: jax.Array,
    m_end_local: jax.Array,
    size_lhs_sublane: int,
) -> None:
    """Accumulate and save partial sublane rows across consecutive gm tiles."""
    partial_out_zeros = jnp.zeros_like(partial_out_ref)
    tiled_out_ref[0] += jnp.where(gm_id == 0, partial_out_zeros, partial_out_ref[...])
    # Clamp so m_end_local == tile_m never speculatively reads past tiled_out_ref.
    last_row = jnp.minimum(m_end_local // size_lhs_sublane, tiled_out_ref.shape[0] - 1)
    partial_out_ref[...] = jnp.where(
        m_end_local % size_lhs_sublane == 0,
        partial_out_zeros,
        tiled_out_ref[last_row],
    )


class _MlpIndexMaps:
    """Row windows for the fused MLP kernel's single gm-tile grid axis."""

    def __init__(self, metadata_ref: MetadataRef, size_lhs_sublane: int) -> None:
        """Initialize index maps from tile metadata and sublane block size."""
        self.metadata_ref = metadata_ref
        self.size_lhs_sublane = size_lhs_sublane

    def lhs_index_map(self, gm_id: jax.Array) -> tuple[slice | pl.Slice, int, int]:
        """Map ``gm_id`` to its bounded sublane slice of ``lhs``."""
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]
        row_start = m_start // self.size_lhs_sublane
        row_end = pl.cdiv(m_end, self.size_lhs_sublane)
        return (pl.ds(row_start, row_end - row_start), 0, 0)

    def out_index_map(self, gm_id: jax.Array) -> tuple[slice | pl.Slice, int, int]:
        """Map ``gm_id`` to its bounded sublane slice of ``out``."""
        is_last_gm = gm_id == (pl.num_programs(0) - 1)
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]
        row_start = m_start // self.size_lhs_sublane
        capped_row_end = m_end // self.size_lhs_sublane
        last_row_end = pl.cdiv(m_end, self.size_lhs_sublane)
        row_end = jnp.where(is_last_gm, last_row_end, capped_row_end)
        return (pl.ds(row_start, row_end - row_start), 0, 0)


def _mlp_tile_metadata(
    metadata_ref: MetadataRef,
    gm_id: jax.Array,
    num_gm: jax.Array,
    size_lhs_sublane: int,
) -> tuple[jax.Array, _MlpTileWindow, _MlpGroupFlow]:
    """Decode active row window and group-transition flags for gm tile ``gm_id``."""
    group_id = metadata_ref.gm_id_to_group_id[gm_id]
    prev_group_id = metadata_ref.gm_id_to_group_id[jnp.maximum(gm_id - 1, 0)]
    is_new_group = jnp.logical_or(gm_id == 0, prev_group_id != group_id)
    has_next = gm_id + 1 < num_gm
    next_group_id = metadata_ref.gm_id_to_group_id[jnp.minimum(gm_id + 1, num_gm - 1)]
    fetch_next = jnp.logical_and(has_next, next_group_id != group_id)
    m_start = metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
    m_offset = m_start - m_start % size_lhs_sublane
    window = _MlpTileWindow(
        m_start_local=m_start - m_offset,
        m_end_local=m_end - m_offset,
    )
    group_flow = _MlpGroupFlow(
        group_id=group_id,
        next_group_id=next_group_id,
        is_new_group=is_new_group,
        fetch_next=fetch_next,
    )
    return m_offset, window, group_flow


def _mlp_kernel_main(
    scalar_refs: _MlpScalarRefs,
    input_refs: _MlpInputRefs,
    out_ref: jax.Array,
    scratch_refs: _MlpScratchRefs,
    *,
    cfgs: MlpConfigs,
) -> None:
    """Entry point for the fused gate/up + down MoE MLP Pallas kernel."""
    up, down = cfgs.up, cfgs.down
    dims = up.dims
    size_lhs_sublane = dims.size_lhs_sublane
    partial_out_ref = scratch_refs.partial_out
    if partial_out_ref is None:
        msg = "_mlp_kernel_main requires partial_out scratch buffer"
        raise ValueError(msg)
    refs = _MlpTransferRefs(inputs=input_refs, scratch=scratch_refs)

    # Start loading the first non-empty local group's weights before scanning
    # metadata so DMA overlaps with fill_metadata.
    group_offset = scalar_refs.group_offset[0]
    max_num_group = group_offset + dims.size_group
    first_lhs_group = _mlp_find_first_group(
        scalar_refs.group_sizes, group_offset, max_num_group
    )
    _mlp_prefetch_first_group(refs, first_lhs_group, group_offset, cfgs)

    tiled = dataclasses.replace(
        up, tiles=dataclasses.replace(up.tiles, tile_m=cfgs.tile_m)
    )
    num_gm = fill_metadata(
        scalar_refs.group_sizes,
        scalar_refs.group_offset,
        scratch_refs.metadata,
        cfgs=tiled,
    )

    def body(tiled_lhs_ref: jax.Array, tiled_out_ref: jax.Array) -> None:
        """Process one gm tile through pipelined gate/up and down projections."""
        gm_id = pl.program_id(0)
        _m_offset, window, group_flow = _mlp_tile_metadata(
            scratch_refs.metadata, gm_id, num_gm, size_lhs_sublane
        )
        ctx = _MlpStepContext(refs=refs, window=window, cfgs=cfgs)
        bucket_idx = _mlp_compute_bucket_idx(window.m_end_local, cfgs.bucket_sizes)

        _mlp_run_up_parts(
            tiled_lhs_ref, scratch_refs.inter, ctx, bucket_idx, group_flow
        )
        _mlp_run_down_parts(
            scratch_refs.inter, tiled_out_ref, ctx, bucket_idx, group_flow
        )
        _mlp_finalize_out_sublanes(
            tiled_out_ref,
            partial_out_ref,
            gm_id,
            window.m_end_local,
            size_lhs_sublane,
        )

    index_maps = _MlpIndexMaps(scratch_refs.metadata, size_lhs_sublane)
    bounded = pl.BoundedSlice(cfgs.tile_m // size_lhs_sublane)
    lhs_spec = pl.BlockSpec(
        (bounded, size_lhs_sublane, dims.size_k), index_maps.lhs_index_map
    )
    out_spec = pl.BlockSpec(
        (bounded, size_lhs_sublane, down.dims.size_n), index_maps.out_index_map
    )
    pipeline_fn = pltpu.emit_pipeline(
        body, grid=(num_gm,), in_specs=(lhs_spec,), out_specs=out_spec
    )
    lhs_in = input_refs.lhs.reshape(-1, size_lhs_sublane, input_refs.lhs.shape[-1])
    out_in = out_ref.reshape(-1, size_lhs_sublane, out_ref.shape[-1])
    pipeline_fn(lhs_in, out_in)


def _mlp_kernel_entry(
    scalar_refs: _MlpScalarRefs,
    input_refs: _MlpInputRefs,
    out_ref: jax.Array,
    *,
    cfgs: MlpConfigs,
    scratch_spec: _MlpScratchRefs,
) -> None:
    """Allocate scratch buffers in scoped memory and run ``_mlp_kernel_main``."""
    # Allocate inside run_scoped so sub-byte VMEM weight slots (e.g. FP4) stay
    # packed at their logical bit width instead of 1 byte/element.
    pl.run_scoped(
        functools.partial(
            _mlp_kernel_main,
            scalar_refs,
            input_refs,
            out_ref,
            cfgs=cfgs,
        ),
        scratch_spec,
    )


def mlp_supported(
    lhs: _ArrayOrStruct,
    weights: MlpWeights,
    group_sizes: _ArrayOrStruct,
    options: MlpOptions,
) -> bool:
    """Return whether ``gmm_v2_mlp`` supports these static shapes and dtypes."""
    return (
        make_mlp_configs(
            lhs,
            weights,
            group_sizes,
            jax.ShapeDtypeStruct((1,), jnp.int32),
            options,
        )
        is not None
    )


@jax.jit(static_argnames=["options"])
def gmm_v2_mlp(
    lhs: jax.Array,
    weights: MlpWeights,
    group_sizes: jax.Array,
    group_offset: jax.Array | None = None,
    *,
    options: MlpOptions,
) -> jax.Array:
    """Compute ``gmm_v2(gmm_v2(lhs, w1, fuse_act), w2)`` in one fused kernel.

    Rows past the routed prefix are left unwritten, matching ``gmm_v2`` with
    ``zero_initialize=False``. Call ``mlp_supported`` to check eligibility
    before invoking.

    Args:
        lhs: Routed activations ``[size_m, size_k]``.
        weights: Gate/up and down weights with 4-D FP32 block scales.
        group_sizes: Per-group routed row counts ``[size_lhs_group]``.
        group_offset: Optional starting local group offset ``[1]`` or scalar.
        options: Static execution, partitioning, and tiling options.

    Returns:
        Projected output matrix ``[size_m, size_n]`` in ``lhs.dtype``.

    Raises:
        ValueError: If shapes, dtypes, or tiling options are unsupported.
    """
    if lhs.ndim != _LHS_NDIM:
        msg = f"gmm_v2_mlp expects 2D activations [size_m, size_k], got {lhs.shape}"
        raise ValueError(msg)
    size_m = lhs.shape[0]
    if size_m <= 0:
        msg = "gmm_v2_mlp does not support empty activations (size_m <= 0)"
        raise ValueError(msg)
    size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m)
    padded_size_m = align_to(size_m, size_lhs_sublane)
    if padded_size_m != size_m:
        lhs = jnp.pad(lhs, ((0, padded_size_m - size_m), (0, 0)))

    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    elif jnp.isscalar(group_offset):
        group_offset = group_offset[None]

    tpu_info = pltpu.get_tpu_info()
    vmem_limit_bytes = _mlp_compiler_vmem_limit_bytes(
        options, tpu_info.vmem_capacity_bytes
    )

    cfgs = make_mlp_configs(lhs, weights, group_sizes, group_offset, options)
    if cfgs is None or weights.w1_scale is None or weights.w2_scale is None:
        msg = (
            "gmm_v2_mlp does not support inputs: "
            f"lhs={lhs.shape}/{lhs.dtype}, "
            f"w1={weights.w1.shape}/{weights.w1.dtype}, "
            f"w2={weights.w2.shape}/{weights.w2.dtype}, "
            f"group_sizes.dtype={group_sizes.dtype}, "
            f"options={options}"
        )
        raise ValueError(msg)

    w1 = cast("jax.Array", weights.w1)
    w2 = cast("jax.Array", weights.w2)
    w1_scale = cast("jax.Array", weights.w1_scale)
    w2_scale = cast("jax.Array", weights.w2_scale)

    up, down = cfgs.up, cfgs.down
    dims = up.dims
    size_lhs_sublane = dims.size_lhs_sublane
    up_part = cfgs.up_part_size
    down_part = cfgs.down_part_size
    size_n = down.dims.size_n
    up_parts = cfgs.up_parts
    down_parts = cfgs.down_parts
    w1_num_blocks = w1_scale.shape[1]
    w2_num_blocks = w2_scale.shape[1]

    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, cfgs.tile_m) - 1
    scratch_spec = _MlpScratchRefs(
        w1_gate_slots=cast(
            "jax.Array", pltpu.VMEM((up_parts, dims.size_k, up_part), w1.dtype)
        ),
        w1_up_slots=cast(
            "jax.Array", pltpu.VMEM((up_parts, dims.size_k, up_part), w1.dtype)
        ),
        w1_gate_scale_slots=cast(
            "jax.Array",
            pltpu.VMEM((up_parts, w1_num_blocks, 1, up_part), jnp.float32),
        ),
        w1_up_scale_slots=cast(
            "jax.Array",
            pltpu.VMEM((up_parts, w1_num_blocks, 1, up_part), jnp.float32),
        ),
        w2_slots=cast(
            "jax.Array",
            pltpu.VMEM((down_parts, cfgs.size_inter, down_part), w2.dtype),
        ),
        w2_scale_slots=cast(
            "jax.Array",
            pltpu.VMEM((down_parts, w2_num_blocks, 1, down_part), jnp.float32),
        ),
        inter=cast(
            "jax.Array",
            pltpu.VMEM(
                (cfgs.tile_m // size_lhs_sublane, size_lhs_sublane, cfgs.size_inter),
                up.out_dtype,
            ),
        ),
        partial_out=cast(
            "jax.Array", pltpu.VMEM((size_lhs_sublane, size_n), down.out_dtype)
        ),
        metadata=MetadataRef(
            gm_id_to_group_id=cast("jax.Array", pltpu.SMEM((max_num_gm,), jnp.int32)),
            gm_id_to_m_offset=cast(
                "jax.Array", pltpu.SMEM((max_num_gm + 1,), jnp.int32)
            ),
        ),
        semaphores=cast("jax.Array", pltpu.SemaphoreType.DMA((up_parts + down_parts,))),
    )

    out_init = jax.ShapeDtypeStruct((dims.size_m, size_n), down.out_dtype)
    cost_up = get_cost_estimate(up)
    cost_down = get_cost_estimate(down)
    # Fusion keeps the activated intermediate in VMEM, avoiding both its HBM
    # write after gate/up and its HBM read before down.
    inter_hbm_bytes = 2 * dims.size_m * cfgs.size_inter * up.out_dtype.itemsize
    cost = pl.CostEstimate(
        flops=cost_up.flops + cost_down.flops,
        bytes_accessed=(
            cost_up.bytes_accessed + cost_down.bytes_accessed - inter_hbm_bytes
        ),
        transcendentals=dims.size_m * cfgs.size_inter,
    )
    name = (
        f"gmm_v2_mlp-g_{dims.size_group}-m_{dims.size_m}-k_{dims.size_k}"
        f"-act_{options.fuse_act}-n_{dims.size_n}-out_n_{size_n}-tm_{cfgs.tile_m}"
        f"-bm_{'_'.join(map(str, cfgs.bucket_sizes))}-p_{up_parts}"
        f"-down_parts_{down_parts}"
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    hbm_ref = cast("jax.Array", hbm)
    in_spec = _MlpInputRefs(
        lhs=hbm_ref, w1=hbm_ref, w1_scale=hbm_ref, w2=hbm_ref, w2_scale=hbm_ref
    )
    scalar_inputs = _MlpScalarRefs(group_sizes=group_sizes, group_offset=group_offset)
    tensor_inputs = _MlpInputRefs(
        lhs=lhs, w1=w1, w1_scale=w1_scale, w2=w2, w2_scale=w2_scale
    )
    return pl.pallas_call(
        functools.partial(_mlp_kernel_entry, cfgs=cfgs, scratch_spec=scratch_spec),
        out_shape=out_init,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[in_spec],
            out_specs=hbm,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=name,
        cost_estimate=cost,
    )(scalar_inputs, tensor_inputs)[:size_m]
