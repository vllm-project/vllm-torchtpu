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
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Util.


def swigluoai(
    gate: jax.Array, up: jax.Array, *, alpha: float = 1.702, limit: float = 7.0
) -> jax.Array:
    """Activation used in some models such as GPT-OSS."""

    gate = jnp.clip(gate, max=limit)
    up = jnp.clip(up, min=-limit, max=limit)
    glu = gate * jax.nn.sigmoid(alpha * gate)
    return (up + 1.0) * glu


def silu_and_mul_with_clamp(
    gate: jax.Array, up: jax.Array, limit: float = 10.0
) -> jax.Array:
    """Activation used in some models DeepSeek V4."""
    # The limit value is from DSV4's config.
    # TODO: pass limit from model config, instead of hardcoding here.
    gate = jnp.clip(gate, max=limit)
    up = jnp.clip(up, min=-limit, max=limit)
    return jax.nn.silu(gate) * up


def silu_and_mul_bf16(gate: jax.Array, up: jax.Array) -> jax.Array:
    """SiLU-and-mul with the bfloat16 roundings of upstream vLLM's SiluAndMul.

    Unfused, the w13 GEMM writes gate and up as bfloat16 and SiluAndMul
    evaluates silu in float32 and rounds it to bfloat16 before the multiply.
    This reproduces those three roundings on float32 inputs (such as gmm_v2's
    accumulator) and returns bfloat16. The dtype is fixed to bfloat16 because
    the TPU platform runs MoE activations in bfloat16.
    """
    gate = gate.astype(jnp.bfloat16)
    up = up.astype(jnp.bfloat16)
    silu = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16)
    return silu * up


def situ_and_mul(
    gate: jax.Array, up: jax.Array, beta: float, linear_beta: float | None
) -> jax.Array:
    gate = beta * jnp.tanh(gate / beta) * jax.nn.sigmoid(gate)
    if linear_beta is not None:
        up = linear_beta * jnp.tanh(up / linear_beta)
    return gate * up


def interleave_lane(lhs: jax.Array, rhs: jax.Array) -> jax.Array:
    """Interleaves two arrays along lane dim at zero-cost."""
    assert lhs.shape == rhs.shape
    chunk_size = pltpu.get_tpu_info().num_lanes
    num_chunks = lhs.shape[-1] // chunk_size
    lhs_chunks = jnp.split(lhs, num_chunks, axis=-1)
    rhs_chunks = jnp.split(rhs, num_chunks, axis=-1)
    interleaved = []
    for i in range(num_chunks):
        interleaved += [lhs_chunks[i], rhs_chunks[i]]
    return jnp.concat(interleaved, axis=-1)


def deinterleave_lane(val: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Deinterleaves an array along lane dim at zero-cost."""
    chunk_size = pltpu.get_tpu_info().num_lanes
    num_chunks = val.shape[-1] // chunk_size
    chunks = jnp.split(val, num_chunks, axis=-1)
    lhs = jnp.concat(chunks[0::2], axis=-1)
    rhs = jnp.concat(chunks[1::2], axis=-1)
    return lhs, rhs


def apply_act_fn(acc: jax.Array, fuse_act: str | None):
    """Applies a fused activation function to the accumulator.

    This function is used when an activation function is fused with the matrix
    multiplication. The input accumulator `acc` is expected to contain
    concatenated results for both the 'gate' and 'up' projections.

    Args:
        acc: The accumulator array, with the last dimension being 2 * tile_n.
        fuse_act: The name of the activation function to apply.

    Returns:
        The result of applying the activation function.

    Raises:
        NotImplementedError: If an unsupported `fuse_act` is provided.
    """

    if fuse_act is None:
        return acc

    acc_gate, acc_up = deinterleave_lane(acc)
    match fuse_act:
        case "silu":
            return jax.nn.silu(acc_gate) * acc_up
        case "silu_bf16":
            return silu_and_mul_bf16(acc_gate, acc_up).astype(acc.dtype)
        case "gelu":
            return jax.nn.gelu(acc_gate) * acc_up
        case "gelu_tanh":
            return jax.nn.gelu(acc_gate, approximate=True) * acc_up
        case "swigluoai":
            return swigluoai(acc_gate, acc_up)
        case "silu_and_mul_with_clamp":
            return silu_and_mul_with_clamp(acc_gate, acc_up)
        case str() if fuse_act.startswith("swiglustep:"):
            limit = float(fuse_act.split(":")[1])
            # vLLM SwigluStepAndMul clamps after SiLU, unlike DeepSeek-V4.
            gate = jnp.minimum(jax.nn.silu(acc_gate), limit)
            return gate * jnp.clip(acc_up, -limit, limit)
        case str() if fuse_act.startswith("situ:"):
            _, beta, linear_beta = fuse_act.split(":")
            linear_beta = None if linear_beta == "none" else float(linear_beta)
            return situ_and_mul(acc_gate, acc_up, float(beta), linear_beta)
        case _:
            raise NotImplementedError(f"Unsupported activation function: {fuse_act}")


def align_to(x, a):
    return pl.cdiv(x, a) * a


def _get_lhs_sublane_size(dtype: jnp.dtype, size_m: int) -> int:
    """Sublane block size the kernel processes lhs rows in."""
    size_lhs_sublane = pltpu.get_tpu_info().get_sublane_tiling(dtype)
    size_lhs_sublane = min(size_lhs_sublane, size_m)
    return size_lhs_sublane


def compact_scale_tile_fits(tile_k: int, quant_block_size: int, size_k: int) -> bool:
    """Whether a K tile's compact uint8 scale rows form a valid block.

    Compact scales put a tile's quant blocks on the sublane axis of an 8-bit
    array, so the tile must hold a multiple of the uint8 sublane tiling, or all
    of K's blocks.
    """
    blocks = pl.cdiv(tile_k, quant_block_size)
    scale_rows = pltpu.get_tpu_info().get_sublane_tiling(jnp.uint8)
    return blocks % scale_rows == 0 or blocks * quant_block_size == size_k


def get_packing_factor(storage_dtype: jnp.dtype, quant_dtype: jnp.dtype | None) -> int:
    if quant_dtype is None or quant_dtype == storage_dtype:
        return 1
    storage_bits = jax.dtypes.itemsize_bits(storage_dtype)
    quant_bits = jax.dtypes.itemsize_bits(quant_dtype)
    packing_factor, remainder = divmod(storage_bits, quant_bits)
    if remainder != 0:
        raise ValueError(
            f"Storage dtype {storage_dtype} is not divisible by "
            f"quant dtype {quant_dtype}"
        )
    return packing_factor


# Define data classes.


class RhsRef(ABC):
    """Abstract class that defines interfaces for rhs values."""

    @abstractmethod
    def get_weight(self) -> jax.Array: ...

    @abstractmethod
    def get_scale(self, replicate_size: int | None = None) -> jax.Array:
        """Returns scale array, optionally replicated across sublanes."""
        ...

    @abstractmethod
    def get_bias(self) -> jax.Array: ...

    @abstractmethod
    def get_global_scale(self) -> jax.Array: ...


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WeightsRef(RhsRef):
    """Dataclass for a single weights."""

    weight: Any
    scale: Any | None
    bias: Any | None
    global_scale: Any | None = None

    def get_weight(self) -> jax.Array:
        return self.weight[...]

    def get_scale(self, replicate_size: int | None = None) -> jax.Array:
        assert self.scale is not None
        if self.scale.dtype == jnp.float8_e4m3fn:
            # Compact E4M3 scales: convert the dense [blocks, tn] block first.
            scale = self.scale[...].astype(jnp.float32)[:, None, :]
            if replicate_size is not None:
                scale = jnp.broadcast_to(
                    scale, (scale.shape[0], replicate_size, scale.shape[-1])
                )
            return scale
        if replicate_size is not None:
            # Perform zero-stride load for efficient broadcasting across sublanes.
            return self.scale[:, pl.ds(0, replicate_size, 0), :]
        return self.scale[...]

    def get_bias(self) -> jax.Array:
        assert self.bias is not None
        return self.bias[...]

    def get_global_scale(self) -> jax.Array:
        assert self.global_scale is not None
        return self.global_scale[...]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FusedWeightsRef(RhsRef):
    """Dataclass for gate and up weights used in fused activation."""

    gate: WeightsRef
    up: WeightsRef

    def get_weight(self) -> jax.Array:
        w_gate = self.gate.get_weight()
        w_up = self.up.get_weight()
        return interleave_lane(w_gate, w_up)

    def get_scale(self, replicate_size: int | None = None) -> jax.Array:
        s_gate = self.gate.get_scale(replicate_size)
        s_up = self.up.get_scale(replicate_size)
        return interleave_lane(s_gate, s_up)

    def get_bias(self) -> jax.Array:
        b_gate = self.gate.get_bias()
        b_up = self.up.get_bias()
        return interleave_lane(b_gate, b_up)

    def get_global_scale(self) -> jax.Array:
        g_gate = self.gate.get_global_scale()
        g_up = self.up.get_global_scale()
        return interleave_lane(g_gate, g_up)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MetadataRef:
    gm_id_to_group_id: jax.Array
    gm_id_to_m_offset: jax.Array


@dataclasses.dataclass(frozen=True)
class TileSizes:
    tile_m: int
    tile_k: int
    tile_n: int
    bucket_base: int


@dataclasses.dataclass(frozen=True)
class Dimensions:
    size_m: int
    size_k: int
    size_n: int
    size_group: int
    size_lhs_group: int
    size_lhs_sublane: int
    # Most lhs rows any one group holds, when the caller knows it.
    max_group_size: int | None = None


@dataclasses.dataclass(frozen=True)
class InputConfigs:
    quant_dtype: jnp.dtype | None
    quant_block_size: int
    dtype: jnp.dtype
    has_bias: bool = False
    has_scale: bool = False
    has_global_scale: bool = False
    has_compact_scale: bool = False

    @property
    def should_unpack(self) -> bool:
        """True if rhs weights are sub-byte (e.g. INT4) packed in
        INT32/UINT32 carriers."""
        return get_packing_factor(self.dtype, self.quant_dtype) > 1

    @property
    def should_dequantize_before_matmul(self) -> bool:
        """Dequantize rhs before matmul if block size limits MXU utilization."""
        if not self.has_scale:
            return False
        assert self.quant_block_size is not None
        mxu_size = pltpu.get_tpu_info().mxu_column_size
        return self.quant_block_size < mxu_size

    @property
    def should_dequantize_after_matmul(self) -> bool:
        return self.has_scale and not self.should_dequantize_before_matmul

    @property
    def should_quantize(self) -> bool:
        if self.quant_dtype is None:
            return False
        return self.quant_dtype != self.dtype


@dataclasses.dataclass(frozen=True)
class GmmConfigs:
    tiles: TileSizes
    dims: Dimensions
    lhs_cfgs: InputConfigs
    rhs_cfgs: InputConfigs
    out_dtype: jnp.dtype
    acc_dtype: jnp.dtype
    zero_init: bool
    fuse_act: str | None

    @property
    def num_quant_blocks_per_tile_k(self) -> int:
        return pl.cdiv(self.tiles.tile_k, self.rhs_cfgs.quant_block_size)

    @property
    def out_size_n(self) -> int:
        if self.fuse_act is None:
            return self.dims.size_n
        else:
            return self.dims.size_n // 2


TileFn = Callable[[Dimensions, InputConfigs, InputConfigs, int, str | None], TileSizes]


class IndexMaps:
    """Index maps for GMM kernel."""

    def __init__(self, metadata_ref: MetadataRef, cfgs: GmmConfigs):
        self.metadata_ref = metadata_ref
        self.cfgs = cfgs

    def lhs_index_map(self, _: jax.Array, gm_id: jax.Array, k_id: jax.Array):
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

        row_start = m_start // self.cfgs.dims.size_lhs_sublane
        row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
        row_size = row_end - row_start

        return (pl.ds(row_start, row_size), 0, k_id)

    def rhs_weight_index_map(self, n_id: jax.Array, gm_id: jax.Array, k_id: jax.Array):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        return (group_id, k_id, n_id)

    def rhs_bias_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        return (group_id, 0, n_id)

    def rhs_scale_index_map(self, n_id: jax.Array, gm_id: jax.Array, k_id: jax.Array):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        # Simply multiplying k_id by num_quant_blocks_per_tile_k will not work
        # since a single quant block could be shared along multiple k tile.
        k_row = k_id * self.cfgs.tiles.tile_k
        b_row = k_row // self.cfgs.rhs_cfgs.quant_block_size
        b_tile_id = b_row // self.cfgs.num_quant_blocks_per_tile_k
        if self.cfgs.rhs_cfgs.has_compact_scale:
            return (group_id, b_tile_id, n_id)
        return (group_id, b_tile_id, 0, n_id)

    def out_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
        is_last_gm = gm_id == (pl.num_programs(1) - 1)
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

        row_start = m_start // self.cfgs.dims.size_lhs_sublane
        capped_row_end = m_end // self.cfgs.dims.size_lhs_sublane
        last_row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
        row_end = jnp.where(is_last_gm, last_row_end, capped_row_end)
        row_size = row_end - row_start

        return (pl.ds(row_start, row_size), 0, n_id)


def generate_block_specs(
    metadata_ref: MetadataRef, cfgs: GmmConfigs
) -> tuple[tuple[pl.BlockSpec, WeightsRef], pl.BlockSpec]:
    """Generates block specs for the given lhs, rhs, and out refs."""

    index_map = IndexMaps(metadata_ref, cfgs)
    bounded_slice_gm = pl.BoundedSlice(cfgs.tiles.tile_m // cfgs.dims.size_lhs_sublane)

    lhs_block_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k),
        index_map.lhs_index_map,
    )

    rhs_weight_spec = pl.BlockSpec(
        (None, cfgs.tiles.tile_k, cfgs.tiles.tile_n),
        index_map.rhs_weight_index_map,
        pipeline_mode=pl.Buffered(buffer_count=3),
    )
    rhs_scale_block_spec = rhs_bias_block_spec = rhs_global_scale_spec = None
    if cfgs.rhs_cfgs.has_bias:
        rhs_bias_block_spec = pl.BlockSpec(
            (None, 1, cfgs.tiles.tile_n),
            index_map.rhs_bias_index_map,
        )
    if cfgs.rhs_cfgs.has_scale:
        scale_shape = (None, cfgs.num_quant_blocks_per_tile_k, cfgs.tiles.tile_n)
        if not cfgs.rhs_cfgs.has_compact_scale:
            scale_shape = (*scale_shape[:-1], 1, scale_shape[-1])
        rhs_scale_block_spec = pl.BlockSpec(
            scale_shape,
            index_map.rhs_scale_index_map,
        )
    if cfgs.rhs_cfgs.has_global_scale:
        rhs_global_scale_spec = pl.BlockSpec(
            (None, 1, cfgs.tiles.tile_n), index_map.rhs_bias_index_map
        )

    rhs_block_spec = WeightsRef(
        weight=rhs_weight_spec,
        scale=rhs_scale_block_spec,
        bias=rhs_bias_block_spec,
        global_scale=rhs_global_scale_spec,
    )

    out_block_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_n),
        index_map.out_index_map,
    )

    return (lhs_block_spec, rhs_block_spec), out_block_spec


# Define kernels.


def _dequantize_tile(
    tiled_rhs: jax.Array, tiled_rhs_ref: RhsRef, cfgs: GmmConfigs
) -> jax.Array:
    """Dequantizes a [tile_k, tile_n] weight tile in VMEM to the lhs dtype.

    Taken when the quant block is below the MXU column size, so the scales
    cannot be applied to the matmul's output without small contractions.
    """
    rhs_qbs = cfgs.rhs_cfgs.quant_block_size
    rhs_tile_n = tiled_rhs.shape[1]
    tiled_rhs_scale = tiled_rhs_ref.get_scale(replicate_size=rhs_qbs).astype(
        cfgs.lhs_cfgs.dtype
    )
    num_blocks = cfgs.num_quant_blocks_per_tile_k
    tiled_rhs_dequant = tiled_rhs.astype(cfgs.lhs_cfgs.dtype).reshape(
        num_blocks, rhs_qbs, rhs_tile_n
    )
    tiled_rhs_dequant = tiled_rhs_dequant * tiled_rhs_scale
    return tiled_rhs_dequant.reshape(cfgs.tiles.tile_k, rhs_tile_n)


def _write_group_rows(
    acc: jax.Array,
    tiled_out_ref: jax.Array,
    partial_out_ref: jax.Array,
    *,
    gm_id: jax.Array,
    m_start_local: jax.Array,
    m_end_local: jax.Array,
    size_lhs_sublane: int,
):
    """Writes a gm tile's rows of one group, merging the sublane slabs it
    shares with the groups before and after it through partial_out_ref."""
    # Mask out rows that does not belong to the current group.
    iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
    mask = jnp.logical_and(m_start_local <= iota, iota < m_end_local)
    acc_masked = jnp.where(mask, acc, 0)

    # Write the final output to the output ref.
    tiled_out_2d_ref = tiled_out_ref.reshape(-1, tiled_out_ref.shape[-1])
    tiled_out_2d_ref[: acc.shape[0]] = acc_masked.astype(tiled_out_ref.dtype)

    # If this is the first tile for grid[n_id, :, :], we initialize the
    # partial out to zeros. Otherwise, partial out from last tile of
    # grid[n_id-1, :, :] can be used and cause numeric issues.
    partial_out_zeros = jnp.zeros_like(partial_out_ref)

    # Accumulate the partial output from the previous step.
    tiled_out_ref[0] += jnp.where(gm_id == 0, partial_out_zeros, partial_out_ref[...])

    # Consider following case where size_lhs_sublane = 4, number denotes group
    # id and | denotes boundaries between sublanes:
    # | 0 0 1 2 | 2 2 2 2 | 3 3 4 4 |
    #
    # Assuming group id of current step is 1, current step will not completely
    # fill size_lhs_sublane rows and will be revisited at the next step. By
    # storing the partial rows into the partial_out_ref, the next step can
    # read them and accumulate to them.  Additionally, for group id of 2,
    # since it completely fills the size_lhs_sublane rows, we need to zero out
    # partial_out_ref to avoid numeric error for group 3.
    last_row = m_end_local // size_lhs_sublane
    partial_out_ref[...] = jnp.where(
        m_end_local % size_lhs_sublane == 0,
        partial_out_zeros,
        tiled_out_ref[last_row],
    )


def inner_kernel(
    # In
    tiled_lhs_ref: jax.Array,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_k]
    tiled_rhs_ref: RhsRef,  # [tile_k, tile_n]
    # Out
    tiled_out_ref: jax.Array,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_n]
    # Scratch
    partial_out_ref: jax.Array,  # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
):
    """Inner kernel invoked by emit_pipeline to perform matmul.

    tiled_lhs_ref and tiled_out_ref points to rows [m_start:m_end] of lhs and out.
    Additionally, m_start and m_end does not have to align with tile boundaries
    [m_offset:m_offset+tile_m]. Therefore, rows [m_offset:m_start] and
    [m_end:m_offset+tile_m] of tiled_lhs_ref and tiled_out_ref will contain
    invalid data and needs to be masked out.

    Args:
        tiled_lhs_ref: Contains value lhs[m_start:m_end, k_start:k_end]
        tiled_rhs_ref: Contains value rhs[g_id, k_start:k_end, n_start:n_end]. where
            g_id is the group associated with lhs[m_start:m_end, :]
        tiled_out_ref: Contains value out[m_start:m_end, n_start:n_end]
        partial_out_ref: Contains last size_lhs_sublane rows of the previous output.
            Will be initialized to zero if this is first tile for grid[n_id, :, :].
        acc_ref: Reference to the accumulator.
        metadata_ref: Reference to the metadata.
        cfgs: GmmConfigs.
    """

    gm_id = pl.program_id(1)
    m_start = metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
    m_offset = m_start - m_start % cfgs.dims.size_lhs_sublane

    m_start_local = m_start - m_offset
    m_end_local = m_end - m_offset

    def _matmul(is_first_k_step: bool, is_last_k_step: bool, bucket_m: int):
        tpu_info = pltpu.get_tpu_info()
        mxu_size = tpu_info.mxu_column_size

        # Step 1: Input pre-processing.
        tiled_lhs = tiled_lhs_ref.reshape(-1, cfgs.tiles.tile_k)[:bucket_m]
        tiled_rhs = tiled_rhs_ref.get_weight()

        # This should only be taken in the case where we don't requantize
        # the scales and thus we need to dequantize inside VMEM to avoid small
        # contracting dimmensions
        rhs_tile_n = tiled_rhs.shape[1]
        rhs_qbs = cfgs.rhs_cfgs.quant_block_size
        if cfgs.rhs_cfgs.should_dequantize_before_matmul:
            tiled_rhs = _dequantize_tile(tiled_rhs, tiled_rhs_ref, cfgs)
            rhs_qbs = cfgs.tiles.tile_k

        valid_k = cfgs.dims.size_k % cfgs.tiles.tile_k
        if is_last_k_step and valid_k != 0:
            mask_rhs = lax.broadcasted_iota(jnp.int32, tiled_rhs.shape, 0) < valid_k
            tiled_rhs = jnp.where(mask_rhs, tiled_rhs, 0)

        # Step 2: Matmul.
        acc_list = []
        if not cfgs.lhs_cfgs.should_quantize:
            # Unquantized matmul path.
            for start_n in range(0, rhs_tile_n, mxu_size):
                end_n = min(rhs_tile_n, start_n + mxu_size)
                col_size = end_n - start_n

                acc_n = jnp.zeros((bucket_m, col_size), dtype=acc_ref.dtype)
                for start_k in range(0, cfgs.tiles.tile_k, rhs_qbs):
                    end_k = min(cfgs.tiles.tile_k, start_k + rhs_qbs)

                    block_acc = jnp.matmul(
                        tiled_lhs[:, start_k:end_k],
                        tiled_rhs[start_k:end_k, start_n:end_n],
                        preferred_element_type=jnp.float32,
                    ).astype(acc_ref.dtype)

                    if cfgs.rhs_cfgs.should_dequantize_after_matmul:
                        b_id = start_k // rhs_qbs
                        rhs_scale_replicated = tiled_rhs_ref.get_scale(
                            replicate_size=bucket_m
                        )[b_id, :, start_n : start_n + col_size]
                        block_acc *= rhs_scale_replicated.astype(acc_ref.dtype)

                    acc_n += block_acc
                acc_list.append(acc_n)
        else:
            # Quantized matmul path.
            lhs_q_dtype = cast(jnp.dtype, cfgs.lhs_cfgs.quant_dtype)
            q_block_size = cfgs.lhs_cfgs.quant_block_size

            if jnp.issubdtype(lhs_q_dtype, jnp.floating):
                dtype_max = float(jnp.finfo(lhs_q_dtype).max)
                preferred_element_type = jnp.float32
            else:
                dtype_max = float(jnp.iinfo(lhs_q_dtype).max)
                preferred_element_type = jnp.int32

            # Without n outer loop, result of quantized matmul becomes available only
            # at the last iteration of the loop. This means [tile_m, tile_n] value
            # needs to be stored until the last iteration. By adding n outer loop,
            # result of [tile_m, mxu_size] becomes available at the end of every k
            # inner loop which can be used to pipeline subsequent VPU or VST ops with
            # MXU ops for the next [tile_m, mxu_size].
            for start_n in range(0, rhs_tile_n, mxu_size):
                end_n = min(rhs_tile_n, start_n + mxu_size)
                col_size = end_n - start_n

                acc_n = jnp.zeros((bucket_m, col_size), dtype=acc_ref.dtype)
                for start_k in range(0, cfgs.tiles.tile_k, q_block_size):
                    end_k = min(cfgs.tiles.tile_k, start_k + q_block_size)

                    block_lhs = tiled_lhs[:, start_k:end_k]
                    block_rhs = tiled_rhs[start_k:end_k, start_n:end_n]

                    # Perform lhs quantization. Note that for every block_lhs,
                    # same computation will be performed tiles_n//mxu_size times.
                    # But we can let compiler perform CSE and avoid recomputation.
                    block_abs_max = jnp.max(jnp.abs(block_lhs), axis=1, keepdims=True)
                    block_scale = block_abs_max / dtype_max

                    # If block_scale=0, it will cause division by zero and return either
                    # NaN or Inf. Since this can cause numeric issue when downcasting to
                    # quantized value, we convert them into 0.
                    block_scale_inv = jnp.where(block_scale == 0, 0, 1 / block_scale)
                    # Convert lhs into quantized dtype.
                    block_lhs_q = (block_lhs * block_scale_inv).astype(lhs_q_dtype)

                    # Unlike unquantized path, compiler may not perform implicit type
                    # conversion due to numeric concerns. As this can cause unsupported
                    # matmul error, explicit type conversion is performed.
                    if not tpu_info.is_matmul_supported(lhs_q_dtype, block_rhs.dtype):
                        block_rhs = block_rhs.astype(lhs_q_dtype)

                    block_acc = jnp.matmul(
                        block_lhs_q,
                        block_rhs,
                        preferred_element_type=preferred_element_type,
                    ).astype(acc_ref.dtype)

                    block_acc *= block_scale.astype(acc_ref.dtype)

                    # Apply rhs subchannel scale per quant block.
                    if cfgs.rhs_cfgs.should_dequantize_after_matmul:
                        b_id = start_k // rhs_qbs
                        rhs_scale_replicated = tiled_rhs_ref.get_scale(
                            replicate_size=bucket_m
                        )[b_id, :, start_n : start_n + col_size]
                        block_acc *= rhs_scale_replicated.astype(acc_ref.dtype)

                    acc_n += block_acc
                acc_list.append(acc_n)
        acc = jnp.concatenate(acc_list, axis=1)

        # Step 3: Output post-processing.
        if not is_first_k_step:
            acc += acc_ref[...]
        acc_m = acc.shape[0]

        if is_last_k_step:
            if cfgs.rhs_cfgs.has_global_scale:
                # A per-output-channel scale commutes with the K reduction.
                acc = acc.astype(jnp.float32) * tiled_rhs_ref.get_global_scale()
            if cfgs.rhs_cfgs.has_bias:
                tiled_rhs_bias = tiled_rhs_ref.get_bias()
                acc += tiled_rhs_bias.astype(acc.dtype)

            acc = apply_act_fn(acc, cfgs.fuse_act)
            _write_group_rows(
                acc,
                tiled_out_ref,
                partial_out_ref,
                gm_id=gm_id,
                m_start_local=m_start_local,
                m_end_local=m_end_local,
                size_lhs_sublane=cfgs.dims.size_lhs_sublane,
            )
        else:
            acc_ref[:acc_m] = acc

    def run_matmul_step(bucket_idx: int):
        bucket_m = cfgs.tiles.bucket_base * (bucket_idx + 1)

        @jax.named_scope(f"bm{bucket_m}_first_last")
        def matmul_first_last():
            _matmul(is_first_k_step=True, is_last_k_step=True, bucket_m=bucket_m)

        @jax.named_scope(f"bm{bucket_m}_first")
        def matmul_first():
            _matmul(is_first_k_step=True, is_last_k_step=False, bucket_m=bucket_m)

        @jax.named_scope(f"bm{bucket_m}_mid")
        def matmul_mid():
            _matmul(is_first_k_step=False, is_last_k_step=False, bucket_m=bucket_m)

        @jax.named_scope(f"bm{bucket_m}_last")
        def matmul_last():
            _matmul(is_first_k_step=False, is_last_k_step=True, bucket_m=bucket_m)

        num_k = pl.num_programs(2)
        k_id = pl.program_id(2)
        is_first_k_step = k_id == 0
        is_last_k_step = k_id == (num_k - 1)

        if bucket_m == cfgs.tiles.tile_m:
            lax.cond(
                is_first_k_step,
                lambda: lax.cond(is_last_k_step, matmul_first_last, matmul_first),
                lambda: lax.cond(is_last_k_step, matmul_last, matmul_mid),
            )
        else:
            # Partial buckets always have a single K step: calculate_tiling keeps
            # one bucket when K is split, and gmm_v2 rejects such explicit tiles.
            matmul_first_last()

    branches = []
    for bucket_idx in range(cfgs.tiles.tile_m // cfgs.tiles.bucket_base):
        branches.append(functools.partial(run_matmul_step, bucket_idx=bucket_idx))
    bucket_idx = (m_end_local - 1) // cfgs.tiles.bucket_base
    lax.switch(bucket_idx, branches)


def fill_metadata(
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
) -> jax.Array:
    """Fills the metadata for the given lhs group sizes and group offset.

    Iterates over the lhs group sizes and if the group id is valid, determines
    the number of gm tiles that are needed to process the current group. Then,
    it fills starting and ending offset (gm_id_to_m_offset), and the group id
    (gm_id_to_group_id) for each gm tile.

    Args:
        lhs_group_sizes_ref: The group sizes of lhs.
        group_offset_ref: Offset of the first group to process.
        metadata_ref: Metadata that is used to determine the group id and m offsets
            for each gmm tile.
        cfgs: GmmConfigs.

    Returns:
        The number of gm tiles to process lhs with given group offset.
    """

    group_offset = group_offset_ref[0]
    max_num_group = group_offset + cfgs.dims.size_group
    metadata_ref.gm_id_to_m_offset[0] = 0

    @jax.named_scope("inner_tm_loop")
    def inner_tm_loop(tm_id, curr_m_offset, *, end_m_offset, group_id):
        local_offset = curr_m_offset % cfgs.dims.size_lhs_sublane
        tm_size = jnp.minimum(
            cfgs.tiles.tile_m - local_offset, end_m_offset - curr_m_offset
        )

        metadata_ref.gm_id_to_group_id[tm_id] = group_id

        next_m_offset = curr_m_offset + tm_size
        metadata_ref.gm_id_to_m_offset[tm_id] = curr_m_offset
        metadata_ref.gm_id_to_m_offset[tm_id + 1] = next_m_offset

        return next_m_offset

    @jax.named_scope("outer_group_loop")
    def outer_group_loop(lhs_group_id, carry):
        num_gm, start_m_offset = carry

        group_id = lhs_group_id - group_offset
        group_size = lhs_group_sizes_ref[lhs_group_id]
        end_m_offset = start_m_offset + group_size

        # Assume following arguments:
        # - size_lhs_sublane & tile_m = 4
        # - group_size = 3
        # - start_m_offset = 7
        #
        # If we visualize it, it will look like this where:
        # - |: denotes boundaries between sublanes
        # - 0: denotes values for other groups
        # - 1: denotes values for the current group
        # | 0 0 0 0 | 0 0 0 1 | 1 1 0 0 |
        #
        # In this example, we see that we require processing 2 m tiles.
        # But, performing a naive cdiv(group_size, tile_m) will return 1.
        # Instead, adding local_offset will give us the correct value.
        local_offset = start_m_offset % cfgs.dims.size_lhs_sublane
        aligned_group_size = group_size + local_offset
        curr_num_gm = pl.cdiv(aligned_group_size, cfgs.tiles.tile_m)

        # We need to handle cases where we should not process the group.
        # 1. Even if group_size is 0, if local_offset is not 0, cdiv will return 1.
        # 2. If group comes before the group_offset, we should not process it.
        should_process = jnp.logical_and(group_size > 0, group_id >= 0)
        curr_num_gm = jnp.where(should_process, curr_num_gm, 0)
        next_num_gm = num_gm + curr_num_gm

        tm_loop_fn = functools.partial(
            inner_tm_loop,
            end_m_offset=end_m_offset,
            group_id=group_id,
        )
        lax.fori_loop(num_gm, next_num_gm, tm_loop_fn, start_m_offset)

        return next_num_gm, end_m_offset

    num_gm, _ = lax.fori_loop(0, max_num_group, outer_group_loop, (0, 0))
    return num_gm


def zero_out_start(
    out_ref: jax.Array,  # [size_m, size_n]
    zero_ref: jax.Array,  # [tile_zero_m, num_lanes]
    semaphore_ref: jax.Array,  # [1]
    metadata_ref: MetadataRef,
    num_gm: jax.Array,
    *,
    dims: Dimensions,
):
    """Zero out output rows that are not used in the computation."""

    num_lanes = pltpu.get_tpu_info().num_lanes
    assert num_lanes == zero_ref.shape[-1]
    zero_ref[...] = jnp.zeros_like(zero_ref)

    zero_dma = zero_ref.reshape(-1, dims.size_lhs_sublane, num_lanes)
    out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, out_ref.shape[-1])
    row_size = zero_dma.shape[0]

    compute_start = metadata_ref.gm_id_to_m_offset[0]
    compute_end = metadata_ref.gm_id_to_m_offset[num_gm]

    left_zero_start = 0
    left_zero_end = compute_start // dims.size_lhs_sublane
    left_zero_size = left_zero_end - left_zero_start
    left_num_loops = pl.cdiv(left_zero_size, row_size)

    right_zero_start = pl.cdiv(compute_end, dims.size_lhs_sublane)
    right_zero_end = out_dma.shape[0]
    right_zero_size = right_zero_end - right_zero_start
    right_num_loops = pl.cdiv(right_zero_size, row_size)

    def fill_zero(i, zero_size, *, start, end):
        dma_start = start + i * row_size
        dma_end = jnp.minimum(dma_start + row_size, end)
        dma_size = dma_end - dma_start

        # Static loop. Will be unrolled during compile time.
        for n_start in range(0, out_dma.shape[-1], num_lanes):
            n_end = n_start + num_lanes
            pltpu.make_async_copy(
                src_ref=zero_dma.at[pl.ds(0, dma_size)],
                dst_ref=out_dma.at[pl.ds(dma_start, dma_size), :, n_start:n_end],
                sem=semaphore_ref.at[0],
            ).start(priority=1)

        return zero_size + dma_size

    @jax.named_scope("left_fill_zero")
    def left_fill_zero(i, zero_size):
        return fill_zero(i, zero_size, start=left_zero_start, end=left_zero_end)

    @jax.named_scope("right_fill_zero")
    def right_fill_zero(i, zero_size):
        return fill_zero(i, zero_size, start=right_zero_start, end=right_zero_end)

    zero_size = lax.fori_loop(0, left_num_loops, left_fill_zero, 0)
    zero_size = lax.fori_loop(0, right_num_loops, right_fill_zero, zero_size)
    return zero_size


def zero_out_end(
    out_ref: jax.Array,  # [size_m, size_n]
    semaphore_ref: jax.Array,  # [1]
    zero_size: jax.Array,
    *,
    dims: Dimensions,
):
    out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, out_ref.shape[-1])
    pltpu.make_async_copy(
        src_ref=out_dma.at[pl.ds(0, zero_size)],
        dst_ref=out_dma.at[pl.ds(0, zero_size)],
        sem=semaphore_ref.at[0],
    ).wait()


def kernel_main(
    # Scalar prefetch
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    # In
    lhs_ref: jax.Array,  # [size_m, size_k]
    rhs_ref: WeightsRef,  # [size_group, size_k, size_n]
    # Out
    out_ref: jax.Array,  # [size_m, size_n]
    # Scratch memory
    partial_out_ref: jax.Array,  # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    zero_ref: jax.Array | None,  # [tile_zero_m, num_lanes]
    semaphore_ref: jax.Array | None,  # [1]
    *,
    cfgs: GmmConfigs,
):
    """Entry point for GMM kernel.

    Computes metadata to determine which rows of lhs needs processing and how
    they will be tiled. And then, invoke inner kernel using metadata.

    Uses the following notation:
    - g: rhs group dimension
    - m: Batch dimension
    - gm: Batch tiling dimension. Aligned to size_lhs_sublane and has tile size
        of tile_m. Skips over empty groups and accounts for revisited tiles.
    - k: in dimension
    - n: out dimension

    Args:
        lhs_group_sizes_ref: Reference to the group sizes of lhs.
        group_offset_ref: Reference to the group offset.
        lhs_ref: Reference to the lhs.
        rhs_ref: Reference to the rhs.
        out_ref: Reference to the out.
        partial_out_ref: Reference to the partial output.
        acc_ref: Reference to the accumulator.
        metadata_ref: Reference to the metadata.
        zero_ref: Scratch memory for storing zero values used in initialization.
        semaphore_ref: Semaphore for zero initialization DMAs.
        cfgs: GmmConfigs.
    """

    num_k = pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k)
    num_n = pl.cdiv(cfgs.out_size_n, cfgs.tiles.tile_n)

    if cfgs.rhs_cfgs.should_unpack:
        rhs_weight = rhs_ref.weight.bitcast(cfgs.rhs_cfgs.quant_dtype)
        rhs_ref = dataclasses.replace(rhs_ref, weight=rhs_weight)
    if cfgs.rhs_cfgs.has_compact_scale:
        assert rhs_ref.scale is not None
        rhs_scale = rhs_ref.scale.bitcast(jnp.float8_e4m3fn)
        rhs_ref = dataclasses.replace(rhs_ref, scale=rhs_scale)

    # Fill metadata buffer and return number of group & m interations.
    num_gm = fill_metadata(
        lhs_group_sizes_ref,
        group_offset_ref,
        metadata_ref,
        cfgs=cfgs,
    )

    if cfgs.zero_init:
        zero_size = zero_out_start(
            out_ref,
            cast(jax.Array, zero_ref),
            cast(jax.Array, semaphore_ref),
            metadata_ref,
            num_gm,
            dims=cfgs.dims,
        )

    (lhs_spec, rhs_spec), out_spec = generate_block_specs(metadata_ref, cfgs)

    if cfgs.fuse_act is not None:
        rhs_up_ref = jax.tree.map(lambda x: x.at[..., cfgs.out_size_n :], rhs_ref)
        rhs_ref = FusedWeightsRef(gate=rhs_ref, up=rhs_up_ref)

        rhs_spec = FusedWeightsRef(
            gate=rhs_spec,
            up=rhs_spec,
        )

    # Execute the inner kernel.
    pipeline_fn = pltpu.emit_pipeline(
        functools.partial(inner_kernel, cfgs=cfgs),
        grid=(num_n, num_gm, num_k),
        in_specs=(lhs_spec, rhs_spec),
        out_specs=out_spec,
    )

    # Bounded slice requires second last dim to be aligned to the sublane size.
    # rhs_ref uses static tiling thus reshape is not needed.
    lhs_in = lhs_ref.reshape(-1, cfgs.dims.size_lhs_sublane, lhs_ref.shape[-1])
    out_in = out_ref.reshape(-1, cfgs.dims.size_lhs_sublane, out_ref.shape[-1])
    scratches = [partial_out_ref, acc_ref, metadata_ref]
    pipeline_fn(lhs_in, rhs_ref, out_in, scratches=scratches)

    if cfgs.zero_init:
        zero_out_end(out_ref, cast(jax.Array, semaphore_ref), zero_size, dims=cfgs.dims)


# Largest dequantized weight tile (k x n, both projections of a fused
# activation) that gets six M buckets rather than four. Measured, not derived:
# on 2304 x 2304 FP4 / FP8 expert tiles with ~256-row groups, five to seven
# buckets ran 23% faster than four alone, but in the served program six ran
# as fast as five and faster than seven, as each bucket compiles its own copy
# of the tile body. Larger tiles keep four; smaller ones take six unmeasured.
_MAX_ELEMS_FOR_EXTRA_BUCKETS = 2304 * 2304


def calculate_tiling(
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None = None,
) -> TileSizes:
    """Calculate optimal tile sizes for GMM kernel."""

    lhs_dtype = lhs_cfgs.dtype
    rhs_dtype = rhs_cfgs.quant_dtype or rhs_cfgs.dtype

    lhs_bits = jax.dtypes.itemsize_bits(lhs_dtype)
    rhs_bits = jax.dtypes.itemsize_bits(rhs_dtype)

    # When using bf16 for lhs and rhs, 128 is the largest tile_m value that is
    # safe to use for most scenarios. But if lower bitwidth is used, we need
    # to tweak tile_m to account for using faster hardware unit.
    # TODO: Account for different TPU hardware specs.
    bf16_bf16_tile_m = 128
    rhs_mod = min(pl.cdiv(16, rhs_bits), 2)
    tile_m = bf16_bf16_tile_m // rhs_mod
    if lhs_cfgs.should_quantize:
        tile_m *= 2
    tile_m = min(tile_m, dims.size_m)

    # To avoid stalling MXU, we add some buffer room where tile_n cannot go
    # smaller than 2x of mxu_column_size.
    tile_n_limit = pltpu.get_tpu_info().mxu_column_size * 2
    tile_n_limit = min(tile_n_limit, dims.size_n)

    size_n_per_rhs = dims.size_n
    fuse_act_factor = 1
    if fuse_act is not None:
        # When computing activation function, rhs is concatenated along dim n.
        fuse_act_factor = 2
        size_n_per_rhs //= fuse_act_factor
        tile_n_limit //= fuse_act_factor

    def _is_tile_k_quant_block_compatible(tk: int) -> bool:
        return (
            tk % rhs_cfgs.quant_block_size == 0 or rhs_cfgs.quant_block_size % tk == 0
        )

    # Initialize tile_k and tile_n to their maximum valid values.
    num_k_tiles = num_n_tiles = 1
    num_lanes = pltpu.get_tpu_info().num_lanes
    tile_k = align_to(dims.size_k, num_lanes)
    tile_n = align_to(size_n_per_rhs, num_lanes)

    def _gmm_vmem_estimate(tm: int, tn: int, tk: int) -> int:
        # 1. LHS tile (double-buffered HBM load)
        lhs_tile_bytes = lhs_bits // 8
        lhs_vmem = 2 * tm * tk * lhs_tile_bytes
        # If LHS is quantized on-the-fly, we need an extra single-buffered cast
        # buffer in VMEM.
        if lhs_cfgs.should_quantize:
            lhs_quant_bits = jax.dtypes.itemsize_bits(
                cast(jnp.dtype, lhs_cfgs.quant_dtype)
            )
            lhs_vmem += tm * tk * (lhs_quant_bits // 8)

        # 2. RHS tile (triple-buffered, includes scale and bias if present)
        # If fuse_act is enabled, we have both gate and up weights,
        # so RHS memory is doubled.
        rhs_weight_vmem = tk * tn * rhs_bits // 8
        rhs_scale_vmem = 0
        if rhs_cfgs.has_scale and rhs_cfgs.quant_block_size is not None:
            num_quant_blocks_per_tile_k = pl.cdiv(tk, rhs_cfgs.quant_block_size)
            # Compact E4M3 block scales stay one byte in VMEM.
            scale_bytes = 1 if rhs_cfgs.has_compact_scale else 4
            rhs_scale_vmem = num_quant_blocks_per_tile_k * tn * scale_bytes
        # FP32 per-channel inputs of shape [1, tn]: the bias and the global scale.
        num_per_channel = int(rhs_cfgs.has_bias) + int(rhs_cfgs.has_global_scale)
        rhs_per_channel_vmem = num_per_channel * tn * 4
        rhs_vmem = fuse_act_factor * (
            3 * rhs_weight_vmem + 2 * rhs_scale_vmem + 2 * rhs_per_channel_vmem
        )

        # 3. Accumulator
        acc_cols = fuse_act_factor * tn
        acc_dtype_bytes = 2 if lhs_cfgs.quant_dtype is not None else 4
        acc_vmem = tm * acc_cols * acc_dtype_bytes

        # 4. Output tile (double-buffered)
        out_dtype_bytes = jax.dtypes.itemsize_bits(lhs_cfgs.dtype) // 8
        out_vmem = 2 * tm * tn * out_dtype_bytes

        return lhs_vmem + rhs_vmem + acc_vmem + out_vmem

    # Multiple k tiles will introduce accumulation overhead. Thus, we first try
    # to fit the tensors into vmem by only adjusting tile_n.

    # Decrease tile_n until total memory fits in vmem limit.
    while (
        _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
        and tile_n > tile_n_limit
    ):
        num_n_tiles += 1
        tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles

    # If decreasing tile_n is no longer possible, we decrease tile_k instead.
    if tile_n < tile_n_limit:
        num_n_tiles -= 1
        tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles

    # Decrease tile_k until total memory fits in vmem limit and tile_k is valid,
    # also when tile_n stopped exactly at its limit.
    if _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes:
        while (
            _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
            or not _is_tile_k_quant_block_compatible(tile_k)
        ) and tile_k > num_lanes:
            num_k_tiles += 1
            tile_k = align_to(dims.size_k, num_k_tiles * num_lanes) // num_k_tiles

    if rhs_cfgs.has_compact_scale:
        qbs = cast(int, rhs_cfgs.quant_block_size)
        if not compact_scale_tile_fits(tile_k, qbs, dims.size_k):
            # Split K evenly into tiles that hold a multiple of the uint8 sublane
            # tiling in quant blocks, none larger than the tile_k chosen above.
            step = math.lcm(
                num_lanes, qbs * pltpu.get_tpu_info().get_sublane_tiling(jnp.uint8)
            )
            max_tile_k = tile_k // step * step
            if max_tile_k == 0:
                raise ValueError(
                    f"No tile_k for compact E4M3 scales with size_k={dims.size_k} "
                    f"and quant block size {qbs}: a tile must hold all of K's "
                    f"blocks or a multiple of {step} rows"
                )
            num_k_tiles = pl.cdiv(dims.size_k, max_tile_k)
            tile_k = align_to(pl.cdiv(dims.size_k, num_k_tiles), step)

    if tile_n == 0 or tile_k == 0:
        final_estimate = _gmm_vmem_estimate(tile_m, tile_n, tile_k)
        raise ValueError(
            f"Could not find valid tile sizes for {dims=} and"
            f" {final_estimate=} (limit: {vmem_limit_bytes})."
        )

    # TODO: max number of bucket was chosen empirically.
    # Revisit the value to be based on number of instruction memory size.
    # Partial-M buckets are only correct with a single K step (see
    # run_matmul_step), so a split K keeps one bucket.
    max_num_buckets = 4 if pl.cdiv(dims.size_k, tile_k) == 1 else 1
    # Each bucket compiles its own copy of the tile body. Block-quantized
    # weight tiles that are dequantized for a bf16 lhs and hold up to
    # _MAX_ELEMS_FOR_EXTRA_BUCKETS weights take two more buckets, so a group
    # of a few hundred rows runs in one grid step instead of paying its weight
    # tile's dequantization and MXU push again on a short remainder tile.
    num_m_buckets = max_num_buckets
    if (
        max_num_buckets > 1
        and not lhs_cfgs.should_quantize
        and rhs_cfgs.should_dequantize_before_matmul
        and fuse_act_factor * tile_k * tile_n <= _MAX_ELEMS_FOR_EXTRA_BUCKETS
    ):
        num_m_buckets += 2
    bucket_base = tile_m
    for _ in range(1, num_m_buckets):
        new_tile_m = tile_m + bucket_base
        if new_tile_m > dims.size_m:
            break
        if _gmm_vmem_estimate(new_tile_m, tile_n, tile_k) > vmem_limit_bytes:
            break
        tile_m = new_tile_m

    # The decode group-sized tiles below stay within max_num_buckets one-slab
    # buckets, not num_m_buckets.
    if max_num_buckets > 1 and dims.max_group_size is not None:
        # A group starts anywhere in a sublane slab, so a tile of
        # max_group_size + sublane - 1 rows takes any group in one step, and
        # slab-sized buckets run only the slabs it fills. Decode groups hold a
        # few rows, and one-slab matmuls run them faster than 64-row buckets.
        sublane = dims.size_lhs_sublane
        group_tile_m = align_to(dims.max_group_size + sublane - 1, sublane)
        if group_tile_m <= min(tile_m, max_num_buckets * sublane):
            tile_m, bucket_base = group_tile_m, sublane

    return TileSizes(
        tile_m=tile_m, tile_k=tile_k, tile_n=tile_n, bucket_base=bucket_base
    )


def validate_inputs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    fuse_act: str | None = None,
    packing_factor: int = 1,
) -> Dimensions:
    """Validates the inputs for the GMM kernel."""

    size_m = lhs.shape[0]
    size_group, size_k, size_n = rhs.shape
    size_k *= packing_factor
    size_lhs_group = group_sizes.shape[0]

    assert size_group <= size_lhs_group
    assert lhs.shape == (size_m, size_k)
    assert rhs.shape == (size_group, size_k // packing_factor, size_n)
    if rhs_bias is not None:
        assert rhs_bias.shape == (size_group, 1, size_n)
    if rhs_scale is not None:
        num_quant_blocks = rhs_scale.shape[1]
        scale_shape = (size_group, num_quant_blocks, 1, size_n)
        if rhs_scale.dtype == jnp.uint8 and rhs_scale.ndim == 3:
            scale_shape = (size_group, num_quant_blocks, size_n)
        assert rhs_scale.shape == scale_shape
        assert size_k % num_quant_blocks == 0

    assert group_offset.shape == (1,)

    size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m)
    if fuse_act is not None:
        num_lanes = pltpu.get_tpu_info().num_lanes
        if size_n % (2 * num_lanes) != 0:
            raise ValueError(
                f"{size_n=} should be divisible by 2 * num_lanes when fuse_act is "
                "enabled since we need to split n dimension for gate and up."
            )

    return Dimensions(
        size_m=size_m,
        size_k=size_k,
        size_n=size_n,
        size_group=size_group,
        size_lhs_group=size_lhs_group,
        size_lhs_sublane=size_lhs_sublane,
    )


def get_cost_estimate(cfgs: GmmConfigs):
    """Returns the cost estimate for the GMM kernel."""

    dims = cfgs.dims
    lhs_dtype = cfgs.lhs_cfgs.quant_dtype or cfgs.lhs_cfgs.dtype
    rhs_dtype = cfgs.rhs_cfgs.quant_dtype or cfgs.rhs_cfgs.dtype

    # We use bits for rhs since it could sub-byte dtype like int4.
    rhs_bits = jax.dtypes.itemsize_bits(rhs_dtype)
    fp32_bytes = jnp.dtype(jnp.float32).itemsize

    # TODO: Add compute flops for quant, dequant, and bias.
    flops = 2 * dims.size_m * dims.size_k * dims.size_n

    lhs_bytes = dims.size_m * dims.size_k * lhs_dtype.itemsize

    rhs_size = dims.size_group * dims.size_k * dims.size_n
    rhs_bytes = rhs_size * rhs_bits // 8
    if cfgs.rhs_cfgs.has_scale:
        num_quant_blocks = pl.cdiv(dims.size_k, cfgs.rhs_cfgs.quant_block_size)
        scale_bytes = 1 if cfgs.rhs_cfgs.has_compact_scale else fp32_bytes
        rhs_bytes += dims.size_group * num_quant_blocks * dims.size_n * scale_bytes
    if cfgs.rhs_cfgs.has_global_scale:
        rhs_bytes += dims.size_group * dims.size_n * fp32_bytes
    if cfgs.rhs_cfgs.has_bias:
        rhs_bytes += dims.size_group * dims.size_n * fp32_bytes

    out_bytes = dims.size_m * cfgs.out_size_n * cfgs.out_dtype.itemsize

    total_bytes = lhs_bytes + rhs_bytes + out_bytes

    return pl.CostEstimate(
        flops=flops,
        bytes_accessed=total_bytes,
        transcendentals=0,
    )


def get_scope_name(cfgs: GmmConfigs) -> str:
    dims = cfgs.dims
    tiles = cfgs.tiles
    return (
        f"gmm_v2-g_{dims.size_group}-m_{dims.size_m}-k_{dims.size_k}-act_{cfgs.fuse_act}"
        f"-n_{dims.size_n}-tm_{tiles.tile_m}-tk_{tiles.tile_k}-tn_{tiles.tile_n}"
    )


def make_gmm_configs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    *,
    tile_info: TileSizes | TileFn,
    vmem_limit_bytes: int,
    out_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype | None,
    maybe_quantize_lhs: bool,
    zero_initialize: bool,
    fuse_act: str | None = None,
    rhs_quant_dtype: jnp.dtype | None = None,
    rhs_global_scale: jax.Array | None = None,
    max_group_size: int | None = None,
):
    """Fills the GMM config for the GMM kernel."""

    packing_factor = get_packing_factor(rhs.dtype, rhs_quant_dtype)

    dims = validate_inputs(
        lhs,
        rhs,
        rhs_scale,
        rhs_bias,
        group_sizes,
        group_offset,
        fuse_act,
        packing_factor,
    )
    dims = dataclasses.replace(dims, max_group_size=max_group_size)

    if rhs_scale is not None:
        has_scale = True
        rhs_quant_dtype = rhs_quant_dtype or rhs.dtype
        num_blocks = rhs_scale.shape[1]
        block_size = dims.size_k // num_blocks
    else:
        has_scale = False
        block_size = dims.size_k

    rhs_cfgs = InputConfigs(
        quant_dtype=rhs_quant_dtype,
        quant_block_size=block_size,
        dtype=rhs.dtype,
        has_bias=rhs_bias is not None,
        has_scale=has_scale,
        has_global_scale=rhs_global_scale is not None,
        has_compact_scale=(
            rhs_scale is not None
            and rhs_scale.ndim == 3
            and rhs_scale.dtype == jnp.uint8
        ),
    )

    lhs_q_dtype = None
    if maybe_quantize_lhs and rhs_cfgs.should_dequantize_after_matmul:
        # Choose lhs quantization dtype based on TPU hardware support.
        is_rhs_float = jnp.issubdtype(cast(jnp.dtype, rhs_quant_dtype), jnp.floating)
        tpu_info = pltpu.get_tpu_info()
        # Check if there is hardware compute support for rhs dtype group.
        if tpu_info.fp8_ops_per_second > 0:
            # Special handling for 4-bit integer rhs as it can be converted to fp8
            # without a numeric issues. Note that this is not the case for 4-bit
            # floating rhs as conversion to int8 will cause numeric issues.
            is_rhs_4bits = (
                jax.dtypes.itemsize_bits(cast(jnp.dtype, rhs_quant_dtype)) == 4
            )
            if is_rhs_float or is_rhs_4bits:
                lhs_q_dtype = jnp.float8_e4m3fn.dtype
        if tpu_info.int8_ops_per_second > 0 and not is_rhs_float:
            lhs_q_dtype = jnp.int8.dtype

    lhs_cfgs = InputConfigs(
        quant_dtype=lhs_q_dtype,
        # Input quantization involves reading all elements in a block to compute
        # scale value. Since this operation is very memory intensive, we use a
        # block size that is small enough to minimize memory overhead but large
        # enough to minimize compute overhead of quantization.
        quant_block_size=512,
        dtype=lhs.dtype,
    )

    if out_dtype is None:
        out_dtype = lhs.dtype

    if acc_dtype is None:
        if lhs_cfgs.quant_dtype is None:
            acc_dtype = jnp.float32.dtype
        else:
            # Input quantization requires elementwise ops which can put pressure on
            # VPUs. Using faster bf16 hardware during accumulation can help offset the
            # pressure.
            acc_dtype = jnp.bfloat16.dtype

    if isinstance(tile_info, TileSizes):
        tiles = tile_info
    else:
        tiles = tile_info(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act)

    return GmmConfigs(
        dims=dims,
        tiles=tiles,
        lhs_cfgs=lhs_cfgs,
        rhs_cfgs=rhs_cfgs,
        out_dtype=jnp.dtype(out_dtype),
        acc_dtype=jnp.dtype(acc_dtype),
        zero_init=zero_initialize,
        fuse_act=fuse_act,
    )


def get_metadata(cfgs: GmmConfigs) -> dict[str, str | int | float]:
    cfgs_dict = dataclasses.asdict(cfgs)
    ret = {}
    for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
        key = jax.tree_util.keystr(path, simple=True, separator=".")
        if not isinstance(val, str | int | float):
            val = str(val)
        ret[key] = val
    return ret


@jax.jit(
    static_argnames=[
        "tile_info",
        "vmem_limit_bytes",
        "precision",
        "preferred_element_type",
        "acc_dtype",
        "maybe_quantize_lhs",
        "zero_initialize",
        "fuse_act",
        "rhs_quant_dtype",
        "max_group_size",
    ]
)
def gmm_v2(
    lhs: jax.Array,  # [size_m, size_k]
    rhs: jax.Array,  # [size_group, size_k, size_n]
    group_sizes: jax.Array,  # int32[size_lhs_group]
    rhs_scale: jax.Array | None = None,  # [size_group, num_blocks, 1, out_size]
    rhs_bias: jax.Array | None = None,  # [size_group, 1, out_size]
    group_offset: jax.Array | None = None,  # int32[1]
    *,
    tile_info: TileSizes | TileFn = calculate_tiling,
    vmem_limit_bytes: int | None = None,
    precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
    preferred_element_type: jnp.dtype | None = None,
    acc_dtype: jnp.dtype | None = None,
    maybe_quantize_lhs: bool = True,
    zero_initialize: bool = True,
    fuse_act: str | None = None,
    rhs_quant_dtype: jnp.dtype | None = None,
    rhs_global_scale: jax.Array | None = None,
    max_group_size: int | None = None,
) -> jax.Array:
    """GMM kernel implemented with emit_pipeline.

    Dynamically calculate offset lhs/out tiles to reduce redundant computations.
    Additionally, it adjusts dma size based on number of valid rows and utilize
    triple buffering on weights to better utilize memory.

    Args:
        lhs: lhs with shape [size_m, size_k].
        rhs: rhs with shape  native -> [size_group, size_k, size_n],
            packed -> [size_group, size_k/8, size_n]
        group_sizes: The group sizes of lhs rows of shape [size_lhs_group,].
        rhs_scale: [size_group, num_blocks, 1, out_size], or compact uint8
            E4M3 bits [size_group, num_blocks, out_size]. Compact scales stay
            one byte in HBM, and each tile is dequantized with them in BF16
            (E2M1 x E4M3 products are exact in BF16).
        rhs_bias: The rhs bias of shape [size_group, 1, out_size].
        group_offset: Optional. The group offset of shape [1,].
        tile_info: The tile sizes or tile function to use.
        vmem_limit_bytes: Optional vmem limit in bytes.
        precision: Unused. Exists for compatibility reasons.
        preferred_element_type: Optional jnp.dtype for the output matrix.
        acc_dtype: Optional jnp.dtype for the accumulator.
        maybe_quantize_lhs: Quantize lhs if set to True and rhs is quantized.
        zero_initialize: Whether to initialize unvisited output elements to zero.
        fuse_act: Activation function to fuse with GMM, None if no fusion.
        rhs_quant_dtype: Quantized dtype encoded by a pre-packed RHS carrier.
            Packed along k-axis
        rhs_global_scale: Optional FP32 [size_group, 1, out_size]
            per-output-channel multiplier, applied to the FP32 accumulator once
            per output tile.
        max_group_size: Optional bound on any group's size; small bounds
            (decode) get tiles that fit one group and one-sublane buckets.
            A performance hint: a larger group spans more grid steps.

    Returns:
        Output of shape [size_m, size_n].
    """

    del precision

    # The kernel reshapes lhs by its sublane block, so pad the rows up to it.
    # The extra rows sit past every group, so they add no work, and they are
    # sliced back off the output below.
    size_m = lhs.shape[0]
    size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m)
    padded_size_m = align_to(size_m, size_lhs_sublane)
    if padded_size_m != size_m:
        lhs = jnp.pad(lhs, ((0, padded_size_m - size_m), (0, 0)))

    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    else:
        if jnp.isscalar(group_offset):
            group_offset = group_offset[None]

    if vmem_limit_bytes is None:
        vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)

    cfgs = make_gmm_configs(
        lhs,
        rhs,
        rhs_scale,
        rhs_bias,
        group_sizes,
        group_offset,
        tile_info=tile_info,
        vmem_limit_bytes=vmem_limit_bytes,
        out_dtype=preferred_element_type,
        acc_dtype=acc_dtype,
        maybe_quantize_lhs=maybe_quantize_lhs,
        zero_initialize=zero_initialize,
        fuse_act=fuse_act,
        rhs_quant_dtype=rhs_quant_dtype,
        rhs_global_scale=rhs_global_scale,
        max_group_size=max_group_size,
    )
    dims = cfgs.dims
    tiles = cfgs.tiles

    # Prepare block specs.
    rhs_scale_spec = rhs_bias_spec = rhs_global_scale_spec = None
    if tiles.tile_m != tiles.bucket_base and pl.cdiv(dims.size_k, tiles.tile_k) > 1:
        raise NotImplementedError(
            f"Partial-M buckets (tile_m={tiles.tile_m}, bucket_base="
            f"{tiles.bucket_base}) need a single K step, but tile_k={tiles.tile_k} "
            f"splits size_k={dims.size_k}"
        )
    if cfgs.rhs_cfgs.has_compact_scale and not compact_scale_tile_fits(
        tiles.tile_k, cast(int, cfgs.rhs_cfgs.quant_block_size), dims.size_k
    ):
        raise ValueError(
            f"Compact E4M3 scales need tile_k to cover all {dims.size_k} rows or a "
            f"multiple of {pltpu.get_tpu_info().get_sublane_tiling(jnp.uint8)} "
            f"quant blocks; got tile_k={tiles.tile_k}, quant block size "
            f"{cfgs.rhs_cfgs.quant_block_size}"
        )
    if (
        cfgs.rhs_cfgs.has_compact_scale
        and not cfgs.rhs_cfgs.should_dequantize_before_matmul
    ):
        raise NotImplementedError(
            "Compact E4M3 scales need the weights dequantized before the matmul, "
            f"but quant block size {cfgs.rhs_cfgs.quant_block_size} is not below "
            f"the MXU column size {pltpu.get_tpu_info().mxu_column_size}"
        )
    if rhs_global_scale is not None:
        global_shape = (dims.size_group, 1, dims.size_n)
        if (
            rhs_global_scale.dtype != jnp.float32
            or rhs_global_scale.shape != global_shape
        ):
            raise ValueError(
                f"rhs_global_scale must be FP32 {list(global_shape)}; got dtype "
                f"{rhs_global_scale.dtype}, shape {rhs_global_scale.shape}"
            )
        rhs_global_scale_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if rhs_scale is not None:
        if not cfgs.rhs_cfgs.has_compact_scale:
            rhs_scale = rhs_scale.astype(jnp.float32)
        rhs_scale_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if rhs_bias is not None:
        rhs_bias = rhs_bias.astype(jnp.float32)
        rhs_bias_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    # Initialize scratch shapes.
    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, tiles.tile_m) - 1
    acc_cols = 2 * tiles.tile_n if cfgs.fuse_act is not None else tiles.tile_n
    scratch_shapes = [
        # partial_out_ref
        pltpu.VMEM((dims.size_lhs_sublane, tiles.tile_n), cfgs.out_dtype),
        # acc_ref
        pltpu.VMEM((tiles.tile_m, acc_cols), cfgs.acc_dtype),
        # metadata_ref
        MetadataRef(
            gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
            gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
        ),
    ]

    num_lanes = pltpu.get_tpu_info().num_lanes
    if cfgs.zero_init:
        # TODO: Create better heuristics for determining this value.
        target_zero_ref_bytes = 2 * 1024 * 1024

        # Zero initialization is done by tiling size_m dim where each tile invokes
        # zero initializing DMA for up-to tile_zero_m rows. This means larger
        # tile_zero_m will result in fewer number of tiles and lead to smaller
        # overhead. However, in order to invoke DMA call up-to tile_zero_m rows, we
        # need to store equivalent sized memory in VMEM buffer for the duration of
        # DMA. Storing [tile_zero_m, size_n] in buffer will trigger OOM if
        # tile_zero_m is too large. Instead, if we set column size as num_lanes
        # (which is smallest allowed column size for DMA) and reuse the buffer by
        # size_n//num_lanes times in a single tile, we can significantly increase
        # tile_zero_m without triggering OOM.
        out_bytes = jnp.dtype(cfgs.out_dtype).itemsize
        tile_zero_m = target_zero_ref_bytes // num_lanes // out_bytes
        tile_zero_m = min(tile_zero_m, dims.size_m)

        scratch_shapes += [
            pltpu.VMEM((tile_zero_m, num_lanes), cfgs.out_dtype),
            pltpu.SemaphoreType.DMA((1,)),
        ]
    else:
        scratch_shapes += [None, None]

    aligned_n = align_to(cfgs.out_size_n, num_lanes)
    out_init = jax.ShapeDtypeStruct((dims.size_m, aligned_n), cfgs.out_dtype)
    rhs_weights = WeightsRef(
        weight=rhs, scale=rhs_scale, bias=rhs_bias, global_scale=rhs_global_scale
    )

    return pl.pallas_call(
        functools.partial(kernel_main, cfgs=cfgs),
        out_shape=out_init,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                WeightsRef(
                    weight=pl.BlockSpec(memory_space=pltpu.HBM),
                    scale=rhs_scale_spec,
                    bias=rhs_bias_spec,
                    global_scale=rhs_global_scale_spec,
                ),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=get_scope_name(cfgs),
        cost_estimate=get_cost_estimate(cfgs),
        metadata=get_metadata(cfgs),
    )(group_sizes, group_offset, lhs, rhs_weights)[:size_m, : cfgs.out_size_n]


# Fused expert MLP: gmm(act(gmm(lhs, rhs1)), rhs2) for decode-sized groups.


# Weight slots of gmm_v2_mlp's DMA ring: the gm tile being computed and the
# next one, whose copies run during the current tile's matmuls.
_MLP_WEIGHT_SLOTS = 2
# VMEM gmm_v2_mlp_routed leaves to XLA for its operands (see _mlp_call).
_ROUTED_XLA_VMEM_ROOM = 16 << 20
# _route_rows sums per-group token counts as bf16, exact up to 256.
_ROUTED_MAX_TOKENS = 256


def _matmul_tile(lhs: jax.Array, rhs: jax.Array) -> jax.Array:
    """lhs @ rhs with an FP32 result, as two column halves: for decode rows
    that measured faster than MXU-wide column chunks."""
    half = rhs.shape[1] // 2
    if rhs.shape[1] % 2 or half % pltpu.get_tpu_info().num_lanes:
        return jnp.matmul(lhs, rhs, preferred_element_type=jnp.float32)
    return jnp.concatenate(
        [
            jnp.matmul(lhs, rhs[:, :half], preferred_element_type=jnp.float32),
            jnp.matmul(lhs, rhs[:, half:], preferred_element_type=jnp.float32),
        ],
        axis=1,
    )


@dataclasses.dataclass(frozen=True)
class RouteRefs:
    """gmm_v2_mlp_routed's token-side operands (in VMEM).

    groups[t, k] is the group of token t's k-th route (-1: dropped) and
    weights[t, k] scales that route's output row in the token's output.
    """

    groups: jax.Array  # int32[num_tokens, topk]
    weights: jax.Array  # [num_tokens, topk]


jax.tree_util.register_dataclass(
    RouteRefs, data_fields=["groups", "weights"], meta_fields=[]
)


def _route_rows(groups: jax.Array, num_groups: int) -> list[jax.Array]:
    """Each route's row in the routes' stable sort by group, as one int32
    [num_tokens, 1] column per route slot (-1 for a dropped route).

    A route's row is its group's first row plus the earlier tokens routed to
    the group, since a token routes to a group at most once. A count is at
    most num_tokens <= _ROUTED_MAX_TOKENS, an integer bf16 holds exactly, so
    the bf16 matmuls that sum them with an FP32 accumulator are exact.
    """
    num_tokens, topk = groups.shape
    num_lanes = align_to(num_groups, pltpu.get_tpu_info().num_lanes)
    shape = (num_tokens, num_lanes)
    group_ids = lax.broadcasted_iota(jnp.int32, shape, 1)
    hits = [groups[:, k : k + 1] == group_ids for k in range(topk)]
    routed = functools.reduce(jnp.logical_or, hits).astype(jnp.bfloat16)
    earlier = lax.broadcasted_iota(jnp.int32, (num_tokens, num_tokens), 0) > (
        lax.broadcasted_iota(jnp.int32, (num_tokens, num_tokens), 1)
    )
    before = jnp.dot(
        earlier.astype(jnp.bfloat16), routed, preferred_element_type=jnp.float32
    )
    counts = jnp.sum(routed.astype(jnp.float32), axis=0, keepdims=True)
    lower_groups = lax.broadcasted_iota(jnp.int32, (num_lanes, num_lanes), 0) < (
        lax.broadcasted_iota(jnp.int32, (num_lanes, num_lanes), 1)
    )
    first = jnp.dot(
        jnp.broadcast_to(counts, (8, num_lanes)).astype(jnp.bfloat16),
        lower_groups.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )[:1]
    rows = first + before
    return [
        jnp.where(
            groups[:, k : k + 1] >= 0,
            jnp.sum(jnp.where(hits[k], rows, 0.0), axis=1, keepdims=True),
            -1.0,
        ).astype(jnp.int32)
        for k in range(topk)
    ]


def _route_matrix(
    rows: list[jax.Array], weights: jax.Array, num_rows: int, weighted: bool
) -> jax.Array:
    """[num_tokens, num_rows]: 1 (or the route's weight) where a route of the
    token owns the row. A token's routes own distinct rows, so each entry is
    one value, exact in any dtype that holds it."""
    shape = (rows[0].shape[0], num_rows)
    row_ids = lax.broadcasted_iota(jnp.int32, shape, 1)
    weights = weights.astype(jnp.float32)
    matrix = jnp.zeros(shape, jnp.float32)
    for k, route_rows in enumerate(rows):
        value = weights[:, k : k + 1] if weighted else 1.0
        matrix = jnp.where(route_rows == row_ids, value, matrix)
    return matrix


def _route_buckets(size_m: int, sublane: int) -> list[int]:
    """Row counts the routed dispatch and combine compile for: four sublanes,
    then all size_m rows. Tuned on Inkling2-Mini decode (EP8, 32 tokens, bf16:
    64 rows hold the local routes of most steps); a bucket per power of two
    measured slower in the served program (more kernel code) than the rows
    it saves."""
    small = min(4 * sublane, size_m)
    return [small] + ([size_m] if small < size_m else [])


def kernel_mlp(
    # Scalar prefetch
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    # In (HBM; routed: the tokens and the routes in VMEM)
    lhs_in: jax.Array,  # [size_m, size_k]; routed: the tokens [num_tokens, size_k]
    rhs1_hbm: WeightsRef,  # [size_group, size_k, 2 * hidden]
    rhs2_hbm: WeightsRef,  # [size_group, hidden, size_n2]
    route: RouteRefs | None,
    # Out (HBM; routed: VMEM)
    out: jax.Array,  # [size_m, size_n2]; routed: [num_tokens, size_n2]
    # Scratch memory
    lhs_ref: jax.Array,  # [size_m, size_k]
    out_ref: jax.Array,  # [size_m, size_n2]
    rhs1_ref: WeightsRef,  # [slots, size_k, 2 * hidden]
    rhs2_ref: WeightsRef,  # [slots, hidden, size_n2]
    metadata_ref: MetadataRef,
    weight_sems: jax.Array,  # DMA [4, slots]
    io_sems: jax.Array,  # DMA [2]
    *,
    cfgs1: GmmConfigs,
    cfgs2: GmmConfigs,
):
    """Entry point of gmm_v2_mlp: one loop over the gm tiles, each running
    both projections of its group's rows with the hidden rows in VMEM.

    The weights stream through a ring of manual DMAs, so a tile pays no
    pipeline step, and each tile waits for the second projection's weights
    only before using them, so the first tile's down projection weights land
    during its gate-up matmul.

    Routed (``route`` given, gmm_v2_mlp_routed): the grouped rows are
    gathered from the tokens in VMEM and the output rows are combined back
    into weighted token sums there, both as one-hot matmuls over the rows
    the groups own.
    """
    routed = route is not None
    sublane = cfgs1.dims.size_lhs_sublane
    hidden = cfgs1.out_size_n
    num_slots = rhs1_ref.weight.shape[0]

    def weight_copies(group_id, slot):
        return [
            pltpu.make_async_copy(
                src.at[group_id], dst.at[slot], weight_sems.at[i, slot]
            )
            for i, (src, dst) in enumerate(
                [
                    (rhs1_hbm.weight, rhs1_ref.weight),
                    (rhs1_hbm.scale, rhs1_ref.scale),
                    (rhs2_hbm.weight, rhs2_ref.weight),
                    (rhs2_hbm.scale, rhs2_ref.scale),
                ]
            )
        ]

    def start_copies(gm_id, carry):
        group_id = metadata_ref.gm_id_to_group_id[gm_id]
        for copy in weight_copies(group_id, gm_id % num_slots):
            copy.start()
        return carry

    # The first gm tile's group is the first group with rows: start its
    # weights before building the metadata. DMAs start from plain loops: a
    # start under pl.when inside a loop is predicated straight-line code that
    # does not overlap the compute.
    group_offset = group_offset_ref[0]

    def find_first_group(lhs_group_id, first):
        has_rows = lhs_group_sizes_ref[lhs_group_id] > 0
        is_first = jnp.logical_and(first < 0, has_rows)
        return jnp.where(is_first, lhs_group_id - group_offset, first)

    first_group = lax.fori_loop(
        group_offset,
        group_offset + cfgs1.dims.size_group,
        find_first_group,
        jnp.int32(-1),
    )

    def start_first_copies(_, carry):
        for copy in weight_copies(first_group, 0):
            copy.start()
        return carry

    lax.fori_loop(0, jnp.where(first_group >= 0, 1, 0), start_first_copies, 0)
    num_gm = fill_metadata(
        lhs_group_sizes_ref, group_offset_ref, metadata_ref, cfgs=cfgs1
    )

    # Only the slabs the gm tiles touch are copied in and out; their rows that
    # no group owns read as zeros.
    num_rows = jnp.where(num_gm > 0, metadata_ref.gm_id_to_m_offset[num_gm], 0)
    num_slabs = pl.cdiv(num_rows, sublane)
    lhs_slabs = lhs_ref.reshape(-1, sublane, lhs_ref.shape[-1])
    out_slabs = out_ref.reshape(-1, sublane, out_ref.shape[-1])

    def slab_copy(src, dst, slab, sem):
        rows = pl.ds(pl.multiple_of(slab * sublane, sublane), sublane)
        return pltpu.make_async_copy(src.at[rows], dst.at[rows], sem)

    def start_lhs_copy(slab, carry):
        slab_copy(lhs_in, lhs_ref, slab, io_sems.at[0]).start()
        return carry

    def wait_lhs_copy(slab, carry):
        slab_copy(lhs_in, lhs_ref, slab, io_sems.at[0]).wait()
        return carry

    def zero_slab(slab, carry):
        out_slabs[slab] = jnp.zeros(out_slabs.shape[1:], out_slabs.dtype)
        return carry

    if routed:
        # The dispatch and the combine run over the first `bucket` rows; the
        # rows past the groups' are zero, so stale VMEM cannot reach a token.
        buckets = _route_buckets(lhs_ref.shape[0], sublane)
        bucket_id = sum(
            (num_slabs * sublane > b).astype(jnp.int32) for b in buckets[:-1]
        )
        route_rows = _route_rows(route.groups[...], cfgs1.dims.size_group)
        route_weights = route.weights[...]

        # A non-finite token value would reach every row through the one-hot
        # matmul (0 * inf is NaN): it reads as zero.
        tokens = lhs_in[...].astype(jnp.float32)
        tokens = jnp.where(jnp.isfinite(tokens), tokens, 0.0).astype(lhs_ref.dtype)

        def dispatch(bucket: int):
            onehot = _route_matrix(route_rows, route_weights, bucket, weighted=False)
            # Exact: each row takes one token.
            lhs_ref[:bucket] = lax.dot_general(
                onehot.astype(lhs_ref.dtype),
                tokens,
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(lhs_ref.dtype)
            out_ref[:bucket] = jnp.zeros((bucket, out_ref.shape[-1]), out_ref.dtype)

        lax.switch(bucket_id, [functools.partial(dispatch, b) for b in buckets])
    else:
        lax.fori_loop(0, num_slabs, start_lhs_copy, 0)
        lax.fori_loop(0, num_slabs, zero_slab, 0)
        lax.fori_loop(0, num_slabs, wait_lhs_copy, 0)

    def run_gm_tile(gm_id, carry):
        slot = gm_id % num_slots
        # Prefetch the next tile's weights into the slot the previous one freed.
        lax.fori_loop(gm_id + 1, jnp.minimum(gm_id + 2, num_gm), start_copies, 0)
        group_id = metadata_ref.gm_id_to_group_id[gm_id]
        w1_copy, s1_copy, w2_copy, s2_copy = weight_copies(group_id, slot)
        w1_copy.wait()
        s1_copy.wait()

        m_start = metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
        slab_start = m_start // sublane
        m_start_local = m_start - slab_start * sublane
        m_end_local = m_end - slab_start * sublane
        rhs1 = jax.tree.map(lambda x: x.at[slot], rhs1_ref)
        rhs2 = jax.tree.map(lambda x: x.at[slot], rhs2_ref)
        # As kernel_main: bitcast packed carriers before splitting gate / up.
        if cfgs1.rhs_cfgs.should_unpack:
            weight = rhs1.weight.bitcast(cfgs1.rhs_cfgs.quant_dtype)
            rhs1 = dataclasses.replace(rhs1, weight=weight)
        if cfgs2.rhs_cfgs.should_unpack:
            weight = rhs2.weight.bitcast(cfgs2.rhs_cfgs.quant_dtype)
            rhs2 = dataclasses.replace(rhs2, weight=weight)
        rhs1 = FusedWeightsRef(
            gate=jax.tree.map(lambda x: x.at[..., :hidden], rhs1),
            up=jax.tree.map(lambda x: x.at[..., hidden:], rhs1),
        )

        def run(bucket_m: int):
            num_bucket_slabs = bucket_m // sublane
            lhs = lhs_slabs[pl.ds(slab_start, num_bucket_slabs)].reshape(
                bucket_m, lhs_slabs.shape[-1]
            )
            w1 = _dequantize_tile(rhs1.get_weight(), rhs1, cfgs1)
            hidden_rows = apply_act_fn(_matmul_tile(lhs, w1), cfgs1.fuse_act)
            # Rounded as gmm_v2 rounds the first projection's output.
            hidden_rows = hidden_rows.astype(cfgs1.out_dtype)
            w2_copy.wait()
            s2_copy.wait()
            w2 = _dequantize_tile(rhs2.get_weight(), rhs2, cfgs2)
            acc = _matmul_tile(hidden_rows, w2).astype(out_slabs.dtype)
            rows = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
            mask = jnp.logical_and(m_start_local <= rows, rows < m_end_local)
            out_rows = out_slabs.at[pl.ds(slab_start, num_bucket_slabs)]
            out_rows[...] = jnp.where(
                mask, acc, out_rows[...].reshape(acc.shape)
            ).reshape(out_rows.shape)

        bucket_base = cfgs1.tiles.bucket_base
        branches = [
            jax.named_scope(f"bm{bucket_base * (i + 1)}")(
                functools.partial(run, bucket_base * (i + 1))
            )
            for i in range(cfgs1.tiles.tile_m // bucket_base)
        ]
        lax.switch((m_end_local - 1) // bucket_base, branches)
        return carry

    lax.fori_loop(0, num_gm, run_gm_tile, 0)

    if routed:

        def combine(bucket: int):
            matrix = _route_matrix(route_rows, route_weights, bucket, weighted=True)
            out[...] = jnp.dot(
                matrix.astype(out_ref.dtype),
                out_ref[:bucket],
                preferred_element_type=jnp.float32,
            ).astype(out.dtype)

        lax.switch(bucket_id, [functools.partial(combine, b) for b in buckets])
        return

    def start_out_copy(slab, carry):
        slab_copy(out_ref, out, slab, io_sems.at[1]).start()
        return carry

    def wait_out_copy(slab, carry):
        slab_copy(out_ref, out, slab, io_sems.at[1]).wait()
        return carry

    lax.fori_loop(0, num_slabs, start_out_copy, 0)
    lax.fori_loop(0, num_slabs, wait_out_copy, 0)


def make_mlp_configs(
    lhs: jax.Array,
    rhs1: jax.Array,
    rhs2: jax.Array,
    group_sizes: jax.Array,
    rhs1_scale: jax.Array | None,
    rhs2_scale: jax.Array | None,
    *,
    fuse_act: str,
    max_group_size: int,
    rhs_quant_dtype: jnp.dtype | None = None,
    vmem_limit_bytes: int | None = None,
    num_tokens: int = 0,
) -> tuple[GmmConfigs, GmmConfigs] | None:
    """Configs of both projections for gmm_v2_mlp, or None when it cannot run
    them in one loop iteration per gm tile.

    It can when each projection is one weight tile per group that is
    dequantized before its matmul, and calculate_tiling gave both the
    group-sized tiles of a small max_group_size (decode). ``num_tokens``
    budgets gmm_v2_mlp_routed's token rows in VMEM as well.
    """
    if vmem_limit_bytes is None:
        vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
    # The rows as gmm_v2_mlp pads them to the sublane block.
    size_m, size_k = lhs.shape
    padded_size_m = align_to(size_m, _get_lhs_sublane_size(lhs.dtype, size_m))
    lhs = jax.ShapeDtypeStruct((padded_size_m, size_k), lhs.dtype)
    group_offset = jnp.zeros((1,), jnp.int32)
    common = dict(
        tile_info=calculate_tiling,
        vmem_limit_bytes=vmem_limit_bytes,
        out_dtype=lhs.dtype,
        acc_dtype=None,
        maybe_quantize_lhs=False,
        zero_initialize=False,
        rhs_quant_dtype=rhs_quant_dtype,
        max_group_size=max_group_size,
    )
    cfgs1 = make_gmm_configs(
        lhs,
        rhs1,
        rhs1_scale,
        None,
        group_sizes,
        group_offset,
        fuse_act=fuse_act,
        **common,
    )
    packing_factor = get_packing_factor(rhs2.dtype, rhs_quant_dtype)
    if rhs2.shape[1] * packing_factor != cfgs1.out_size_n:
        return None
    hidden = jax.ShapeDtypeStruct((lhs.shape[0], cfgs1.out_size_n), lhs.dtype)
    cfgs2 = make_gmm_configs(
        hidden, rhs2, rhs2_scale, None, group_sizes, group_offset, **common
    )

    def one_tile_dequantized(cfgs: GmmConfigs) -> bool:
        rhs = cfgs.rhs_cfgs
        return (
            cfgs.tiles.tile_k == cfgs.dims.size_k
            and cfgs.tiles.tile_n == cfgs.out_size_n
            and cfgs.tiles.bucket_base == cfgs.dims.size_lhs_sublane
            and rhs.should_dequantize_before_matmul
            and not (rhs.has_compact_scale or rhs.has_global_scale)
        )

    if not (
        one_tile_dequantized(cfgs1)
        and one_tile_dequantized(cfgs2)
        and cfgs1.tiles
        == dataclasses.replace(
            cfgs2.tiles, tile_k=cfgs1.tiles.tile_k, tile_n=cfgs1.tiles.tile_n
        )
    ):
        return None

    if _mlp_vmem_bytes(cfgs1, cfgs2, num_tokens) > 0.9 * vmem_limit_bytes:
        return None
    return cfgs1, cfgs2


def _mlp_vmem_bytes(cfgs1: GmmConfigs, cfgs2: GmmConfigs, num_tokens: int) -> int:
    """VMEM gmm_v2_mlp keeps resident at once: both projections' weight slots
    with FP32 scales, the dequantized tiles and FP32 results, and all lhs and
    out rows (with gmm_v2_mlp_routed's token rows, FP32 tokens and route
    matrices). Mosaic's other temporaries (the interleaved gate/up tile,
    broadcast scales) take a 10% margin on top."""
    tile_m = cfgs1.tiles.tile_m
    act_bytes = jnp.dtype(cfgs1.lhs_cfgs.dtype).itemsize
    size_m = cfgs1.dims.size_m

    def rhs_bytes(cfgs: GmmConfigs) -> int:
        rhs_bits = jax.dtypes.itemsize_bits(cast(jnp.dtype, cfgs.rhs_cfgs.quant_dtype))
        k, n = cfgs.dims.size_k, cfgs.dims.size_n
        weight = _MLP_WEIGHT_SLOTS * k * n * rhs_bits // 8
        scale = _MLP_WEIGHT_SLOTS * cfgs.num_quant_blocks_per_tile_k * n * 4
        return weight + scale + k * n * act_bytes + tile_m * n * 4

    io_bytes = (
        (size_m + num_tokens) * (cfgs1.dims.size_k + cfgs2.dims.size_n) * act_bytes
    )
    if num_tokens:
        # A few FP32 route matrices over all rows are live while one is built.
        io_bytes += num_tokens * (cfgs1.dims.size_k + 4 * size_m) * 4
    return rhs_bytes(cfgs1) + rhs_bytes(cfgs2) + io_bytes


@jax.jit(
    static_argnames=[
        "fuse_act",
        "max_group_size",
        "rhs_quant_dtype",
        "vmem_limit_bytes",
    ]
)
def gmm_v2_mlp(
    lhs: jax.Array,  # [size_m, size_k]
    rhs1: jax.Array,  # [size_group, size_k, 2 * hidden]
    rhs2: jax.Array,  # [size_group, hidden, size_n2]
    group_sizes: jax.Array,  # int32[size_group]
    rhs1_scale: jax.Array | None = None,
    rhs2_scale: jax.Array | None = None,
    *,
    fuse_act: str,
    max_group_size: int,
    rhs_quant_dtype: jnp.dtype | None = None,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
    """gmm_v2(act(gmm_v2(lhs, rhs1)), rhs2) for small groups, in one kernel.

    One kernel loop runs each gm tile through both projections, so a decode
    group costs one loop iteration and the call one kernel instead of two.
    Results equal the two gmm_v2 calls' up to the f32 summation order of the
    compiled matmuls (same block products, roundings and masking). Only for
    the configs make_mlp_configs accepts.
    """
    if vmem_limit_bytes is None:
        vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
    # As in gmm_v2: pad the rows to the sublane block; no group owns them.
    size_m = lhs.shape[0]
    padded_size_m = align_to(size_m, _get_lhs_sublane_size(lhs.dtype, size_m))
    if padded_size_m != size_m:
        lhs = jnp.pad(lhs, ((0, padded_size_m - size_m), (0, 0)))
    configs = make_mlp_configs(
        lhs,
        rhs1,
        rhs2,
        group_sizes,
        rhs1_scale,
        rhs2_scale,
        fuse_act=fuse_act,
        max_group_size=max_group_size,
        rhs_quant_dtype=rhs_quant_dtype,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    if configs is None:
        raise ValueError(
            "gmm_v2_mlp: these shapes need two gmm_v2 calls (make_mlp_configs)"
        )
    return _mlp_call(
        lhs,
        rhs1,
        rhs2,
        group_sizes,
        rhs1_scale,
        rhs2_scale,
        None,
        configs,
        vmem_limit_bytes=vmem_limit_bytes,
    )[:size_m]


def make_mlp_routed_configs(
    tokens: jax.Array,
    topk: int,
    rhs1: jax.Array,
    rhs2: jax.Array,
    rhs1_scale: jax.Array | None,
    rhs2_scale: jax.Array | None,
    *,
    fuse_act: str,
    max_group_size: int,
    rhs_quant_dtype: jnp.dtype | None = None,
    vmem_limit_bytes: int | None = None,
) -> tuple[GmmConfigs, GmmConfigs] | None:
    """make_mlp_configs for gmm_v2_mlp_routed's grouped rows (num_tokens *
    topk of them) with its token rows in VMEM, or None when it cannot run."""
    num_tokens, size_k = tokens.shape
    sublane = _get_lhs_sublane_size(tokens.dtype, num_tokens)
    if align_to(num_tokens, sublane) > _ROUTED_MAX_TOKENS:
        return None
    return make_mlp_configs(
        jax.ShapeDtypeStruct((num_tokens * topk, size_k), tokens.dtype),
        rhs1,
        rhs2,
        jax.ShapeDtypeStruct((rhs1.shape[0],), jnp.int32),
        rhs1_scale,
        rhs2_scale,
        fuse_act=fuse_act,
        max_group_size=max_group_size,
        rhs_quant_dtype=rhs_quant_dtype,
        vmem_limit_bytes=vmem_limit_bytes,
        num_tokens=align_to(num_tokens, sublane),
    )


@jax.jit(
    static_argnames=[
        "fuse_act",
        "max_group_size",
        "rhs_quant_dtype",
        "vmem_limit_bytes",
    ]
)
def gmm_v2_mlp_routed(
    tokens: jax.Array,  # [num_tokens, size_k]
    route_groups: jax.Array,  # int32[num_tokens, topk]
    route_weights: jax.Array,  # [num_tokens, topk]
    rhs1: jax.Array,  # [size_group, size_k, 2 * hidden]
    rhs2: jax.Array,  # [size_group, hidden, size_n2]
    rhs1_scale: jax.Array | None = None,
    rhs2_scale: jax.Array | None = None,
    *,
    fuse_act: str,
    max_group_size: int,
    rhs_quant_dtype: jnp.dtype | None = None,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
    """The routed expert MLP of each token, weighted and summed, in one
    kernel: gmm_v2_mlp over the routes grouped by expert, with the rows
    gathered from and combined back into the tokens in VMEM.

    Token t's k-th route goes to group ``route_groups[t, k]`` (-1: dropped;
    a token routes to a group at most once). With ``lhs`` the tokens of the
    routes in their stable sort by group and ``y = gmm_v2_mlp(lhs, ...)``,
    returns ``out[t] = sum_k route_weights[t, k] * y[row of route (t, k)]``
    as a one-hot matmul with an FP32 accumulator rounded to the tokens'
    dtype: the one-hot combine's products, equal to it up to the f32
    summation order of the compiled matmuls. ``route_weights`` take the dtype
    of the output rows, and non-finite token values read as zero. Only for
    the shapes make_mlp_routed_configs accepts.
    """
    if vmem_limit_bytes is None:
        vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
    num_tokens, topk = route_groups.shape
    configs = make_mlp_routed_configs(
        tokens,
        topk,
        rhs1,
        rhs2,
        rhs1_scale,
        rhs2_scale,
        fuse_act=fuse_act,
        max_group_size=max_group_size,
        rhs_quant_dtype=rhs_quant_dtype,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    if configs is None:
        raise ValueError(
            "gmm_v2_mlp_routed: these shapes need two gmm_v2 calls (make_mlp_configs)"
        )
    route_groups = route_groups.astype(jnp.int32)
    group_sizes = jnp.sum(
        route_groups[..., None] == jnp.arange(rhs1.shape[0], dtype=jnp.int32),
        axis=(0, 1),
        dtype=jnp.int32,
    )
    # Padding tokens route nowhere (-1) and take no weight.
    pad = align_to(num_tokens, _get_lhs_sublane_size(tokens.dtype, num_tokens))
    pad -= num_tokens
    tokens = jnp.pad(tokens, ((0, pad), (0, 0)))
    route_groups = jnp.pad(route_groups, ((0, pad), (0, 0)), constant_values=-1)
    route_weights = jnp.pad(route_weights.astype(tokens.dtype), ((0, pad), (0, 0)))
    route = RouteRefs(groups=route_groups, weights=route_weights)
    return _mlp_call(
        tokens,
        rhs1,
        rhs2,
        group_sizes,
        rhs1_scale,
        rhs2_scale,
        route,
        configs,
        vmem_limit_bytes=vmem_limit_bytes,
    )[:num_tokens]


def _mlp_call(
    lhs: jax.Array,  # [size_m, size_k]; routed: the tokens
    rhs1: jax.Array,
    rhs2: jax.Array,
    group_sizes: jax.Array,
    rhs1_scale: jax.Array | None,
    rhs2_scale: jax.Array | None,
    route: RouteRefs | None,
    configs: tuple[GmmConfigs, GmmConfigs],
    *,
    vmem_limit_bytes: int,
) -> jax.Array:
    cfgs1, cfgs2 = configs
    dims = cfgs1.dims

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    weights_spec = WeightsRef(weight=hbm, scale=hbm, bias=None)
    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, cfgs1.tiles.tile_m) - 1
    size_n2 = cfgs2.out_size_n
    rhs1_scale = _f32_or_none(rhs1_scale)
    rhs2_scale = _f32_or_none(rhs2_scale)

    def weight_slots(weight: jax.Array, scale: jax.Array) -> WeightsRef:
        return WeightsRef(
            weight=pltpu.VMEM((_MLP_WEIGHT_SLOTS, *weight.shape[1:]), weight.dtype),
            scale=pltpu.VMEM((_MLP_WEIGHT_SLOTS, *scale.shape[1:]), scale.dtype),
            bias=None,
        )

    if route is None:
        out_rows, lhs_spec, out_spec, route_specs = dims.size_m, hbm, hbm, None
    else:
        # The token-side operands and the output are small: in VMEM, where
        # the ops around the MoE keep them.
        vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
        out_rows, lhs_spec, out_spec = lhs.shape[0], vmem, vmem
        route_specs = jax.tree.map(lambda _: vmem, route)
        # XLA keeps the kernel's operands and output in VMEM, where the ops
        # around the MoE layer have them, only when the kernel leaves it room
        # (tpu7x compiles of a decode MoE layer, hidden 2304 and up to 32
        # tokens: 16 MiB did, 10 MiB did not). The operands take num_tokens
        # rows, a few MiB at most under _ROUTED_MAX_TOKENS.
        needed = align_to(
            int(_mlp_vmem_bytes(cfgs1, cfgs2, lhs.shape[0]) / 0.9), 1 << 20
        )
        room = pltpu.get_tpu_info().vmem_capacity_bytes - _ROUTED_XLA_VMEM_ROOM
        vmem_limit_bytes = min(vmem_limit_bytes, max(needed, room))

    return pl.pallas_call(
        functools.partial(kernel_mlp, cfgs1=cfgs1, cfgs2=cfgs2),
        out_shape=jax.ShapeDtypeStruct((out_rows, size_n2), lhs.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[lhs_spec, weights_spec, weights_spec, route_specs],
            out_specs=out_spec,
            scratch_shapes=[
                pltpu.VMEM((dims.size_m, dims.size_k), lhs.dtype),
                pltpu.VMEM((dims.size_m, size_n2), lhs.dtype),
                weight_slots(rhs1, rhs1_scale),
                weight_slots(rhs2, rhs2_scale),
                MetadataRef(
                    gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
                    gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
                ),
                pltpu.SemaphoreType.DMA((4, _MLP_WEIGHT_SLOTS)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=f"{get_scope_name(cfgs1)}-mlp-n_{size_n2}"
        + ("" if route is None else "-routed"),
        cost_estimate=_sum_cost_estimates(cfgs1, cfgs2),
        metadata=get_metadata(cfgs1),
    )(
        group_sizes,
        jnp.zeros((1,), jnp.int32),
        lhs,
        WeightsRef(weight=rhs1, scale=rhs1_scale, bias=None),
        WeightsRef(weight=rhs2, scale=rhs2_scale, bias=None),
        route,
    )


def _sum_cost_estimates(*cfgs: GmmConfigs) -> pl.CostEstimate:
    estimates = [get_cost_estimate(c) for c in cfgs]
    return pl.CostEstimate(
        flops=sum(e.flops for e in estimates),
        bytes_accessed=sum(e.bytes_accessed for e in estimates),
        transcendentals=sum(e.transcendentals for e in estimates),
    )


def _f32_or_none(scale: jax.Array | None) -> jax.Array | None:
    return None if scale is None else scale.astype(jnp.float32)
