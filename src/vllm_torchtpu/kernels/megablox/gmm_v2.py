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
    weight_lookahead: bool = False  # see generate_block_specs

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

    weight_pipeline_mode = pl.Buffered(buffer_count=3)
    if cfgs.weight_lookahead:
        # Two weight buffers with lookahead: while a grid step computes on one,
        # the other loads the next weight block that differs from it. With K in
        # one tile, that is the next group's weights, however many grid steps
        # the current group spans; with K split, the block changes every step,
        # so this is plain double buffering.
        weight_pipeline_mode = pl.Buffered(buffer_count=2, use_lookahead=True)
    rhs_weight_spec = pl.BlockSpec(
        (None, cfgs.tiles.tile_k, cfgs.tiles.tile_n),
        index_map.rhs_weight_index_map,
        pipeline_mode=weight_pipeline_mode,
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


def unquantized_tile_matmul(
    tiled_lhs: jax.Array,
    tiled_rhs: jax.Array,
    tiled_rhs_ref: RhsRef,
    *,
    rhs_qbs: int,
    scale_after_matmul: bool,
    acc_dtype: jnp.dtype,
) -> list[jax.Array]:
    """Matmul of an unquantized lhs tile, one accumulator per MXU column block.

    ``tiled_lhs`` is [bucket_m, tile_k]. Each [bucket_m, mxu_column_size] block
    sums the f32 products of its rhs_qbs-row k blocks in acc_dtype; with
    scale_after_matmul, each k block's product is first multiplied by its rhs
    scale.
    """
    bucket_m, tile_k = tiled_lhs.shape
    mxu_size = pltpu.get_tpu_info().mxu_column_size
    rhs_tile_n = tiled_rhs.shape[1]
    acc_list = []
    for start_n in range(0, rhs_tile_n, mxu_size):
        end_n = min(rhs_tile_n, start_n + mxu_size)
        col_size = end_n - start_n

        acc_n = jnp.zeros((bucket_m, col_size), dtype=acc_dtype)
        for start_k in range(0, tile_k, rhs_qbs):
            end_k = min(tile_k, start_k + rhs_qbs)

            block_acc = jnp.matmul(
                tiled_lhs[:, start_k:end_k],
                tiled_rhs[start_k:end_k, start_n:end_n],
                preferred_element_type=jnp.float32,
            ).astype(acc_dtype)

            if scale_after_matmul:
                b_id = start_k // rhs_qbs
                rhs_scale_replicated = tiled_rhs_ref.get_scale(replicate_size=bucket_m)[
                    b_id, :, start_n : start_n + col_size
                ]
                block_acc *= rhs_scale_replicated.astype(acc_dtype)

            acc_n += block_acc
        acc_list.append(acc_n)
    return acc_list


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
            tiled_rhs_scale = tiled_rhs_ref.get_scale(replicate_size=rhs_qbs).astype(
                cfgs.lhs_cfgs.dtype
            )
            num_blocks = cfgs.num_quant_blocks_per_tile_k
            tiled_rhs_dequant = tiled_rhs.astype(cfgs.lhs_cfgs.dtype).reshape(
                num_blocks, rhs_qbs, rhs_tile_n
            )
            tiled_rhs_dequant = tiled_rhs_dequant * tiled_rhs_scale
            tiled_rhs = tiled_rhs_dequant.reshape(cfgs.tiles.tile_k, rhs_tile_n)
            rhs_qbs = cfgs.tiles.tile_k

        valid_k = cfgs.dims.size_k % cfgs.tiles.tile_k
        if is_last_k_step and valid_k != 0:
            mask_rhs = lax.broadcasted_iota(jnp.int32, tiled_rhs.shape, 0) < valid_k
            tiled_rhs = jnp.where(mask_rhs, tiled_rhs, 0)

        # Step 2: Matmul.
        acc_list = []
        if not cfgs.lhs_cfgs.should_quantize:
            # Unquantized matmul path.
            acc_list = unquantized_tile_matmul(
                tiled_lhs,
                tiled_rhs,
                tiled_rhs_ref,
                rhs_qbs=rhs_qbs,
                scale_after_matmul=cfgs.rhs_cfgs.should_dequantize_after_matmul,
                acc_dtype=acc_ref.dtype,
            )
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

            # Mask out rows that does not belong to the current group.
            iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
            mask = jnp.logical_and(m_start_local <= iota, iota < m_end_local)
            acc_masked = jnp.where(mask, acc, 0)

            # Write the final output to the output ref.
            tiled_out_2d_ref = tiled_out_ref.reshape(-1, cfgs.tiles.tile_n)
            tiled_out_2d_ref[:acc_m] = acc_masked.astype(tiled_out_ref.dtype)

            # If this is the first tile for grid[n_id, :, :], we initialize the
            # partial out to zeros. Otherwise, partial out from last tile of
            # grid[n_id-1, :, :] can be used and cause numeric issues.
            partial_out_zeros = jnp.zeros_like(partial_out_ref)

            # Accumulate the partial output from the previous step.
            tiled_out_ref[0] += jnp.where(
                gm_id == 0, partial_out_zeros, partial_out_ref[...]
            )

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
            last_row = m_end_local // cfgs.dims.size_lhs_sublane
            partial_out_ref[...] = jnp.where(
                m_end_local % cfgs.dims.size_lhs_sublane == 0,
                partial_out_zeros,
                tiled_out_ref[last_row],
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
    bucket_idx = m_end_local // cfgs.tiles.bucket_base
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

        # 2. RHS tile (triple-buffered, includes scale and bias if present).
        # With weight_lookahead the kernel keeps two weight buffers; the budget
        # still counts three, so both modes pick the same tiles.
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
    bucket_base = tile_m
    for _ in range(1, max_num_buckets):
        new_tile_m = tile_m + bucket_base
        if new_tile_m > dims.size_m:
            break
        if _gmm_vmem_estimate(new_tile_m, tile_n, tile_k) > vmem_limit_bytes:
            break
        tile_m = new_tile_m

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
    weight_lookahead: bool = False,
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
        weight_lookahead=weight_lookahead,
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


# gmm_v2's VMEM limit when the caller passes none, as a fraction of capacity.
DEFAULT_VMEM_LIMIT_FRACTION = 0.9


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
        "weight_lookahead",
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
    weight_lookahead: bool = False,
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
        weight_lookahead: Keep two weight buffers instead of three, the free
            one loading the next weight block that differs from the current
            one (with K in one tile, the next group's weights). Same results.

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
        vmem_limit_bytes = int(
            pltpu.get_tpu_info().vmem_capacity_bytes * DEFAULT_VMEM_LIMIT_FRACTION
        )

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
        weight_lookahead=weight_lookahead,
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


# Gate/up and down projections of a MoE layer in one kernel.
#
# Each expert's weights stream through VMEM slots by explicit DMAs: the gate/up
# weights in `num_parts` column parts, then the down weights in `down_parts`
# column parts. A slot is refilled with the next expert's weights as soon as the
# matmul that reads it finishes, so every copy overlaps the other parts'
# matmuls and no expert waits on its own weights after the first. The
# activation stays in VMEM. Every row gets the arithmetic of `gmm_v2` gate/up
# (fused activation) followed by `gmm_v2` down: same MXU-wide column blocks,
# same block-scale multiplies and the same f32 accumulation order, and the
# activation rows are rounded the way the gate/up kernel stores them.
#
# TODO: move models/qwen4_exp's model-owned gmm_mlp_v2 (nonep_moe) onto this
# kernel once it covers what that copy uses: quantized activations, two experts
# per visit, packed lhs rows and in-place output rows.


# Row buckets of gmm_v2_mlp below the row tile (the tile is always the last).
DEFAULT_MLP_BUCKETS = (32, 64)
# Rows per gm tile of gmm_v2_mlp: tiles past it run as more tiles of the same
# expert, which reuse the expert's weights in VMEM; larger tiles add matmul code
# for every bucket and outgrow the kernel's instruction memory.
DEFAULT_MLP_TILE_ROWS = 64
# Weight dtypes gmm_v2_mlp takes: the ones its tests run against gmm_v2.
MLP_WEIGHT_DTYPES = tuple(
    jnp.dtype(d) for d in (jnp.float4_e2m1fn, jnp.float8_e4m3fn, jnp.int8)
)
# gmm_v2_mlp's and gmm_v2_mlp_scatter's VMEM limit when the caller passes none,
# as a fraction of capacity. Above gmm_v2's default: the slots hold one
# expert's whole gate/up and down weights next to the row tiles and the matmul
# temporaries.
MLP_VMEM_LIMIT_FRACTION = 0.96


@dataclasses.dataclass(frozen=True)
class MlpConfigs:
    up: GmmConfigs  # gate/up projection with the fused activation
    down: GmmConfigs  # down projection
    num_parts: int  # column parts of the gate/up weights per expert
    down_parts: int  # column parts of the down weights per expert
    bucket_ms: tuple[int, ...]  # row buckets of the matmuls, ascending, last = tile_m
    tile_m: int  # rows per gm tile of this kernel (gate/up kernel: up.tiles.tile_m)

    @property
    def size_inter(self) -> int:
        return self.up.out_size_n

    @property
    def part_size(self) -> int:
        return self.size_inter // self.num_parts

    @property
    def down_part_size(self) -> int:
        return self.down.dims.size_n // self.down_parts


def mlp_vmem_bytes(cfgs: MlpConfigs) -> int:
    """VMEM the fused kernel holds: one expert's gate/up and down weights and
    scales, the double-buffered lhs and output row tiles, the activation tile,
    the previous tile's last output rows, and the f32 accumulators of its
    largest row bucket. Scales count as `calculate_tiling` counts them; other
    matmul temporaries are not counted."""
    up, down = cfgs.up, cfgs.down
    tile_m, sub = cfgs.tile_m, up.dims.size_lhs_sublane
    size_k, size_inter, size_n = up.dims.size_k, cfgs.size_inter, down.dims.size_n

    def nbytes(count: int, dtype) -> int:
        return count * jax.dtypes.itemsize_bits(dtype) // 8

    weights = nbytes(size_k * 2 * size_inter, up.rhs_cfgs.dtype) + nbytes(
        size_inter * size_n, down.rhs_cfgs.dtype
    )
    scales = 4 * (
        up.num_quant_blocks_per_tile_k * 2 * size_inter
        + down.num_quant_blocks_per_tile_k * size_n
    )
    rows = (
        2 * nbytes(tile_m * size_k, up.lhs_cfgs.dtype)
        + 2 * nbytes(tile_m * size_n, down.out_dtype)
        + nbytes(tile_m * size_inter, up.out_dtype)
        + nbytes(sub * size_n, down.out_dtype)
    )
    accumulators = 4 * tile_m * (2 * cfgs.part_size + cfgs.down_part_size)
    return weights + scales + rows + accumulators


def _mlp_argument_reason(
    w1_scale: jax.Array | None, w2_scale: jax.Array | None, fuse_act: str | None
) -> str | None:
    """The refusals that follow from the arguments alone, without TPU info."""
    if fuse_act is None:
        return "no fused activation"
    for name, scale in (("w1_scale", w1_scale), ("w2_scale", w2_scale)):
        if scale is None:
            return f"{name} is None"
        if scale.ndim == 3 and scale.dtype == jnp.uint8:
            return f"{name} holds compact E4M3 block scales"
        if scale.ndim != 4:
            return f"{name} has shape {scale.shape}, not [size_group, num_blocks, 1, n]"
    return None


def make_mlp_configs(
    lhs: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    *,
    fuse_act: str | None,
    num_parts: int,
    down_parts: int,
    buckets: tuple[int, ...] | None = None,
    tile_rows: int | None = None,
    maybe_quantize_lhs: bool = False,
    rhs_quant_dtype: jnp.dtype | None = None,
    vmem_limit_bytes: int | None = None,
) -> MlpConfigs | str:
    """Configs of the fused gate/up + down kernel, or why it does not apply.

    The two projections keep the tiles `gmm_v2` picks for them; the fused
    kernel's row tile is at most either projection's. It requires a fused
    activation, one k and one n tile for each projection, FP32 scales of shape
    [size_group, num_blocks, 1, n] applied after the matmul (blocks of at least
    the MXU column size), unquantized activations, unpacked weights of a dtype
    in MLP_WEIGHT_DTYPES, a w2 that takes every gate/up output column, and
    `mlp_vmem_bytes` within ``vmem_limit_bytes`` (default: MLP_VMEM_LIMIT_FRACTION
    of VMEM). It takes no bias and no global scale.
    """

    reason = _mlp_argument_reason(w1_scale, w2_scale, fuse_act)
    if reason is not None:
        return reason

    # Tiles as gmm_v2 picks them with its default VMEM limit. Its tile budget
    # counts three buffers of each projection's weight tile, so with one weight
    # tile per projection, the one copy of both projections' weights this
    # kernel holds stays within two thirds of that limit.
    tiling_limit_bytes = int(
        pltpu.get_tpu_info().vmem_capacity_bytes * DEFAULT_VMEM_LIMIT_FRACTION
    )
    up = make_gmm_configs(
        lhs,
        w1,
        w1_scale,
        None,
        group_sizes,
        group_offset,
        tile_info=calculate_tiling,
        vmem_limit_bytes=tiling_limit_bytes,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=maybe_quantize_lhs,
        zero_initialize=False,
        fuse_act=fuse_act,
        rhs_quant_dtype=rhs_quant_dtype,
    )
    w2_size_k = w2.shape[1] * get_packing_factor(w2.dtype, rhs_quant_dtype)
    if w2_size_k != up.out_size_n:
        return (
            f"w2 size_k={w2_size_k} differs from the gate/up output "
            f"size {up.out_size_n}"
        )
    inter = jax.ShapeDtypeStruct((lhs.shape[0], up.out_size_n), up.out_dtype)
    down = make_gmm_configs(
        inter,
        w2,
        w2_scale,
        None,
        group_sizes,
        group_offset,
        tile_info=calculate_tiling,
        vmem_limit_bytes=tiling_limit_bytes,
        out_dtype=lhs.dtype,
        acc_dtype=None,
        maybe_quantize_lhs=maybe_quantize_lhs,
        zero_initialize=False,
        fuse_act=None,
        rhs_quant_dtype=rhs_quant_dtype,
    )
    if tile_rows is None:
        tile_rows = DEFAULT_MLP_TILE_ROWS
    # Each projection's tiling fits its row tile in VMEM; this kernel holds
    # the row tiles of both.
    tile_m = min(tile_rows, up.tiles.tile_m, down.tiles.tile_m)
    if buckets is None:
        # Decode steps route a few rows to each expert: most tiles fit 32 rows,
        # larger batches or skewed routing 64.
        buckets = DEFAULT_MLP_BUCKETS
    # Buckets of the row tile or larger collapse into the tile.
    buckets = tuple(sorted({b for b in buckets if b < tile_m})) + (tile_m,)
    cfgs = MlpConfigs(
        up=up,
        down=down,
        num_parts=num_parts,
        down_parts=down_parts,
        bucket_ms=tuple(buckets),
        tile_m=tile_m,
    )
    num_lanes = pltpu.get_tpu_info().num_lanes
    mxu_size = pltpu.get_tpu_info().mxu_column_size
    for name, c in (("gate/up", up), ("down", down)):
        if c.rhs_cfgs.should_unpack:
            quant_dtype = jnp.dtype(c.rhs_cfgs.quant_dtype)
            return f"{name} weights pack {quant_dtype} in {c.rhs_cfgs.dtype}"
        if c.rhs_cfgs.dtype not in MLP_WEIGHT_DTYPES:
            dtypes = ", ".join(map(str, MLP_WEIGHT_DTYPES))
            return f"{name} weight dtype {c.rhs_cfgs.dtype} is not one of {dtypes}"
        if not c.rhs_cfgs.should_dequantize_after_matmul:
            return (
                f"{name} quant block size {c.rhs_cfgs.quant_block_size} is below "
                f"the MXU column size {mxu_size}"
            )
        if c.lhs_cfgs.should_quantize:
            return f"{name} activations quantize to {c.lhs_cfgs.quant_dtype}"
        if c.tiles.tile_k != c.dims.size_k:
            return f"{name} tile_k={c.tiles.tile_k} splits size_k={c.dims.size_k}"
        if c.tiles.tile_n * (2 if c.fuse_act else 1) != c.dims.size_n:
            return f"{name} tile_n={c.tiles.tile_n} splits size_n={c.dims.size_n}"
    if up.out_size_n % num_parts:
        return f"intermediate size {up.out_size_n} splits unevenly in {num_parts}"
    if down.dims.size_n % down_parts:
        return f"output size {down.dims.size_n} splits unevenly in {down_parts}"
    # Each part holds whole MXU-wide column blocks (interleaved gate/up).
    if (2 * cfgs.part_size) % mxu_size or cfgs.part_size % num_lanes:
        return (
            f"gate/up part of {cfgs.part_size} columns holds partial "
            f"{mxu_size}-wide interleaved blocks or {num_lanes}-lane tiles"
        )
    if cfgs.down_part_size % mxu_size:
        return (
            f"down part of {cfgs.down_part_size} columns is not a multiple of "
            f"the MXU column size {mxu_size}"
        )
    sub = up.dims.size_lhs_sublane
    for b in buckets:
        if b <= 0 or b % sub:
            return f"row bucket {b} is not a positive multiple of {sub} rows"
    if up.tiles.tile_m % tile_m:
        return (
            f"row tile {tile_m} does not divide the gate/up row tile {up.tiles.tile_m}"
        )
    if vmem_limit_bytes is None:
        vmem_limit_bytes = int(
            pltpu.get_tpu_info().vmem_capacity_bytes * MLP_VMEM_LIMIT_FRACTION
        )
    vmem_bytes = mlp_vmem_bytes(cfgs)
    if vmem_bytes > vmem_limit_bytes:
        return (
            f"the kernel holds {vmem_bytes} bytes in VMEM, over the limit of "
            f"{vmem_limit_bytes}"
        )
    return cfgs


def mlp_kernel_main(
    # Scalar prefetch
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    # In
    lhs_ref: jax.Array,  # [size_m, size_k]
    w1_ref: jax.Array,  # [size_group, size_k, 2 * size_inter]
    s1_ref: jax.Array,  # [size_group, num_blocks, 1, 2 * size_inter]
    w2_ref: jax.Array,  # [size_group, size_inter, size_n]
    s2_ref: jax.Array,  # [size_group, num_blocks, 1, size_n]
    # Out
    out_ref: jax.Array,  # [size_m, size_n]
    # Scratch memory
    w1_gate_slots: jax.Array,  # [num_parts, size_k, part_size]
    w1_up_slots: jax.Array,  # [num_parts, size_k, part_size]
    s1_gate_slots: jax.Array,  # [num_parts, num_blocks, 1, part_size]
    s1_up_slots: jax.Array,  # [num_parts, num_blocks, 1, part_size]
    w2_slots: jax.Array,  # [down_parts, size_inter, down_part_size]
    s2_slots: jax.Array,  # [down_parts, num_blocks, 1, down_part_size]
    inter_ref: jax.Array,  # [tile_m // size_lhs_sublane, size_lhs_sublane, size_inter]
    partial_out_ref: jax.Array,  # [size_lhs_sublane, size_n]
    metadata_ref: MetadataRef,
    group_start_ref: jax.Array,  # SMEM int32[1]: first row of the current group
    sems: jax.Array,  # DMA[num_parts + down_parts]
    *,
    cfgs: MlpConfigs,
):
    """Entry point of the fused gate/up + down kernel (see MlpConfigs)."""
    _mlp_kernel(
        lhs_group_sizes_ref,
        group_offset_ref,
        lhs_ref,
        w1_ref,
        s1_ref,
        w2_ref,
        s2_ref,
        w1_gate_slots,
        w1_up_slots,
        s1_gate_slots,
        s1_up_slots,
        w2_slots,
        s2_slots,
        inter_ref,
        metadata_ref,
        group_start_ref,
        sems,
        cfgs=cfgs,
        out_ref=out_ref,
        partial_out_ref=partial_out_ref,
        scatter=None,
    )


@dataclasses.dataclass(frozen=True)
class ExtraRowRefs:
    """Refs of the rows `gmm_v2_mlp_scatter` sends once at entry (its `extra`)."""

    rows: jax.Array  # HBM [num_extra, row_sublanes, L]
    member: jax.Array  # SMEM int32[num_extra]
    row: jax.Array  # SMEM int32[num_extra]
    expected: jax.Array  # SMEM int32[2]: landing here, to send
    recv: jax.Array  # HBM [num_extra_recv, row_sublanes, L]
    sems: jax.Array  # DMA[3]: send, local, receive
    counts: jax.Array  # SMEM int32[2]: remote, local sent


@dataclasses.dataclass(frozen=True)
class OwnerTailRefs:
    """Refs of `gmm_v2_mlp_scatter`'s owner tail (its `tail`)."""

    tp_rank: jax.Array  # SMEM int32[K, blk]: per owner-order route position
    dp_pos: jax.Array  # SMEM int32[K, blk]
    sent: jax.Array  # SMEM int32[K, blk]
    weight: jax.Array  # SMEM float32[K, blk]
    fits: jax.Array  # SMEM int32[1]: 0 = the step sends nothing
    out: jax.Array  # HBM [tp * blk, row_sublanes, L]: every TP rank's sums
    sems: jax.Array  # DMA[7]: loads x2, stores x2, pushes x2, forwards
    recv_sems: jax.Array  # DMA[1 + chunks]: peer rows, partner chunks
    tp_size: int
    chunk: int  # tokens summed per stage slot


@dataclasses.dataclass(frozen=True)
class ScatterRefs:
    """Refs of `gmm_v2_mlp_scatter`'s row sends (see there)."""

    dest_member: jax.Array  # SMEM int32[size_m]
    dest_row: jax.Array  # SMEM int32[size_m]
    me: jax.Array  # SMEM int32[1]
    expected: jax.Array  # SMEM int32[1]
    recv: jax.Array  # HBM [num_recv_rows, row_sublanes, size_n / row_sublanes]
    stage: jax.Array  # VMEM [2, stage_rows, row_sublanes, size_n / row_sublanes]
    send_sems: jax.Array  # DMA[2]
    local_sems: jax.Array  # DMA[2]
    recv_sem: jax.Array  # DMA[1]
    in_flight: jax.Array  # SMEM int32[4]: rows in flight (remote x2, local x2)
    axis: str | tuple[str, ...]
    num_members: int | tuple[int, ...]
    extra: ExtraRowRefs | None = None
    tail: OwnerTailRefs | None = None


def _axes(axis, num_members):
    if isinstance(axis, str):
        return (axis,), (num_members,)
    return tuple(axis), tuple(num_members)


def member_device(index, axis, num_members) -> dict:
    """Mesh coordinates of member `index`, members numbered row-major over the
    given axes (other mesh axes keep the caller's coordinate)."""
    axes, sizes = _axes(axis, num_members)
    coords = {}
    for a, n in zip(reversed(axes[1:]), reversed(sizes[1:])):
        coords[a] = lax.rem(index, n)
        index = index // n
    coords[axes[0]] = index
    return coords


def _signal_all(sem, axis, num_members) -> None:
    axes, sizes = _axes(axis, num_members)
    total = 1
    for n in sizes:
        total *= n
    for i in range(total):
        coords, rest = {}, i
        for a, n in zip(reversed(axes), reversed(sizes)):
            coords[a] = rest % n
            rest //= n
        pl.semaphore_signal(
            sem, 1, device_id=coords, device_id_type=pl.DeviceIdType.MESH
        )
    pl.semaphore_wait(sem, total)


def member_barrier(axis, num_members) -> None:
    """Every member has entered the kernel. A second round on a scoped
    semaphore keeps back-to-back kernels from consuming each other's signals."""
    _signal_all(pltpu.get_barrier_semaphore(), axis, num_members)

    @functools.partial(pl.run_scoped, second=pltpu.SemaphoreType.REGULAR)
    def _(second):
        _signal_all(second, axis, num_members)


# Rows of one semaphore wait: a wait names a row-sized block of the receive
# buffer for each row it covers.
_WAIT_ROWS = 64


def wait_rows(sem, ref, rows) -> None:
    """Block until `rows` rows of `ref`'s row size have been counted on `sem`.
    Each wait names rows of `ref` itself, so a step covers at most its rows."""
    step = max(1, min(_WAIT_ROWS, ref.shape[0]))

    def body(j, carry):
        chunk = jnp.minimum(step, rows - j * step)
        pltpu.make_async_copy(
            ref.at[pl.ds(0, chunk)], ref.at[pl.ds(0, chunk)], sem
        ).wait()
        return carry

    lax.fori_loop(0, (rows + step - 1) // step, body, 0)


def owner_token_sum(
    tp_ref,
    dp_ref,
    sent_ref,
    weight_ref,
    t,
    row,
    shared,
    *,
    topk: int,
    tp_size: int,
    dtype,
    row_shape: tuple[int, ...],
) -> jax.Array:
    """Owned token ``t``'s MoE output in f32, summed as the ragged EP
    exchange's owner combine does. Per TP rank of the experts: per DP
    member, its routes weighted and summed in f32 in expert order and rounded
    once to ``dtype``; the members summed in f32 and rounded once. Then the TP
    ranks' partials summed in f32 in rank order; with ``shared``, each rank's
    partial first adds its shared-expert partial with one rounding.

    The [K, N] SMEM refs hold, per owner-order route position ``j`` of token
    ``t``: the TP rank of its expert (``tp_size``: none), its DP position,
    whether an output comes for it, its weight in f32. ``row(j)`` reads route
    ``j``'s output row and ``shared(r)`` TP rank ``r``'s shared partial (or
    ``shared`` is None), each of ``row_shape``.
    """
    acc_m = jnp.zeros(row_shape, jnp.float32)
    acc_r = jnp.zeros(row_shape, jnp.float32)
    out = jnp.zeros(row_shape, jnp.float32)
    parts = [jnp.zeros(row_shape, jnp.float32) for _ in range(tp_size)]
    for j in range(topk):
        r = tp_ref[j, t]
        d = dp_ref[j, t]
        x = row(j).astype(jnp.float32)
        prod = jnp.where(sent_ref[j, t] != 0, weight_ref[j, t] * x, 0.0)
        if j:
            new_r = r != tp_ref[j - 1, t]
            new_m = jnp.logical_or(new_r, d != dp_ref[j - 1, t])
            acc_r = jnp.where(new_r, 0.0, acc_r)
            acc_m = jnp.where(new_m, 0.0, acc_m)
        acc_m = acc_m + prod
        group = r < tp_size
        if j + 1 < topk:
            end_r = tp_ref[j + 1, t] != r
            end_m = jnp.logical_or(end_r, dp_ref[j + 1, t] != d)
        else:
            end_r = end_m = True
        part = acc_m.astype(dtype).astype(jnp.float32)
        acc_r = acc_r + jnp.where(jnp.logical_and(group, end_m), part, 0.0)
        part_r = acc_r.astype(dtype).astype(jnp.float32)
        if shared is None:
            out = out + jnp.where(jnp.logical_and(group, end_r), part_r, 0.0)
        else:
            done = jnp.logical_and(group, end_r)
            parts = [
                jnp.where(jnp.logical_and(done, r == rr), part_r, parts[rr])
                for rr in range(tp_size)
            ]
    if shared is not None:
        for rr in range(tp_size):
            x = shared(rr).astype(jnp.float32) + parts[rr]
            out = out + x.astype(dtype).astype(jnp.float32)
    return out


def _owner_tail(sc: ScatterRefs, tl: OwnerTailRefs) -> None:
    """`gmm_v2_mlp_scatter`'s owner tail, once every row bound here has landed:
    sums this member's owned tokens in chunks and copies each summed chunk to
    its rows of `tl.out` here and on the engine's other TP ranks; returns once
    its own copies have left and the other ranks' rows have landed."""
    topk, blk = tl.tp_rank.shape
    tp, chunk = tl.tp_size, tl.chunk
    row_shape = sc.recv.shape[1:]
    dtype = sc.stage.dtype
    me = sc.me[0]
    my_tp = lax.rem(me, tp)
    first = me - my_tp  # this engine's TP rank 0
    # Route position j of owned token i at row j * blk + i; TP rank r's shared
    # partial of it at row r * blk + i.
    recv = sc.recv.reshape(topk, blk, *row_shape)
    shared = None
    if sc.extra is not None:
        shared = sc.extra.recv.reshape(tp, blk, *row_shape)
    # The row stage is free after the last tile. Per slot, in groups of `chunk`
    # rows: the chunk's rows of each route position, then of each TP rank's
    # shared partial, then its sums.
    groups = sc.stage.reshape(2, sc.stage.shape[1] // chunk, chunk, *row_shape)
    sums = topk + (0 if shared is None else tp)
    nfull, rest = divmod(blk, chunk)
    chunks = [(c * chunk, chunk) for c in range(nfull)]
    if rest:
        chunks.append((nfull * chunk, rest))
    forward_sem = tl.sems.at[6]
    peer_sem = tl.recv_sems.at[0]

    def device(member):
        return member_device(member, sc.axis, sc.num_members)

    if tp == 4:
        # Ranks 2k and 2k + 1 are the two cores of chip k: each chunk crosses
        # to the other chip once, to the partner, which forwards what lands to
        # the chip's other core.
        other_core = first + my_tp + 1 - 2 * lax.rem(my_tp, 2)
        partner_tp = lax.rem(my_tp + 2, 4)

        def pushes(c):
            return (
                (first + partner_tp, tl.recv_sems.at[1 + c]),
                (other_core, peer_sem),
            )

        expected = 2 * blk  # the other core's rows and its forward of its partner's
    else:
        peers = [first + lax.rem(my_tp + k, tp) for k in range(1, tp)]

        def pushes(c):
            del c
            return tuple((p, peer_sem) for p in peers)

        expected = (tp - 1) * blk

    def loads(c0, n, slot):
        sem = tl.sems.at[slot]
        cps = [
            pltpu.make_async_copy(
                recv.at[:, pl.ds(c0, n)],
                groups.at[slot, pl.ds(0, topk), pl.ds(0, n)],
                sem,
            )
        ]
        if shared is not None:
            cps.append(
                pltpu.make_async_copy(
                    shared.at[:, pl.ds(c0, n)],
                    groups.at[slot, pl.ds(topk, tp), pl.ds(0, n)],
                    sem,
                )
            )
        return cps

    def copies(c, c0, n, slot):
        src = groups.at[slot, sums, pl.ds(0, n)]
        dst = tl.out.at[pl.ds(my_tp * blk + c0, n)]
        out = [pltpu.make_async_copy(src, dst, tl.sems.at[2 + slot])]
        for member, recv_sem in pushes(c):
            out.append(
                pltpu.make_async_remote_copy(
                    src,
                    dst,
                    tl.sems.at[4 + slot],
                    recv_sem,
                    device_id=device(member),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            )
        return out

    def wait_copies(c, c0, n, slot):
        local, *remote = copies(c, c0, n, slot)
        local.wait()
        for d in remote:
            d.wait_send()

    def compute(c0, n, slot):
        for i in range(n):
            out = owner_token_sum(
                tl.tp_rank,
                tl.dp_pos,
                tl.sent,
                tl.weight,
                c0 + i,
                lambda j, i=i: groups[slot, j, i],
                None if shared is None else (lambda r, i=i: groups[slot, topk + r, i]),
                topk=topk,
                tp_size=tp,
                dtype=dtype,
                row_shape=row_shape,
            )
            groups[slot, sums, i] = out.astype(dtype)

    @pl.when(tl.fits[0] != 0)
    def _():
        with jax.named_scope("tail_sum"):
            for cp in loads(*chunks[0], 0):
                cp.start()

            def body(c, carry):
                slot = lax.rem(c, 2)
                # The next chunk's rows load while this one is summed.
                if nfull > 1:

                    @pl.when(c + 1 < nfull)
                    def _():
                        for cp in loads((c + 1) * chunk, chunk, 1 - slot):
                            cp.start()

                if rest:

                    @pl.when(c + 1 == nfull)
                    def _():
                        for cp in loads(nfull * chunk, rest, 1 - slot):
                            cp.start()

                for cp in loads(c * chunk, chunk, slot):
                    cp.wait()

                @pl.when(c >= 2)
                def _():
                    # The sums of chunk c - 2 have left this slot.
                    wait_copies(c - 2, (c - 2) * chunk, chunk, slot)

                compute(c * chunk, chunk, slot)
                for d in copies(c, c * chunk, chunk, slot):
                    d.start()
                return carry

            if nfull:
                lax.fori_loop(0, nfull, body, 0)
            if rest:
                slot = nfull % 2
                for cp in loads(nfull * chunk, rest, slot):
                    cp.wait()
                if nfull >= 2:
                    wait_copies(nfull - 2, (nfull - 2) * chunk, chunk, slot)
                compute(nfull * chunk, rest, slot)
                for d in copies(nfull, nfull * chunk, rest, slot):
                    d.start()
        if tp == 4:
            with jax.named_scope("tail_peers"):
                # Only after this rank's own chunks are out, so a rank that
                # forwards never holds back rows another rank waits for.
                def forward(c, c0, n):
                    rows = tl.out.at[pl.ds(partner_tp * blk + c0, n)]
                    wait_rows(tl.recv_sems.at[1 + c], tl.out, n)
                    pltpu.make_async_remote_copy(
                        rows,
                        rows,
                        forward_sem,
                        peer_sem,
                        device_id=device(other_core),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

                def forward_full(c, carry):
                    forward(c, c * chunk, chunk)
                    return carry

                if nfull:
                    lax.fori_loop(0, nfull, forward_full, 0)
                if rest:
                    forward(nfull, nfull * chunk, rest)
        with jax.named_scope("tail_push"):
            for c in range(max(0, len(chunks) - 2), len(chunks)):
                wait_copies(c, *chunks[c], c % 2)
            if tp == 4:
                wait_rows(forward_sem, tl.out, blk)
        if tp > 1:
            with jax.named_scope("tail_peers"):
                wait_rows(peer_sem, tl.out, expected)


def _mlp_kernel(
    lhs_group_sizes_ref,
    group_offset_ref,
    lhs_ref,
    w1_ref,
    s1_ref,
    w2_ref,
    s2_ref,
    w1_gate_slots,
    w1_up_slots,
    s1_gate_slots,
    s1_up_slots,
    w2_slots,
    s2_slots,
    inter_ref,
    metadata_ref,
    group_start_ref,
    sems,
    *,
    cfgs: MlpConfigs,
    out_ref,
    partial_out_ref,
    scatter: ScatterRefs | None,
):
    up, down = cfgs.up, cfgs.down
    dims = up.dims
    sub = dims.size_lhs_sublane
    tile_m = cfgs.tile_m
    size_k = dims.size_k
    size_inter = cfgs.size_inter
    part = cfgs.part_size
    down_part = cfgs.down_part_size
    size_n = down.dims.size_n

    def up_copies(p, group_id):
        c0 = p * part
        sem = sems.at[p]
        return (
            pltpu.make_async_copy(
                w1_ref.at[group_id, :, pl.ds(c0, part)], w1_gate_slots.at[p], sem
            ),
            pltpu.make_async_copy(
                w1_ref.at[group_id, :, pl.ds(size_inter + c0, part)],
                w1_up_slots.at[p],
                sem,
            ),
            pltpu.make_async_copy(
                s1_ref.at[group_id, :, :, pl.ds(c0, part)], s1_gate_slots.at[p], sem
            ),
            pltpu.make_async_copy(
                s1_ref.at[group_id, :, :, pl.ds(size_inter + c0, part)],
                s1_up_slots.at[p],
                sem,
            ),
        )

    def down_copies(q, group_id):
        c0 = q * down_part
        sem = sems.at[cfgs.num_parts + q]
        return (
            pltpu.make_async_copy(
                w2_ref.at[group_id, :, pl.ds(c0, down_part)], w2_slots.at[q], sem
            ),
            pltpu.make_async_copy(
                s2_ref.at[group_id, :, :, pl.ds(c0, down_part)], s2_slots.at[q], sem
            ),
        )

    def start(copies):
        for c in copies:
            c.start()

    def wait(copies):
        for c in copies:
            c.wait()

    # The first tile's weights start copying before the metadata loop: the
    # first local group with rows, which fill_metadata assigns to tile 0.
    group_offset = group_offset_ref[0]
    max_num_group = group_offset + dims.size_group

    def is_empty(lhs_group_id):
        size = lhs_group_sizes_ref[jnp.minimum(lhs_group_id, max_num_group - 1)]
        return jnp.logical_and(lhs_group_id < max_num_group, size <= 0)

    first_lhs_group = lax.while_loop(is_empty, lambda i: i + 1, group_offset)

    @pl.when(first_lhs_group < max_num_group)
    def _():
        group_id = first_lhs_group - group_offset
        for p in range(cfgs.num_parts):
            start(up_copies(p, group_id))
        for q in range(cfgs.down_parts):
            start(down_copies(q, group_id))

    if scatter is not None:
        # No row may land in a member's receive buffer before that member runs
        # this kernel.
        member_barrier(scatter.axis, scatter.num_members)
        for i in range(4):
            scatter.in_flight[i] = 0

    tiled = dataclasses.replace(up, tiles=dataclasses.replace(up.tiles, tile_m=tile_m))
    num_gm = fill_metadata(
        lhs_group_sizes_ref, group_offset_ref, metadata_ref, cfgs=tiled
    )

    def scaled_matmul(tiled_lhs, rhs: RhsRef, c: GmmConfigs, bucket_m: int):
        """Step 2 of `inner_kernel._matmul` on the unquantized-lhs path, for a
        [bucket_m, tile_k] tile."""
        assert tiled_lhs.shape == (bucket_m, c.tiles.tile_k), tiled_lhs.shape
        acc_list = unquantized_tile_matmul(
            tiled_lhs,
            rhs.get_weight(),
            rhs,
            rhs_qbs=c.rhs_cfgs.quant_block_size,
            scale_after_matmul=c.rhs_cfgs.should_dequantize_after_matmul,
            acc_dtype=c.acc_dtype,
        )
        return jnp.concatenate(acc_list, axis=1)

    def send_extra_rows(sc: ScatterRefs, ex: ExtraRowRefs):
        """Send every `extra` row to its member's second receive buffer now;
        the transfers overlap the expert compute."""
        me = sc.me[0]

        def send(i, counts):
            member = ex.member[i]
            src = ex.rows.at[pl.ds(i, 1)]
            dst = ex.recv.at[pl.ds(ex.row[i], 1)]
            is_local = member == me

            @pl.when(is_local)
            def _():
                pltpu.make_async_copy(src, dst, ex.sems.at[1]).start()

            @pl.when(jnp.logical_not(is_local))
            def _():
                pltpu.make_async_remote_copy(
                    src,
                    dst,
                    ex.sems.at[0],
                    ex.sems.at[2],
                    device_id=member_device(member, sc.axis, sc.num_members),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

            local = is_local.astype(jnp.int32)
            return counts[0] + 1 - local, counts[1] + local

        remote, local = lax.fori_loop(
            0, ex.expected[1], send, (jnp.int32(0), jnp.int32(0))
        )
        ex.counts[0] = remote
        ex.counts[1] = local

    def send_tile_rows(slot, m_offset, m_start_local, m_end_local):
        """Send the tile's rows from stage `slot`: row `i` of the block is row
        `m_offset + i` of lhs, bound for row `dest_row` of member
        `dest_member`'s receive buffer (a local copy for this member)."""
        sc = scatter
        assert sc is not None
        me = sc.me[0]

        def send(i, counts):
            row = m_offset + i
            member = sc.dest_member[row]
            src = sc.stage.at[slot, pl.ds(i, 1)]
            dst = sc.recv.at[pl.ds(sc.dest_row[row], 1)]
            is_local = member == me

            @pl.when(is_local)
            def _():
                pltpu.make_async_copy(src, dst, sc.local_sems.at[slot]).start()

            @pl.when(jnp.logical_not(is_local))
            def _():
                pltpu.make_async_remote_copy(
                    src,
                    dst,
                    sc.send_sems.at[slot],
                    sc.recv_sem.at[0],
                    device_id=member_device(member, sc.axis, sc.num_members),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

            local = is_local.astype(jnp.int32)
            return counts[0] + 1 - local, counts[1] + local

        remote, local = lax.fori_loop(
            m_start_local, m_end_local, send, (jnp.int32(0), jnp.int32(0))
        )
        sc.in_flight[slot] = remote
        sc.in_flight[2 + slot] = local

    def body(tiled_lhs_ref, tiled_out_ref=None):
        gm_id = pl.program_id(0)
        slot = lax.rem(gm_id, 2) if scatter is not None else None
        group_id = metadata_ref.gm_id_to_group_id[gm_id]
        prev_group_id = metadata_ref.gm_id_to_group_id[jnp.maximum(gm_id - 1, 0)]
        is_new_group = jnp.logical_or(gm_id == 0, prev_group_id != group_id)
        has_next = gm_id + 1 < num_gm
        next_group_id = metadata_ref.gm_id_to_group_id[
            jnp.minimum(gm_id + 1, num_gm - 1)
        ]
        fetch_next = jnp.logical_and(has_next, next_group_id != group_id)

        m_start = metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
        m_offset = m_start - m_start % sub
        m_start_local = m_start - m_offset
        m_end_local = m_end - m_offset

        def row_mask(shape):
            iota = lax.broadcasted_iota(jnp.int32, shape, 0)
            return jnp.logical_and(m_start_local <= iota, iota < m_end_local)

        def up_part(p: int, bucket_m: int):
            tiled_lhs = tiled_lhs_ref.reshape(-1, size_k)[:bucket_m]
            gate = WeightsRef(
                weight=w1_gate_slots.at[p], scale=s1_gate_slots.at[p], bias=None
            )
            up_w = WeightsRef(
                weight=w1_up_slots.at[p], scale=s1_up_slots.at[p], bias=None
            )
            acc = scaled_matmul(
                tiled_lhs, FusedWeightsRef(gate=gate, up=up_w), up, bucket_m
            )
            acc = apply_act_fn(acc, up.fuse_act)
            acc_masked = jnp.where(row_mask(acc.shape), acc, 0)
            inter_2d = inter_ref.reshape(-1, size_inter)
            inter_2d[:bucket_m, p * part : (p + 1) * part] = acc_masked.astype(
                inter_ref.dtype
            )

        def down_part_fn(q: int, bucket_m: int):
            tiled_lhs = inter_ref.reshape(-1, size_inter)[:bucket_m]
            rhs = WeightsRef(weight=w2_slots.at[q], scale=s2_slots.at[q], bias=None)
            acc = scaled_matmul(tiled_lhs, rhs, down, bucket_m)
            acc_masked = jnp.where(row_mask(acc.shape), acc, 0)
            if scatter is not None:
                # Rows as whole tiles, so each one can leave at any offset.
                stage = scatter.stage
                stage[slot, :bucket_m] = acc_masked.astype(stage.dtype).reshape(
                    bucket_m, stage.shape[2], stage.shape[3]
                )
                return
            assert tiled_out_ref is not None
            tiled_out_2d_ref = tiled_out_ref.reshape(-1, size_n)
            tiled_out_2d_ref[:bucket_m, q * down_part : (q + 1) * down_part] = (
                acc_masked.astype(tiled_out_ref.dtype)
            )

        # Smallest bucket holding the rows up to m_end_local; the int32 zero
        # keeps the index a JAX scalar when there is a single bucket.
        bucket_ms = cfgs.bucket_ms
        bucket_idx = sum(
            (m_end_local > b).astype(jnp.int32) for b in bucket_ms[:-1]
        ) + jnp.int32(0)

        for p in range(cfgs.num_parts):
            with jax.named_scope(f"mlp_wait_up{p}"):

                @pl.when(is_new_group)
                def _(p=p):
                    wait(up_copies(p, group_id))

            with jax.named_scope(f"mlp_up{p}"):
                lax.switch(
                    bucket_idx,
                    [functools.partial(up_part, p, b) for b in bucket_ms],
                )

            @pl.when(fetch_next)
            def _(p=p):
                start(up_copies(p, next_group_id))

        # The gate/up kernel stores its rows with `out[0] += partial` in each of
        # its gm tiles, and the next tile adds this tile's last partial sublane
        # block: x + 0 there. Its tiles start where a group starts and every
        # up.tiles.tile_m rows after the group's first sublane block.
        @pl.when(is_new_group)
        def _():
            group_start_ref[0] = m_start

        group_block = group_start_ref[0] - group_start_ref[0] % sub

        @pl.when(
            jnp.logical_or(is_new_group, (m_start - group_block) % up.tiles.tile_m == 0)
        )
        def _():
            inter_ref[0] = inter_ref[0] + jnp.zeros_like(inter_ref[0])

        @pl.when(jnp.logical_and(m_end_local % sub != 0, has_next))
        def _():
            last_row = m_end_local // sub
            inter_ref[last_row] = inter_ref[last_row] + jnp.zeros_like(inter_ref[0])

        if scatter is not None:
            with jax.named_scope("mlp_wait_stage"):
                # The stage slot's rows from two tiles ago have left.
                wait_rows(
                    scatter.send_sems.at[slot], scatter.recv, scatter.in_flight[slot]
                )
                wait_rows(
                    scatter.local_sems.at[slot],
                    scatter.recv,
                    scatter.in_flight[2 + slot],
                )

        for q in range(cfgs.down_parts):
            with jax.named_scope(f"mlp_wait_down{q}"):

                @pl.when(is_new_group)
                def _(q=q):
                    wait(down_copies(q, group_id))

            with jax.named_scope(f"mlp_down{q}"):
                lax.switch(
                    bucket_idx,
                    [functools.partial(down_part_fn, q, b) for b in bucket_ms],
                )

            @pl.when(fetch_next)
            def _(q=q):
                start(down_copies(q, next_group_id))

        if scatter is not None:
            with jax.named_scope("mlp_send_rows"):
                send_tile_rows(slot, m_offset, m_start_local, m_end_local)
            return

        # Output rows as the down kernel stores them (see inner_kernel).
        assert tiled_out_ref is not None and partial_out_ref is not None
        partial_out_zeros = jnp.zeros_like(partial_out_ref)
        tiled_out_ref[0] += jnp.where(
            gm_id == 0, partial_out_zeros, partial_out_ref[...]
        )
        last_row = m_end_local // sub
        partial_out_ref[...] = jnp.where(
            m_end_local % sub == 0,
            partial_out_zeros,
            tiled_out_ref[last_row],
        )

    index_maps = MlpIndexMaps(metadata_ref, sub)
    bounded = pl.BoundedSlice(tile_m // sub)
    lhs_spec = pl.BlockSpec((bounded, sub, size_k), index_maps.lhs_index_map)
    lhs_in = lhs_ref.reshape(-1, sub, lhs_ref.shape[-1])
    if scatter is not None:
        if scatter.extra is not None:
            send_extra_rows(scatter, scatter.extra)
        pipeline_fn = pltpu.emit_pipeline(body, grid=(num_gm,), in_specs=(lhs_spec,))
        pipeline_fn(lhs_in)
        # Every row sent from here has left, and every row bound here has landed.
        for i in range(2):
            wait_rows(scatter.send_sems.at[i], scatter.recv, scatter.in_flight[i])
            wait_rows(scatter.local_sems.at[i], scatter.recv, scatter.in_flight[2 + i])
        wait_rows(scatter.recv_sem.at[0], scatter.recv, scatter.expected[0])
        ex = scatter.extra
        if ex is not None:
            wait_rows(ex.sems.at[0], ex.recv, ex.counts[0])
            wait_rows(ex.sems.at[1], ex.recv, ex.counts[1])
            wait_rows(ex.sems.at[2], ex.recv, ex.expected[0])
        if scatter.tail is not None:
            _owner_tail(scatter, scatter.tail)
        return
    out_spec = pl.BlockSpec((bounded, sub, size_n), index_maps.out_index_map)
    pipeline_fn = pltpu.emit_pipeline(
        body, grid=(num_gm,), in_specs=(lhs_spec,), out_specs=out_spec
    )
    out_in = out_ref.reshape(-1, sub, out_ref.shape[-1])
    pipeline_fn(lhs_in, out_in)


def mlp_unsupported_reason(
    lhs: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    group_sizes: jax.Array,
    *,
    fuse_act: str | None,
    num_parts: int = 2,
    down_parts: int = 1,
    buckets: tuple[int, ...] | None = None,
    tile_rows: int | None = None,
    maybe_quantize_lhs: bool = False,
    rhs_quant_dtype: jnp.dtype | None = None,
    vmem_limit_bytes: int | None = None,
) -> str | None:
    """Why `gmm_v2_mlp` does not take these inputs (static shapes and dtypes),
    or None if it takes them.

    Inputs refused by their arguments alone (such as unscaled weights) are
    answered without querying the TPU, so CPU callers of the MoE layer keep
    working; the other checks need the chip's tiling, as `gmm_v2` does.
    """

    reason = _mlp_argument_reason(w1_scale, w2_scale, fuse_act)
    if reason is not None:
        return reason
    sub = _get_lhs_sublane_size(lhs.dtype, lhs.shape[0])
    padded = jax.ShapeDtypeStruct(
        (align_to(lhs.shape[0], sub), lhs.shape[1]), lhs.dtype
    )
    cfgs = make_mlp_configs(
        padded,
        w1,
        w1_scale,
        w2,
        w2_scale,
        group_sizes,
        jax.ShapeDtypeStruct((1,), jnp.int32),
        fuse_act=fuse_act,
        num_parts=num_parts,
        down_parts=down_parts,
        buckets=buckets,
        tile_rows=tile_rows,
        maybe_quantize_lhs=maybe_quantize_lhs,
        rhs_quant_dtype=rhs_quant_dtype,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    return cfgs if isinstance(cfgs, str) else None


class MlpIndexMaps:
    """Row windows of the fused kernel's single grid axis (gm tiles)."""

    def __init__(self, metadata_ref: MetadataRef, size_lhs_sublane: int):
        self.metadata_ref = metadata_ref
        self.sub = size_lhs_sublane

    def lhs_index_map(self, gm_id: jax.Array):
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]
        row_start = m_start // self.sub
        row_end = pl.cdiv(m_end, self.sub)
        return (pl.ds(row_start, row_end - row_start), 0, 0)

    def out_index_map(self, gm_id: jax.Array):
        is_last_gm = gm_id == (pl.num_programs(0) - 1)
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]
        row_start = m_start // self.sub
        capped_row_end = m_end // self.sub
        last_row_end = pl.cdiv(m_end, self.sub)
        row_end = jnp.where(is_last_gm, last_row_end, capped_row_end)
        return (pl.ds(row_start, row_end - row_start), 0, 0)


@jax.jit(
    static_argnames=[
        "fuse_act",
        "num_parts",
        "down_parts",
        "buckets",
        "tile_rows",
        "vmem_limit_bytes",
        "maybe_quantize_lhs",
        "rhs_quant_dtype",
    ]
)
def gmm_v2_mlp(
    lhs: jax.Array,  # [size_m, size_k]
    w1: jax.Array,  # [size_group, size_k, 2 * size_inter]
    w2: jax.Array,  # [size_group, size_inter, size_n]
    group_sizes: jax.Array,  # int32[size_lhs_group]
    w1_scale: jax.Array,  # [size_group, num_blocks, 1, 2 * size_inter]
    w2_scale: jax.Array,  # [size_group, num_blocks, 1, size_n]
    group_offset: jax.Array | None = None,  # int32[1]
    *,
    fuse_act: str,
    num_parts: int = 2,
    down_parts: int = 1,
    buckets: tuple[int, ...] | None = None,
    tile_rows: int | None = None,
    vmem_limit_bytes: int | None = None,
    maybe_quantize_lhs: bool = False,
    rhs_quant_dtype: jnp.dtype | None = None,
) -> jax.Array:
    """`gmm_v2(gmm_v2(lhs, w1, fuse_act), w2)` in one kernel, same results.

    Rows past the routed rows are not written, as in `gmm_v2` without zero
    initialization. Takes no bias and no global scale. Raises ValueError naming
    the input it does not support (see `make_mlp_configs`);
    `mlp_unsupported_reason` tells beforehand.
    """

    size_m = lhs.shape[0]
    size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m)
    padded_size_m = align_to(size_m, size_lhs_sublane)
    if padded_size_m != size_m:
        lhs = jnp.pad(lhs, ((0, padded_size_m - size_m), (0, 0)))

    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    elif jnp.isscalar(group_offset):
        group_offset = group_offset[None]

    if vmem_limit_bytes is None:
        vmem_limit_bytes = int(
            pltpu.get_tpu_info().vmem_capacity_bytes * MLP_VMEM_LIMIT_FRACTION
        )

    cfgs = make_mlp_configs(
        lhs,
        w1,
        w1_scale,
        w2,
        w2_scale,
        group_sizes,
        group_offset,
        fuse_act=fuse_act,
        num_parts=num_parts,
        down_parts=down_parts,
        buckets=buckets,
        tile_rows=tile_rows,
        maybe_quantize_lhs=maybe_quantize_lhs,
        rhs_quant_dtype=rhs_quant_dtype,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    if isinstance(cfgs, str):
        raise ValueError(f"gmm_v2_mlp does not support these inputs: {cfgs}")
    up, down = cfgs.up, cfgs.down
    dims = up.dims
    sub = dims.size_lhs_sublane
    part = cfgs.part_size
    down_part = cfgs.down_part_size
    size_n = down.dims.size_n

    w1_scale = w1_scale.astype(jnp.float32)
    w2_scale = w2_scale.astype(jnp.float32)
    nb1 = w1_scale.shape[1]
    nb2 = w2_scale.shape[1]

    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, cfgs.tile_m) - 1
    scratch_shapes = [
        pltpu.VMEM((num_parts, dims.size_k, part), w1.dtype),
        pltpu.VMEM((num_parts, dims.size_k, part), w1.dtype),
        pltpu.VMEM((num_parts, nb1, 1, part), jnp.float32),
        pltpu.VMEM((num_parts, nb1, 1, part), jnp.float32),
        pltpu.VMEM((down_parts, cfgs.size_inter, down_part), w2.dtype),
        pltpu.VMEM((down_parts, nb2, 1, down_part), jnp.float32),
        pltpu.VMEM((cfgs.tile_m // sub, sub, cfgs.size_inter), up.out_dtype),
        pltpu.VMEM((sub, size_n), down.out_dtype),
        MetadataRef(
            gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
            gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
        ),
        pltpu.SMEM((1,), jnp.int32),
        pltpu.SemaphoreType.DMA((num_parts + down_parts,)),
    ]

    num_lanes = pltpu.get_tpu_info().num_lanes
    aligned_n = align_to(size_n, num_lanes)
    out_init = jax.ShapeDtypeStruct((dims.size_m, aligned_n), down.out_dtype)
    cost_up = get_cost_estimate(up)
    cost_down = get_cost_estimate(down)
    cost = pl.CostEstimate(
        flops=cost_up.flops + cost_down.flops,
        bytes_accessed=cost_up.bytes_accessed + cost_down.bytes_accessed,
        transcendentals=0,
    )
    name = (
        f"gmm_v2_mlp-g_{dims.size_group}-m_{dims.size_m}-k_{dims.size_k}"
        f"-act_{fuse_act}-n_{dims.size_n}-n2_{size_n}-tm_{cfgs.tile_m}"
        f"-bm_{'_'.join(map(str, cfgs.bucket_ms))}-p_{num_parts}-q_{down_parts}"
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(mlp_kernel_main, cfgs=cfgs),
        out_shape=out_init,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm] * 5,
            out_specs=hbm,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=name,
        cost_estimate=cost,
    )(group_sizes, group_offset, lhs, w1, w1_scale, w2, w2_scale)[:size_m, :size_n]


def mlp_scatter_kernel_main(
    *refs,
    cfgs: MlpConfigs,
    axis,
    num_members,
    extra: bool,
    tail: tuple[int, int] | None = None,
):
    """Entry point of `gmm_v2_mlp_scatter` (refs: scalar prefetch, inputs,
    outputs, scratch; the `extra` ones present when `extra`, the owner tail's
    when `tail` = (TP ranks, tokens per chunk))."""
    refs = list(refs)

    def take(n):
        out = refs[:n]
        del refs[:n]
        return out

    group_sizes, group_offset, dest_member, dest_row, me, expected = take(6)
    extra_prefetch = take(3) if extra else []
    tail_prefetch = take(5) if tail else []
    lhs, w1, s1, w2, s2 = take(5)
    extra_inputs = take(1) if extra else []
    recv = take(1)[0]
    extra_outputs = take(1) if extra else []
    tail_outputs = take(1) if tail else []
    (
        w1_gate_slots,
        w1_up_slots,
        s1_gate_slots,
        s1_up_slots,
        w2_slots,
        s2_slots,
        inter_ref,
        metadata_ref,
        group_start_ref,
        sems,
        stage_ref,
        send_sems,
        local_sems,
        recv_sem,
        in_flight_ref,
    ) = take(15)
    extra_scratch = take(2) if extra else []
    tail_scratch = take(2) if tail else []
    assert not refs
    extra_refs = None
    if extra:
        extra_member, extra_row, extra_expected = extra_prefetch
        (extra_rows,) = extra_inputs
        (extra_recv,) = extra_outputs
        extra_sems, extra_counts = extra_scratch
        extra_refs = ExtraRowRefs(
            rows=extra_rows,
            member=extra_member,
            row=extra_row,
            expected=extra_expected,
            recv=extra_recv,
            sems=extra_sems,
            counts=extra_counts,
        )
    tail_refs = None
    if tail:
        tp_rank, dp_pos, sent, weight, fits = tail_prefetch
        tail_sems, tail_recv_sems = tail_scratch
        tail_refs = OwnerTailRefs(
            tp_rank=tp_rank,
            dp_pos=dp_pos,
            sent=sent,
            weight=weight,
            fits=fits,
            out=tail_outputs[0],
            sems=tail_sems,
            recv_sems=tail_recv_sems,
            tp_size=tail[0],
            chunk=tail[1],
        )
    _mlp_kernel(
        group_sizes,
        group_offset,
        lhs,
        w1,
        s1,
        w2,
        s2,
        w1_gate_slots,
        w1_up_slots,
        s1_gate_slots,
        s1_up_slots,
        w2_slots,
        s2_slots,
        inter_ref,
        metadata_ref,
        group_start_ref,
        sems,
        cfgs=cfgs,
        out_ref=None,
        partial_out_ref=None,
        scatter=ScatterRefs(
            dest_member=dest_member,
            dest_row=dest_row,
            me=me,
            expected=expected,
            recv=recv,
            stage=stage_ref,
            send_sems=send_sems,
            local_sems=local_sems,
            recv_sem=recv_sem,
            in_flight=in_flight_ref,
            axis=axis,
            num_members=num_members,
            extra=extra_refs,
            tail=tail_refs,
        ),
    )


# Sublanes of one row in the receive buffer: a bf16 row of H elements is one
# [16, H / 16] block of whole tiles.
SCATTER_ROW_SUBLANES = 16


def scatter_rows_supported(dtype, size_n: int) -> bool:
    return (
        jnp.dtype(dtype) == jnp.bfloat16 and size_n % (SCATTER_ROW_SUBLANES * 128) == 0
    )


@jax.jit(
    static_argnames=[
        "num_recv_rows",
        "num_extra_recv_rows",
        "axis",
        "num_members",
        "collective_id",
        "fuse_act",
        "num_parts",
        "buckets",
        "tile_rows",
        "vmem_limit_bytes",
        "maybe_quantize_lhs",
        "rhs_quant_dtype",
    ]
)
def gmm_v2_mlp_scatter(
    lhs: jax.Array,  # [size_m, size_k]
    w1: jax.Array,  # [size_group, size_k, 2 * size_inter]
    w2: jax.Array,  # [size_group, size_inter, size_n]
    group_sizes: jax.Array,  # int32[size_lhs_group]
    w1_scale: jax.Array,  # [size_group, num_blocks, 1, 2 * size_inter]
    w2_scale: jax.Array,  # [size_group, num_blocks, 1, size_n]
    group_offset: jax.Array,  # int32[1]
    dest_member: jax.Array,  # int32[size_m]
    dest_row: jax.Array,  # int32[size_m]
    me: jax.Array,  # int32[1]
    expected: jax.Array,  # int32[1]
    extra: tuple[jax.Array, ...] | None = None,
    tail: tuple[jax.Array, ...] | None = None,
    *,
    num_recv_rows: int,
    num_extra_recv_rows: int = 0,
    axis: str | tuple[str, ...],
    num_members: int | tuple[int, ...],
    collective_id: int,
    fuse_act: str,
    num_parts: int = 2,
    buckets: tuple[int, ...] | None = None,
    tile_rows: int | None = None,
    vmem_limit_bytes: int | None = None,
    maybe_quantize_lhs: bool = False,
    rhs_quant_dtype: jnp.dtype | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """`gmm_v2_mlp` whose output rows go to their owners as they are computed.

    A collective kernel over the `num_members` members of mesh axis `axis`
    (other mesh axes keep the caller's coordinate), or over the members of
    several axes given as tuples, numbered row-major. Output row `j` (a routed
    row of lhs) is sent to row `dest_row[j]` of member `dest_member[j]`'s
    receive buffer as soon as its tile's down projection is done, while the
    following experts compute; rows for this member (`me`) are local copies.
    Returns this member's receive buffer `[num_recv_rows, 16, size_n / 16]`
    once its own rows have left and `expected` rows sent by the other members
    have landed. Rows nobody writes keep stale data. Row values are the ones
    `gmm_v2_mlp` returns.

    `extra` = (rows [n, 16, size_n / 16], member [n], row [n], expected [2]):
    the first `expected[1]` rows are sent once at entry to row `row` of member
    `member`'s second receive buffer `[num_extra_recv_rows, ...]`, overlapping
    the expert compute; `expected[0]` rows land here. Then the result is
    (receive, second receive).

    `tail` = (tp_rank, dp_pos, sent, weight, fits): the owner combine's tail,
    with the members given over a (DP, TP) pair of axes, an engine's TP ranks
    along the second. The [K, blk] arrays describe this member's owned tokens
    as `owner_token_sum` reads them; route position `j` of owned token `i`
    lands at receive row `j * blk + i` and TP rank `r`'s shared partial of it
    (with `extra`) at second-receive row `r * blk + i`. Once every row bound
    here has landed, the kernel sums its owned tokens a few at a time and
    copies each summed chunk to its rows of the result on every TP rank of
    its engine (at 4 TP ranks, ranks 2k and 2k + 1 being the cores of one
    chip, a chunk crosses to the other chip once and is forwarded there).
    Then the result is the engine's sums `[tp * blk, 16, size_n / 16]`, owned
    block by owned block, returned once this member's copies have left and
    the other ranks' blocks have landed. `fits[0]` = 0: no sums, no copies.
    """

    reason = _mlp_argument_reason(w1_scale, w2_scale, fuse_act)
    if reason is not None:
        raise ValueError(f"gmm_v2_mlp_scatter does not support these inputs: {reason}")
    size_m = lhs.shape[0]
    size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m)
    padded_size_m = align_to(size_m, size_lhs_sublane)
    if padded_size_m != size_m:
        lhs = jnp.pad(lhs, ((0, padded_size_m - size_m), (0, 0)))
        dest_member = jnp.pad(dest_member, (0, padded_size_m - size_m))
        dest_row = jnp.pad(dest_row, (0, padded_size_m - size_m))

    if vmem_limit_bytes is None:
        vmem_limit_bytes = int(
            pltpu.get_tpu_info().vmem_capacity_bytes * MLP_VMEM_LIMIT_FRACTION
        )

    cfgs = make_mlp_configs(
        lhs,
        w1,
        w1_scale,
        w2,
        w2_scale,
        group_sizes,
        group_offset,
        fuse_act=fuse_act,
        num_parts=num_parts,
        down_parts=1,
        buckets=buckets,
        tile_rows=tile_rows,
        maybe_quantize_lhs=maybe_quantize_lhs,
        rhs_quant_dtype=rhs_quant_dtype,
        # The row stage takes the place of gmm_v2_mlp's output tiles.
        vmem_limit_bytes=vmem_limit_bytes,
    )
    if isinstance(cfgs, str):
        raise ValueError(f"gmm_v2_mlp_scatter does not support these inputs: {cfgs}")
    if not scatter_rows_supported(lhs.dtype, cfgs.down.dims.size_n):
        raise ValueError(
            f"gmm_v2_mlp_scatter sends bf16 rows of a multiple of "
            f"{SCATTER_ROW_SUBLANES * 128} elements; got {lhs.dtype} rows of "
            f"{cfgs.down.dims.size_n}"
        )
    up, down = cfgs.up, cfgs.down
    dims = up.dims
    sub = dims.size_lhs_sublane
    part = cfgs.part_size
    size_n = down.dims.size_n
    row_sub = SCATTER_ROW_SUBLANES

    w1_scale = w1_scale.astype(jnp.float32)
    w2_scale = w2_scale.astype(jnp.float32)
    nb1 = w1_scale.shape[1]
    nb2 = w2_scale.shape[1]

    tail_cfg = None
    stage_rows = cfgs.tile_m
    if tail is not None:
        tp_size = num_members[-1] if isinstance(num_members, tuple) else 0
        topk, blk = tail[0].shape
        if not isinstance(axis, tuple) or len(axis) != 2:
            raise ValueError(
                f"gmm_v2_mlp_scatter's owner tail needs a (DP, TP) axis pair, "
                f"got axis={axis!r}"
            )
        if num_recv_rows != topk * blk:
            raise ValueError(
                f"gmm_v2_mlp_scatter's owner tail needs num_recv_rows = K * blk "
                f"= {topk * blk}, got {num_recv_rows}"
            )
        if extra is not None and num_extra_recv_rows != tp_size * blk:
            raise ValueError(
                f"gmm_v2_mlp_scatter's owner tail needs num_extra_recv_rows = "
                f"tp * blk = {tp_size * blk}, got {num_extra_recv_rows}"
            )
        # A stage slot holds a chunk's K route rows, shared rows and sums per
        # token (grown past a tile only where one token's rows do not fit).
        per_token = topk + (0 if extra is None else tp_size) + 1
        chunk = next(
            c
            for c in (4, 2, 1)
            if per_token * c <= max(cfgs.tile_m, per_token) and cfgs.tile_m % c == 0
        )
        stage_rows = max(cfgs.tile_m, per_token * chunk)
        tail_cfg = (tp_size, chunk)

    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, cfgs.tile_m) - 1
    scratch_shapes = [
        pltpu.VMEM((num_parts, dims.size_k, part), w1.dtype),
        pltpu.VMEM((num_parts, dims.size_k, part), w1.dtype),
        pltpu.VMEM((num_parts, nb1, 1, part), jnp.float32),
        pltpu.VMEM((num_parts, nb1, 1, part), jnp.float32),
        pltpu.VMEM((1, cfgs.size_inter, size_n), w2.dtype),
        pltpu.VMEM((1, nb2, 1, size_n), jnp.float32),
        pltpu.VMEM((cfgs.tile_m // sub, sub, cfgs.size_inter), up.out_dtype),
        MetadataRef(
            gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
            gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
        ),
        pltpu.SMEM((1,), jnp.int32),
        pltpu.SemaphoreType.DMA((num_parts + 1,)),
        pltpu.VMEM((2, stage_rows, row_sub, size_n // row_sub), lhs.dtype),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((1,)),
        pltpu.SMEM((4,), jnp.int32),
    ]
    if extra is not None:
        scratch_shapes += [pltpu.SemaphoreType.DMA((3,)), pltpu.SMEM((2,), jnp.int32)]
    cost_up = get_cost_estimate(up)
    cost_down = get_cost_estimate(down)
    cost = pl.CostEstimate(
        flops=cost_up.flops + cost_down.flops,
        bytes_accessed=cost_up.bytes_accessed + cost_down.bytes_accessed,
        transcendentals=0,
    )
    name = (
        f"gmm_v2_mlp_scatter-g_{dims.size_group}-m_{dims.size_m}-k_{dims.size_k}"
        f"-act_{fuse_act}-n_{dims.size_n}-n2_{size_n}-tm_{cfgs.tile_m}"
        f"-bm_{'_'.join(map(str, cfgs.bucket_ms))}-p_{num_parts}-c{collective_id}"
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    recv_shape = pltpu.HBM((num_recv_rows, row_sub, size_n // row_sub), lhs.dtype)
    prefetch = [group_sizes, group_offset, dest_member, dest_row, me, expected]
    inputs = [lhs, w1, w1_scale, w2, w2_scale]
    out_shape = recv_shape
    out_specs = hbm
    if extra is not None:
        extra_rows, extra_member, extra_row, extra_expected = extra
        prefetch += [extra_member, extra_row, extra_expected]
        inputs += [pltpu.with_memory_space_constraint(extra_rows, pltpu.HBM)]
        out_shape = (
            recv_shape,
            pltpu.HBM((num_extra_recv_rows,) + extra_rows.shape[1:], extra_rows.dtype),
        )
        out_specs = (hbm, hbm)
        name += "-x"
    if tail is not None and tail_cfg is not None:
        tp_size, chunk = tail_cfg
        blk = tail[0].shape[1]
        prefetch += list(tail)
        result = pltpu.HBM((tp_size * blk, row_sub, size_n // row_sub), lhs.dtype)
        out_shape = (out_shape, result) if extra is None else (*out_shape, result)
        out_specs = (hbm,) * len(out_shape)
        scratch_shapes += [
            pltpu.SemaphoreType.DMA((7,)),
            pltpu.SemaphoreType.DMA((1 + pl.cdiv(blk, chunk),)),
        ]
        name += "-t"
    # The receive buffers and the owner tail's result are pinned to HBM: other
    # members write into them.
    out = pl.pallas_call(
        functools.partial(
            mlp_scatter_kernel_main,
            cfgs=cfgs,
            axis=axis,
            num_members=num_members,
            extra=extra is not None,
            tail=tail_cfg,
        ),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(prefetch),
            in_specs=[hbm] * len(inputs),
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
            collective_id=collective_id,
        ),
        name=name,
        cost_estimate=cost,
    )(*prefetch, *inputs)
    return out if tail is None else out[-1]
