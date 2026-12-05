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
from collections.abc import Callable, Sequence
from typing import Any, Protocol, cast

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
    # TODO(kyuyeunk): Account for different TPU hardware specs.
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

    # TODO(alynie, kyuyeunk): max number of bucket was choosen empiirically.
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

    # TODO(kyuyeunk): Add compute flops for quant, dequant, and bias.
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


_DEFAULT_GMM_VMEM_FRACTION: float = 0.9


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
            pltpu.get_tpu_info().vmem_capacity_bytes * _DEFAULT_GMM_VMEM_FRACTION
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
        # TODO(kyuyeunk): Create better heuristics for determining this value.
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


# Gate/up and down projections of an MoE layer fused into one Pallas kernel.
#
# Each expert's weights stream through VMEM slots via explicit asynchronous
# DMAs: gate/up weights in `num_parts` column parts, then down weights in
# `down_parts` column parts. Each slot is refilled with the next expert's
# weights once the matmul reading it completes, overlapping copies with the
# other parts' matmuls while keeping intermediate activations in VMEM. Every
# row follows the arithmetic of `gmm_v2` gate/up (fused activation) followed
# by `gmm_v2` down: matching generation matmul column blocks, block-scale
# multiplies, f32 accumulation order, and sublane boundary rounding.
#
# The tile, bucket, VMEM-fraction, and split defaults below are provisional
# placeholders for the default-off path, to be tuned per TPU generation before
# enabling the path by default.

# Provisional row buckets for gmm_v2_mlp below tile_m (tile_m is always last).
DEFAULT_MLP_BUCKETS: tuple[int, ...] = (32, 64)
# Provisional rows per gm tile of gmm_v2_mlp: tiles past this reuse the
# expert's weights in VMEM across additional tiles while keeping compiled
# bucket code compact.
DEFAULT_MLP_TILE_ROWS: int = 64
_LHS_NDIM: int = 2
_WEIGHT_NDIM: int = 3
_BLOCK_SCALE_NDIM: int = 4
# Provisional VMEM cap fraction reserving 4% headroom for compiler temporaries
# and scalar/register spills while keeping weight slots and tiles resident.
_MLP_VMEM_LIMIT_FRACTION: float = 0.96

ArrayOrStruct = jax.Array | jax.ShapeDtypeStruct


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
        w1_scale: Optional gate/up 4-D block scales.
        w2_scale: Optional down 4-D block scales.
    """

    w1: ArrayOrStruct
    w2: ArrayOrStruct
    w1_scale: ArrayOrStruct | None = None
    w2_scale: ArrayOrStruct | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class MlpOptions:
    """Static execution and tiling options for ``gmm_v2_mlp``.

    Attributes:
        fuse_act: Name of the fused gate/up activation function, or None.
        num_parts: Number of column parts for gate/up weights per expert.
        down_parts: Number of column parts for down weights per expert.
        buckets: Optional ascending row bucket sizes below ``tile_rows``.
        tile_rows: Optional maximum rows per gm tile.
        vmem_limit_bytes: Optional compiler VMEM budget in bytes.
        maybe_quantize_lhs: Whether on-the-fly LHS quantization is requested.
        rhs_quant_dtype: Optional logical dtype for packed RHS carriers.
    """

    fuse_act: str | None = None
    num_parts: int = 2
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
        num_parts: Number of column parts for gate/up weights per expert.
        down_parts: Number of column parts for down weights per expert.
        bucket_ms: Ascending row bucket sizes ending with ``tile_m``.
        tile_m: Rows per gm tile in the fused kernel.
    """

    up: GmmConfigs
    down: GmmConfigs
    num_parts: int
    down_parts: int
    bucket_ms: tuple[int, ...]
    tile_m: int

    @property
    def size_inter(self) -> int:
        """Return the intermediate MLP width after gate/up activation."""
        return self.up.out_size_n

    @property
    def part_size(self) -> int:
        """Return the column width of each gate/up weight part."""
        return self.size_inter // self.num_parts

    @property
    def down_part_size(self) -> int:
        """Return the column width of each down-projection weight part."""
        return self.down.dims.size_n // self.down_parts


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MlpScalarRefs:
    """SMEM scalar-prefetch references for ``mlp_kernel_main``.

    Attributes:
        group_sizes: Per-group routed row counts ``int32[size_lhs_group]``.
        group_offset: Starting local group index ``int32[1]``.
    """

    group_sizes: jax.Array
    group_offset: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MlpInputRefs:
    """HBM input references for ``mlp_kernel_main``.

    Attributes:
        lhs: Routed activations ``[size_m, size_k]``.
        w1: Gate/up projection weights ``[size_group, size_k, 2 * size_inter]``.
        w1_scale: Gate/up block scales ``[size_group, num_blocks, 1, 2 * size_inter]``.
        w2: Down projection weights ``[size_group, size_inter, size_n]``.
        w2_scale: Down block scales ``[size_group, num_blocks, 1, size_n]``.
    """

    lhs: jax.Array
    w1: jax.Array
    w1_scale: jax.Array
    w2: jax.Array
    w2_scale: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MlpScratchRefs:
    """VMEM/SMEM scratch and DMA semaphore references for ``mlp_kernel_main``.

    Attributes:
        w1_gate_slots: VMEM slots for gate weight column parts.
        w1_up_slots: VMEM slots for up weight column parts.
        w1_gate_scale_slots: VMEM slots for gate block scales.
        w1_up_scale_slots: VMEM slots for up block scales.
        w2_slots: VMEM slots for down weight column parts.
        w2_scale_slots: VMEM slots for down block scales.
        inter: VMEM buffer for intermediate activated rows.
        partial_out: VMEM carry buffer for partial trailing output sublanes.
        metadata: SMEM tile-to-group and tile-to-row-offset metadata.
        group_start: SMEM scalar storing the active group's first row offset.
        sems: DMA semaphores, one per gate/up part and one per down part.
    """

    w1_gate_slots: jax.Array
    w1_up_slots: jax.Array
    w1_gate_scale_slots: jax.Array
    w1_up_scale_slots: jax.Array
    w2_slots: jax.Array
    w2_scale_slots: jax.Array
    inter: jax.Array
    partial_out: jax.Array
    metadata: MetadataRef
    group_start: jax.Array
    sems: jax.Array


def _mlp_gmm_config_supported(cfg: GmmConfigs) -> bool:
    """Return whether one projection's ``GmmConfigs`` fits ``gmm_v2_mlp``.

    Args:
        cfg: Single-projection GMM configuration.

    Returns:
        True when the projection uses single-tile block-scaled weights without
        unpacking, bias, global scales, compact scales, or LHS quantization.
    """
    n_factor = 2 if cfg.fuse_act else 1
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
    """Return whether ``cfgs`` satisfies column-part and row-bucket alignment.

    Args:
        cfgs: Candidate fused MLP configuration.
        num_lanes: TPU vector lane count.
        matmul_col_size: Matmul column block width from ``get_tpu_info()``.

    Returns:
        True when part widths and row buckets satisfy alignment invariants.
    """
    up, down = cfgs.up, cfgs.down
    return not (
        down.dims.size_k != up.out_size_n
        or up.out_size_n % cfgs.num_parts != 0
        or down.dims.size_n % cfgs.down_parts != 0
        # Each gate/up part holds whole interleaved matmul column blocks.
        or (2 * cfgs.part_size) % matmul_col_size != 0
        or cfgs.part_size % num_lanes != 0
        or cfgs.down_part_size % matmul_col_size != 0
        or any(
            bucket <= 0 or bucket % up.dims.size_lhs_sublane != 0
            for bucket in cfgs.bucket_ms
        )
        or up.tiles.tile_m % cfgs.tile_m != 0
    )


def _mlp_inputs_valid(weights: MlpWeights, options: MlpOptions) -> bool:
    """Validate basic weight scale ranks and static option bounds.

    Args:
        weights: Gate/up and down weights with optional scales.
        options: Static fused MLP options.

    Returns:
        True when scale shapes and static option counts pass fast pre-checks.
    """
    return not (
        options.fuse_act is None
        or weights.w1_scale is None
        or weights.w2_scale is None
        or weights.w1.ndim != _WEIGHT_NDIM
        or weights.w2.ndim != _WEIGHT_NDIM
        or weights.w1.shape[0] != weights.w2.shape[0]
        or weights.w1_scale.ndim != _BLOCK_SCALE_NDIM
        or weights.w2_scale.ndim != _BLOCK_SCALE_NDIM
        or options.num_parts <= 0
        or options.down_parts <= 0
        or (options.tile_rows is not None and options.tile_rows <= 0)
        or (options.vmem_limit_bytes is not None and options.vmem_limit_bytes <= 0)
    )


def _mlp_shapes_valid(
    lhs: ArrayOrStruct,
    weights: MlpWeights,
    group_sizes: ArrayOrStruct,
    options: MlpOptions,
) -> bool:
    """Validate tensor ranks, group counts, and scale shapes before tiling.

    Args:
        lhs: Padded routed activations or shape/dtype spec ``[size_m, size_k]``.
        weights: Gate/up and down weights with 4-D block scales.
        group_sizes: Group sizes array or spec ``[size_lhs_group]``.
        options: Static fused MLP options.

    Returns:
        True when input ranks, group counts, and block-scale shapes match.
    """
    if weights.w1_scale is None or weights.w2_scale is None:
        return False
    if lhs.ndim != _LHS_NDIM or lhs.shape[0] <= 0 or group_sizes.ndim != 1:
        return False
    size_group = weights.w1.shape[0]
    if size_group != weights.w2.shape[0] or size_group > group_sizes.shape[0]:
        return False
    w1_k = weights.w1.shape[1] * get_packing_factor(
        weights.w1.dtype, options.rhs_quant_dtype
    )
    w2_k = weights.w2.shape[1] * get_packing_factor(
        weights.w2.dtype, options.rhs_quant_dtype
    )
    w1_num_blocks = weights.w1_scale.shape[1]
    w2_num_blocks = weights.w2_scale.shape[1]
    return (
        lhs.shape[1] == w1_k
        and w1_num_blocks > 0
        and w2_num_blocks > 0
        and w1_k % w1_num_blocks == 0
        and w2_k % w2_num_blocks == 0
        and weights.w1_scale.shape
        == (size_group, w1_num_blocks, 1, weights.w1.shape[2])
        and weights.w2_scale.shape
        == (size_group, w2_num_blocks, 1, weights.w2.shape[2])
    )


def _mlp_vmem_limit_bytes(options: MlpOptions, vmem_capacity_bytes: int) -> int:
    """Resolve the compiler VMEM budget in bytes for ``gmm_v2_mlp``.

    Args:
        options: Static fused MLP options.
        vmem_capacity_bytes: Hardware VMEM capacity in bytes.

    Returns:
        VMEM budget in bytes for the fused kernel.
    """
    if options.vmem_limit_bytes is not None:
        return options.vmem_limit_bytes
    return int(vmem_capacity_bytes * _MLP_VMEM_LIMIT_FRACTION)


def _mlp_vmem_bytes(
    cfgs: MlpConfigs,
    w1_num_blocks: int,
    w2_num_blocks: int,
) -> int:
    """Estimate combined VMEM bytes for ``gmm_v2_mlp`` scratch and tile buffers.

    Args:
        cfgs: Candidate fused MLP configuration.
        w1_num_blocks: Number of block-scale groups along ``w1`` K.
        w2_num_blocks: Number of block-scale groups along ``w2`` K.

    Returns:
        Combined VMEM allocation footprint in bytes.
    """
    up, down = cfgs.up, cfgs.down
    dims = up.dims
    sub = dims.size_lhs_sublane
    size_n = down.dims.size_n
    w1_bits = jax.dtypes.itemsize_bits(up.rhs_cfgs.dtype)
    w2_bits = jax.dtypes.itemsize_bits(down.rhs_cfgs.dtype)
    fp32_bytes = jnp.dtype(jnp.float32).itemsize

    w1_slots_bytes = 2 * cfgs.num_parts * dims.size_k * cfgs.part_size * w1_bits // 8
    w1_scale_slots_bytes = (
        2 * cfgs.num_parts * w1_num_blocks * cfgs.part_size * fp32_bytes
    )
    w2_slots_bytes = (
        cfgs.down_parts * cfgs.size_inter * cfgs.down_part_size * w2_bits // 8
    )
    w2_scale_slots_bytes = (
        cfgs.down_parts * w2_num_blocks * cfgs.down_part_size * fp32_bytes
    )
    inter_bytes = cfgs.tile_m * cfgs.size_inter * up.out_dtype.itemsize
    partial_out_bytes = sub * size_n * down.out_dtype.itemsize
    lhs_tile_bytes = 2 * cfgs.tile_m * dims.size_k * up.lhs_cfgs.dtype.itemsize
    out_tile_bytes = 2 * cfgs.tile_m * size_n * down.out_dtype.itemsize
    return (
        w1_slots_bytes
        + w1_scale_slots_bytes
        + w2_slots_bytes
        + w2_scale_slots_bytes
        + inter_bytes
        + partial_out_bytes
        + lhs_tile_bytes
        + out_tile_bytes
    )


def make_mlp_configs(
    lhs: ArrayOrStruct,
    weights: MlpWeights,
    group_sizes: ArrayOrStruct,
    group_offset: ArrayOrStruct,
    options: MlpOptions,
) -> MlpConfigs | None:
    """Build configs for ``gmm_v2_mlp``, or return None if unsupported.

    Both projections keep the tiles ``gmm_v2`` picks for them; the fused
    kernel tiles rows like the gate/up kernel. It requires a single K and N
    tile for each projection, block scales applied after matmul, unquantized
    activations, no bias, no global scale, no packed RHS unpacking, and a
    combined scratch + tile VMEM footprint within the effective VMEM budget.

    Args:
        lhs: Padded routed activations or shape/dtype spec ``[size_m, size_k]``.
        weights: Gate/up and down weights with block scales.
        group_sizes: Group sizes array or spec ``[size_lhs_group]``.
        group_offset: Starting group offset array or spec ``[1]``.
        options: Static execution, partitioning, and tiling options.

    Returns:
        A validated ``MlpConfigs`` instance, or None when unsupported.
    """
    if (
        not _mlp_inputs_valid(weights, options)
        or not _mlp_shapes_valid(lhs, weights, group_sizes, options)
        or group_offset.shape != (1,)
        or weights.w1_scale is None
        or weights.w2_scale is None
    ):
        return None

    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    matmul_col_size = tpu_info.mxu_column_size
    if weights.w1.shape[-1] % (2 * num_lanes) != 0:
        return None

    # Tile both projections with gmm_v2's default VMEM fraction.
    vmem_limit_bytes = int(tpu_info.vmem_capacity_bytes * _DEFAULT_GMM_VMEM_FRACTION)
    up = make_gmm_configs(
        cast("jax.Array", lhs),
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
    w2_packing = get_packing_factor(weights.w2.dtype, options.rhs_quant_dtype)
    if up.out_size_n != weights.w2.shape[1] * w2_packing:
        return None
    inter = jax.ShapeDtypeStruct((lhs.shape[0], up.out_size_n), up.out_dtype)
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
        DEFAULT_MLP_TILE_ROWS if options.tile_rows is None else options.tile_rows
    )
    tile_m = min(requested_tile, up.tiles.tile_m)
    raw_buckets = DEFAULT_MLP_BUCKETS if options.buckets is None else options.buckets
    # Buckets at or above tile_m collapse into the tile itself.
    resolved_buckets = (
        *sorted({bucket for bucket in raw_buckets if bucket < tile_m}),
        tile_m,
    )
    cfgs = MlpConfigs(
        up=up,
        down=down,
        num_parts=options.num_parts,
        down_parts=options.down_parts,
        bucket_ms=resolved_buckets,
        tile_m=tile_m,
    )
    if not _mlp_layout_supported(
        cfgs, num_lanes=num_lanes, matmul_col_size=matmul_col_size
    ):
        return None
    effective_vmem_limit = _mlp_vmem_limit_bytes(options, tpu_info.vmem_capacity_bytes)
    required_vmem = _mlp_vmem_bytes(
        cfgs, weights.w1_scale.shape[1], weights.w2_scale.shape[1]
    )
    return cfgs if required_vmem <= effective_vmem_limit else None


@dataclasses.dataclass(frozen=True, slots=True)
class _MlpTransferRefs:
    """Paired HBM input refs and VMEM scratch refs for weight DMA helpers."""

    inputs: MlpInputRefs
    scratch: MlpScratchRefs


@dataclasses.dataclass(frozen=True, slots=True)
class _MlpTileWindow:
    """Row window coordinates and group boundary flags for one gm tile."""

    m_start: jax.Array
    m_start_local: jax.Array
    m_end_local: jax.Array
    is_new_group: jax.Array
    has_next: jax.Array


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


def _run_async_copies(copies: Sequence[_AsyncCopy], *, start: bool) -> None:
    """Start or wait on every asynchronous DMA descriptor in ``copies``.

    Args:
        copies: Sequence of DMA copy descriptors.
        start: When True launch the copies; when False wait for completion.
    """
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
    """Build DMA descriptors for one gate/up column part of ``group_id``.

    Args:
        refs: Paired HBM input and VMEM scratch refs.
        part_idx: Gate/up column part index.
        group_id: Local expert index to load.
        cfgs: Fused MLP configuration.

    Returns:
        Tuple of 4 DMA descriptors (gate/up weights and scales).
    """
    part = cfgs.part_size
    size_inter = cfgs.size_inter
    col_start = part_idx * part
    sem = refs.scratch.sems.at[part_idx]
    return (
        pltpu.make_async_copy(
            refs.inputs.w1.at[group_id, :, pl.ds(col_start, part)],
            refs.scratch.w1_gate_slots.at[part_idx],
            sem,
        ),
        pltpu.make_async_copy(
            refs.inputs.w1.at[group_id, :, pl.ds(size_inter + col_start, part)],
            refs.scratch.w1_up_slots.at[part_idx],
            sem,
        ),
        pltpu.make_async_copy(
            refs.inputs.w1_scale.at[group_id, :, :, pl.ds(col_start, part)],
            refs.scratch.w1_gate_scale_slots.at[part_idx],
            sem,
        ),
        pltpu.make_async_copy(
            refs.inputs.w1_scale.at[
                group_id, :, :, pl.ds(size_inter + col_start, part)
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
    """Build DMA descriptors for one down-projection column part of ``group_id``.

    Args:
        refs: Paired HBM input and VMEM scratch refs.
        part_idx: Down-projection column part index.
        group_id: Local expert index to load.
        cfgs: Fused MLP configuration.

    Returns:
        Tuple of 2 DMA descriptors (down weights and scales).
    """
    down_part = cfgs.down_part_size
    col_start = part_idx * down_part
    sem = refs.scratch.sems.at[cfgs.num_parts + part_idx]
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
    """Start or wait on gate/up DMA copies for ``part_idx`` and ``group_id``.

    Args:
        refs: Paired HBM input and VMEM scratch refs.
        part_idx: Gate/up column part index.
        group_id: Local expert index.
        cfgs: Fused MLP configuration.
        start: When True launch the copies; when False wait for completion.
    """
    _run_async_copies(_mlp_up_copies(refs, part_idx, group_id, cfgs), start=start)


def _mlp_transfer_down(
    refs: _MlpTransferRefs,
    part_idx: int,
    group_id: jax.Array,
    cfgs: MlpConfigs,
    *,
    start: bool,
) -> None:
    """Start or wait on down-projection DMA copies for ``part_idx`` and ``group_id``.

    Args:
        refs: Paired HBM input and VMEM scratch refs.
        part_idx: Down-projection column part index.
        group_id: Local expert index.
        cfgs: Fused MLP configuration.
        start: When True launch the copies; when False wait for completion.
    """
    _run_async_copies(_mlp_down_copies(refs, part_idx, group_id, cfgs), start=start)


def _mlp_find_first_group(
    lhs_group_sizes_ref: jax.Array,
    group_offset: jax.Array,
    max_num_group: jax.Array,
) -> jax.Array:
    """Return the first local group index with a positive row count.

    Args:
        lhs_group_sizes_ref: SMEM ref of per-group routed row counts.
        group_offset: First global group index owned locally.
        max_num_group: Exclusive upper global group index owned locally.

    Returns:
        First global group index in ``[group_offset, max_num_group)`` with
        non-zero rows, or ``max_num_group`` if all local groups are empty.
    """

    def _is_empty(lhs_group_id: jax.Array) -> jax.Array:
        """Check whether ``lhs_group_id`` is in range and has zero rows.

        Args:
            lhs_group_id: Candidate global group index.

        Returns:
            Scalar boolean array indicating whether to keep advancing.
        """
        clamped = jnp.minimum(lhs_group_id, max_num_group - 1)
        size = lhs_group_sizes_ref[clamped]
        return jnp.logical_and(lhs_group_id < max_num_group, size <= 0)

    def _next_group(lhs_group_id: jax.Array) -> jax.Array:
        """Advance the group search index by one.

        Args:
            lhs_group_id: Current global group index.

        Returns:
            Incremented global group index.
        """
        return lhs_group_id + 1

    return lax.while_loop(_is_empty, _next_group, group_offset)


def _mlp_prefetch_first_group(
    refs: _MlpTransferRefs,
    first_lhs_group: jax.Array,
    group_offset: jax.Array,
    cfgs: MlpConfigs,
) -> None:
    """Launch weight DMAs for the first non-empty local group before tile 0.

    Args:
        refs: Paired HBM input and VMEM scratch refs.
        first_lhs_group: First non-empty global group index, or upper bound.
        group_offset: First local global group index.
        cfgs: Fused MLP configuration.
    """
    max_num_group = group_offset + cfgs.up.dims.size_group

    def _launch_all() -> None:
        """Start every gate/up and down part DMA for the first active expert."""
        group_id = first_lhs_group - group_offset
        for part_idx in range(cfgs.num_parts):
            _mlp_transfer_up(refs, part_idx, group_id, cfgs, start=True)
        for part_idx in range(cfgs.down_parts):
            _mlp_transfer_down(refs, part_idx, group_id, cfgs, start=True)

    pl.when(first_lhs_group < max_num_group)(_launch_all)


def _mlp_scaled_matmul(
    tiled_lhs: jax.Array,
    rhs: RhsRef,
    cfg: GmmConfigs,
    bucket_m: int,
) -> jax.Array:
    """Compute block-scaled matmul matching ``inner_kernel._matmul`` Step 2.

    Args:
        tiled_lhs: Unquantized activation slice ``[bucket_m, tile_k]``.
        rhs: VMEM weight and scale reference for the active part.
        cfg: Projection GMM configuration.
        bucket_m: Active row bucket height.

    Returns:
        Accumulated projection result ``[bucket_m, rhs_tile_n]``.
    """
    matmul_col_size = pltpu.get_tpu_info().mxu_column_size
    tiled_rhs = rhs.get_weight()
    rhs_tile_n = tiled_rhs.shape[1]
    rhs_qbs = cfg.rhs_cfgs.quant_block_size
    acc_list = []
    for start_n in range(0, rhs_tile_n, matmul_col_size):
        end_n = min(rhs_tile_n, start_n + matmul_col_size)
        col_size = end_n - start_n

        acc_n = jnp.zeros((bucket_m, col_size), dtype=cfg.acc_dtype)
        for start_k in range(0, cfg.tiles.tile_k, rhs_qbs):
            end_k = min(cfg.tiles.tile_k, start_k + rhs_qbs)
            block_acc = jnp.matmul(
                tiled_lhs[:, start_k:end_k],
                tiled_rhs[start_k:end_k, start_n:end_n],
                preferred_element_type=jnp.float32,
            ).astype(cfg.acc_dtype)

            block_id = start_k // rhs_qbs
            rhs_scale_replicated = rhs.get_scale(replicate_size=bucket_m)[
                block_id, :, start_n : start_n + col_size
            ]
            block_acc *= rhs_scale_replicated.astype(cfg.acc_dtype)
            acc_n += block_acc
        acc_list.append(acc_n)
    return jnp.concatenate(acc_list, axis=1)


def _mlp_row_mask(shape: tuple[int, ...], window: _MlpTileWindow) -> jax.Array:
    """Build the active row mask ``[m_start_local, m_end_local)`` for a tile.

    Args:
        shape: Target tile shape.
        window: Active row window coordinates.

    Returns:
        Boolean mask matching ``shape``.
    """
    iota = lax.broadcasted_iota(jnp.int32, shape, 0)
    return jnp.logical_and(window.m_start_local <= iota, iota < window.m_end_local)


def _mlp_compute_bucket_idx(
    m_end_local: jax.Array,
    bucket_ms: tuple[int, ...],
) -> jax.Array:
    """Select the smallest row bucket index covering ``m_end_local``.

    Args:
        m_end_local: Exclusive local end row within the current gm tile.
        bucket_ms: Ascending tuple of row bucket sizes.

    Returns:
        Scalar int32 index into ``bucket_ms``.
    """
    bucket_idx = jnp.int32(0)
    for bucket_m in bucket_ms[:-1]:
        bucket_idx = bucket_idx + (m_end_local > bucket_m).astype(jnp.int32)
    return bucket_idx


def _mlp_up_part(
    tiled_lhs_ref: jax.Array,
    inter_ref: jax.Array,
    ctx: _MlpStepContext,
    part_idx: int,
    bucket_m: int,
) -> None:
    """Compute one gate/up column part with fused activation into ``inter_ref``.

    Args:
        tiled_lhs_ref: VMEM input activation tile ref.
        inter_ref: VMEM intermediate activation scratch ref.
        ctx: Trace-time refs, row window, and MLP config.
        part_idx: Gate/up column part index.
        bucket_m: Active row bucket height.
    """
    cfgs = ctx.cfgs
    scratch = ctx.refs.scratch
    tiled_lhs = tiled_lhs_ref.reshape(-1, cfgs.up.dims.size_k)[:bucket_m]
    gate = WeightsRef(
        weight=scratch.w1_gate_slots.at[part_idx],
        scale=scratch.w1_gate_scale_slots.at[part_idx],
        bias=None,
    )
    up_weight = WeightsRef(
        weight=scratch.w1_up_slots.at[part_idx],
        scale=scratch.w1_up_scale_slots.at[part_idx],
        bias=None,
    )
    acc = _mlp_scaled_matmul(
        tiled_lhs, FusedWeightsRef(gate=gate, up=up_weight), cfgs.up, bucket_m
    )
    acc = apply_act_fn(acc, cfgs.up.fuse_act)
    acc_masked = jnp.where(_mlp_row_mask(acc.shape, ctx.window), acc, 0)
    inter_2d = inter_ref.reshape(-1, cfgs.size_inter)
    part = cfgs.part_size
    inter_2d[:bucket_m, part_idx * part : (part_idx + 1) * part] = acc_masked.astype(
        inter_ref.dtype
    )


def _mlp_down_part(
    inter_ref: jax.Array,
    tiled_out_ref: jax.Array,
    ctx: _MlpStepContext,
    part_idx: int,
    bucket_m: int,
) -> None:
    """Compute one down-projection column part into ``tiled_out_ref``.

    Args:
        inter_ref: VMEM intermediate activation scratch ref.
        tiled_out_ref: VMEM output tile ref.
        ctx: Trace-time refs, row window, and MLP config.
        part_idx: Down-projection column part index.
        bucket_m: Active row bucket height.
    """
    cfgs = ctx.cfgs
    scratch = ctx.refs.scratch
    tiled_lhs = inter_ref.reshape(-1, cfgs.size_inter)[:bucket_m]
    rhs = WeightsRef(
        weight=scratch.w2_slots.at[part_idx],
        scale=scratch.w2_scale_slots.at[part_idx],
        bias=None,
    )
    acc = _mlp_scaled_matmul(tiled_lhs, rhs, cfgs.down, bucket_m)
    acc_masked = jnp.where(_mlp_row_mask(acc.shape, ctx.window), acc, 0)
    tiled_out_2d = tiled_out_ref.reshape(-1, cfgs.down.dims.size_n)
    down_part = cfgs.down_part_size
    tiled_out_2d[:bucket_m, part_idx * down_part : (part_idx + 1) * down_part] = (
        acc_masked.astype(tiled_out_ref.dtype)
    )


def _mlp_run_up_parts(
    tiled_lhs_ref: jax.Array,
    inter_ref: jax.Array,
    ctx: _MlpStepContext,
    bucket_idx: jax.Array,
    group_flow: _MlpGroupFlow,
) -> None:
    """Execute all gate/up parts with pipelined weight wait and next prefetch.

    Args:
        tiled_lhs_ref: VMEM input activation tile ref.
        inter_ref: VMEM intermediate activation scratch ref.
        ctx: Trace-time refs, row window, and MLP config.
        bucket_idx: Selected row bucket index.
        group_flow: Current/next expert IDs and DMA gate flags.
    """
    cfgs = ctx.cfgs
    refs = ctx.refs
    for part_idx in range(cfgs.num_parts):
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
                    for bucket_m in cfgs.bucket_ms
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
    """Execute all down-projection parts with pipelined wait and next prefetch.

    Args:
        inter_ref: VMEM intermediate activation scratch ref.
        tiled_out_ref: VMEM output tile ref.
        ctx: Trace-time refs, row window, and MLP config.
        bucket_idx: Selected row bucket index.
        group_flow: Current/next expert IDs and DMA gate flags.
    """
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
                    for bucket_m in cfgs.bucket_ms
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


def _mlp_finalize_inter_sublanes(
    inter_ref: jax.Array,
    group_start_ref: jax.Array,
    window: _MlpTileWindow,
    cfgs: MlpConfigs,
) -> None:
    """Match the two-call gate/up partial-output zero addition on sublane edges.

    The standalone gate/up kernel adds ``partial_out`` on row 0 of each of its
    ``up.tiles.tile_m`` tiles and carries a partial last sublane into the next
    tile. Performing ``x + 0`` on those exact sublanes reproduces signed-zero
    rounding bit-for-bit.

    Args:
        inter_ref: VMEM intermediate activation scratch ref.
        group_start_ref: Single-element SMEM ref storing the active group start.
        window: Active row window coordinates and boundary flags.
        cfgs: Fused MLP configuration.
    """
    sub = cfgs.up.dims.size_lhs_sublane

    def _record_group_start() -> None:
        """Record the active group's first global row offset."""
        group_start_ref[0] = window.m_start

    pl.when(window.is_new_group)(_record_group_start)

    group_block = group_start_ref[0] - group_start_ref[0] % sub
    at_up_tile_start = jnp.logical_or(
        window.is_new_group,
        (window.m_start - group_block) % cfgs.up.tiles.tile_m == 0,
    )

    def _round_first_sublane() -> None:
        """Add zero to row 0 to normalize signed zeros like two-call gmm_v2."""
        inter_ref[0] = inter_ref[0] + jnp.zeros_like(inter_ref[0])

    pl.when(at_up_tile_start)(_round_first_sublane)

    def _round_last_sublane() -> None:
        """Add zero to a partial trailing sublane carried into the next tile."""
        last_row = jnp.minimum(window.m_end_local // sub, inter_ref.shape[0] - 1)
        inter_ref[last_row] = inter_ref[last_row] + jnp.zeros_like(inter_ref[0])

    pl.when(jnp.logical_and(window.m_end_local % sub != 0, window.has_next))(
        _round_last_sublane
    )


def _mlp_finalize_out_sublanes(
    tiled_out_ref: jax.Array,
    partial_out_ref: jax.Array,
    gm_id: jax.Array,
    m_end_local: jax.Array,
    sublane_size: int,
) -> None:
    """Accumulate and save partial sublane rows across consecutive gm tiles.

    Args:
        tiled_out_ref: VMEM output tile ref.
        partial_out_ref: VMEM carry buffer for partial trailing sublanes.
        gm_id: Current gm grid index.
        m_end_local: Exclusive local end row within the current gm tile.
        sublane_size: Number of LHS rows per sublane block.
    """
    partial_out_zeros = jnp.zeros_like(partial_out_ref)
    tiled_out_ref[0] += jnp.where(gm_id == 0, partial_out_zeros, partial_out_ref[...])
    # Clamp so m_end_local == tile_m never speculatively reads past tiled_out_ref.
    last_row = jnp.minimum(m_end_local // sublane_size, tiled_out_ref.shape[0] - 1)
    partial_out_ref[...] = jnp.where(
        m_end_local % sublane_size == 0,
        partial_out_zeros,
        tiled_out_ref[last_row],
    )


def mlp_kernel_main(
    scalar_refs: MlpScalarRefs,
    input_refs: MlpInputRefs,
    out_ref: jax.Array,
    scratch_refs: MlpScratchRefs,
    *,
    cfgs: MlpConfigs,
) -> None:
    """Entry point for the fused gate/up + down MoE MLP Pallas kernel.

    Args:
        scalar_refs: SMEM scalar-prefetch refs (``group_sizes``, ``group_offset``).
        input_refs: HBM input refs (``lhs``, ``w1``, ``w1_scale``, ``w2``,
            ``w2_scale``).
        out_ref: HBM output ref ``[size_m, size_n]``.
        scratch_refs: VMEM/SMEM scratch and DMA semaphore refs.
        cfgs: Static fused MLP configuration.
    """
    up, down = cfgs.up, cfgs.down
    dims = up.dims
    sub = dims.size_lhs_sublane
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
        """Process one gm tile through pipelined gate/up and down projections.

        Args:
            tiled_lhs_ref: VMEM slice of routed input rows for this gm tile.
            tiled_out_ref: VMEM slice of output rows for this gm tile.
        """
        gm_id = pl.program_id(0)
        metadata_ref = scratch_refs.metadata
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
        window = _MlpTileWindow(
            m_start=m_start,
            m_start_local=m_start - m_offset,
            m_end_local=m_end - m_offset,
            is_new_group=is_new_group,
            has_next=has_next,
        )
        group_flow = _MlpGroupFlow(
            group_id=group_id,
            next_group_id=next_group_id,
            is_new_group=is_new_group,
            fetch_next=fetch_next,
        )
        ctx = _MlpStepContext(refs=refs, window=window, cfgs=cfgs)
        bucket_idx = _mlp_compute_bucket_idx(window.m_end_local, cfgs.bucket_ms)

        _mlp_run_up_parts(
            tiled_lhs_ref, scratch_refs.inter, ctx, bucket_idx, group_flow
        )
        _mlp_finalize_inter_sublanes(
            scratch_refs.inter, scratch_refs.group_start, window, cfgs
        )
        _mlp_run_down_parts(
            scratch_refs.inter, tiled_out_ref, ctx, bucket_idx, group_flow
        )
        _mlp_finalize_out_sublanes(
            tiled_out_ref, scratch_refs.partial_out, gm_id, window.m_end_local, sub
        )

    index_maps = MlpIndexMaps(scratch_refs.metadata, sub)
    bounded = pl.BoundedSlice(cfgs.tile_m // sub)
    lhs_spec = pl.BlockSpec((bounded, sub, dims.size_k), index_maps.lhs_index_map)
    out_spec = pl.BlockSpec((bounded, sub, down.dims.size_n), index_maps.out_index_map)
    pipeline_fn = pltpu.emit_pipeline(
        body, grid=(num_gm,), in_specs=(lhs_spec,), out_specs=out_spec
    )
    lhs_in = input_refs.lhs.reshape(-1, sub, input_refs.lhs.shape[-1])
    out_in = out_ref.reshape(-1, sub, out_ref.shape[-1])
    pipeline_fn(lhs_in, out_in)


def mlp_supported(
    lhs: ArrayOrStruct,
    weights: MlpWeights,
    group_sizes: ArrayOrStruct,
    options: MlpOptions,
) -> bool:
    """Return whether ``gmm_v2_mlp`` supports these static shapes and dtypes.

    Args:
        lhs: Routed activations or shape/dtype spec ``[size_m, size_k]``.
        weights: Gate/up and down weights with optional scales.
        group_sizes: Group sizes array or spec ``[size_lhs_group]``.
        options: Static execution, partitioning, and tiling options.

    Returns:
        True when ``gmm_v2_mlp`` can execute the given inputs.
    """
    if not _mlp_inputs_valid(weights, options) or not _mlp_shapes_valid(
        lhs, weights, group_sizes, options
    ):
        return False
    sub = _get_lhs_sublane_size(lhs.dtype, lhs.shape[0])
    padded = jax.ShapeDtypeStruct(
        (align_to(lhs.shape[0], sub), lhs.shape[1]), lhs.dtype
    )
    cfgs = make_mlp_configs(
        padded,
        weights,
        group_sizes,
        jax.ShapeDtypeStruct((1,), jnp.int32),
        options,
    )
    return cfgs is not None


class MlpIndexMaps:
    """Row windows for the fused MLP kernel's single gm-tile grid axis."""

    def __init__(self, metadata_ref: MetadataRef, size_lhs_sublane: int) -> None:
        """Initialize index maps from tile metadata and sublane block size.

        Args:
            metadata_ref: SMEM ref holding per-tile row offsets.
            size_lhs_sublane: Number of LHS rows per sublane block.
        """
        self.metadata_ref = metadata_ref
        self.sub = size_lhs_sublane

    def lhs_index_map(self, gm_id: jax.Array) -> tuple[slice | pl.Slice, int, int]:
        """Map ``gm_id`` to its bounded sublane slice of ``lhs``.

        Args:
            gm_id: Active gm tile index.

        Returns:
            BlockSpec index tuple ``(sublane_slice, 0, 0)``.
        """
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]
        row_start = m_start // self.sub
        row_end = pl.cdiv(m_end, self.sub)
        return (pl.ds(row_start, row_end - row_start), 0, 0)

    def out_index_map(self, gm_id: jax.Array) -> tuple[slice | pl.Slice, int, int]:
        """Map ``gm_id`` to its bounded sublane slice of ``out``.

        Args:
            gm_id: Active gm tile index.

        Returns:
            BlockSpec index tuple ``(sublane_slice, 0, 0)``.
        """
        is_last_gm = gm_id == (pl.num_programs(0) - 1)
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]
        row_start = m_start // self.sub
        capped_row_end = m_end // self.sub
        last_row_end = pl.cdiv(m_end, self.sub)
        row_end = jnp.where(is_last_gm, last_row_end, capped_row_end)
        return (pl.ds(row_start, row_end - row_start), 0, 0)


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
        weights: Gate/up and down weights with 4-D block scales.
        group_sizes: Per-group routed row counts ``[size_lhs_group]``.
        group_offset: Optional starting local group offset ``[1]`` or scalar.
        options: Static execution, partitioning, and tiling options.

    Returns:
        Projected output matrix ``[size_m, size_n]`` in ``lhs.dtype``.

    Raises:
        ValueError: If shapes, dtypes, or tiling options are unsupported.
    """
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
    vmem_limit_bytes = _mlp_vmem_limit_bytes(options, tpu_info.vmem_capacity_bytes)

    cfgs = make_mlp_configs(lhs, weights, group_sizes, group_offset, options)
    if cfgs is None or weights.w1_scale is None or weights.w2_scale is None:
        msg = "gmm_v2_mlp does not support these inputs"
        raise ValueError(msg)

    w1 = cast("jax.Array", weights.w1)
    w2 = cast("jax.Array", weights.w2)
    w1_scale = cast("jax.Array", weights.w1_scale).astype(jnp.float32)
    w2_scale = cast("jax.Array", weights.w2_scale).astype(jnp.float32)

    up, down = cfgs.up, cfgs.down
    dims = up.dims
    sub = dims.size_lhs_sublane
    part = cfgs.part_size
    down_part = cfgs.down_part_size
    size_n = down.dims.size_n
    num_parts = cfgs.num_parts
    down_parts = cfgs.down_parts
    w1_num_blocks = w1_scale.shape[1]
    w2_num_blocks = w2_scale.shape[1]

    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, cfgs.tile_m) - 1
    scratch_spec = MlpScratchRefs(
        w1_gate_slots=cast(
            "jax.Array", pltpu.VMEM((num_parts, dims.size_k, part), w1.dtype)
        ),
        w1_up_slots=cast(
            "jax.Array", pltpu.VMEM((num_parts, dims.size_k, part), w1.dtype)
        ),
        w1_gate_scale_slots=cast(
            "jax.Array", pltpu.VMEM((num_parts, w1_num_blocks, 1, part), jnp.float32)
        ),
        w1_up_scale_slots=cast(
            "jax.Array", pltpu.VMEM((num_parts, w1_num_blocks, 1, part), jnp.float32)
        ),
        w2_slots=cast(
            "jax.Array", pltpu.VMEM((down_parts, cfgs.size_inter, down_part), w2.dtype)
        ),
        w2_scale_slots=cast(
            "jax.Array",
            pltpu.VMEM((down_parts, w2_num_blocks, 1, down_part), jnp.float32),
        ),
        inter=cast(
            "jax.Array",
            pltpu.VMEM((cfgs.tile_m // sub, sub, cfgs.size_inter), up.out_dtype),
        ),
        partial_out=cast("jax.Array", pltpu.VMEM((sub, size_n), down.out_dtype)),
        metadata=MetadataRef(
            gm_id_to_group_id=cast("jax.Array", pltpu.SMEM((max_num_gm,), jnp.int32)),
            gm_id_to_m_offset=cast(
                "jax.Array", pltpu.SMEM((max_num_gm + 1,), jnp.int32)
            ),
        ),
        group_start=cast("jax.Array", pltpu.SMEM((1,), jnp.int32)),
        sems=cast("jax.Array", pltpu.SemaphoreType.DMA((num_parts + down_parts,))),
    )

    num_lanes = tpu_info.num_lanes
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
        f"-act_{options.fuse_act}-n_{dims.size_n}-out_n_{size_n}-tm_{cfgs.tile_m}"
        f"-bm_{'_'.join(map(str, cfgs.bucket_ms))}-p_{num_parts}"
        f"-down_parts_{down_parts}"
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    hbm_ref = cast("jax.Array", hbm)
    in_spec = MlpInputRefs(
        lhs=hbm_ref, w1=hbm_ref, w1_scale=hbm_ref, w2=hbm_ref, w2_scale=hbm_ref
    )
    scalar_inputs = MlpScalarRefs(group_sizes=group_sizes, group_offset=group_offset)
    tensor_inputs = MlpInputRefs(
        lhs=lhs, w1=w1, w1_scale=w1_scale, w2=w2, w2_scale=w2_scale
    )
    return pl.pallas_call(
        functools.partial(mlp_kernel_main, cfgs=cfgs),
        out_shape=out_init,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[in_spec],
            out_specs=hbm,
            scratch_shapes=[cast("Any", scratch_spec)],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=name,
        cost_estimate=cost,
    )(scalar_inputs, tensor_inputs)[:size_m, :size_n]
