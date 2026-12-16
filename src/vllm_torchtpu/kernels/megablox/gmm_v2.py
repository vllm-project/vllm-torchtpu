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
import os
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


def _is_gated_act(fuse_act: str | None) -> bool:
    """True for gated activations (2*N rhs split into gate+up), False for None or unary activations."""
    return fuse_act is not None and fuse_act != "relu2_no_mul"


def apply_act_fn(acc: jax.Array, fuse_act: str | None):
    """Applies a fused activation function to the accumulator.

    This function is used when an activation function is fused with the matrix
    multiplication. For gated activations, the input accumulator `acc` contains
    concatenated results for both the 'gate' and 'up' projections (last dim
    2 * tile_n). For unary activations such as ``"relu2_no_mul"``, the last
    dim is ``tile_n``.

    Args:
        acc: The accumulator array.
        fuse_act: The name of the activation function to apply.

    Returns:
        The result of applying the activation function.

    Raises:
        NotImplementedError: If an unsupported `fuse_act` is provided.
    """

    if fuse_act is None:
        return acc
    if fuse_act == "relu2_no_mul":
        # Match Ergo's exact BF16 up_proj rounding -> FP32 ReLU^2 boundary.
        up = acc.astype(jnp.bfloat16).astype(jnp.float32)
        return jnp.square(jax.nn.relu(up)).astype(acc.dtype)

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
    # 1-byte dtypes (FP8/int8) require full 32-row HBM tiling on TPU7x
    # (T(32, 128)(4, 1)); never clamp below the hardware sublane tiling.
    if jax.dtypes.itemsize_bits(dtype) <= 8:
        return size_lhs_sublane
    return min(size_lhs_sublane, size_m)


# Streamed sub-tile UE8M0 weight dequant inside the (N, K) loop eliminates the
# full [tile_k, tile_n] VMEM dequant buffer (16-32 MB -> 0.5-2 MB), unlocking
# larger tile_n (2048/4096) and overlapping VPU dequant with MXU matmul + DMA.
_ERGO_GMM_STREAM_DEQUANT = os.environ.get(
    "ERGO_GMM_STREAM_DEQUANT", "1"
).strip().lower() not in ("0", "false", "no", "off")


def _gmm_v2_bucket_base_128_min_avg() -> int:
    """Opt-in avg tokens/group threshold for promoting bucket_base 64 -> 128."""
    raw = os.environ.get("ERGO_GMM_V2_BUCKET_BASE_128_MIN_AVG", "512").strip()
    val = int(raw) if raw else 512
    return max(1, val)


def _stream_dequant_config(
    size_m: int,
    size_group: int,
    size_k: int,
    tile_k: int,
    tile_n: int,
    rhs_qbs: int | None,
    mxu_size: int,
    *,
    lhs_should_quantize: bool,
    rhs_dequant_before_matmul: bool,
    has_compact_scale: bool,
    fuse_act_factor: int = 1,
) -> tuple[int, int, int] | None:
    """Return ``(deq_k, deq_n, max_tile_n)`` for streamed UE8M0 sub-tile dequant, or None."""
    if (
        not _ERGO_GMM_STREAM_DEQUANT
        or lhs_should_quantize
        or not rhs_dequant_before_matmul
        or not has_compact_scale
        or fuse_act_factor != 1
        or rhs_qbs is None
        or size_group <= 1
    ):
        return None
    min_dk = rhs_qbs * 32  # uint8 compact scale sublane tiling (32 on v6e/v7x)
    if tile_k < min_dk or tile_k % min_dk != 0 or size_k % tile_k != 0:
        return None
    avg_g = size_m / size_group
    if avg_g <= 32:
        # Keep each triple-buffered weight tile <= ~8 MB (tn=2048 for K=8192,
        # tn=4096 for K=4096) so calculate_tiling retains all 4 partial-M
        # buckets (avoiding hot-expert weight reloads under skewed MoE routing).
        pref_k, pref_n, max_tn = 2048, 512, (2048 if tile_k >= 8192 else 4096)
    elif avg_g >= 128:
        pref_k, pref_n, max_tn = 1024, 256, (2048 if tile_k >= 8192 else 4096)
    else:
        # Mid-regime (avg_g ~ 64): single full-K matmul avoids extra fp32 acc adds.
        return None
    deq_k = min(tile_k, max(min_dk, pref_k))
    if tile_k % deq_k != 0:
        deq_k = min_dk
    deq_n = min(tile_n, max(mxu_size, pref_n))
    if tile_n % deq_n != 0:
        deq_n = mxu_size
    return deq_k, deq_n, max_tn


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
    def get_scale_block(
        self, b_id: int, start_n: int, col_size: int, replicate_size: int
    ) -> jax.Array:
        """Returns `[replicate_size, col_size]` scale for one quant block."""
        ...

    @abstractmethod
    def get_bias(self) -> jax.Array: ...

    @abstractmethod
    def get_global_scale(self) -> jax.Array: ...

    @abstractmethod
    def get_norm_scale(self) -> jax.Array: ...


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WeightsRef(RhsRef):
    """Dataclass for a single weights."""

    weight: Any
    scale: Any | None
    bias: Any | None
    global_scale: Any | None = None
    norm_scale: Any | None = None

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
        if self.scale.dtype == jnp.uint8:
            # Compact UE8M0 block scales (MXFP8/MXFP4): decode exponent bytes in
            # VMEM using packed uint16 (BF16 shares FP32's top 16 bits, so this
            # is bit-identical to uint32->fp32->bf16 across all 256 byte values,
            # including subnormal 0 -> 0x0040 = 2^-127, at 2x VPU throughput).
            # Keep shape [num_blocks, 1, tile_n] (~1 MB) for inline broadcast.
            u16 = self.scale[...].astype(jnp.uint16)
            bits = jnp.where(
                u16 == 0,
                jnp.uint16(1 << 6),
                lax.shift_left(u16, jnp.uint16(7)),
            )
            return lax.bitcast_convert_type(bits, jnp.bfloat16)[:, None, :]
        if self.scale.ndim == 2:
            # 3D FP32 scales [E, num_blocks, N] load as 2D [blocks, tile_n] tiles
            # without 8x TPU sublane padding on a size-1 dim (W16-Q1b).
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

    def get_scale_block(
        self, b_id: int, start_n: int, col_size: int, replicate_size: int
    ) -> jax.Array:
        assert self.scale is not None
        if self.scale.ndim == 2 and self.scale.dtype == jnp.float32:
            row = self.scale[...][b_id : b_id + 1, start_n : start_n + col_size]
            return jnp.broadcast_to(row, (replicate_size, col_size))
        return self.get_scale(replicate_size=replicate_size)[
            b_id, :, start_n : start_n + col_size
        ]

    def get_bias(self) -> jax.Array:
        assert self.bias is not None
        return self.bias[...]

    def get_global_scale(self) -> jax.Array:
        assert self.global_scale is not None
        return self.global_scale[...]

    def get_norm_scale(self) -> jax.Array:
        assert self.norm_scale is not None
        return self.norm_scale[...]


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

    def get_scale_block(
        self, b_id: int, start_n: int, col_size: int, replicate_size: int
    ) -> jax.Array:
        s_gate = self.gate.get_scale_block(b_id, start_n, col_size, replicate_size)
        s_up = self.up.get_scale_block(b_id, start_n, col_size, replicate_size)
        return interleave_lane(s_gate, s_up)

    def get_bias(self) -> jax.Array:
        b_gate = self.gate.get_bias()
        b_up = self.up.get_bias()
        return interleave_lane(b_gate, b_up)

    def get_global_scale(self) -> jax.Array:
        g_gate = self.gate.get_global_scale()
        g_up = self.up.get_global_scale()
        return interleave_lane(g_gate, g_up)

    def get_norm_scale(self) -> jax.Array:
        n_gate = self.gate.get_norm_scale()
        n_up = self.up.get_norm_scale()
        return interleave_lane(n_gate, n_up)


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
    expected_m: int | None = None

    @property
    def eff_m(self) -> int:
        if self.expected_m is None:
            return self.size_m
        return max(1, min(self.expected_m, self.size_m))


@dataclasses.dataclass(frozen=True)
class InputConfigs:
    quant_dtype: jnp.dtype | None
    quant_block_size: int
    dtype: jnp.dtype
    has_bias: bool = False
    has_scale: bool = False
    has_global_scale: bool = False
    has_norm_scale: bool = False
    has_compact_scale: bool = False
    compact_scale_is_e8m0: bool = False
    has_3d_fp32_scale: bool = False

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
    has_lhs_scale: bool = False
    return_row_sum_sq: bool = False

    @property
    def num_quant_blocks_per_tile_k(self) -> int:
        return pl.cdiv(self.tiles.tile_k, self.rhs_cfgs.quant_block_size)

    @property
    def out_size_n(self) -> int:
        if _is_gated_act(self.fuse_act):
            return self.dims.size_n // 2
        return self.dims.size_n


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
        if (
            self.cfgs.rhs_cfgs.has_compact_scale
            or self.cfgs.rhs_cfgs.has_3d_fp32_scale
        ):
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
    rhs_norm_scale_spec = None
    if cfgs.rhs_cfgs.has_bias:
        rhs_bias_block_spec = pl.BlockSpec(
            (None, 1, cfgs.tiles.tile_n),
            index_map.rhs_bias_index_map,
        )
    if cfgs.rhs_cfgs.has_scale:
        scale_shape = (None, cfgs.num_quant_blocks_per_tile_k, cfgs.tiles.tile_n)
        if not (
            cfgs.rhs_cfgs.has_compact_scale
            or cfgs.rhs_cfgs.has_3d_fp32_scale
        ):
            scale_shape = (*scale_shape[:-1], 1, scale_shape[-1])
        rhs_scale_block_spec = pl.BlockSpec(
            scale_shape,
            index_map.rhs_scale_index_map,
            pipeline_mode=pl.Buffered(buffer_count=3),
        )
    if cfgs.rhs_cfgs.has_global_scale:
        rhs_global_scale_spec = pl.BlockSpec(
            (None, 1, cfgs.tiles.tile_n), index_map.rhs_bias_index_map
        )
    if cfgs.rhs_cfgs.has_norm_scale:
        rhs_norm_scale_spec = pl.BlockSpec(
            (None, 1, cfgs.tiles.tile_n), index_map.rhs_bias_index_map
        )

    rhs_block_spec = WeightsRef(
        weight=rhs_weight_spec,
        scale=rhs_scale_block_spec,
        bias=rhs_bias_block_spec,
        global_scale=rhs_global_scale_spec,
        norm_scale=rhs_norm_scale_spec,
    )

    out_block_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_n),
        index_map.out_index_map,
    )

    return (lhs_block_spec, rhs_block_spec), out_block_spec


# Define kernels.


def _load_lhs_scale_vmem(
    lhs_scale_ref: jax.Array,  # [n_blocks_1024, 8, 128] f32 in VMEM
    m_offset: jax.Array,
    bucket_m: int,
) -> jax.Array:  # [bucket_m, 1] f32
    """Extract per-row FP32 LHS scales for ``[m_offset : m_offset + bucket_m]``.

    Reads two 1024-element ``(8, 128)`` VREG blocks (statically aligned on the
    sublane/lane axes), aligns the starting row and lane via ``pltpu.roll``,
    and returns ``[bucket_m, 1]`` FP32 for broadcasting across output columns.
    """
    lanes = 128
    b0 = m_offset // 1024
    r_rem = (m_offset // lanes) % 8
    resid = lax.rem(m_offset, jnp.int32(lanes))
    v16 = jnp.concatenate([lhs_scale_ref[b0], lhs_scale_ref[b0 + 1]], axis=0)
    for s in (4, 2, 1):
        v16 = jnp.where((r_rem & s) != 0, pltpu.roll(v16, 16 - s, 0), v16)
    window = v16[:8, :]
    roll_shift = jnp.bitwise_and(lanes - resid, jnp.int32(lanes - 1))
    rot = pltpu.roll(window, roll_shift, 1)
    rot_next = pltpu.roll(rot, 7, 0)
    lane = lax.broadcasted_iota(jnp.int32, window.shape, 1)
    rows = jnp.where(lane < lanes - resid, rot, rot_next)
    return rows.reshape(-1)[:bucket_m][:, None]


def _add_row_sum_sq_vmem(
    row_sum_sq_ref: jax.Array,  # [n_blocks_1024, 8, 128] f32 in VMEM
    m_offset: jax.Array,
    sq_col: jax.Array,  # [bucket_m, 1] f32
    bucket_m: int,
) -> None:
    """Accumulate per-row squared sums ``sq_col`` into VMEM ``[m_offset : m_offset + bucket_m]``.

    Inverse of ``_load_lhs_scale_vmem``: packs ``sq_col`` into an aligned
    ``(8, 128)`` VREG, shifts right by ``m_offset % 128`` (propagating lane
    carries to row + 1) and down by ``(m_offset // 128) % 8`` inside a
    ``(16, 128)`` double-block window, and adds directly into ``b0`` and
    ``b0 + 1``. Guaranteed wrap-free for all ``bucket_m <= 896`` and strictly
    in-bounds when ``row_sum_sq_ref`` has ``cdiv(size_m, 1024) + 1`` blocks.
    """
    s_1024 = jnp.pad(sq_col.T, ((0, 0), (0, 1024 - bucket_m)))
    v_add = s_1024.reshape(8, 128)
    b0 = m_offset >> 10
    off = m_offset & 1023
    r_off = off >> 7
    c_off = off & 127
    z8 = jnp.zeros((8, 128), dtype=jnp.float32)
    v16 = jnp.concatenate([v_add, z8], axis=0)
    rot_c = pltpu.roll(v16, c_off, axis=1)
    lane_iota = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
    stay = jnp.where(lane_iota >= c_off, rot_c, 0.0)
    carry = jnp.where(lane_iota < c_off, rot_c, 0.0)
    shifted = stay + pltpu.roll(carry, 1, axis=0)
    for s in (4, 2, 1):
        shifted = jnp.where(
            (r_off & s) != 0, pltpu.roll(shifted, s, axis=0), shifted
        )
    row_sum_sq_ref[b0] = row_sum_sq_ref[b0] + shifted[:8, :]
    row_sum_sq_ref[b0 + 1] = row_sum_sq_ref[b0 + 1] + shifted[8:, :]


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
    lhs_scale_ref: jax.Array | None = None,
    row_sum_sq_ref: jax.Array | None = None,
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
        sl_cnt = bucket_m // cfgs.dims.size_lhs_sublane
        valid_k = cfgs.dims.size_k % cfgs.tiles.tile_k
        rhs_qbs = cfgs.rhs_cfgs.quant_block_size
        stream_cfg = (
            _stream_dequant_config(
                cfgs.dims.eff_m,
                cfgs.dims.size_group,
                cfgs.dims.size_k,
                cfgs.tiles.tile_k,
                cfgs.tiles.tile_n,
                rhs_qbs,
                mxu_size,
                lhs_should_quantize=cfgs.lhs_cfgs.should_quantize,
                rhs_dequant_before_matmul=cfgs.rhs_cfgs.should_dequantize_before_matmul,
                has_compact_scale=(
                    cfgs.rhs_cfgs.has_compact_scale
                    and isinstance(tiled_rhs_ref, WeightsRef)
                    and tiled_rhs_ref.scale is not None
                    and tiled_rhs_ref.scale.dtype == jnp.uint8
                ),
            )
            if not (is_last_k_step and valid_k != 0)
            else None
        )
        is_sub16_lhs = jax.dtypes.itemsize_bits(cfgs.lhs_cfgs.dtype) < 16
        upcast_sub16_lhs = (
            is_sub16_lhs and cfgs.rhs_cfgs.should_dequantize_before_matmul
        )
        compute_dt = jnp.bfloat16.dtype if upcast_sub16_lhs else cfgs.lhs_cfgs.dtype
        # When streaming sub-tile dequant, slice tiled_lhs_ref per deq_k chunk
        # instead of materializing a full [bucket_m, tile_k] VMEM copy (saves
        # ~7 MiB VMEM at tm=512, K=8192 so mbt=17408 stays spill-free < 57.6 MiB).
        stream_lhs = (
            stream_cfg is not None
            and bucket_m % cfgs.dims.size_lhs_sublane == 0
        )
        tiled_lhs = (
            None
            if stream_lhs
            else tiled_lhs_ref[:sl_cnt, :, :].reshape(bucket_m, cfgs.tiles.tile_k)
        )
        if tiled_lhs is not None and tiled_lhs.dtype != compute_dt:
            tiled_lhs = tiled_lhs.astype(compute_dt)
        if stream_cfg is None:
            tiled_rhs = tiled_rhs_ref.get_weight()
            rhs_tile_n = tiled_rhs.shape[1]
        else:
            tiled_rhs = None
            rhs_tile_n = cfgs.tiles.tile_n

        # This should only be taken in the case where we don't requantize
        # the scales and thus we need to dequantize inside VMEM to avoid small
        # contracting dimmensions
        if cfgs.rhs_cfgs.should_dequantize_before_matmul and stream_cfg is None:
            tiled_rhs_scale = tiled_rhs_ref.get_scale(replicate_size=rhs_qbs).astype(
                compute_dt
            )
            num_blocks = cfgs.num_quant_blocks_per_tile_k
            tiled_rhs_dequant = tiled_rhs.astype(compute_dt).reshape(
                num_blocks, rhs_qbs, rhs_tile_n
            )
            tiled_rhs_dequant = tiled_rhs_dequant * tiled_rhs_scale
            tiled_rhs = tiled_rhs_dequant.reshape(cfgs.tiles.tile_k, rhs_tile_n)
            rhs_qbs = cfgs.tiles.tile_k

        if stream_cfg is None and is_last_k_step and valid_k != 0:
            mask_rhs = lax.broadcasted_iota(jnp.int32, tiled_rhs.shape, 0) < valid_k
            tiled_rhs = jnp.where(mask_rhs, tiled_rhs, 0)

        # Step 2: Matmul.
        lhs_s_vec = (
            _load_lhs_scale_vmem(cast(jax.Array, lhs_scale_ref), m_offset, bucket_m)
            if (cfgs.has_lhs_scale and is_last_k_step)
            else None
        )
        acc_list = []

        if stream_cfg is not None:
            deq_k, deq_n, _ = stream_cfg
            k_blks = deq_k // cast(int, rhs_qbs)
            w_ref = cast(WeightsRef, tiled_rhs_ref).weight
            s_ref = cast(WeightsRef, tiled_rhs_ref).scale
            lhs_sl_cnt = bucket_m // cfgs.dims.size_lhs_sublane
            if is_sub16_lhs and stream_lhs:
                # Invert (K outer, N inner) so each [bucket_m, deq_k] FP8->BF16
                # VPU cast executes 1x per K chunk instead of (tile_n / deq_n)x
                # while keeping live BF16 LHS <= 1 MiB and exact K-order FP32 acc.
                n_ranges = [
                    (start_n, min(rhs_tile_n, start_n + deq_n))
                    for start_n in range(0, rhs_tile_n, deq_n)
                ]
                acc_chunks = [
                    jnp.zeros((bucket_m, end_n - start_n), dtype=cfgs.acc_dtype)
                    for start_n, end_n in n_ranges
                ]
                for start_k in range(0, cfgs.tiles.tile_k, deq_k):
                    end_k = start_k + deq_k
                    kb0 = start_k // cast(int, rhs_qbs)
                    kb1 = end_k // cast(int, rhs_qbs)
                    lhs_blk = (
                        tiled_lhs_ref[:lhs_sl_cnt, :, start_k:end_k]
                        .reshape(bucket_m, deq_k)
                        .astype(compute_dt)
                    )
                    for n_idx, (start_n, end_n) in enumerate(n_ranges):
                        col_size = end_n - start_n
                        u16 = s_ref[kb0:kb1, start_n:end_n].astype(jnp.uint16)
                        bits = jnp.where(
                            u16 == 0,
                            jnp.uint16(1 << 6),
                            lax.shift_left(u16, jnp.uint16(7)),
                        )
                        s_blk = lax.bitcast_convert_type(bits, jnp.bfloat16).astype(
                            compute_dt
                        )[:, None, :]
                        w_blk = (
                            w_ref[start_k:end_k, start_n:end_n]
                            .astype(compute_dt)
                            .reshape(k_blks, cast(int, rhs_qbs), col_size)
                            * s_blk
                        ).reshape(deq_k, col_size)
                        acc_chunks[n_idx] += jnp.matmul(
                            lhs_blk,
                            w_blk,
                            preferred_element_type=jnp.float32,
                        ).astype(cfgs.acc_dtype)
                acc_list.extend(acc_chunks)
            else:
                qbs_i = cast(int, rhs_qbs)
                for start_n in range(0, rhs_tile_n, deq_n):
                    end_n = min(rhs_tile_n, start_n + deq_n)
                    col_size = end_n - start_n
                    acc_n = jnp.zeros((bucket_m, col_size), dtype=cfgs.acc_dtype)
                    for start_k in range(0, cfgs.tiles.tile_k, deq_k):
                        end_k = start_k + deq_k
                        kb0 = start_k // qbs_i
                        kb1 = end_k // qbs_i
                        u16 = s_ref[kb0:kb1, start_n:end_n].astype(jnp.uint16)
                        bits = jnp.where(
                            u16 == 0,
                            jnp.uint16(1 << 6),
                            lax.shift_left(u16, jnp.uint16(7)),
                        )
                        s_blk_2d = lax.bitcast_convert_type(bits, jnp.bfloat16).astype(
                            compute_dt
                        )
                        s_blk = s_blk_2d[:, None, :]
                        w_blk = (
                            w_ref[start_k:end_k, start_n:end_n]
                            .astype(compute_dt)
                            .reshape(k_blks, qbs_i, col_size)
                            * s_blk
                        ).reshape(deq_k, col_size)
                        lhs_blk = (
                            tiled_lhs_ref[:lhs_sl_cnt, :, start_k:end_k].reshape(
                                bucket_m, deq_k
                            )
                            if stream_lhs
                            else tiled_lhs[:, start_k:end_k]
                        )
                        if lhs_blk.dtype != compute_dt:
                            lhs_blk = lhs_blk.astype(compute_dt)
                        prod = jnp.matmul(
                            lhs_blk,
                            w_blk,
                            preferred_element_type=jnp.float32,
                        ).astype(cfgs.acc_dtype)
                        acc_n = acc_n + prod
                    acc_list.append(acc_n)
        elif not cfgs.lhs_cfgs.should_quantize:
            # Unquantized matmul path.
            for start_n in range(0, rhs_tile_n, mxu_size):
                end_n = min(rhs_tile_n, start_n + mxu_size)
                col_size = end_n - start_n

                acc_n = jnp.zeros((bucket_m, col_size), dtype=cfgs.acc_dtype)
                for start_k in range(0, cfgs.tiles.tile_k, rhs_qbs):
                    end_k = min(cfgs.tiles.tile_k, start_k + rhs_qbs)

                    block_acc = jnp.matmul(
                        tiled_lhs[:, start_k:end_k],
                        tiled_rhs[start_k:end_k, start_n:end_n],
                        preferred_element_type=jnp.float32,
                    ).astype(cfgs.acc_dtype)

                    if cfgs.rhs_cfgs.should_dequantize_after_matmul:
                        b_id = start_k // rhs_qbs
                        rhs_scale_replicated = tiled_rhs_ref.get_scale_block(
                            b_id, start_n, col_size, bucket_m
                        )
                        block_acc *= rhs_scale_replicated.astype(cfgs.acc_dtype)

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

                acc_n = jnp.zeros((bucket_m, col_size), dtype=cfgs.acc_dtype)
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
                    ).astype(cfgs.acc_dtype)

                    block_acc *= block_scale.astype(cfgs.acc_dtype)

                    # Apply rhs subchannel scale per quant block.
                    if cfgs.rhs_cfgs.should_dequantize_after_matmul:
                        b_id = start_k // rhs_qbs
                        rhs_scale_replicated = tiled_rhs_ref.get_scale_block(
                            b_id, start_n, col_size, bucket_m
                        )
                        block_acc *= rhs_scale_replicated.astype(cfgs.acc_dtype)

                    acc_n += block_acc
                acc_list.append(acc_n)

        # Step 3: Output post-processing.
        acc = jnp.concatenate(acc_list, axis=1)

        if not is_first_k_step:
            acc += acc_ref[: acc.shape[0]]
        acc_m = acc.shape[0]

        if is_last_k_step:
            if lhs_s_vec is not None:
                # Per-row LHS activation scale commutes with the K reduction.
                acc = acc.astype(jnp.float32) * lhs_s_vec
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

            if cfgs.return_row_sum_sq:
                assert row_sum_sq_ref is not None
                acc_f32 = acc_masked.astype(jnp.float32)
                sq_col = jnp.sum(acc_f32 * acc_f32, axis=1, keepdims=True)
                _add_row_sum_sq_vmem(row_sum_sq_ref, m_offset, sq_col, bucket_m)
                if cfgs.rhs_cfgs.has_norm_scale:
                    acc_masked = acc_f32 * tiled_rhs_ref.get_norm_scale()

            # Write the final output to the output ref.
            tiled_out_ref[:sl_cnt, :, :] = acc_masked.astype(
                tiled_out_ref.dtype
            ).reshape(sl_cnt, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_n)

            # If this is the first tile for grid[n_id, :, :], we initialize the
            # partial out to zeros. Otherwise, partial out from last tile of
            # grid[n_id-1, :, :] can be used and cause numeric issues.
            partial_out_zeros = jnp.zeros_like(partial_out_ref)

            # Accumulate partial output.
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
            safe_last_row = jnp.minimum(last_row, tiled_out_ref.shape[0] - 1)
            partial_out_ref[...] = jnp.where(
                m_end_local % cfgs.dims.size_lhs_sublane == 0,
                partial_out_zeros,
                tiled_out_ref[safe_last_row],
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

        num_k_static = pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k)
        if bucket_m == cfgs.tiles.tile_m or num_k_static > 1:
            lax.cond(
                is_first_k_step,
                lambda: lax.cond(is_last_k_step, matmul_first_last, matmul_first),
                lambda: lax.cond(is_last_k_step, matmul_last, matmul_mid),
            )
        else:
            # Single-K buckets take the direct first+last path, avoiding dead
            # acc_ref branches and 3x redundant MLIR codegen.
            matmul_first_last()

    branches = []
    for bucket_idx in range(cfgs.tiles.tile_m // cfgs.tiles.bucket_base):
        branches.append(functools.partial(run_matmul_step, bucket_idx=bucket_idx))
    bucket_idx = jnp.maximum(m_end_local - 1, 0) // cfgs.tiles.bucket_base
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
    # Roll zero-initialization in 32-row chunks (2.0V vs 1,024V when
    # tile_zero_m=8192) while staying safe for tiny unit-test shapes.
    zero_rows = zero_ref.shape[0]
    if zero_rows >= 32 and zero_rows % 32 == 0:
        z_tile = jnp.zeros((32, num_lanes), dtype=zero_ref.dtype)

        @pl.loop(0, zero_rows, step=32)
        def _zero_init_tile(r):
            zero_ref[pl.ds(r, 32), :] = z_tile
    elif zero_rows >= 16 and zero_rows % 16 == 0:
        z_tile = jnp.zeros((16, num_lanes), dtype=zero_ref.dtype)

        @pl.loop(0, zero_rows, step=16)
        def _zero_init_tile_16(r):
            zero_ref[pl.ds(r, 16), :] = z_tile
    elif zero_rows > 32:
        full_rows = (zero_rows // 32) * 32
        z_tile = jnp.zeros((32, num_lanes), dtype=zero_ref.dtype)

        @pl.loop(0, full_rows, step=32)
        def _zero_init_tile_full(r):
            zero_ref[pl.ds(r, 32), :] = z_tile

        rem = zero_rows - full_rows
        zero_ref[pl.ds(full_rows, rem), :] = jnp.zeros(
            (rem, num_lanes), dtype=zero_ref.dtype
        )
    else:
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
    lhs_scale_ref: jax.Array | None,  # [n_blocks_1024, 8, 128] f32 in VMEM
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
    row_sum_sq_ref: jax.Array | None = None,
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

    if cfgs.return_row_sum_sq:
        assert row_sum_sq_ref is not None
        z8 = jnp.zeros((8, 128), dtype=jnp.float32)
        lax.fori_loop(
            0,
            row_sum_sq_ref.shape[0],
            lambda b, _: row_sum_sq_ref.__setitem__(b, z8),
            None,
        )

    num_k = pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k)
    num_n = pl.cdiv(cfgs.out_size_n, cfgs.tiles.tile_n)

    if cfgs.rhs_cfgs.should_unpack:
        rhs_weight = rhs_ref.weight.bitcast(cfgs.rhs_cfgs.quant_dtype)
        rhs_ref = dataclasses.replace(rhs_ref, weight=rhs_weight)
    if cfgs.rhs_cfgs.has_compact_scale:
        assert rhs_ref.scale is not None
        if not cfgs.rhs_cfgs.compact_scale_is_e8m0:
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

    if _is_gated_act(cfgs.fuse_act):
        rhs_up_ref = jax.tree.map(lambda x: x.at[..., cfgs.out_size_n :], rhs_ref)
        rhs_ref = FusedWeightsRef(gate=rhs_ref, up=rhs_up_ref)

        rhs_spec = FusedWeightsRef(
            gate=rhs_spec,
            up=rhs_spec,
        )

    # Bounded slice requires second last dim to be aligned to the sublane size.
    # rhs_ref uses static tiling thus reshape is not needed.
    lhs_in = lhs_ref.reshape(-1, cfgs.dims.size_lhs_sublane, lhs_ref.shape[-1])
    out_in = out_ref.reshape(-1, cfgs.dims.size_lhs_sublane, out_ref.shape[-1])

    # Execute the inner kernel.
    pipeline_fn = pltpu.emit_pipeline(
        functools.partial(
            inner_kernel,
            cfgs=cfgs,
            lhs_scale_ref=lhs_scale_ref,
            row_sum_sq_ref=row_sum_sq_ref,
        ),
        grid=(num_n, num_gm, num_k),
        in_specs=(lhs_spec, rhs_spec),
        out_specs=out_spec,
    )

    pipeline_fn(
        lhs_in,
        rhs_ref,
        out_in,
        scratches=(partial_out_ref, acc_ref, metadata_ref),
    )

    if cfgs.zero_init:
        zero_out_end(out_ref, cast(jax.Array, semaphore_ref), zero_size, dims=cfgs.dims)


def calculate_tiling(
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None = None,
    *,
    out_dtype: jnp.dtype | None = None,
    lhs_scale_vmem_bytes: int = 0,
    return_row_sum_sq: bool = False,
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
    # For sub-MXU weight-dequant decode (small average tokens per expert m/E),
    # padding every expert to 64 rows wastes MXU/LHS bandwidth and starves
    # tile_n. Using bucket_base=16 (m/E<=16) or 32 (m/E<=32) lifts HBM BW by
    # 1.29-1.34x while keeping partial-M buckets for skewed hot experts.
    min_small_tm = max(16, dims.size_lhs_sublane)
    if (
        rhs_cfgs.should_dequantize_before_matmul
        and not lhs_cfgs.should_quantize
        and dims.size_group > 1
        and dims.size_m >= min_small_tm
    ):
        avg_g = dims.eff_m / dims.size_group
        if avg_g <= 16:
            tile_m = min(tile_m, min_small_tm)
        elif avg_g <= 32:
            tile_m = min(tile_m, max(32, min_small_tm))
    tile_m = min(tile_m, dims.size_m)

    # To avoid stalling MXU, we add some buffer room where tile_n cannot go
    # smaller than 2x of mxu_column_size.
    tile_n_limit = pltpu.get_tpu_info().mxu_column_size * 2
    tile_n_limit = min(tile_n_limit, dims.size_n)

    size_n_per_rhs = dims.size_n
    fuse_act_factor = 1
    if _is_gated_act(fuse_act):
        # When computing a gated activation function, rhs is concatenated along dim n.
        fuse_act_factor = 2
        size_n_per_rhs //= fuse_act_factor
        tile_n_limit //= fuse_act_factor

    def _is_tile_k_quant_block_compatible(tk: int) -> bool:
        if rhs_cfgs.has_3d_fp32_scale:
            # 3D FP32 scale tile has shape (tk // qbs, tile_n); keep sublane
            # dim aligned to 8 (FP32 TPU tile height) unless covering full K.
            return tk % rhs_cfgs.quant_block_size == 0 and (
                tk == dims.size_k
                or (tk // rhs_cfgs.quant_block_size) % 8 == 0
            )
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
        # FP32 per-channel inputs of shape [1, tn]: bias, global_scale, norm_scale.
        num_per_channel = (
            int(rhs_cfgs.has_bias)
            + int(rhs_cfgs.has_global_scale)
            + int(rhs_cfgs.has_norm_scale)
        )
        rhs_per_channel_vmem = num_per_channel * tn * 4
        # Sub-MXU block quantization (e.g. MXFP4/MXFP8 block-32) materializes an
        # unpacked [tk, tn] tile in compute dtype (bf16 for sub-16-bit lhs)
        # inside _matmul before the N loop.
        compute_tile_bytes = max(2, lhs_tile_bytes)
        rhs_dequant_vmem = 0
        if rhs_cfgs.should_dequantize_before_matmul:
            tpu_info_est = pltpu.get_tpu_info()
            mxu_est = tpu_info_est.mxu_column_size
            scfg = _stream_dequant_config(
                dims.eff_m,
                dims.size_group,
                dims.size_k,
                tk,
                tn,
                rhs_cfgs.quant_block_size,
                mxu_est,
                lhs_should_quantize=lhs_cfgs.should_quantize,
                rhs_dequant_before_matmul=rhs_cfgs.should_dequantize_before_matmul,
                has_compact_scale=(
                    rhs_cfgs.has_compact_scale and rhs_cfgs.compact_scale_is_e8m0
                ),
                fuse_act_factor=fuse_act_factor,
            )
            if scfg is not None:
                dk_est, dn_est, _ = scfg
                rhs_dequant_vmem = 2 * dk_est * dn_est * compute_tile_bytes
            else:
                rhs_dequant_vmem = tk * tn * compute_tile_bytes
                # Non-streaming sub-16-bit LHS upcasts tiled_lhs to BF16 in VMEM.
                if lhs_bits < 16 and not lhs_cfgs.should_quantize:
                    lhs_vmem += tm * tk * 2
        rhs_vmem = fuse_act_factor * (
            3 * rhs_weight_vmem
            + 3 * rhs_scale_vmem
            + 2 * rhs_per_channel_vmem
            + rhs_dequant_vmem
        )

        # 3. Accumulator
        acc_cols = fuse_act_factor * tn
        acc_dtype_bytes = 2 if lhs_cfgs.quant_dtype is not None else 4
        acc_vmem = tm * acc_cols * acc_dtype_bytes

        # 4. Output tile (double-buffered) + partial_out_ref scratch tile
        eff_out_dtype = out_dtype if out_dtype is not None else lhs_cfgs.dtype
        out_dtype_bytes = jax.dtypes.itemsize_bits(eff_out_dtype) // 8
        out_vmem = (2 * tm + dims.size_lhs_sublane) * tn * out_dtype_bytes

        # 5. Optional row_sum_sq VMEM output + Mosaic scratch
        row_sum_sq_out_vmem = (
            (pl.cdiv(dims.size_m, 1024) + 1) * 8 * 128 * 4
            if return_row_sum_sq
            else 0
        )
        # Mosaic reserves ~512 KiB of scoped VMEM for DMA descriptors & compiler temps.
        mosaic_scratch_vmem = 512 * 1024

        return (
            lhs_vmem
            + lhs_scale_vmem_bytes
            + rhs_vmem
            + acc_vmem
            + out_vmem
            + row_sum_sq_out_vmem
            + mosaic_scratch_vmem
        )

    # Multiple k tiles will introduce accumulation overhead. Thus, we first try
    # to fit the tensors into vmem by only adjusting tile_n.
    # Decrease tile_n until total memory fits in vmem limit.
    while (
        _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
        and tile_n > tile_n_limit
    ):
        num_n_tiles += 1
        tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles

    # When dequantizing sub-MXU weights in VMEM, nudge num_n_tiles up to the
    # next exact num_lanes-aligned divisor so we avoid padded tail columns and
    # leave VMEM headroom for larger partial-M buckets (e.g. 256/512 vs 64).
    if (
        rhs_cfgs.should_dequantize_before_matmul
        and tile_n > tile_n_limit
        and size_n_per_rhs % tile_n != 0
    ):
        for cand_tiles in range(num_n_tiles + 1, num_n_tiles * 2 + 1):
            if size_n_per_rhs % cand_tiles == 0:
                cand_n = size_n_per_rhs // cand_tiles
                if cand_n >= tile_n_limit and cand_n % num_lanes == 0:
                    num_n_tiles = cand_tiles
                    tile_n = cand_n
                    break

    scfg_tn = _stream_dequant_config(
        dims.eff_m,
        dims.size_group,
        dims.size_k,
        tile_k,
        tile_n,
        rhs_cfgs.quant_block_size,
        pltpu.get_tpu_info().mxu_column_size,
        lhs_should_quantize=lhs_cfgs.should_quantize,
        rhs_dequant_before_matmul=rhs_cfgs.should_dequantize_before_matmul,
        has_compact_scale=(
            rhs_cfgs.has_compact_scale and rhs_cfgs.compact_scale_is_e8m0
        ),
        fuse_act_factor=fuse_act_factor,
    )
    if (
        scfg_tn is not None
        and tile_n > scfg_tn[2]
        and size_n_per_rhs % scfg_tn[2] == 0
        and scfg_tn[2] >= tile_n_limit
    ):
        num_n_tiles = size_n_per_rhs // scfg_tn[2]
        tile_n = scfg_tn[2]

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
    max_num_buckets = 4 if pl.cdiv(dims.size_k, tile_k) == 1 else 1
    eff_base128_min_avg = _gmm_v2_bucket_base_128_min_avg()
    if (
        rhs_cfgs.should_dequantize_before_matmul
        and max_num_buckets > 1
        and tile_m == 64
        and dims.eff_m >= max(512, dims.size_group * eff_base128_min_avg)
        and _gmm_vmem_estimate(128, tile_n, tile_k) <= vmem_limit_bytes
    ):
        tile_m = 128
    # For native W8A8 large-m prefill (m/E >= 512), halving tile_n (e.g.
    # 2048->1024) unlocks tile_m=512 (4x weight reuse -> +12.6% TF/core).
    if (
        lhs_cfgs.should_quantize
        and rhs_cfgs.should_dequantize_after_matmul
        and max_num_buckets > 1
        and tile_m == 128
        and dims.eff_m >= max(512, dims.size_group * 512)
        and tile_n >= tile_n_limit * 2
        and tile_n % (num_lanes * 2) == 0
        and _gmm_vmem_estimate(256, tile_n, tile_k) > vmem_limit_bytes
        and _gmm_vmem_estimate(512, tile_n // 2, tile_k) <= vmem_limit_bytes
    ):
        tile_n //= 2
    max_tile_m = 896 if (lhs_scale_vmem_bytes > 0 or return_row_sum_sq) else dims.size_m
    bucket_base = tile_m
    for _ in range(1, max_num_buckets):
        new_tile_m = tile_m + bucket_base
        if new_tile_m > dims.size_m or new_tile_m > max_tile_m:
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
    expected_m: int | None = None,
    out_dtype: jnp.dtype | None = None,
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
        if rhs_scale.ndim == 3 and rhs_scale.dtype in (jnp.uint8, jnp.float32):
            scale_shape = (size_group, num_quant_blocks, size_n)
        assert rhs_scale.shape == scale_shape
        assert size_k % num_quant_blocks == 0

    assert group_offset.shape == (1,)

    size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m)
    if out_dtype is not None:
        size_lhs_sublane = max(
            size_lhs_sublane, _get_lhs_sublane_size(jnp.dtype(out_dtype), size_m)
        )
    if _is_gated_act(fuse_act):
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
        expected_m=expected_m,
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
    if cfgs.has_lhs_scale:
        lhs_bytes += dims.size_m * fp32_bytes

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
    if cfgs.return_row_sum_sq:
        out_bytes += dims.size_m * fp32_bytes

    total_bytes = lhs_bytes + rhs_bytes + out_bytes

    return pl.CostEstimate(
        flops=flops,
        bytes_accessed=total_bytes,
        transcendentals=0,
    )


def get_scope_name(cfgs: GmmConfigs) -> str:
    dims = cfgs.dims
    tiles = cfgs.tiles
    sumsq_tag = "-sumsq" if cfgs.return_row_sum_sq else ""
    fp8_tag = "-fp8lhs" if cfgs.has_lhs_scale else ""
    return (
        f"gmm_v2-g_{dims.size_group}-m_{dims.size_m}-k_{dims.size_k}-act_{cfgs.fuse_act}"
        f"-n_{dims.size_n}-tm_{tiles.tile_m}-tk_{tiles.tile_k}-tn_{tiles.tile_n}"
        f"{sumsq_tag}{fp8_tag}"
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
    out_rms_norm_scale: jax.Array | None = None,
    expected_m: int | None = None,
    has_lhs_scale: bool = False,
    return_row_sum_sq: bool = False,
):
    """Fills the GMM config for the GMM kernel."""

    packing_factor = get_packing_factor(rhs.dtype, rhs_quant_dtype)
    eff_out_dtype = jnp.dtype(out_dtype) if out_dtype is not None else None

    dims = validate_inputs(
        lhs,
        rhs,
        rhs_scale,
        rhs_bias,
        group_sizes,
        group_offset,
        fuse_act,
        packing_factor,
        expected_m=expected_m,
        out_dtype=eff_out_dtype,
    )

    if rhs_scale is not None:
        has_scale = True
        rhs_quant_dtype = rhs_quant_dtype or rhs.dtype
        num_blocks = rhs_scale.shape[1]
        block_size = dims.size_k // num_blocks
    else:
        has_scale = False
        block_size = dims.size_k

    has_compact_scale = (
        rhs_scale is not None
        and rhs_scale.ndim == 3
        and rhs_scale.dtype == jnp.uint8
    )
    has_3d_fp32_scale = (
        rhs_scale is not None
        and rhs_scale.ndim == 3
        and rhs_scale.dtype == jnp.float32
    )
    rhs_cfgs = InputConfigs(
        quant_dtype=rhs_quant_dtype,
        quant_block_size=block_size,
        dtype=rhs.dtype,
        has_bias=rhs_bias is not None,
        has_scale=has_scale,
        has_global_scale=rhs_global_scale is not None,
        has_norm_scale=out_rms_norm_scale is not None,
        has_compact_scale=has_compact_scale,
        compact_scale_is_e8m0=(
            has_compact_scale
            and rhs_global_scale is None
            and block_size == 32
            and rhs_quant_dtype in (jnp.float8_e4m3fn, jnp.float4_e2m1fn)
        ),
        has_3d_fp32_scale=has_3d_fp32_scale,
    )

    lhs_q_dtype = None
    if (
        maybe_quantize_lhs
        and rhs_cfgs.should_dequantize_after_matmul
        and jax.dtypes.itemsize_bits(lhs.dtype) >= 16
    ):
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
        out_dtype = (
            jnp.bfloat16.dtype
            if jax.dtypes.itemsize_bits(lhs.dtype) < 16
            else lhs.dtype
        )

    if acc_dtype is None:
        if lhs_cfgs.quant_dtype is None:
            acc_dtype = jnp.float32.dtype
        else:
            # Input quantization requires elementwise ops which can put pressure on
            # VPUs. Using faster bf16 hardware during accumulation can help offset the
            # pressure.
            acc_dtype = jnp.bfloat16.dtype

    lhs_scale_vmem_bytes = (
        (pl.cdiv(dims.size_m, 1024) + 1) * 1024 * 4 * int(has_lhs_scale)
    )
    if isinstance(tile_info, TileSizes):
        tiles = tile_info
    elif tile_info is calculate_tiling:
        tiles = calculate_tiling(
            dims,
            lhs_cfgs,
            rhs_cfgs,
            vmem_limit_bytes,
            fuse_act,
            out_dtype=jnp.dtype(out_dtype),
            lhs_scale_vmem_bytes=lhs_scale_vmem_bytes,
            return_row_sum_sq=return_row_sum_sq,
        )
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
        has_lhs_scale=has_lhs_scale,
        return_row_sum_sq=return_row_sum_sq,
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


def _gmm_v2_impl(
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
    out_rms_norm_scale: jax.Array | None = None,
    expected_m: int | None = None,
    lhs_scale: jax.Array | None = None,
    return_row_sum_sq: bool = False,
):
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

    # The kernel reshapes lhs/out by its sublane block, so pad rows up to it.
    # The extra rows sit past every group, so they add no work, and they are
    # sliced back off the output below.
    size_m = lhs.shape[0]
    size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m)
    if preferred_element_type is not None:
        size_lhs_sublane = max(
            size_lhs_sublane,
            _get_lhs_sublane_size(jnp.dtype(preferred_element_type), size_m),
        )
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
        out_rms_norm_scale=out_rms_norm_scale,
        expected_m=expected_m,
        has_lhs_scale=lhs_scale is not None,
        return_row_sum_sq=return_row_sum_sq,
    )
    dims = cfgs.dims
    tiles = cfgs.tiles

    lhs_scale_3d: jax.Array | None = None
    lhs_scale_spec = None
    if lhs_scale is not None:
        if _is_gated_act(fuse_act):
            raise NotImplementedError(
                f"lhs_scale is not supported with gated fuse_act={fuse_act!r}"
            )
        if tiles.tile_m > 896:
            raise ValueError(
                f"lhs_scale requires tile_m <= 896 for single-VREG 8x128 scale "
                f"window; got tile_m={tiles.tile_m}"
            )
        ls_flat = lhs_scale.reshape(-1).astype(jnp.float32)
        if ls_flat.shape[0] != size_m:
            raise ValueError(
                f"lhs_scale must have {size_m} elements matching lhs.shape[0]; "
                f"got shape {lhs_scale.shape}"
            )
        n_scale_blocks = pl.cdiv(dims.size_m, 1024) + 1
        pad_len = n_scale_blocks * 1024 - size_m
        if pad_len > 0:
            ls_flat = jnp.pad(ls_flat, (0, pad_len))
        lhs_scale_3d = ls_flat.reshape(n_scale_blocks, 8, 128)
        lhs_scale_spec = pl.BlockSpec(memory_space=pltpu.VMEM)

    # Prepare block specs.
    rhs_scale_spec = rhs_bias_spec = rhs_global_scale_spec = None
    rhs_norm_scale_spec = None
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
    if return_row_sum_sq:
        if _is_gated_act(fuse_act):
            raise NotImplementedError(
                f"return_row_sum_sq is not supported with gated fuse_act={fuse_act!r}"
            )
        if tiles.tile_m > 896:
            raise ValueError(
                f"return_row_sum_sq requires tile_m <= 896 for single-VREG 8x128 "
                f"window; got tile_m={tiles.tile_m}"
            )
        if dims.size_n % tiles.tile_n != 0:
            raise ValueError(
                f"return_row_sum_sq requires size_n ({dims.size_n}) divisible by "
                f"tile_n ({tiles.tile_n})"
            )
    if out_rms_norm_scale is not None:
        if not return_row_sum_sq:
            raise ValueError("out_rms_norm_scale requires return_row_sum_sq")
        norm_shape = (dims.size_group, 1, dims.size_n)
        if out_rms_norm_scale.ndim == 2:
            out_rms_norm_scale = out_rms_norm_scale[:, None, :]
        out_rms_norm_scale = out_rms_norm_scale.astype(jnp.float32)
        if out_rms_norm_scale.shape != norm_shape:
            raise ValueError(
                f"out_rms_norm_scale must have shape {list(norm_shape)}; got "
                f"{out_rms_norm_scale.shape}"
            )
        rhs_norm_scale_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if rhs_scale is not None:
        if not cfgs.rhs_cfgs.has_compact_scale:
            rhs_scale = rhs_scale.astype(jnp.float32)
        rhs_scale_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if rhs_bias is not None:
        rhs_bias = rhs_bias.astype(jnp.float32)
        rhs_bias_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    # Initialize scratch shapes.
    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, tiles.tile_m) - 1
    acc_cols = 2 * tiles.tile_n if _is_gated_act(cfgs.fuse_act) else tiles.tile_n
    scratch_shapes: list[Any] = [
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
        weight=rhs,
        scale=rhs_scale,
        bias=rhs_bias,
        global_scale=rhs_global_scale,
        norm_scale=out_rms_norm_scale,
    )

    if return_row_sum_sq:
        n_sq_blocks = pl.cdiv(dims.size_m, 1024) + 1
        out_shape_spec: Any = (
            out_init,
            jax.ShapeDtypeStruct((n_sq_blocks, 8, 128), jnp.float32),
        )
        out_specs_arg: Any = (
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        )

        def _kernel_entry(
            gs_r, go_r, lhs_r, rhs_r, ls_r, out_r, sq_r,
            p_r, acc_r, meta_r, z_r, sem_r,
        ):
            kernel_main(
                gs_r, go_r, lhs_r, rhs_r, ls_r, out_r,
                p_r, acc_r, meta_r, z_r, sem_r,
                cfgs=cfgs,
                row_sum_sq_ref=sq_r,
            )
    else:
        out_shape_spec = out_init
        out_specs_arg = pl.BlockSpec(memory_space=pltpu.HBM)
        _kernel_entry = functools.partial(kernel_main, cfgs=cfgs)

    res = pl.pallas_call(
        _kernel_entry,
        out_shape=out_shape_spec,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                WeightsRef(
                    weight=pl.BlockSpec(memory_space=pltpu.HBM),
                    scale=rhs_scale_spec,
                    bias=rhs_bias_spec,
                    global_scale=rhs_global_scale_spec,
                    norm_scale=rhs_norm_scale_spec,
                ),
                lhs_scale_spec,
            ],
            out_specs=out_specs_arg,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=get_scope_name(cfgs),
        cost_estimate=get_cost_estimate(cfgs),
        metadata=get_metadata(cfgs),
    )(group_sizes, group_offset, lhs, rhs_weights, lhs_scale_3d)
    if return_row_sum_sq:
        mat_out, row_sum_sq_3d = res
        return (
            mat_out[:size_m, : cfgs.out_size_n],
            row_sum_sq_3d.reshape(-1)[:size_m],
        )
    return res[:size_m, : cfgs.out_size_n]


_GMM_V2_STATIC_ARGNAMES = [
    "tile_info",
    "vmem_limit_bytes",
    "precision",
    "preferred_element_type",
    "acc_dtype",
    "maybe_quantize_lhs",
    "zero_initialize",
    "fuse_act",
    "rhs_quant_dtype",
    "expected_m",
]


@jax.jit(static_argnames=_GMM_V2_STATIC_ARGNAMES)
def gmm_v2(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    rhs_scale: jax.Array | None = None,
    rhs_bias: jax.Array | None = None,
    group_offset: jax.Array | None = None,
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
    out_rms_norm_scale: jax.Array | None = None,
    expected_m: int | None = None,
    lhs_scale: jax.Array | None = None,
) -> jax.Array:
    return _gmm_v2_impl(
        lhs=lhs,
        rhs=rhs,
        group_sizes=group_sizes,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
        tile_info=tile_info,
        vmem_limit_bytes=vmem_limit_bytes,
        precision=precision,
        preferred_element_type=preferred_element_type,
        acc_dtype=acc_dtype,
        maybe_quantize_lhs=maybe_quantize_lhs,
        zero_initialize=zero_initialize,
        fuse_act=fuse_act,
        rhs_quant_dtype=rhs_quant_dtype,
        rhs_global_scale=rhs_global_scale,
        out_rms_norm_scale=out_rms_norm_scale,
        expected_m=expected_m,
        lhs_scale=lhs_scale,
        return_row_sum_sq=False,
    )


@jax.jit(static_argnames=_GMM_V2_STATIC_ARGNAMES)
def gmm_v2_with_row_sum_sq(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    rhs_scale: jax.Array | None = None,
    rhs_bias: jax.Array | None = None,
    group_offset: jax.Array | None = None,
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
    out_rms_norm_scale: jax.Array | None = None,
    expected_m: int | None = None,
    lhs_scale: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run stock-tiled ``gmm_v2`` (e.g. ``tn=2048, tk=4096``) returning ``(out_scaled, row_sum_sq)``.

    When ``out_rms_norm_scale`` is supplied, computes pre-scale squared row sums
    into a tiny VMEM buffer and applies ``out_rms_norm_scale`` in FP32 before
    storing ``out_scaled``, allowing callers to fold ``rsqrt(sum_sq/H + eps)``
    into downstream MoE combine weights and eliminate ``expert_major_rms_norm``
    and its extra ``[M, H]`` HBM tensor without forcing ``tile_n == size_n``.
    """
    return _gmm_v2_impl(
        lhs=lhs,
        rhs=rhs,
        group_sizes=group_sizes,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
        tile_info=tile_info,
        vmem_limit_bytes=vmem_limit_bytes,
        precision=precision,
        preferred_element_type=preferred_element_type,
        acc_dtype=acc_dtype,
        maybe_quantize_lhs=maybe_quantize_lhs,
        zero_initialize=zero_initialize,
        fuse_act=fuse_act,
        rhs_quant_dtype=rhs_quant_dtype,
        rhs_global_scale=rhs_global_scale,
        out_rms_norm_scale=out_rms_norm_scale,
        expected_m=expected_m,
        lhs_scale=lhs_scale,
        return_row_sum_sq=True,
    )
