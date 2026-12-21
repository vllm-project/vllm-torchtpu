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
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import stacked as stacked_ops
from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.kernels.megablox import scale_pairs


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
    return gate_up_act(acc_gate, acc_up, fuse_act)


def gate_up_act(acc_gate: jax.Array, acc_up: jax.Array, fuse_act: str) -> jax.Array:
    """The fused activation of apply_act_fn on separate gate and up values."""
    match fuse_act:
        case "silu":
            return jax.nn.silu(acc_gate) * acc_up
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


# Largest lhs bucket fed to the MXU as fp8 (see fp8_rhs_feed_dtype). Its
# matmuls per 128-deep quant block re-stream the lhs rows, which binds from
# 64 rows on (a tie with bf16 there). Crossover measured on tpu7x MXU timings.
FP8_RHS_MAX_BUCKET_M = 48
# Decode tile_m on the fp8 rhs feed (replaces tile_m 64): on tpu7x, rows up to
# it cost no more than one row.
FP8_RHS_TILE_M = 32
# Decode buffers past FP8_RHS_TILE_M hold few rows per local expert (EP leaves
# each core ~1/EP of size_m), so tiles keep the fp8 feed for small groups and
# one bf16 bucket for the rest: bf16 rows are free until the weight push stops
# binding, so finer bf16 buckets would only grow the program.
FP8_DECODE_TILE_M = 128
FP8_DECODE_BUCKETS = (16, 32, 48, FP8_DECODE_TILE_M)
# Largest routed buffer given decode tiles (e.g. 64 requests x 8 tokens x
# top-4); prefill chunks above it keep the MXU-bound tiling.
FP8_DECODE_MAX_M = 2048
# Up to this size_m local groups stay within FP8_RHS_TILE_M rows, so the
# small-m tiles (2 fp8 buckets, a third of the program) serve them.
FP8_SMALL_DECODE_MAX_M = 512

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


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WeightsRef(RhsRef):
    """Dataclass for a single weights."""

    weight: Any
    scale: Any | None
    bias: Any | None

    def get_weight(self) -> jax.Array:
        return self.weight[...]

    def get_scale(self, replicate_size: int | None = None) -> jax.Array:
        assert self.scale is not None
        if replicate_size is not None:
            # Perform zero-stride load for efficient broadcasting across sublanes.
            return self.scale[:, pl.ds(0, replicate_size, 0), :]
        return self.scale[...]

    def get_bias(self) -> jax.Array:
        assert self.bias is not None
        return self.bias[...]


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
    # Ascending row counts a tile's matmul is compiled for, ending at tile_m;
    # empty means the multiples of bucket_base.
    buckets: tuple[int, ...] = ()
    # Weight blocks the rhs pipeline keeps in flight.
    rhs_buffer_count: int = 3

    @property
    def bucket_sizes(self) -> tuple[int, ...]:
        if self.buckets:
            return self.buckets
        num = self.tile_m // self.bucket_base
        return tuple(self.bucket_base * (i + 1) for i in range(num))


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
    # lhs only: the rows arrive as e4m3 with a per-row f32 scale [m, 1]
    # (gmm_v2's lhs_row_scale). `dtype` then stays the logical bf16, so every
    # dtype-keyed choice (work dtype, rhs feed, W8A8 buckets, default out
    # dtype) is the bf16 call's; only the lhs VMEM and DMA are 1 byte/elt.
    prequantized_fp8: bool = False
    # rhs only: the block scales stay bf16 pairs (scale_pairs) and the fp8 x fp8
    # body widens each tile's in VMEM (_packed_scale_ok).
    scale_packed: bool = False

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


layer_kernel = stacked_ops.layer_kernel
layer_view = stacked_ops.layer_view
_layer_index = stacked_ops.layer_index


def _check_f32_scales(*scales) -> None:
    stacked_ops.check_dtype(jnp.float32, *scales)


def fp8_rhs_feed_dtype(
    lhs_cfgs: InputConfigs, rhs_cfgs: InputConfigs
) -> jnp.dtype | None:
    """fp8 dtype that holds fp4 rhs exactly and multiplies bf16 lhs natively.

    Feeding it to the MXU (scale applied after the matmul) halves the weight
    pushes of the bf16 dequantize-before-matmul path, which bind at skinny m.
    """
    fp8 = jnp.float8_e4m3fn.dtype
    rhs_q = rhs_cfgs.quant_dtype
    tpu_info = pltpu.get_tpu_info()
    if (
        rhs_cfgs.should_dequantize_before_matmul
        # Lane-aligned blocks only: narrower ones would mean tiny-K matmuls.
        and rhs_cfgs.quant_block_size % tpu_info.num_lanes == 0
        and not lhs_cfgs.should_quantize
        and rhs_q is not None
        and jnp.issubdtype(rhs_q, jnp.floating)
        and jax.dtypes.itemsize_bits(rhs_q) == 4
        and tpu_info.is_matmul_supported(lhs_cfgs.dtype, fp8)
    ):
        return fp8
    return None


def _weight_layer_kernel(kernel, num_prefetch: int, stacked: tuple):
    """stacked.layer_kernel for WeightsRef operands whose weight is an [L, ...] stack but whose scale is already the
    layer's own (unpack_layer of a bf16-pair stack): only `weight` (and a stacked bias) is read at row `layer`."""
    import dataclasses as _dc  # noqa: PLC0415

    def wrapped(*refs, **kw):
        pre = refs[:num_prefetch]
        layer = refs[num_prefetch][0]
        rest = list(refs[num_prefetch + 1:])
        for i in stacked:
            w = rest[i]
            rest[i] = _dc.replace(w, weight=w.weight.at[layer],
                                  bias=None if w.bias is None else w.bias.at[layer])
        return kernel(*pre, *rest, **kw)

    if hasattr(kernel, "keywords"):
        wrapped.keywords = kernel.keywords
    return wrapped


def _f32_scale_layer(rhs_scale, rhs, layer):
    """_f32_scale under stacks: a bf16-pair [L, ...] scale stack unpacked at row `layer` only (scale_pairs.unpack_layer,
    the layer's own f32 [G, B, 1, N]; the weight stays stacked); f32 stacks / per-layer scales as _f32_scale."""
    if rhs_scale is None:
        return None
    if layer is not None and scale_pairs.is_packed(rhs_scale) and rhs_scale.ndim == rhs.ndim + 1:
        assert rhs.dtype == jnp.float4_e2m1fn, (rhs.dtype, rhs_scale.dtype)
        return scale_pairs.unpack_layer(rhs_scale, layer)
    return _f32_scale(rhs_scale, rhs)


def _scale_stacked(rhs_scale, rhs) -> bool:
    """Whether a stacked call's scale is still an [L, ...] stack (rhs [L, G, K, N], scale [L, G, B, 1, N]) or
    already the layer's own (unpack_layer)."""
    return rhs_scale is not None and rhs_scale.ndim == rhs.ndim + 1


def _f32_scale(rhs_scale: jax.Array, rhs: jax.Array) -> jax.Array:
    """Scales stored as bf16 pairs (scale_pairs) unpacked to gmm_v2's f32 layout:
    one pass over the scales per call, which the decode stream kernel avoids."""
    if scale_pairs.is_packed(rhs_scale):
        # Only the NVFP4 requant writes bf16 pairs; no other scale is int32.
        assert rhs.dtype == jnp.float4_e2m1fn, (rhs.dtype, rhs_scale.dtype)
        return scale_pairs.unpack_experts(rhs_scale)
    return rhs_scale


def requantize_fp8_colscale(
    w: jax.Array,  # fp4 [tile_k, tile_n]
    block_scale: jax.Array,  # f32 [tile_k // qbs, tile_n] or [tile_k // qbs, 1, tile_n]
    qbs: int,
    work_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Re-expresses per-K-block scaled fp4 as e4m3 with one scale per column.

    Returns (w8, col_scale [1, tile_n] f32) with w8 * col_scale ~= w * block_scale,
    so the tile is a single full-depth fp8 matmul scaled once at the end,
    without the per-block f32 accumulate of the per-block fp8 feed. A 2-D
    block_scale (one row per block: the scale tiles of fp8-x-fp8-only calls,
    generate_block_specs) gives the same values with the scale math on 1/8
    of the vregs of the [blocks, 1, tile_n] layout.
    """
    fp8 = jnp.float8_e4m3fn
    w_max = float(jnp.finfo(w.dtype).max)
    dense = block_scale.ndim == 2
    col_max = jnp.max(block_scale, axis=0, keepdims=dense)  # [1, tile_n]
    col_scale = col_max * (w_max / float(jnp.finfo(fp8).max))
    ratio = (block_scale / jnp.where(col_scale == 0, 1.0, col_scale)).astype(
        work_dtype
    )
    if dense:
        ratio = ratio[:, None, :]
    num_blocks, tile_n = block_scale.shape[0], w.shape[1]
    w_blocks = w.astype(work_dtype).reshape(num_blocks, qbs, tile_n) * ratio
    return w_blocks.reshape(-1, tile_n).astype(fp8), col_scale


def quantize_rows_fp8(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-row e4m3 quantization: returns (x8, row_scale [m, 1] f32)."""
    fp8 = jnp.float8_e4m3fn
    amax = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(jnp.float32)
    row_scale = amax / float(jnp.finfo(fp8).max)
    inv = jnp.where(row_scale == 0, 0.0, 1.0 / row_scale).astype(x.dtype)
    return (x * inv).astype(fp8), row_scale


def _packed_half_tiles(cfgs: "GmmConfigs") -> int:
    """n tiles per half of a bf16-pair scale's columns (no fused activation)."""
    return cfgs.dims.size_n // 2 // cfgs.tiles.tile_n


def _w8a8_only(cfgs: "GmmConfigs") -> bool:
    """Whether every bucket of the call runs the fp8 x fp8 body."""
    return all(
        cfgs.fp8_rhs_dtype(b) is None and cfgs.uses_fp8_w8a8(b)
        for b in cfgs.tiles.bucket_sizes
    )


def _w8a8_block_scale(tiled_rhs_ref: "RhsRef", cfgs: "GmmConfigs") -> jax.Array:
    """The rhs tile's f32 block scales [num_blocks, tile_n (x2 fused)]: read,
    or widened from bf16 pairs (exact, so the same values either way). Fused
    gate/up tiles share words (gate low, up high: w13's columns n and n + N/2)."""
    if not cfgs.rhs_cfgs.scale_packed:
        return tiled_rhs_ref.get_scale()
    if isinstance(tiled_rhs_ref, FusedWeightsRef):
        words = tiled_rhs_ref.gate.scale[...]
        return interleave_lane(
            scale_pairs.unpack_half(words, high=False),
            scale_pairs.unpack_half(words, high=True),
        )
    words = tiled_rhs_ref.scale[...]
    high = pl.program_id(0) >= _packed_half_tiles(cfgs)
    bits = jnp.where(
        high, words & jnp.int32(-65536), lax.shift_left(words, jnp.int32(16))
    )
    return lax.bitcast_convert_type(bits, jnp.float32)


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

    def fp8_rhs_dtype(self, bucket_m: int) -> jnp.dtype | None:
        """fp8 dtype to feed the MXU this bucket's rhs in, or None for bf16."""
        if bucket_m > FP8_RHS_MAX_BUCKET_M:
            return None
        return fp8_rhs_feed_dtype(self.lhs_cfgs, self.rhs_cfgs)

    def uses_fp8_w8a8(self, bucket_m: int) -> bool:
        """Whether this prefill bucket runs fp8 x fp8 (TPU_GMM_FP8_W8A8):
        rhs requantized per column, lhs per row. Large-m tiles bind on the
        MXU's lhs stream, which fp8 halves (fp8 rhs alone does not help).
        Buckets of at most FP8_RHS_MAX_BUCKET_M rows keep the fp8 rhs feed."""
        return (
            envs.TPU_GMM_FP8_W8A8
            and bucket_m > FP8_RHS_MAX_BUCKET_M
            and self.dims.size_m > FP8_DECODE_MAX_M
            and fp8_rhs_feed_dtype(self.lhs_cfgs, self.rhs_cfgs) is not None
            and pltpu.get_tpu_info().is_matmul_supported(
                jnp.float8_e4m3fn.dtype, jnp.float8_e4m3fn.dtype
            )
        )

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

    def lhs_row_scale_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
        # The lhs tile's rows; one scale per row whatever the k tile.
        rows, _, _ = self.lhs_index_map(n_id, gm_id, 0)
        return (rows, 0, 0)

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
        if self.cfgs.rhs_cfgs.scale_packed and self.cfgs.fuse_act is None:
            # Columns n and n + N/2 share a word: tile n_id's words are those
            # of tile n_id mod (N/2 / tile_n), in the half _w8a8_block_scale picks.
            n_id = n_id % _packed_half_tiles(self.cfgs)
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


def _scale_buffering(tile_m: int) -> pl.Buffered:
    """Decode tiles queue the scale blocks ahead of the weight stream.

    A decode step is DMA-bound, and a scale block refetched only one step ahead
    left the weight stream idle at every grid step: tpu7x, NVFP4 experts with
    per-128 scales, 10.4 -> 9.5 us per touched expert (9.0 us of pure weight
    streaming). Prefill tiles are MXU-bound and stay double-buffered.
    """
    if tile_m <= FP8_DECODE_TILE_M:
        return pl.Buffered(buffer_count=3, use_lookahead=True)
    return pl.Buffered(buffer_count=2)


def lhs_row_scale_block_spec(
    metadata_ref: MetadataRef, cfgs: GmmConfigs, width: int = 1
) -> pl.BlockSpec:
    """The pre-quantized lhs's f32 row scales [m // sublane, sublane, w]
    (w = 1, or the lane width when the scales come lane-broadcast from the
    SparseCore gather; column 0 is the scale): the lhs tile's rows (see
    InputConfigs.prequantized_fp8)."""
    index_map = IndexMaps(metadata_ref, cfgs)
    bounded_slice_gm = pl.BoundedSlice(cfgs.tiles.tile_m // cfgs.dims.size_lhs_sublane)
    return pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, width),
        index_map.lhs_row_scale_index_map,
    )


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
        pipeline_mode=pl.Buffered(buffer_count=cfgs.tiles.rhs_buffer_count),
    )
    rhs_scale_block_spec = rhs_bias_block_spec = None
    if cfgs.rhs_cfgs.has_bias:
        rhs_bias_block_spec = pl.BlockSpec(
            (None, 1, cfgs.tiles.tile_n),
            index_map.rhs_bias_index_map,
        )
    if cfgs.rhs_cfgs.has_scale:
        rhs_scale_block_spec = pl.BlockSpec(
            (
                None,
                cfgs.num_quant_blocks_per_tile_k,
                # fp8 x fp8 tiles read the scales as [blocks, tile_n] rows
                # (_w8a8_block_scale), not one padded vreg row per block. Only
                # that body runs on such calls (_k1_body_mode, fp8_rhs_dtype);
                # every other scale reader assumes the 3-D block.
                None if _w8a8_only(cfgs) else 1,
                cfgs.tiles.tile_n,
            ),
            index_map.rhs_scale_index_map,
            pipeline_mode=_scale_buffering(cfgs.tiles.tile_m),
        )

    rhs_block_spec = WeightsRef(
        weight=rhs_weight_spec,
        scale=rhs_scale_block_spec,
        bias=rhs_bias_block_spec,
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

    # A pre-quantized lhs comes with its row scale tile (run_gmm_pipeline).
    tiled_row_scale_ref = None
    if isinstance(tiled_lhs_ref, tuple):
        tiled_lhs_ref, tiled_row_scale_ref = tiled_lhs_ref
    assert (tiled_row_scale_ref is not None) == cfgs.lhs_cfgs.prequantized_fp8

    gm_id = pl.program_id(1)
    m_start = metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
    m_offset = m_start - m_start % cfgs.dims.size_lhs_sublane

    m_start_local = m_start - m_offset
    m_end_local = m_end - m_offset

    chunk_mode = _k1_body_mode(cfgs)
    pipe_buckets = _pipe_buckets_env()

    def _pipe_bucket(bucket_m):
        # TPU_GMM_V2_K1_PIPE_BUCKETS: only these buckets take the chunk mode
        # (the others keep the fully unrolled body); unset = all buckets.
        if chunk_mode is not None and chunk_mode.startswith("pipe"):
            # The pipelined loop walks MXU column chunks in pairs.
            mxu_size = pltpu.get_tpu_info().mxu_column_size
            rhs_n = cfgs.tiles.tile_n * (2 if cfgs.fuse_act is not None else 1)
            if rhs_n % (2 * mxu_size) != 0:
                return False
        return pipe_buckets is None or bucket_m in pipe_buckets

    if chunk_mode is None or not (
        chunk_mode in ("roll", "chunk") or chunk_mode.startswith("pipe")
    ):
        chunk_mode = None

    def _dequant_rhs_before():
        tiled_rhs = tiled_rhs_ref.get_weight()
        rhs_qbs = cfgs.rhs_cfgs.quant_block_size
        tiled_rhs_scale = tiled_rhs_ref.get_scale(replicate_size=rhs_qbs).astype(
            cfgs.lhs_cfgs.dtype
        )
        num_blocks = cfgs.num_quant_blocks_per_tile_k
        tiled_rhs_dequant = tiled_rhs.astype(cfgs.lhs_cfgs.dtype).reshape(
            num_blocks, rhs_qbs, tiled_rhs.shape[1]
        )
        tiled_rhs_dequant = tiled_rhs_dequant * tiled_rhs_scale
        return tiled_rhs_dequant.reshape(cfgs.tiles.tile_k, tiled_rhs.shape[1])

    def _chunk_rhs(start, width):
        # Dequantized rhs columns [start, start + width) of one weight ref.
        def deq(ref, off, w):
            qbs = cfgs.rhs_cfgs.quant_block_size
            nb = cfgs.num_quant_blocks_per_tile_k
            wt = ref.weight[:, pl.ds(off, w)].astype(cfgs.lhs_cfgs.dtype)
            sc = ref.scale[:, :, pl.ds(off, w)].astype(cfgs.lhs_cfgs.dtype)
            sc = jnp.broadcast_to(sc, (nb, qbs, w))
            return (wt.reshape(nb, qbs, w) * sc).reshape(cfgs.tiles.tile_k, w)

        if isinstance(tiled_rhs_ref, FusedWeightsRef):
            # interleave_lane layout: chunk = gate lanes ++ up lanes.
            half = width // 2
            off = start // 2
            if not isinstance(off, int):
                off = pl.multiple_of(off, half)
            return jnp.concatenate(
                [deq(tiled_rhs_ref.gate, off, half), deq(tiled_rhs_ref.up, off, half)],
                axis=-1,
            )
        return deq(tiled_rhs_ref, start, width)

    def _chunked_matmul(tiled_lhs, bucket_m, rolled):
        mxu_size = pltpu.get_tpu_info().mxu_column_size
        rhs_tile_n = cfgs.tiles.tile_n * (2 if cfgs.fuse_act is not None else 1)
        assert rhs_tile_n % mxu_size == 0, (rhs_tile_n, mxu_size)

        def one(start):
            rhs = _chunk_rhs(start, mxu_size)
            block_acc = jnp.matmul(
                tiled_lhs, rhs, preferred_element_type=jnp.float32
            ).astype(acc_ref.dtype)
            return jnp.zeros((bucket_m, mxu_size), acc_ref.dtype) + block_acc

        num_chunks = rhs_tile_n // mxu_size
        if not rolled:
            return jnp.concatenate(
                [one(j * mxu_size) for j in range(num_chunks)], axis=1
            )

        def body(j, carry):
            start = pl.multiple_of(j * mxu_size, mxu_size)
            acc_ref[:bucket_m, pl.ds(start, mxu_size)] = one(start)  # noqa: B023
            return carry

        lax.fori_loop(0, num_chunks, body, 0)
        return acc_ref[:bucket_m]

    def _pipe_matmul(
        bucket_m, unroll, chunk_epilogue, compact, iters=False, deferred=False
    ):
        # Software-pipelined rolled loop over MXU column chunks: chunk j+1 is
        # dequantized into one VMEM buffer while chunk j's matmul reads the
        # other, so the VPU dequant overlaps the MXU inside each iteration and
        # the body holds 4 chunk dequants + 4 matmuls instead of all of them.
        # Same per-chunk operands and matmul as "chunk" mode.
        mxu_size = pltpu.get_tpu_info().mxu_column_size
        rhs_tile_n = cfgs.tiles.tile_n * (2 if cfgs.fuse_act is not None else 1)
        num_chunks = rhs_tile_n // mxu_size
        assert num_chunks >= 2 and num_chunks % 2 == 0, (rhs_tile_n, mxu_size)
        tile_k = cfgs.tiles.tile_k

        def cols(j):
            if isinstance(j, int):
                return pl.ds(j * mxu_size, mxu_size)
            return pl.ds(pl.multiple_of(j * mxu_size, mxu_size), mxu_size)

        def deq(j, buf):
            start = cols(j).start
            buf[...] = _chunk_rhs(start, mxu_size)

        # Per-chunk epilogue (no bias): an MXU chunk holds whole gate/up lane
        # pairs, so the activation, row mask and output store run per chunk
        # inside the loop instead of once over the whole tile after it.
        out_w = mxu_size // 2 if cfgs.fuse_act is not None else mxu_size
        tiled_out_2d_ref = tiled_out_ref.reshape(-1, cfgs.tiles.tile_n)

        def out_cols(j):
            if isinstance(j, int):
                return pl.ds(j * out_w, out_w)
            return pl.ds(pl.multiple_of(j * out_w, out_w), out_w)

        def mm(j, buf):
            lhs = tiled_lhs_ref.reshape(-1, tile_k)[:bucket_m]
            block_acc = jnp.matmul(
                lhs, buf[...], preferred_element_type=jnp.float32
            ).astype(acc_ref.dtype)
            acc = jnp.zeros((bucket_m, mxu_size), acc_ref.dtype) + block_acc
            if not chunk_epilogue:
                acc_ref[:bucket_m, cols(j)] = acc
                return
            acc = apply_act_fn(acc, cfgs.fuse_act)
            iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
            mask = jnp.logical_and(m_start_local <= iota, iota < m_end_local)
            tiled_out_2d_ref[:bucket_m, out_cols(j)] = jnp.where(mask, acc, 0).astype(
                tiled_out_ref.dtype
            )

        def mm_raw(j, buf, raw, slot):
            lhs = tiled_lhs_ref.reshape(-1, tile_k)[:bucket_m]
            block_acc = jnp.matmul(
                lhs, buf[...], preferred_element_type=jnp.float32
            ).astype(acc_ref.dtype)
            raw[:, slot * mxu_size : (slot + 1) * mxu_size] = (
                jnp.zeros((bucket_m, mxu_size), acc_ref.dtype) + block_acc
            )

        def epi(j, raw, slot):
            acc = raw[:, slot * mxu_size : (slot + 1) * mxu_size]
            acc = apply_act_fn(acc, cfgs.fuse_act)
            iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
            mask = jnp.logical_and(m_start_local <= iota, iota < m_end_local)
            tiled_out_2d_ref[:bucket_m, out_cols(j)] = jnp.where(mask, acc, 0).astype(
                tiled_out_ref.dtype
            )

        def scoped_deferred(buf_a, buf_b, raw):
            # The epilogue of pair p-1 runs in iteration p, beside pair p's
            # matmuls, so the iteration does not end on a serial act + store.
            # Iteration 0 runs it on zeros into chunk 0, overwritten later.
            raw[...] = jnp.zeros(raw.shape, raw.dtype)
            deq(0, buf_a)

            def pair(p, carry):
                j = 2 * p
                deq(j + 1, buf_b)
                epi(jnp.maximum(j - 2, 0), raw, 0)
                mm_raw(j, buf_a, raw, 0)
                deq(jnp.minimum(j + 2, num_chunks - 1), buf_a)
                epi(jnp.maximum(j - 1, 0), raw, 1)
                mm_raw(j + 1, buf_b, raw, 1)
                return carry

            num_pairs = num_chunks // 2
            unroll_n = -(-num_pairs // unroll) if iters else unroll
            lax.fori_loop(0, num_pairs, pair, 0, unroll=min(unroll_n, num_pairs))
            epi(num_chunks - 2, raw, 0)
            epi(num_chunks - 1, raw, 1)

        def scoped(buf_a, buf_b):
            deq(0, buf_a)

            def pair(p, carry):
                j = 2 * p
                deq(j + 1, buf_b)
                mm(j, buf_a)
                if compact:
                    # The last pair dequantizes chunk n-1 a second time
                    # (unused) instead of carrying a separate tail.
                    deq(jnp.minimum(j + 2, num_chunks - 1), buf_a)
                else:
                    deq(j + 2, buf_a)
                mm(j + 1, buf_b)
                return carry

            num_pairs = num_chunks // 2 - (0 if compact else 1)
            if iters:
                # unroll = pairs per iteration for a target iteration count.
                unroll_n = -(-num_pairs // unroll) if num_pairs else 1
            else:
                unroll_n = unroll
            if num_pairs > 0:
                lax.fori_loop(
                    0, num_pairs, pair, 0, unroll=min(unroll_n, num_pairs)
                )
            if not compact:
                deq(num_chunks - 1, buf_b)
                mm(num_chunks - 2, buf_a)
                mm(num_chunks - 1, buf_b)

        buf = pltpu.VMEM((tile_k, mxu_size), cfgs.lhs_cfgs.dtype)
        if deferred and chunk_epilogue:
            raw = pltpu.VMEM((bucket_m, 2 * mxu_size), acc_ref.dtype)
            pl.run_scoped(scoped_deferred, buf, buf, raw)
        else:
            pl.run_scoped(scoped, buf, buf)
        if not chunk_epilogue:
            return acc_ref[:bucket_m]
        # Same tail as the whole-tile epilogue below.
        partial_out_zeros = jnp.zeros_like(partial_out_ref)
        tiled_out_ref[0] += jnp.where(
            gm_id == 0, partial_out_zeros, partial_out_ref[...]
        )
        last_row = m_end_local // cfgs.dims.size_lhs_sublane
        partial_out_ref[...] = jnp.where(
            m_end_local % cfgs.dims.size_lhs_sublane == 0,
            partial_out_zeros,
            tiled_out_ref[last_row],
        )
        return None

    def _matmul(
        is_first_k_step: bool,
        is_last_k_step: bool,
        bucket_m: int,
        rhs_pre: jax.Array | None = None,
    ):
        tpu_info = pltpu.get_tpu_info()
        mxu_size = tpu_info.mxu_column_size

        # Step 1: Input pre-processing.
        tiled_lhs = tiled_lhs_ref.reshape(-1, cfgs.tiles.tile_k)[:bucket_m]
        tiled_rhs = tiled_rhs_ref.get_weight() if rhs_pre is None else rhs_pre

        # This should only be taken in the case where we don't requantize
        # the scales and thus we need to dequantize inside VMEM to avoid small
        # contracting dimmensions
        rhs_tile_n = tiled_rhs.shape[1]
        rhs_qbs = cfgs.rhs_cfgs.quant_block_size
        dequant_after = cfgs.rhs_cfgs.should_dequantize_after_matmul
        fp8_rhs = cfgs.fp8_rhs_dtype(bucket_m)
        col_scale = row_scale = None
        if tiled_row_scale_ref is not None:
            # A pre-quantized lhs runs only on fp8 x fp8 buckets
            # (_row_scaled_lhs_ok picks the dequantized call otherwise).
            assert rhs_pre is None and fp8_rhs is None, bucket_m
            assert cfgs.uses_fp8_w8a8(bucket_m), bucket_m
            assert cfgs.dims.size_k % cfgs.tiles.tile_k == 0
        if rhs_pre is not None:
            # Already dequantized once for every bucket (k1 body "hoist").
            rhs_qbs = cfgs.tiles.tile_k
        elif fp8_rhs is None and cfgs.uses_fp8_w8a8(bucket_m):
            # Prefill m: the MXU lhs stream binds; fp8 x fp8 halves it.
            tiled_rhs, col_scale = requantize_fp8_colscale(
                tiled_rhs, _w8a8_block_scale(tiled_rhs_ref, cfgs), rhs_qbs,
                cfgs.lhs_cfgs.dtype,
            )
            if tiled_row_scale_ref is not None:
                # e4m3 rows with their scales from upstream: no in-kernel quant.
                row_scale = tiled_row_scale_ref[:, :, :1].reshape(-1, 1)[:bucket_m]
            else:
                valid_k = cfgs.dims.size_k % cfgs.tiles.tile_k
                if is_last_k_step and valid_k != 0:
                    # Columns past size_k are stale VMEM; keep them out of the amax.
                    col = lax.broadcasted_iota(jnp.int32, tiled_lhs.shape, 1)
                    tiled_lhs = jnp.where(col < valid_k, tiled_lhs, 0)
                tiled_lhs, row_scale = quantize_rows_fp8(tiled_lhs)
            rhs_qbs = cfgs.tiles.tile_k
        elif fp8_rhs is not None:
            # Skinny m: the MXU weight push binds, and fp8 halves it.
            tiled_rhs = tiled_rhs.astype(fp8_rhs)
            dequant_after = True
        elif cfgs.rhs_cfgs.should_dequantize_before_matmul:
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
        if chunk_mode is not None and rhs_pre is None and fp8_rhs is None and (
            col_scale is None
        ) and (
            _pipe_bucket(bucket_m)
        ) and (
            is_first_k_step and is_last_k_step and valid_k == 0
        ):
            # Dequantize + matmul one MXU column chunk at a time (rolled loop
            # for "roll", unrolled for "chunk"): the same per-chunk operands
            # and matmul as below, without the whole-tile bf16 temporary.
            if chunk_mode.startswith("pipe"):
                spec = chunk_mode[4:]
                digits = "".join(ch for ch in spec if ch.isdigit())
                chunk_epilogue = "a" not in spec and not cfgs.rhs_cfgs.has_bias
                iters_override = (pipe_buckets or {}).get(bucket_m)
                acc = _pipe_matmul(
                    bucket_m, iters_override or int(digits or 1), chunk_epilogue,
                    "c" in spec, iters="i" in spec or iters_override is not None,
                    deferred="d" in spec,
                )
                if acc is None:
                    return
            else:
                acc = _chunked_matmul(tiled_lhs, bucket_m, chunk_mode == "roll")
        elif not cfgs.lhs_cfgs.should_quantize:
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

                    if dequant_after:
                        b_id = start_k // rhs_qbs
                        rhs_scale_replicated = tiled_rhs_ref.get_scale(
                            replicate_size=bucket_m
                        )[b_id, :, start_n : start_n + col_size]
                        block_acc *= rhs_scale_replicated.astype(acc_ref.dtype)

                    acc_n += block_acc
                if col_scale is not None:
                    acc_n *= col_scale[:, start_n:end_n] * row_scale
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
        if acc_list:
            acc = jnp.concatenate(acc_list, axis=1)

        # Step 3: Output post-processing.
        if not is_first_k_step:
            acc = jnp.pad(acc, ((cfgs.tiles.tile_m - bucket_m, 0), (0, 0)))
            acc += acc_ref[...]
        acc_m = acc.shape[0]

        if is_last_k_step:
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

    bucket_sizes = cfgs.tiles.bucket_sizes
    k1_mode = _k1_body_mode(cfgs)

    if k1_mode is not None:
        # One k tile: every step is the first and the last, so each bucket
        # needs only its first_last body (the k-step conds would compile up to
        # four copies of the dequant + matmul per bucket).
        rhs_pre = _dequant_rhs_before() if k1_mode == "hoist" else None
        k1_branches = [
            functools.partial(
                _matmul,
                is_first_k_step=True,
                is_last_k_step=True,
                bucket_m=b,
                rhs_pre=rhs_pre,
            )
            for b in bucket_sizes
        ]
        if cfgs.tiles.buckets:
            k1_idx = sum(
                (m_end_local > b).astype(jnp.int32) for b in bucket_sizes[:-1]
            )
        else:
            k1_idx = (m_end_local - 1) // cfgs.tiles.bucket_base
        if os.environ.get("TPU_GMM_V2_K1_PROBE") == "dummy":
            # Diagnostic: one extra never-taken branch with no body.
            k1_branches.append(lambda: None)
        elif os.environ.get("TPU_GMM_V2_K1_PROBE") == "dupe":
            # Diagnostic: one extra never-taken full-size body.
            k1_branches.append(
                functools.partial(
                    _matmul, is_first_k_step=True, is_last_k_step=True,
                    bucket_m=bucket_sizes[-1], rhs_pre=rhs_pre,
                )
            )
        if len(k1_branches) == 1:
            k1_branches[0]()
        else:
            lax.switch(k1_idx, k1_branches)
        return

    def run_matmul_step(bucket_idx: int):
        bucket_m = bucket_sizes[bucket_idx]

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
            # partial m is only invoked at last matmul.
            lax.cond(is_first_k_step, matmul_first_last, matmul_last)

    branches = [
        functools.partial(run_matmul_step, bucket_idx=i)
        for i in range(len(bucket_sizes))
    ]
    # Smallest bucket covering rows [0, m_end_local); m_end_local >= 1.
    if cfgs.tiles.buckets:
        bucket_idx = sum(
            (m_end_local > b).astype(jnp.int32) for b in bucket_sizes[:-1]
        )
    else:
        bucket_idx = (m_end_local - 1) // cfgs.tiles.bucket_base
    lax.switch(bucket_idx, branches)


# Opt-in (default off, read once per process): TPU_GMM_V2_K1_BODY=single
# compiles only the first_last matmul body per bucket when the call has a
# single k tile (bitwise: the same body the k-step conds pick at runtime);
# "hoist" also dequantizes the rhs tile once ahead of the bucket switch.
_K1_BODY_ENV = "TPU_GMM_V2_K1_BODY"


@functools.cache
def _k1_body_env() -> str | None:
    raw = os.environ.get(_K1_BODY_ENV, "").strip().lower()
    if raw in ("", "0", "off"):
        return None
    if raw not in ("single", "hoist", "roll", "chunk") and not (
        raw.startswith("pipe") and (raw[4:].rstrip("acid") or "1").isdigit()
    ):
        raise ValueError(
            f"{_K1_BODY_ENV}={raw!r}: expected single|hoist|roll|chunk|pipe[N]"
        )
    return raw


@functools.cache
def _pipe_buckets_env() -> dict[int, int | None] | None:
    """TPU_GMM_V2_K1_PIPE_BUCKETS=b[:iters],...: buckets that take the chunk
    mode, optionally with their own pipe iteration count."""
    raw = os.environ.get("TPU_GMM_V2_K1_PIPE_BUCKETS", "").strip()
    if not raw:
        return None
    out: dict[int, int | None] = {}
    for item in raw.split(","):
        if item.strip():
            b, _, it = item.strip().partition(":")
            out[int(b)] = int(it) if it else None
    return out


_k1_body_logged: set[str] = set()
_once_logged: set = set()


def _log_once(key, *args) -> None:
    if key in _once_logged:
        return
    _once_logged.add(key)
    try:
        from vllm_torchtpu.logger import init_logger

        init_logger(__name__).info(*args)
    except ImportError:  # kernel-only use without vllm
        import logging

        logging.getLogger(__name__).info(*args)


def _w8a8_buckets(cfgs: "GmmConfigs") -> tuple[int, ...]:
    """Buckets of this call that run fp8 x fp8 (TPU_GMM_FP8_W8A8)."""
    if not envs.TPU_GMM_FP8_W8A8:
        return ()
    return tuple(b for b in cfgs.tiles.bucket_sizes if cfgs.uses_fp8_w8a8(b))


def _k1_body_mode(cfgs: "GmmConfigs") -> str | None:
    mode = _k1_body_env()
    if mode is None or pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k) != 1:
        return None
    if mode != "single" and not (
        cfgs.rhs_cfgs.should_dequantize_before_matmul
        and not cfgs.lhs_cfgs.should_quantize
        and all(cfgs.fp8_rhs_dtype(b) is None for b in cfgs.tiles.bucket_sizes)
    ):
        mode = "single"
    if mode != "single" and any(
        cfgs.uses_fp8_w8a8(b) for b in cfgs.tiles.bucket_sizes
    ):
        # TPU_GMM_FP8_W8A8 takes precedence: hoist / roll / chunk / pipe
        # dequantize the rhs to bf16, which the fp8 x fp8 buckets replace.
        _log_once(
            "w8a8_k1",
            "gmm_v2 TPU_GMM_FP8_W8A8 overrides %s=%s on prefill calls "
            "(size_m=%d): k1 body falls back to single",
            _K1_BODY_ENV, mode, cfgs.dims.size_m,
        )
        mode = "single"
    if mode not in _k1_body_logged:
        _k1_body_logged.add(mode)
        args = (
            "gmm_v2 %s=%s on: one first_last body per bucket (pipe buckets %s)",
            _K1_BODY_ENV, mode, _pipe_buckets_env(),
        )
        try:
            from vllm_torchtpu.logger import init_logger

            init_logger(__name__).info(*args)
        except ImportError:  # kernel-only use without vllm
            import logging

            logging.getLogger(__name__).info(*args)
    return mode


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
    lhs_row_scale_ref: jax.Array | None = None,  # f32 [size_m, 1]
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

    run_gmm_pipeline(
        lhs_ref,
        rhs_ref,
        out_ref,
        partial_out_ref,
        acc_ref,
        metadata_ref,
        num_gm,
        cfgs=cfgs,
        lhs_row_scale_ref=lhs_row_scale_ref,
    )

    if cfgs.zero_init:
        zero_out_end(out_ref, cast(jax.Array, semaphore_ref), zero_size, dims=cfgs.dims)


def run_gmm_pipeline(
    lhs_ref: jax.Array,  # [size_m, size_k]
    rhs_ref: WeightsRef,  # [size_group, size_k, size_n]
    out_ref: jax.Array,  # [size_m, size_n]
    partial_out_ref: jax.Array,  # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    num_gm: jax.Array,
    *,
    cfgs: GmmConfigs,
    rhs_weight_window: jax.Array | None = None,
    last_step_hook: Callable[[], None] | None = None,
    lhs_row_scale_ref: jax.Array | None = None,
):
    """Runs the grouped matmul over the gm tiles that fill_metadata laid out.

    lhs_row_scale_ref: f32 [size_m, 1] row scales of an e4m3 lhs
    (InputConfigs.prequantized_fp8); the pipeline then hands inner_kernel the
    (lhs, row scale) tile pair.

    last_step_hook runs at the start of the last grid step, when the pipeline
    fetches nothing more (kernel_mlp issues the next gmm's first DMA there).

    rhs_weight_window: [2, tile_k, tile_n] VMEM whose slot 0 already holds the
    first grid step's rhs weight block (see kernel_mlp); the pipeline then
    double-buffers rhs weights in it instead of fetching that block itself.
    """
    num_k = pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k)
    num_n = pl.cdiv(cfgs.out_size_n, cfgs.tiles.tile_n)

    if cfgs.rhs_cfgs.should_unpack:
        rhs_weight = rhs_ref.weight.bitcast(cfgs.rhs_cfgs.quant_dtype)
        rhs_ref = dataclasses.replace(rhs_ref, weight=rhs_weight)

    (lhs_spec, rhs_spec), out_spec = generate_block_specs(metadata_ref, cfgs)

    if cfgs.fuse_act is not None:
        up_spec = rhs_spec
        if cfgs.rhs_cfgs.scale_packed:
            # Up's scales are the high halves of gate's words (_w8a8_block_scale).
            rhs_up_ref = dataclasses.replace(rhs_ref, scale=None)
            up_spec = dataclasses.replace(rhs_spec, scale=None)
        else:
            rhs_up_ref = rhs_ref
        rhs_up_ref = jax.tree.map(lambda x: x.at[..., cfgs.out_size_n :], rhs_up_ref)
        rhs_ref = FusedWeightsRef(gate=rhs_ref, up=rhs_up_ref)

        rhs_spec = FusedWeightsRef(
            gate=rhs_spec,
            up=up_spec,
        )

    # Bounded slice requires second last dim to be aligned to the sublane size.
    # rhs_ref uses static tiling thus reshape is not needed.
    lhs_in = lhs_ref.reshape(-1, cfgs.dims.size_lhs_sublane, lhs_ref.shape[-1])
    out_in = out_ref.reshape(-1, cfgs.dims.size_lhs_sublane, out_ref.shape[-1])
    if lhs_row_scale_ref is not None:
        assert cfgs.lhs_cfgs.prequantized_fp8 and rhs_weight_window is None
        lhs_in = (
            lhs_in,
            lhs_row_scale_ref.reshape(
                -1, cfgs.dims.size_lhs_sublane, lhs_row_scale_ref.shape[-1]
            ),
        )
        lhs_spec = (
            lhs_spec,
            lhs_row_scale_block_spec(
                metadata_ref, cfgs, lhs_row_scale_ref.shape[-1]
            ),
        )
    scratches = [partial_out_ref, acc_ref, metadata_ref]
    grid = (num_n, num_gm, num_k)
    body = functools.partial(inner_kernel, cfgs=cfgs)
    if last_step_hook is not None:
        inner_body = body

        def body(*refs):
            is_last = functools.reduce(
                jnp.logical_and,
                [pl.program_id(i) == pl.num_programs(i) - 1 for i in range(3)],
            )
            pl.when(is_last)(last_step_hook)
            inner_body(*refs)

    if rhs_weight_window is None:
        pltpu.emit_pipeline(
            body, grid=grid, in_specs=(lhs_spec, rhs_spec), out_specs=out_spec
        )(lhs_in, rhs_ref, out_in, scratches=scratches)
        return

    assert cfgs.fuse_act is None
    rhs_spec = dataclasses.replace(
        rhs_spec,
        weight=dataclasses.replace(
            rhs_spec.weight,
            pipeline_mode=pl.Buffered(
                buffer_count=rhs_weight_window.shape[0], prefetched_count=1
            ),
        ),
    )
    pipeline_fn, make_allocations = pltpu.emit_pipeline_with_allocations(
        body, grid=grid, in_specs=(lhs_spec, rhs_spec), out_specs=out_spec
    )

    def run(allocations):
        lhs_bref, rhs_bref, *out_brefs = allocations
        rhs_bref = dataclasses.replace(
            rhs_bref, weight=rhs_bref.weight.with_window_ref(rhs_weight_window)
        )
        pipeline_fn(
            lhs_in,
            rhs_ref,
            out_in,
            scratches=scratches,
            allocations=[lhs_bref, rhs_bref, *out_brefs],
        )

    pl.run_scoped(run, make_allocations(lhs_in, rhs_ref, out_in))


def kernel_mlp(
    # Scalar prefetch
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    # In
    lhs_ref: jax.Array,  # [size_m, size_k]
    rhs1_ref: WeightsRef,  # [size_group, size_k, size_n1]
    rhs2_ref: WeightsRef,  # [size_group, size_n1 out, size_n2]
    # Out
    out_ref: jax.Array,  # [size_m, size_n2]
    h_ref: jax.Array,  # [size_m, out size_n1]; the first gmm's output
    # Scratch memory
    partial_out1_ref: jax.Array,
    acc1_ref: jax.Array,
    partial_out2_ref: jax.Array,
    acc2_ref: jax.Array,
    metadata_ref: MetadataRef,
    *,
    cfgs1: GmmConfigs,
    cfgs2: GmmConfigs,
):
    """Two chained gmms over the same groups in one call (see gmm_v2_mlp)."""
    num_gm = fill_metadata(
        lhs_group_sizes_ref, group_offset_ref, metadata_ref, cfgs=cfgs1
    )

    # The second gmm's first rhs block (a whole expert, see _mlp_fusable)
    # streams in under the first gmm's last compute step instead of after it.
    def run(window_ref, sem_ref):
        first = pltpu.make_async_copy(
            rhs2_ref.weight.at[metadata_ref.gm_id_to_group_id[0]],
            window_ref.at[0],
            sem_ref,
        )
        has_work = num_gm > 0
        # Started on the first gmm's last step: HBM is idle there, while
        # earlier it would slow the first gmm's own weight stream.
        run_gmm_pipeline(
            lhs_ref,
            rhs1_ref,
            h_ref,
            partial_out1_ref,
            acc1_ref,
            metadata_ref,
            num_gm,
            cfgs=cfgs1,
            last_step_hook=first.start,
        )

        @pl.when(has_work)
        def _():
            first.wait()

        run_gmm_pipeline(
            h_ref,
            rhs2_ref,
            out_ref,
            partial_out2_ref,
            acc2_ref,
            metadata_ref,
            num_gm,
            cfgs=cfgs2,
            rhs_weight_window=window_ref,
        )

    tiles2 = cfgs2.tiles
    pl.run_scoped(
        run,
        pltpu.VMEM((2, tiles2.tile_k, tiles2.tile_n), rhs2_ref.weight.dtype),
        pltpu.SemaphoreType.DMA(()),
    )


def rhs_weight_block_bytes(tk: int, tn: int, rhs_cfgs: InputConfigs) -> int:
    rhs_dtype = rhs_cfgs.quant_dtype or rhs_cfgs.dtype
    return tk * tn * jax.dtypes.itemsize_bits(rhs_dtype) // 8


def gmm_vmem_estimate(
    tm: int,
    tn: int,
    tk: int,
    *,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    fuse_act: str | None,
    rhs_buffer_count: int = 3,
) -> int:
    """VMEM a gmm_v2 pipeline with these tiles needs."""
    lhs_bits = jax.dtypes.itemsize_bits(lhs_cfgs.dtype)
    fuse_act_factor = 1 if fuse_act is None else 2
    # 1. LHS tile (double-buffered HBM load)
    lhs_tile_bytes = lhs_bits // 8
    lhs_vmem = 2 * tm * tk * lhs_tile_bytes
    if lhs_cfgs.prequantized_fp8:
        # e4m3 rows (1 byte) plus their f32 row scales, one lane-padded
        # [tm, 1] block per buffer.
        num_lanes = pltpu.get_tpu_info().num_lanes
        lhs_vmem = 2 * tm * tk + 2 * tm * num_lanes * 4
    # If LHS is quantized on-the-fly, we need an extra single-buffered cast
    # buffer in VMEM.
    if lhs_cfgs.should_quantize:
        lhs_quant_bits = jax.dtypes.itemsize_bits(cast(jnp.dtype, lhs_cfgs.quant_dtype))
        lhs_vmem += tm * tk * (lhs_quant_bits // 8)

    # 2. RHS tile (weights rhs_buffer_count-deep, scales per _scale_buffering)
    # If fuse_act is enabled, we have both gate and up weights,
    # so RHS memory is doubled.
    rhs_weight_vmem = rhs_weight_block_bytes(tk, tn, rhs_cfgs)
    rhs_scale_vmem = 0
    if rhs_cfgs.has_scale and rhs_cfgs.quant_block_size is not None:
        num_quant_blocks_per_tile_k = pl.cdiv(tk, rhs_cfgs.quant_block_size)
        rhs_scale_vmem = num_quant_blocks_per_tile_k * tn * 4
    rhs_bias_vmem = 0
    if rhs_cfgs.has_bias:
        rhs_bias_vmem = tn * 4
    scale_buffers = _scale_buffering(tm).buffer_count
    rhs_vmem = fuse_act_factor * (
        rhs_buffer_count * rhs_weight_vmem
        + scale_buffers * rhs_scale_vmem
        + 2 * rhs_bias_vmem
    )

    # 3. Accumulator
    acc_cols = fuse_act_factor * tn
    acc_dtype_bytes = 2 if lhs_cfgs.quant_dtype is not None else 4
    acc_vmem = tm * acc_cols * acc_dtype_bytes

    # 4. Output tile (double-buffered)
    out_dtype_bytes = jax.dtypes.itemsize_bits(lhs_cfgs.dtype) // 8
    out_vmem = 2 * tm * tn * out_dtype_bytes

    return lhs_vmem + rhs_vmem + acc_vmem + out_vmem


# Opt-in tile overrides for fp4-rhs (NVFP4 W4A16) calls on one k tile, read
# once per process (default off: tiles unchanged).
#   TPU_GMM_V2_PREFILL_TILES="<tile_m>:<bucket>,...,<tile_m>": calls above
#     FP8_DECODE_MAX_M rows (prefill / mixed steps). Buckets of at most
#     FP8_RHS_MAX_BUCKET_M rows take the fp8 rhs feed (as decode tiles do);
#     larger ones dequantize before the matmul. "256:128,256" (or
#     "256:128/256") keeps every bucket on the default numerics. An optional
#     "@<max size_m>" suffix limits it to calls of at most that many rows.
#     Two optional fields after the buckets, ":<tile_n>[:<rhs buffers>]",
#     replace tile_n (a divisor of the per-rhs n, a multiple of 128; or
#     "<gate_up tn>/<down tn>" for the fused-activation and the plain call)
#     and the rhs pipeline depth. Several specs joined by "+" cover size_m ranges:
#     the first spec whose "@" bound admits the call applies (no bound = any
#     size), e.g. "256:128/256@12288+320:192/256/320@65536" (16K-token
#     chunks of top-4 routes are m=65536). One spec parses as before.
#   TPU_GMM_V2_DECODE_W13="<tile_n>:<gate_up buffers>[:<down buffers>]":
#     decode-sized buffers. Up to FP8_SMALL_DECODE_MAX_M rows the gate_up
#     (fused activation) call takes tile_n and its rhs pipeline depth and the
#     down call its own depth; above it, up to FP8_DECODE_MAX_M rows, only
#     the gate_up depth applies (a wider tile_n stops kernel_mlp's fusion,
#     which costs more there than it saves).
_PREFILL_TILES_ENV = "TPU_GMM_V2_PREFILL_TILES"
# Same format, for calls with a pre-quantized e4m3 lhs (lhs_row_scale) only;
# unset = TPU_GMM_V2_PREFILL_TILES. Their 32-row sublane block aligns group
# starts to 32 rows, which spills more groups past a 256-row tile.
_E4M3_LHS_TILES_ENV = "TPU_GMM_V2_E4M3_LHS_TILES"
_DECODE_W13_ENV = "TPU_GMM_V2_DECODE_W13"


class _PrefillTiles(NamedTuple):
    tile_m: int
    buckets: tuple[int, ...]
    max_m: int | None
    tile_n: int | None = None
    rhs_buffer_count: int | None = None
    # tile_n of the calls without a fused activation (the down projection),
    # when it differs from the gate_up one ("<gate_up tn>/<down tn>").
    tile_n_down: int | None = None


def _parse_prefill_spec(raw: str, spec_raw: str) -> _PrefillTiles:
    spec, _, max_m = spec_raw.strip().partition("@")
    fields = spec.split(":")
    if len(fields) < 2 or len(fields) > 4:
        raise ValueError(
            f"{_PREFILL_TILES_ENV}={raw!r}: want <tile_m>:<buckets>[:<tile_n>"
            f"[:<rhs buffers>]][@<max size_m>] per spec, got {spec_raw!r}"
        )
    tm = int(fields[0])
    # "," or "/" between buckets ("/" fits comma-separated env lists).
    buckets = tuple(
        sorted({int(b) for b in fields[1].replace("/", ",").split(",") if b.strip()})
    )
    if not buckets or buckets[-1] != tm:
        raise ValueError(f"{_PREFILL_TILES_ENV}={raw!r}: buckets must end at tile_m")
    tns = fields[2].split("/") if len(fields) > 2 and fields[2] else []
    if len(tns) > 2:
        raise ValueError(f"{_PREFILL_TILES_ENV}={raw!r}: tile_n wants <tn> or <gate_up tn>/<down tn>")
    tile_n = int(tns[0]) if tns else None
    tile_n_down = int(tns[1]) if len(tns) > 1 else tile_n
    buffers = int(fields[3]) if len(fields) > 3 and fields[3] else None
    for tn in (tile_n, tile_n_down):
        if tn is not None and (tn <= 0 or tn % 128):
            raise ValueError(f"{_PREFILL_TILES_ENV}={raw!r}: tile_n {tn} not a multiple of 128")
    if buffers is not None and buffers < 2:
        raise ValueError(f"{_PREFILL_TILES_ENV}={raw!r}: rhs buffers {buffers} < 2")
    return _PrefillTiles(
        tm, buckets, int(max_m) if max_m else None, tile_n, buffers, tile_n_down
    )


def _parse_prefill_tiles(raw: str) -> tuple[_PrefillTiles, ...]:
    return tuple(_parse_prefill_spec(raw, s) for s in raw.split("+") if s.strip())


def _prefill_spec_for(
    specs: tuple[_PrefillTiles, ...], size_m: int
) -> _PrefillTiles | None:
    """The first spec whose bound admits `size_m` rows."""
    for spec in specs:
        if spec.max_m is None or size_m <= spec.max_m:
            return spec
    return None


@functools.cache
def _e4m3_lhs_tile_env() -> tuple[_PrefillTiles, ...] | None:
    raw = os.environ.get(_E4M3_LHS_TILES_ENV, "").strip()
    return (_parse_prefill_tiles(raw) or None) if raw else None


@functools.cache
def _tile_env() -> (
    tuple[tuple[_PrefillTiles, ...] | None, tuple[int, int, int] | None]
):
    prefill = decode_w13 = None
    raw = os.environ.get(_PREFILL_TILES_ENV, "").strip()
    if raw:
        prefill = _parse_prefill_tiles(raw) or None
    raw = os.environ.get(_DECODE_W13_ENV, "").strip()
    if raw:
        parts = [int(x) for x in raw.split(":")]
        decode_w13 = (parts[0], *(parts[1:] + [3, 3])[:2])
    return prefill, decode_w13


_tile_env_logged: set[str] = set()


def _log_tile_env_once(name: str, dims: Dimensions, tiles: TileSizes) -> None:
    if name in _tile_env_logged:
        return
    _tile_env_logged.add(name)
    args = (
        "gmm_v2 tile override %s=%s applied (size_m=%d k=%d n=%d): %s",
        name, os.environ.get(name), dims.size_m, dims.size_k, dims.size_n, tiles,
    )
    try:
        from vllm_torchtpu.logger import init_logger

        init_logger(__name__).info(*args)
    except ImportError:  # kernel-only use without vllm
        import logging

        logging.getLogger(__name__).info(*args)


def _apply_tile_env(
    tiles: TileSizes,
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None,
) -> TileSizes:
    prefill, decode_w13 = _tile_env()
    prefill_name = _PREFILL_TILES_ENV
    if lhs_cfgs.prequantized_fp8 and _e4m3_lhs_tile_env() is not None:
        prefill, prefill_name = _e4m3_lhs_tile_env(), _E4M3_LHS_TILES_ENV
    if (prefill is None and decode_w13 is None) or (
        tiles.tile_k != align_to(dims.size_k, pltpu.get_tpu_info().num_lanes)
        or fp8_rhs_feed_dtype(lhs_cfgs, rhs_cfgs) is None
    ):
        return tiles
    new, name = None, None
    if prefill is not None and dims.size_m > FP8_DECODE_MAX_M:
        spec = _prefill_spec_for(prefill, dims.size_m)
        sublane = _get_lhs_sublane_size(
            jnp.float8_e4m3fn if lhs_cfgs.prequantized_fp8 else lhs_cfgs.dtype,
            dims.size_m,
        )
        size_n_per_rhs = dims.size_n // (2 if fuse_act is not None else 1)
        spec_tn = None
        if spec is not None:
            spec_tn = spec.tile_n if fuse_act is not None else spec.tile_n_down
        if (
            spec is not None
            and all(b % sublane == 0 for b in spec.buckets)
            and (spec_tn is None or size_n_per_rhs % spec_tn == 0)
        ):
            new = dataclasses.replace(
                tiles,
                tile_m=spec.tile_m,
                bucket_base=spec.buckets[0],
                buckets=spec.buckets,
            )
            if spec_tn is not None:
                new = dataclasses.replace(new, tile_n=spec_tn)
            if spec.rhs_buffer_count is not None:
                new = dataclasses.replace(new, rhs_buffer_count=spec.rhs_buffer_count)
            name = prefill_name
    elif decode_w13 is not None and dims.size_m <= FP8_DECODE_MAX_M:
        tile_n, buffers_gate_up, buffers_down = decode_w13
        if dims.size_m > FP8_SMALL_DECODE_MAX_M:
            if fuse_act is not None:
                new = dataclasses.replace(tiles, rhs_buffer_count=buffers_gate_up)
        elif fuse_act is None:
            new = dataclasses.replace(tiles, rhs_buffer_count=buffers_down)
        elif (dims.size_n // 2) % tile_n == 0:
            new = dataclasses.replace(
                tiles, tile_n=tile_n, rhs_buffer_count=buffers_gate_up
            )
        name = _DECODE_W13_ENV
    if new is None:
        return tiles
    est = gmm_vmem_estimate(
        new.tile_m,
        new.tile_n,
        new.tile_k,
        lhs_cfgs=lhs_cfgs,
        rhs_cfgs=rhs_cfgs,
        fuse_act=fuse_act,
        rhs_buffer_count=new.rhs_buffer_count,
    )
    if est > vmem_limit_bytes:
        return tiles
    _log_tile_env_once(name, dims, new)
    return new


def calculate_tiling(
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None = None,
) -> TileSizes:
    """Calculate optimal tile sizes for GMM kernel."""
    return _apply_tile_env(
        _calculate_tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act),
        dims,
        lhs_cfgs,
        rhs_cfgs,
        vmem_limit_bytes,
        fuse_act,
    )


def _calculate_tiling(
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None = None,
) -> TileSizes:

    rhs_dtype = rhs_cfgs.quant_dtype or rhs_cfgs.dtype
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

    _gmm_vmem_estimate = functools.partial(
        gmm_vmem_estimate, lhs_cfgs=lhs_cfgs, rhs_cfgs=rhs_cfgs, fuse_act=fuse_act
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

    # If decreasing tile_n is no longer possible, we decrease tile_k instead.
    if tile_n < tile_n_limit:
        num_n_tiles -= 1
        tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles

        # Decrease tile_k until total memory fits in vmem limit and tile_k is valid.
        while (
            _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
            or not _is_tile_k_quant_block_compatible(tile_k)
        ) and tile_k > num_lanes:
            num_k_tiles += 1
            tile_k = align_to(dims.size_k, num_k_tiles * num_lanes) // num_k_tiles

    if tile_n == 0 or tile_k == 0:
        final_estimate = _gmm_vmem_estimate(tile_m, tile_n, tile_k)
        raise ValueError(
            f"Could not find valid tile sizes for {dims=} and"
            f" {final_estimate=} (limit: {vmem_limit_bytes})."
        )

    # TODO(alynie, kyuyeunk): max number of bucket was choosen empiirically.
    # Revisit the value to be based on number of instruction memory size.
    max_num_buckets = 4
    if (
        envs.TPU_GMM_FP8_W8A8
        and dims.size_m > FP8_DECODE_MAX_M
        and fp8_rhs_feed_dtype(lhs_cfgs, rhs_cfgs) is not None
    ):
        # Prefill chunks give each expert ~256 +- 16 rows (8192 tokens x top-4
        # over 128 experts, local or TP-sliced); 4 x 64-row buckets cap the
        # tile at 256, so half the groups spill into a second tile that
        # re-streams and re-quantizes the expert for a few rows. A fifth
        # bucket: tpu7x gate_up / down 332 / 159 -> 250 / 114 us (EP),
        # 482 / 382 -> 352 / 280 us (TP-sliced); 384 rows fall off a cliff
        # on EP's gate_up (1082 us). TPU_GMM_V2_PREFILL_TILES, when it
        # applies, still replaces these tiles.
        max_num_buckets = 5
    bucket_base = tile_m
    for _ in range(1, max_num_buckets):
        new_tile_m = tile_m + bucket_base
        if new_tile_m > dims.size_m:
            break
        if _gmm_vmem_estimate(new_tile_m, tile_n, tile_k) > vmem_limit_bytes:
            break
        tile_m = new_tile_m

    # Decode-sized buffer (the average group, size_m / size_group rows, fits
    # one tile): keep small groups on the fp8 feed instead of a >= 64-row
    # bf16 bucket. Partial buckets assume a single k tile (run_matmul_step),
    # and 16-row buckets a sublane tiling of at most 16 rows.
    sublane = _get_lhs_sublane_size(lhs_cfgs.dtype, dims.size_m)
    if (
        tile_m > bucket_base
        and tile_m >= FP8_DECODE_TILE_M
        and dims.size_m <= FP8_DECODE_TILE_M * dims.size_group
        and dims.size_m <= FP8_DECODE_MAX_M
        and num_k_tiles == 1
        and FP8_DECODE_BUCKETS[0] % sublane == 0
        and fp8_rhs_feed_dtype(lhs_cfgs, rhs_cfgs) is not None
    ):
        if dims.size_m <= FP8_SMALL_DECODE_MAX_M:
            return TileSizes(
                tile_m=FP8_RHS_TILE_M,
                tile_k=tile_k,
                tile_n=tile_n,
                bucket_base=FP8_RHS_TILE_M // 2,
            )
        return TileSizes(
            tile_m=FP8_DECODE_TILE_M,
            tile_k=tile_k,
            tile_n=tile_n,
            bucket_base=FP8_DECODE_BUCKETS[0],
            buckets=FP8_DECODE_BUCKETS,
        )

    # A small-size_m tile_m that did not grow makes every group pay for tile_m
    # rows, and rows cost MXU time on the fp8 rhs feed: use fp8-sized tiles in
    # two buckets. Two such tiles cost what one bf16 tile does, and more
    # buckets would bloat the program (each bucket is a copy of the body).
    if (
        bucket_base == tile_m
        and dims.size_m < 2 * tile_m  # growth stopped by size_m, not VMEM
        and fp8_rhs_feed_dtype(lhs_cfgs, rhs_cfgs) is not None
    ):
        if tile_m > FP8_RHS_MAX_BUCKET_M and tile_m % FP8_RHS_TILE_M == 0:
            tile_m = bucket_base = FP8_RHS_TILE_M
        # Partial buckets assume a single k tile (run_matmul_step).
        if num_k_tiles == 1 and tile_m == 2 * sublane:
            bucket_base = sublane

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
    lhs_row_scale: jax.Array | None = None,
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
        assert rhs_scale.shape[:3] == (size_group, num_quant_blocks, 1)
        assert scale_pairs.columns(rhs_scale) == size_n, rhs_scale.shape
        assert size_k % num_quant_blocks == 0

    assert group_offset.shape == (1,)
    if lhs_row_scale is not None:
        # A per-row scale comes with an e4m3 lhs.
        assert lhs.dtype == jnp.float8_e4m3fn, lhs.dtype
        # [m, 1], or lane-broadcast [m, lanes] (column 0 is the scale).
        assert lhs_row_scale.ndim == 2, lhs_row_scale.shape
        assert lhs_row_scale.shape[0] == size_m, lhs_row_scale.shape
        assert lhs_row_scale.shape[1] in (1, 128), (
            lhs_row_scale.shape
        )
        assert lhs_row_scale.dtype == jnp.float32, lhs_row_scale.dtype

    # e4m3 rows: the 8-bit sublane tiling (32 on tpu7x). The 16-row block of
    # the bf16 call does not lower (Mosaic cannot refold an 8-bit HBM lhs into
    # 16-row blocks).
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
    if cfgs.lhs_cfgs.prequantized_fp8:
        lhs_bytes = dims.size_m * (dims.size_k + fp32_bytes)

    rhs_size = dims.size_group * dims.size_k * dims.size_n
    rhs_bytes = rhs_size * rhs_bits // 8
    if cfgs.rhs_cfgs.has_scale:
        num_quant_blocks = pl.cdiv(dims.size_k, cfgs.rhs_cfgs.quant_block_size)
        rhs_bytes += dims.size_group * num_quant_blocks * dims.size_n * fp32_bytes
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
        + ("-lhs_e4m3" if cfgs.lhs_cfgs.prequantized_fp8 else "")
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
    lhs_row_scale: jax.Array | None = None,
):
    """Fills the GMM config for the GMM kernel.

    With ``lhs_row_scale`` (f32 [m, 1]) the lhs is e4m3 rows pre-quantized
    per row: configs are the bf16 lhs's (InputConfigs.prequantized_fp8)."""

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
        lhs_row_scale=lhs_row_scale,
    )
    prequantized = lhs_row_scale is not None
    lhs_dtype = jnp.dtype(jnp.bfloat16) if prequantized else lhs.dtype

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
        scale_packed=has_scale and scale_pairs.is_packed(rhs_scale),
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
        dtype=lhs_dtype,
        prequantized_fp8=prequantized,
    )

    if out_dtype is None:
        out_dtype = lhs_dtype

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
        if key.endswith(("prequantized_fp8", "scale_packed")):
            # Only a pre-quantized lhs / packed scale adds a key: other
            # calls' metadata (and so their custom call) is unchanged.
            if val:
                ret[key] = 1
            continue
        if not isinstance(val, str | int | float):
            val = str(val)
        ret[key] = val
    w8a8 = _w8a8_buckets(cfgs)
    if w8a8:
        # Only with TPU_GMM_FP8_W8A8 on: key-off metadata is unchanged.
        ret["fp8_w8a8_buckets"] = str(w8a8)
        _log_once(
            ("w8a8", cfgs.dims.size_k, cfgs.dims.size_n),
            "gmm_v2 TPU_GMM_FP8_W8A8 on: size_m=%d k=%d n=%d tile_m=%d buckets "
            "%s run fp8 x fp8 (rhs e4m3 per-column, lhs e4m3 per-row scales)",
            cfgs.dims.size_m, cfgs.dims.size_k, cfgs.dims.size_n,
            cfgs.tiles.tile_m, w8a8,
        )
    return ret


def pipeline_scratch_shapes(cfgs: GmmConfigs) -> list:
    """VMEM scratch of run_gmm_pipeline: partial_out_ref, acc_ref."""
    tiles = cfgs.tiles
    acc_cols = 2 * tiles.tile_n if cfgs.fuse_act is not None else tiles.tile_n
    return [
        pltpu.VMEM((cfgs.dims.size_lhs_sublane, tiles.tile_n), cfgs.out_dtype),
        pltpu.VMEM((tiles.tile_m, acc_cols), cfgs.acc_dtype),
    ]


def metadata_scratch_shape(cfgs: GmmConfigs) -> MetadataRef:
    dims = cfgs.dims
    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, cfgs.tiles.tile_m) - 1
    return MetadataRef(
        gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
        gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
    )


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
    layer: jax.Array | int | None = None,
    lhs_row_scale: jax.Array | None = None,  # f32 [size_m, 1]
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
        rhs_scale: The rhs scale of shape [size_group, num_blocks, 1, out_size].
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
        layer: Optional layer index (int or traced int32). If given, rhs,
            rhs_scale and rhs_bias are stacked over layers ([L, ...]) and the
            kernel reads layer `layer` in place (no XLA slice, no copy).
        lhs_row_scale: Optional f32 [size_m, 1] per-row scales of an e4m3
            lhs (lhs ~= lhs * lhs_row_scale): the fp8 x fp8 buckets
            (TPU_GMM_FP8_W8A8) contract the rows as they are instead of
            quantizing them in the kernel. Configs, tiles and the default
            output dtype are the bf16 lhs's. A call that would run any other
            bucket takes the lhs dequantized to bf16 instead.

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
        if lhs_row_scale is not None:
            lhs_row_scale = jnp.pad(
                lhs_row_scale, ((0, padded_size_m - size_m), (0, 0))
            )

    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    else:
        if jnp.isscalar(group_offset):
            group_offset = group_offset[None]

    if vmem_limit_bytes is None:
        vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
    stacked = layer is not None
    if stacked:
        stacked_ops.check_scale_dtype(rhs_scale)
        _check_f32_scales(rhs_bias)

    def configs(lhs, rhs_scale, lhs_row_scale):
        scale_stk = stacked and _scale_stacked(rhs_scale, rhs)
        return make_gmm_configs(
            lhs,
            layer_view(rhs) if stacked else rhs,
            layer_view(rhs_scale) if scale_stk else rhs_scale,
            layer_view(rhs_bias) if stacked else rhs_bias,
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
            lhs_row_scale=lhs_row_scale,
        )

    cfgs = configs(lhs, rhs_scale, lhs_row_scale)
    if cfgs.rhs_cfgs.scale_packed and not _packed_scale_ok(cfgs):
        rhs_scale = _f32_scale_layer(rhs_scale, rhs, layer)
        cfgs = configs(lhs, rhs_scale, lhs_row_scale)
    if lhs_row_scale is not None and not _row_scaled_lhs_ok(cfgs):
        _log_once(
            ("lhs_e4m3_fallback", cfgs.dims.size_m, cfgs.dims.size_k),
            "gmm_v2 e4m3 lhs (size_m=%d k=%d tiles %s): not every bucket runs "
            "fp8 x fp8, so the lhs is dequantized to bf16",
            cfgs.dims.size_m, cfgs.dims.size_k, cfgs.tiles,
        )
        lhs = dequantize_rows_fp8(lhs, lhs_row_scale)
        lhs_row_scale = None
        cfgs = configs(lhs, rhs_scale, None)
        if cfgs.rhs_cfgs.scale_packed and not _packed_scale_ok(cfgs):
            rhs_scale = _f32_scale_layer(rhs_scale, rhs, layer)
            cfgs = configs(lhs, rhs_scale, None)
    scale_stk = stacked and _scale_stacked(rhs_scale, rhs)
    dims = cfgs.dims

    # Prepare block specs.
    rhs_scale_spec = rhs_bias_spec = None
    if rhs_scale is not None:
        if not cfgs.rhs_cfgs.scale_packed:
            rhs_scale = rhs_scale.astype(jnp.float32)
        rhs_scale_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if rhs_bias is not None:
        rhs_bias = rhs_bias.astype(jnp.float32)
        rhs_bias_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    # Initialize scratch shapes.
    scratch_shapes = [*pipeline_scratch_shapes(cfgs), metadata_scratch_shape(cfgs)]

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
    rhs_weights = WeightsRef(weight=rhs, scale=rhs_scale, bias=rhs_bias)

    kernel = functools.partial(kernel_main, cfgs=cfgs)
    prefetch = (group_sizes, group_offset)
    extra_in, extra_specs = (), []
    if lhs_row_scale is not None:
        kernel = functools.partial(_kernel_main_row_scaled, cfgs=cfgs)
        extra_in = (lhs_row_scale,)
        extra_specs = [pl.BlockSpec(memory_space=pltpu.HBM)]
    if stacked:
        kernel = (layer_kernel if scale_stk or rhs_scale is None else _weight_layer_kernel)(kernel, 2, (1,))
        prefetch += (_layer_index(layer),)

    return tight_vmem.pallas_call(
        kernel,
        out_shape=out_init,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(prefetch),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                WeightsRef(
                    weight=pl.BlockSpec(memory_space=pltpu.HBM),
                    scale=rhs_scale_spec,
                    bias=rhs_bias_spec,
                ),
                *extra_specs,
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
    )(*prefetch, lhs, rhs_weights, *extra_in)[
        :size_m, : cfgs.out_size_n
    ]


def dequantize_rows_fp8(x8: jax.Array, row_scale: jax.Array) -> jax.Array:
    """bf16 rows of e4m3 ``x8`` [m, k] with f32 ``row_scale`` [m, 1] (or
    lane-broadcast [m, lanes]: column 0 is the scale)."""
    return (x8.astype(jnp.float32) * row_scale[:, :1]).astype(jnp.bfloat16)


def _row_scaled_lhs_ok(cfgs: GmmConfigs) -> bool:
    """Whether a pre-quantized lhs can run as is: every bucket's body must be
    the fp8 x fp8 one (the only one that reads the row scales), on whole k
    tiles (no stale lhs columns to zero) and sublane-aligned buckets."""
    sublane = cfgs.dims.size_lhs_sublane
    return (
        cfgs.lhs_cfgs.prequantized_fp8
        and cfgs.dims.size_k % cfgs.tiles.tile_k == 0
        and all(b % sublane == 0 for b in cfgs.tiles.bucket_sizes)
        and all(
            cfgs.fp8_rhs_dtype(b) is None and cfgs.uses_fp8_w8a8(b)
            for b in cfgs.tiles.bucket_sizes
        )
    )


def _packed_scale_ok(cfgs: GmmConfigs) -> bool:
    """Whether bf16-pair block scales can stay packed: every bucket's body is
    the fp8 x fp8 one (the only one that widens them, _w8a8_block_scale), and
    each rhs tile's columns lie in one half of the scale words."""
    tile_n = cfgs.tiles.tile_n
    if cfgs.fuse_act is None:
        halves_ok = cfgs.dims.size_n % 2 == 0 and (cfgs.dims.size_n // 2) % tile_n == 0
    else:
        halves_ok = cfgs.out_size_n % tile_n == 0
    return halves_ok and _w8a8_only(cfgs)


def _kernel_main_row_scaled(
    lhs_group_sizes_ref,
    group_offset_ref,
    lhs_ref,
    rhs_ref,
    lhs_row_scale_ref,
    out_ref,
    *scratch,
    cfgs: GmmConfigs,
):
    """kernel_main with the pre-quantized lhs's row scales as a third input."""
    kernel_main(
        lhs_group_sizes_ref,
        group_offset_ref,
        lhs_ref,
        rhs_ref,
        out_ref,
        *scratch,
        cfgs=cfgs,
        lhs_row_scale_ref=lhs_row_scale_ref,
    )


# kernel_mlp hands down's pipeline a prefetched block (newer Pallas TPU API).
_HAS_PIPELINE_PREFETCH = "prefetched_count" in {
    f.name for f in dataclasses.fields(pl.Buffered)
} and hasattr(pltpu, "emit_pipeline_with_allocations")


def _decode_tiles(cfgs: GmmConfigs) -> bool:
    """Decode-sized tiles whose smallest bucket takes the fp8 rhs feed."""
    tiles = cfgs.tiles
    return (
        tiles.tile_m <= FP8_DECODE_TILE_M
        and cfgs.fp8_rhs_dtype(tiles.bucket_sizes[0]) is not None
    )


def _mlp_fusable(cfgs1: GmmConfigs, cfgs2: GmmConfigs, vmem_limit_bytes: int) -> bool:
    """Whether kernel_mlp can run both gmms on one fill_metadata layout."""

    def vmem(cfgs):
        t = cfgs.tiles
        return gmm_vmem_estimate(
            t.tile_m,
            t.tile_n,
            t.tile_k,
            lhs_cfgs=cfgs.lhs_cfgs,
            rhs_cfgs=cfgs.rhs_cfgs,
            fuse_act=cfgs.fuse_act,
            rhs_buffer_count=t.rhs_buffer_count,
        )

    # The prefetch window (2 down weight blocks) lives through both pipelines;
    # down's pipeline double-buffers its weights in it.
    t2 = cfgs2.tiles
    block2 = rhs_weight_block_bytes(t2.tile_k, t2.tile_n, cfgs2.rhs_cfgs)
    window = 2 * block2

    # kernel_mlp's scratch keeps both pipelines' partial_out and acc resident.
    def scratch(cfgs):
        return sum(
            math.prod(x.shape) * jnp.dtype(x.dtype).itemsize
            for x in pipeline_scratch_shapes(cfgs)
        )

    fits = (
        vmem(cfgs1) + scratch(cfgs2) + window <= vmem_limit_bytes
        and vmem(cfgs2) - t2.rhs_buffer_count * block2 + scratch(cfgs1) + window
        <= vmem_limit_bytes
    )
    return (
        fits
        and
        # Decode-sized tiles only: the fused program holds both gmms' bucket
        # bodies, and large ones would bloat it.
        _decode_tiles(cfgs1)
        and _decode_tiles(cfgs2)
        and not cfgs1.zero_init
        and not cfgs2.zero_init
        and cfgs1.tiles.tile_m == cfgs2.tiles.tile_m
        and cfgs1.dims.size_lhs_sublane == cfgs2.dims.size_lhs_sublane
        and cfgs1.dims.size_group == cfgs2.dims.size_group
        and cfgs1.out_size_n == cfgs2.dims.size_k
        # kernel_mlp prefetches one whole expert of the second rhs.
        and cfgs2.fuse_act is None
        and not cfgs2.rhs_cfgs.should_unpack
        and cfgs2.tiles.tile_k == cfgs2.dims.size_k
        and cfgs2.tiles.tile_n == cfgs2.dims.size_n
        and cfgs1.out_size_n % pltpu.get_tpu_info().num_lanes == 0
    )


_stream_logged: set[int] = set()


def _decode_stream_spec() -> tuple[int, int, int] | None:
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream

    return gmm_decode_stream.parse_spec(envs.TPU_GMM_V2_DECODE_STREAM)


def _log_stream_once(size_m: int, chunk: int, slots: int, max_m: int) -> None:
    if size_m in _stream_logged:
        return
    _stream_logged.add(size_m)
    args = (
        "TPU_GMM_V2_DECODE_STREAM=%s on: gmm_v2_mlp size_m=%d runs the streamed "
        "decode MLP kernel (chunk rows %d, slots %d, max size_m %d)",
        os.environ.get("TPU_GMM_V2_DECODE_STREAM"), size_m, chunk, slots, max_m,
    )
    try:
        from vllm_torchtpu.logger import init_logger

        init_logger(__name__).info(*args)
    except ImportError:  # kernel-only use without vllm
        import logging

        logging.getLogger(__name__).info(*args)


def decode_stream_applies(lhs, rhs1, rhs2, rhs1_scale, rhs2_scale, fuse_act) -> bool:
    """Whether gmm_v2_mlp runs these operands as gmm_decode_stream (static)."""
    stream = _decode_stream_spec()
    if stream is None:
        return False
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream

    chunk, _, max_m = stream
    size_m = lhs.shape[0]
    padded = align_to(size_m, _get_lhs_sublane_size(lhs.dtype, size_m))
    lhs = jax.ShapeDtypeStruct((padded, lhs.shape[1]), lhs.dtype)
    return (
        gmm_decode_stream.eligible(
            lhs, rhs1, rhs2, rhs1_scale, rhs2_scale, fuse_act, chunk, max_m
        )
        is None
    )


@jax.jit(
    static_argnames=[
        "fuse_act", "preferred_element_type", "maybe_quantize_lhs", "max_group_size",
        "zero_tail", "row_mask",
    ]
)
def gmm_v2_mlp(
    lhs: jax.Array,  # [size_m, size_k]
    rhs1: jax.Array,  # [size_group, size_k, size_n1]
    rhs2: jax.Array,  # [size_group, size_n1 // (2 if fuse_act else 1), size_n2]
    group_sizes: jax.Array,  # int32[size_lhs_group]
    rhs1_scale: jax.Array | None = None,
    rhs2_scale: jax.Array | None = None,
    group_offset: jax.Array | None = None,  # int32[1]
    *,
    fuse_act: str | None = None,
    preferred_element_type: jnp.dtype | None = None,
    maybe_quantize_lhs: bool = True,
    max_group_size: int | None = None,
    zero_tail: bool = False,
    row_mask: bool = False,
    layer: jax.Array | int | None = None,
    lhs_row_scale: jax.Array | None = None,  # f32 [size_m, 1]
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """gmm_v2(gmm_v2(lhs, rhs1, fuse_act), rhs2) for an MoE expert MLP.

    lhs_row_scale: per-row scales of an e4m3 lhs (see gmm_v2); only the
    first gmm takes it, and the call always runs as two gmm_v2 calls (the
    streamed and fused kernels take a bf16 lhs).

    For decode-sized tiles the two run in one kernel (kernel_mlp), which loads
    the second gmm's first weight block under the first gmm's compute: as two
    calls, each exposes its first block's DMA. Otherwise it is two gmm_v2 calls.
    With TPU_GMM_V2_DECODE_STREAM, decode-sized fp4 calls run
    gmm_decode_stream instead. max_group_size bounds the rows of one group
    (the token count of a top-k routing); None means size_m. zero_tail is
    passed to gmm_decode_stream (`decode_stream_applies` says whether it
    runs); the other kernels ignore it. row_mask (only where
    `decode_stream_applies`): also returns gmm_decode_stream's int32
    [size_m, 1] row mask. layer (see gmm_v2): rhs1/rhs2 and their scales are
    stacked over layers and every path reads layer `layer` in place.
    """
    stacked = layer is not None
    if stacked:
        stacked_ops.check_scale_dtype(rhs1_scale, rhs2_scale)
    view = layer_view if stacked else (lambda x: x)

    # Two calls take the scales as given: gmm_v2 keeps bf16 pairs packed on
    # its fp8 x fp8 tiles (_packed_scale_ok) and widens them otherwise.
    def two_calls(rhs1_scale=rhs1_scale, rhs2_scale=rhs2_scale):
        h = gmm_v2(
            lhs,
            rhs1,
            group_sizes,
            rhs_scale=rhs1_scale,
            group_offset=group_offset,
            zero_initialize=False,
            fuse_act=fuse_act,
            maybe_quantize_lhs=maybe_quantize_lhs,
            layer=layer,
            **({} if lhs_row_scale is None else {"lhs_row_scale": lhs_row_scale}),
        )
        return gmm_v2(
            h[:, : rhs2.shape[-2]],
            rhs2,
            group_sizes,
            rhs_scale=rhs2_scale,
            group_offset=group_offset,
            zero_initialize=False,
            preferred_element_type=preferred_element_type,
            maybe_quantize_lhs=maybe_quantize_lhs,
            layer=layer,
        )

    size_m = lhs.shape[0]
    padded_size_m = align_to(size_m, _get_lhs_sublane_size(lhs.dtype, size_m))
    if padded_size_m != size_m:
        lhs = jnp.pad(lhs, ((0, padded_size_m - size_m), (0, 0)))
    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    elif jnp.isscalar(group_offset):
        group_offset = group_offset[None]
    if lhs_row_scale is not None:
        if row_mask:
            raise ValueError("row_mask needs the gmm_decode_stream path")
        if padded_size_m != size_m:
            lhs_row_scale = jnp.pad(
                lhs_row_scale, ((0, padded_size_m - size_m), (0, 0))
            )
        return two_calls()[:size_m]
    stream = _decode_stream_spec()
    if stream is not None:
        from vllm_torchtpu.kernels.megablox import gmm_decode_stream

        chunk, slots, max_m = stream
        if (
            gmm_decode_stream.eligible(
                lhs, view(rhs1), view(rhs2), view(rhs1_scale), view(rhs2_scale),
                fuse_act, chunk, max_m,
            )
            is None
        ):
            _log_stream_once(padded_size_m, chunk, slots, max_m)
            out = gmm_decode_stream.gmm_decode_stream_mlp(
                lhs,
                rhs1,
                rhs2,
                group_sizes,
                rhs1_scale,
                rhs2_scale,
                group_offset,
                fuse_act=fuse_act,
                out_dtype=preferred_element_type,
                chunk_rows=chunk,
                slots=slots,
                max_group_size=max_group_size,
                zero_tail=zero_tail,
                row_mask=row_mask,
                layer=layer,
            )
            if row_mask:
                return out[0][:size_m], out[1][:size_m]
            return out[:size_m]
    if row_mask:
        raise ValueError("row_mask needs the gmm_decode_stream path")
    vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)

    # Past the streamed kernel, the scales are read as f32.
    rhs1_scale = _f32_scale_layer(rhs1_scale, rhs1, layer)
    rhs2_scale = _f32_scale_layer(rhs2_scale, rhs2, layer)
    scale_stk = stacked and (_scale_stacked(rhs1_scale, rhs1) or rhs1_scale is None)
    sview = view if scale_stk else (lambda x: x)
    common = dict(
        tile_info=calculate_tiling,
        vmem_limit_bytes=vmem_limit_bytes,
        acc_dtype=None,
        maybe_quantize_lhs=maybe_quantize_lhs,
        zero_initialize=False,
    )
    cfgs1 = make_gmm_configs(
        lhs,
        view(rhs1),
        sview(rhs1_scale),
        None,
        group_sizes,
        group_offset,
        out_dtype=None,
        fuse_act=fuse_act,
        **common,
    )
    if cfgs1.out_size_n != rhs2.shape[-2] or not _HAS_PIPELINE_PREFETCH:
        return two_calls()[:size_m]
    h_shape = jax.ShapeDtypeStruct((padded_size_m, cfgs1.out_size_n), cfgs1.out_dtype)
    cfgs2 = make_gmm_configs(
        h_shape,
        view(rhs2),
        sview(rhs2_scale),
        None,
        group_sizes,
        group_offset,
        out_dtype=preferred_element_type,
        **common,
    )
    if not _mlp_fusable(cfgs1, cfgs2, vmem_limit_bytes):
        return two_calls()[:size_m]

    def weights_ref(rhs, rhs_scale):
        if rhs_scale is not None:
            rhs_scale = rhs_scale.astype(jnp.float32)
        spec = WeightsRef(
            weight=pl.BlockSpec(memory_space=pltpu.HBM),
            scale=None if rhs_scale is None else pl.BlockSpec(memory_space=pltpu.HBM),
            bias=None,
        )
        return WeightsRef(weight=rhs, scale=rhs_scale, bias=None), spec

    rhs1_ref, rhs1_spec = weights_ref(rhs1, rhs1_scale)
    rhs2_ref, rhs2_spec = weights_ref(rhs2, rhs2_scale)
    num_lanes = pltpu.get_tpu_info().num_lanes
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    cost1, cost2 = get_cost_estimate(cfgs1), get_cost_estimate(cfgs2)
    kernel = functools.partial(kernel_mlp, cfgs1=cfgs1, cfgs2=cfgs2)
    prefetch = (group_sizes, group_offset)
    if stacked:
        kernel = (layer_kernel if scale_stk else _weight_layer_kernel)(kernel, 2, (1, 2))
        prefetch += (_layer_index(layer),)
    out, _ = tight_vmem.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(
                (padded_size_m, align_to(cfgs2.out_size_n, num_lanes)),
                cfgs2.out_dtype,
            ),
            h_shape,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(prefetch),
            in_specs=[hbm, rhs1_spec, rhs2_spec],
            out_specs=[hbm, hbm],
            scratch_shapes=[
                *pipeline_scratch_shapes(cfgs1),
                *pipeline_scratch_shapes(cfgs2),
                metadata_scratch_shape(cfgs1),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=f"mlp-{get_scope_name(cfgs1)}-{get_scope_name(cfgs2)}",
        cost_estimate=pl.CostEstimate(
            flops=cost1.flops + cost2.flops,
            bytes_accessed=cost1.bytes_accessed + cost2.bytes_accessed,
            transcendentals=0,
        ),
        metadata={
            **{f"gmm1.{k}": v for k, v in get_metadata(cfgs1).items()},
            **{f"gmm2.{k}": v for k, v in get_metadata(cfgs2).items()},
        },
    )(*prefetch, lhs, rhs1_ref, rhs2_ref)
    return out[:size_m, : cfgs2.out_size_n]
