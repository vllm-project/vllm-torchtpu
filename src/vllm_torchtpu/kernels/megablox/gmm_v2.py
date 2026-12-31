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

from vllm_torchtpu import envs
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


def _row_div(x: jax.Array, sub: int) -> jax.Array:
    """x // sub for a row offset x >= 0: a logical shift when sub is a power of
    two (signed // and % by a constant compile to a sign-fixup sequence, and the
    index maps evaluate them on every grid step)."""
    if sub & (sub - 1) == 0:
        return lax.shift_right_logical(x, jnp.int32(sub.bit_length() - 1))
    return x // sub


def _row_mod(x: jax.Array, sub: int) -> jax.Array:
    """x % sub for a row offset x >= 0 (see _row_div)."""
    if sub & (sub - 1) == 0:
        return x & jnp.int32(sub - 1)
    return x % sub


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
        if scale_pairs.is_packed(s_gate):
            # Word n holds gate column n and up column n: up has no scale ref.
            s_gate, s_up = (scale_pairs.unpack_half(s_gate, h) for h in (False, True))
        else:
            s_up = self.up.get_scale(replicate_size)
        return interleave_lane(s_gate, s_up)

    def get_bias(self) -> jax.Array:
        b_gate = self.gate.get_bias()
        b_up = self.up.get_bias()
        return interleave_lane(b_gate, b_up)


@dataclasses.dataclass(frozen=True)
class WidenedScaleRef(RhsRef):
    """rhs whose bf16-pair scale block (scale_pairs) a grid step widened into
    an f32 VMEM buffer.

    Every use then loads the scale in the layout it needs (e.g. broadcast
    across sublanes), as from a DMA'd f32 block, where uses of the widened
    value itself relay it out with sublane permutes.
    """

    rhs: RhsRef
    scale: Any  # f32 [num_quant_blocks, 1, rhs tile_n]
    # A fused tile's scale columns in [gate | up] order (scale_pairs.unpack)
    # instead of the weight's interleave_lane order: get_scale interleaves
    # them, the fp8 x fp8 requant reads them as they are (halves=True).
    halves: bool = False

    def get_weight(self) -> jax.Array:
        return self.rhs.get_weight()

    def get_scale(self, replicate_size: int | None = None) -> jax.Array:
        if self.halves:
            h = self.scale.shape[-1] // 2
            rows = slice(None)
            if replicate_size is not None:
                rows = pl.ds(0, replicate_size, 0)
            scale = self.scale[:, rows, :]
            return interleave_lane(scale[..., :h], scale[..., h:])
        if replicate_size is not None:
            return self.scale[:, pl.ds(0, replicate_size, 0), :]
        return self.scale[...]

    def get_bias(self) -> jax.Array:
        return self.rhs.get_bias()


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
    # Scales stay bf16 pairs (scale_pairs) in HBM and are widened per tile.
    packed_scale: bool = False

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


def _f32_scale(rhs_scale: jax.Array, rhs: jax.Array) -> jax.Array:
    """Scales stored as bf16 pairs (scale_pairs) unpacked to gmm_v2's f32 layout:
    one pass over the scales per call, which the decode stream kernel and
    gmm_v2 tiles that widen their own scale block (_tiles_widen_packed_scale)
    avoid."""
    if scale_pairs.is_packed(rhs_scale):
        # Only the NVFP4 requant writes bf16 pairs; no other scale is int32.
        assert rhs.dtype == jnp.float4_e2m1fn, (rhs.dtype, rhs_scale.dtype)
        return scale_pairs.unpack_experts(rhs_scale)
    return rhs_scale


def _tiles_widen_packed_scale(cfgs: "GmmConfigs") -> bool:
    """Whether each grid step widens its own bf16-pair scale block.

    A word holds columns n and n + size_n / 2, so a fused gate/up tile gets
    its gate and up columns from the same words. An unfused tile would need
    a lane concat of both halves, which costs more per grid step than the
    one unpack pass, except on prefill fp8 x fp8 tiles that span every
    column (_widens_whole_row_scale). The roll / chunk / pipe bodies slice
    the f32 scale ref by column.
    """
    # Only the NVFP4 requant writes bf16 pairs; no other scale is int32.
    assert cfgs.rhs_cfgs.quant_dtype == jnp.float4_e2m1fn, cfgs.rhs_cfgs
    if cfgs.scale_half >= 0 or _widens_whole_row_scale(cfgs):
        return True
    return cfgs.fuse_act is not None and _k1_body_mode(cfgs) in (
        None,
        "single",
        "hoist",
    )


def _widens_whole_row_scale(cfgs: "GmmConfigs") -> bool:
    """Whether an unfused tile widens its bf16-pair scale block itself.

    A prefill fp8 x fp8 tile that spans every column holds both halves of
    each word, so each grid step widens them into two lane-aligned column
    ranges instead of a separate unpack pass that writes and re-reads f32
    scales of twice the size.
    """
    buckets = cfgs.tiles.bucket_sizes
    return (
        cfgs.fuse_act is None
        and cfgs.tiles.tile_n == cfgs.dims.size_n
        and bool(buckets)
        and all(cfgs.uses_fp8_w8a8(b) for b in buckets)
    )


def requantize_fp8_colscale(
    w: jax.Array,  # fp4 [tile_k, tile_n]
    block_scale: jax.Array,  # f32 [tile_k // qbs, 1, tile_n]
    qbs: int,
    work_dtype: jnp.dtype,
    ratio_buf: Any = None,  # f32 VMEM [tile_k // qbs, 1, tile_n]
    halves: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Re-expresses per-K-block scaled fp4 as e4m3 with one scale per column.

    Returns (w8, col_scale [1, tile_n] f32) with w8 * col_scale ~= w * block_scale,
    so the tile is a single full-depth fp8 matmul scaled once at the end,
    without the per-block f32 accumulate of the per-block fp8 feed.

    With ratio_buf, the per-block ratios go through VMEM and come back as a
    zero-stride load that already fills a packed work_dtype vreg's rows: the
    same values as broadcasting the ratio value, which costs sublane permutes
    per weight vreg instead.

    halves: block_scale (and ratio_buf) hold w's interleave_lane columns as
    two contiguous halves; ratios and col_scale are interleaved to match w.
    """
    fp8 = jnp.float8_e4m3fn
    w_max = float(jnp.finfo(w.dtype).max)
    col_max = jnp.max(block_scale, axis=0)  # [1, tile_n]
    col_scale = col_max * (w_max / float(jnp.finfo(fp8).max))
    ratio = block_scale / jnp.where(col_scale == 0, 1.0, col_scale)
    num_blocks, tile_n = block_scale.shape[0], w.shape[1]

    def to_w_order(x):
        h = tile_n // 2
        return interleave_lane(x[..., :h], x[..., h:]) if halves else x

    col_scale = to_w_order(col_scale)
    w_work = w.astype(work_dtype)
    if ratio_buf is None:
        w_blocks = w_work.reshape(num_blocks, qbs, tile_n) * to_w_order(
            ratio.astype(work_dtype)
        )
    else:
        rows = pltpu.get_tpu_info().get_sublane_tiling(work_dtype)
        assert qbs % rows == 0, (qbs, rows)
        ratio_buf[...] = ratio
        ratio_rows = ratio_buf[:, pl.ds(0, rows, 0), :].astype(work_dtype)
        ratio_rows = to_w_order(ratio_rows)
        w_blocks = w_work.reshape(num_blocks, qbs // rows, rows, tile_n) * (
            ratio_rows[:, None]
        )
    return w_blocks.reshape(-1, tile_n).astype(fp8), col_scale


def quantize_rows_fp8(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-row e4m3 quantization: returns (x8, row_scale [m, 1] f32)."""
    fp8 = jnp.float8_e4m3fn
    amax = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(jnp.float32)
    row_scale = amax / float(jnp.finfo(fp8).max)
    inv = jnp.where(row_scale == 0, 0.0, 1.0 / row_scale).astype(x.dtype)
    return (x * inv).astype(fp8), row_scale


def _quantize_rows_fp8_kernel(x_ref, q_ref, s_ref):
    """One-pass Pallas form of `quantize_rows_fp8` on HBM 2D rows."""
    q, s = quantize_rows_fp8(x_ref[...])
    q_ref[...] = q
    s_ref[...] = s


_QUANT_ROWS_MAX_TILE_ELEMS = 2 * 1024 * 1024


def _quant_rows_block_m(rows: int, width: int) -> int | None:
    if width % 128 != 0 or rows < 8:
        return None
    for tm in (512, 256, 128, 64, 32, 16, 8):
        if rows % tm == 0 and tm * width <= _QUANT_ROWS_MAX_TILE_ELEMS:
            return tm
    return None


@functools.partial(jax.jit, static_argnames=("interpret",))
def quantize_rows_fp8_pallas(
    x: jax.Array, *, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """One-pass Pallas per-row e4m3 quantization matching `quantize_rows_fp8`
    for HBM 2D inputs (falls back to `quantize_rows_fp8` when untiled)."""
    rows, k = x.shape
    tm = _quant_rows_block_m(rows, k)
    if tm is None:
        return quantize_rows_fp8(x)
    vmem = min(32 << 20, max(8 << 20, tm * k * 10 + (4 << 20)))
    return pl.pallas_call(
        _quantize_rows_fp8_kernel,
        grid=(rows // tm,),
        in_specs=[pl.BlockSpec((tm, k), lambda i: (i, 0))],
        out_specs=[
            pl.BlockSpec((tm, k), lambda i: (i, 0)),
            pl.BlockSpec((tm, 1), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, k), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=vmem
        ),
        interpret=interpret,
        name="megablox_gmm_v2_quantize_rows_fp8",
    )(x)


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
    # lhs holds e4m3 codes with f32 per-row scales (gmm_v2's lhs_scale).
    lhs_row_scale: bool = False
    # First rhs column of a call that computes the dims.size_n columns from
    # there (gmm_v2's n_block); rhs refs are windowed to them.
    n_offset: int = 0
    # With n_block and bf16-pair scales: the window lies in one half of the
    # columns, whose scales are this half (0 low, 1 high) of words
    # [scale_offset, scale_offset + size_n); -1: no such window.
    scale_half: int = -1
    scale_offset: int = 0

    @property
    def work_dtype(self) -> jnp.dtype:
        """The dtype the kernel dequantizes rhs tiles in: lhs's, bf16 for
        e4m3 rows with row scales."""
        return jnp.bfloat16.dtype if self.lhs_row_scale else self.lhs_cfgs.dtype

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

        sub = self.cfgs.dims.size_lhs_sublane
        row_start = _row_div(m_start, sub)
        row_end = _row_div(m_end + (sub - 1), sub)
        row_size = row_end - row_start

        return (pl.ds(row_start, row_size), 0, k_id)

    def lhs_scale_index_map(self, n_id: jax.Array, gm_id: jax.Array, k_id: jax.Array):
        rows, _, _ = self.lhs_index_map(n_id, gm_id, k_id)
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
        return (group_id, b_tile_id, 0, n_id)

    def out_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
        is_last_gm = gm_id == (pl.num_programs(1) - 1)
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

        sub = self.cfgs.dims.size_lhs_sublane
        row_start = _row_div(m_start, sub)
        capped_row_end = _row_div(m_end, sub)
        last_row_end = _row_div(m_end + (sub - 1), sub)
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
    if cfgs.lhs_row_scale:
        lhs_block_spec = (
            lhs_block_spec,
            pl.BlockSpec(
                (bounded_slice_gm, cfgs.dims.size_lhs_sublane, 1),
                index_map.lhs_scale_index_map,
            ),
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
        scale_cols = cfgs.tiles.tile_n
        if cfgs.rhs_cfgs.packed_scale and cfgs.fuse_act is None:
            if cfgs.scale_half < 0:
                scale_cols //= 2  # bf16-pair words, one per column pair
        rhs_scale_block_spec = pl.BlockSpec(
            (None, cfgs.num_quant_blocks_per_tile_k, 1, scale_cols),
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
    scale_buf_ref: jax.Array | None = None,  # [num_quant_blocks, 1, rhs tile_n]
    rhs8_ref: jax.Array | None = None,  # e4m3 [tile_k, rhs_n] (w8a8_rhs_cache)
    col_scale_ref: jax.Array | None = None,  # f32 [1, rhs_n]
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
        scale_buf_ref: f32 buffer the step widens a bf16-pair scale block into
            (see WidenedScaleRef); fp8 x fp8 buckets then stage their
            requant ratios in it (requantize_fp8_colscale).
        cfgs: GmmConfigs.
    """

    tiled_lhs_scale_ref = None
    if cfgs.lhs_row_scale:
        tiled_lhs_ref, tiled_lhs_scale_ref = tiled_lhs_ref

    if scale_buf_ref is not None and cfgs.rhs_cfgs.packed_scale:
        # fp8 x fp8 tiles take the words widened in place (scale_pairs.unpack
        # order); fused tiles without them keep the weight's lane order.
        halves = isinstance(tiled_rhs_ref, FusedWeightsRef) and bool(
            _w8a8_buckets(cfgs)
        )
        if isinstance(tiled_rhs_ref, FusedWeightsRef) and not halves:
            scale_buf_ref[...] = tiled_rhs_ref.get_scale()
        elif cfgs.scale_half >= 0:
            scale_pairs.widen_half_into(
                tiled_rhs_ref.scale, scale_buf_ref, bool(cfgs.scale_half)
            )
        else:
            words_ref = tiled_rhs_ref.gate.scale if halves else tiled_rhs_ref.scale
            scale_pairs.widen_into(words_ref, scale_buf_ref)
        tiled_rhs_ref = WidenedScaleRef(tiled_rhs_ref, scale_buf_ref, halves)

    gm_id = pl.program_id(1)
    m_start = metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
    m_offset = m_start - _row_mod(m_start, cfgs.dims.size_lhs_sublane)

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
        last_row = _row_div(m_end_local, cfgs.dims.size_lhs_sublane)
        partial_out_ref[...] = jnp.where(
            _row_mod(m_end_local, cfgs.dims.size_lhs_sublane) == 0,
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
        if rhs_pre is not None:
            tiled_rhs = rhs_pre
        elif rhs8_ref is not None:
            tiled_rhs = rhs8_ref
        else:
            tiled_rhs = tiled_rhs_ref.get_weight()

        # This should only be taken in the case where we don't requantize
        # the scales and thus we need to dequantize inside VMEM to avoid small
        # contracting dimmensions
        rhs_tile_n = tiled_rhs.shape[1]
        rhs_qbs = cfgs.rhs_cfgs.quant_block_size
        dequant_after = cfgs.rhs_cfgs.should_dequantize_after_matmul
        fp8_rhs = cfgs.fp8_rhs_dtype(bucket_m)
        col_scale = row_scale = None
        if rhs_pre is not None:
            # Already dequantized once for every bucket (k1 body "hoist").
            rhs_qbs = cfgs.tiles.tile_k
        elif rhs8_ref is not None:
            # w8a8_rhs_cache: the step's requantized tile (same math as below),
            # read per MXU column slice from the cache below.
            tiled_rhs = rhs8_ref
            col_scale = col_scale_ref[...]
            if tiled_lhs_scale_ref is not None:
                # e4m3 rows already: their scales stand for the row quant.
                row_scale = tiled_lhs_scale_ref.reshape(-1, 1)[:bucket_m]
            else:
                tiled_lhs, row_scale = quantize_rows_fp8(tiled_lhs)
            rhs_qbs = cfgs.tiles.tile_k
        elif fp8_rhs is None and cfgs.uses_fp8_w8a8(bucket_m):
            # Prefill m: the MXU lhs stream binds; fp8 x fp8 halves it.
            # The scale block is read before the ratios overwrite it.
            split = isinstance(tiled_rhs_ref, WidenedScaleRef) and tiled_rhs_ref.halves
            tiled_rhs, col_scale = requantize_fp8_colscale(
                tiled_rhs,
                tiled_rhs_ref.scale[...] if split else tiled_rhs_ref.get_scale(),
                rhs_qbs,
                cfgs.work_dtype,
                ratio_buf=scale_buf_ref,
                halves=split,
            )
            if tiled_lhs_scale_ref is not None:
                # e4m3 rows already: their scales stand for the row quant.
                row_scale = tiled_lhs_scale_ref.reshape(-1, 1)[:bucket_m]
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
            # Masked after the cast: the same values, on half the vregs when the
            # output is narrower than the accumulator.
            acc_masked = jnp.where(mask, acc.astype(tiled_out_ref.dtype), 0)

            # Write the final output to the output ref.
            tiled_out_2d_ref = tiled_out_ref.reshape(-1, cfgs.tiles.tile_n)
            tiled_out_2d_ref[:acc_m] = acc_masked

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
            last_row = _row_div(m_end_local, cfgs.dims.size_lhs_sublane)
            partial_out_ref[...] = jnp.where(
                _row_mod(m_end_local, cfgs.dims.size_lhs_sublane) == 0,
                partial_out_zeros,
                tiled_out_ref[last_row],
            )
        else:
            acc_ref[:acc_m] = acc

    bucket_sizes = cfgs.tiles.bucket_sizes
    if rhs8_ref is not None:
        # w8a8_rhs_cache: requantize only when this step's group (so its rhs
        # block) differs from the previous step's. A new n tile restarts at
        # gm 0, which always requantizes.
        group = metadata_ref.gm_id_to_group_id[gm_id]
        prev = metadata_ref.gm_id_to_group_id[jnp.maximum(gm_id - 1, 0)]

        @pl.when(jnp.logical_or(gm_id == 0, group != prev))
        def _requantize():
            # One lane chunk of the (interleaved) tile at a time, written
            # straight into the cache: requantize_fp8_colscale is per column,
            # so this equals requantizing the whole tile at once.
            lanes = pltpu.get_tpu_info().num_lanes
            fused = isinstance(tiled_rhs_ref, FusedWeightsRef)
            width = 2 * lanes if fused else lanes
            num_chunks = rhs8_ref.shape[1] // width

            def chunk(c, carry):
                src = pl.multiple_of(c * lanes, lanes)
                dst = pl.multiple_of(c * width, width)
                if fused:
                    g, u = tiled_rhs_ref.gate, tiled_rhs_ref.up
                    w = jnp.concatenate(
                        [g.weight[:, pl.ds(src, lanes)], u.weight[:, pl.ds(src, lanes)]],
                        axis=-1,
                    )
                    sc = jnp.concatenate(
                        [g.scale[:, :, pl.ds(src, lanes)], u.scale[:, :, pl.ds(src, lanes)]],
                        axis=-1,
                    )
                else:
                    w = tiled_rhs_ref.weight[:, pl.ds(src, lanes)]
                    sc = tiled_rhs_ref.scale[:, :, pl.ds(src, lanes)]
                w8, cs = requantize_fp8_colscale(
                    w, sc, cfgs.rhs_cfgs.quant_block_size, cfgs.work_dtype
                )
                rhs8_ref[:, pl.ds(dst, width)] = w8
                col_scale_ref[:, pl.ds(dst, width)] = cs
                return carry

            lax.fori_loop(0, num_chunks, chunk, 0)

        cache_branches = [
            functools.partial(
                _matmul, is_first_k_step=True, is_last_k_step=True, bucket_m=b
            )
            for b in bucket_sizes
        ]
        if len(cache_branches) == 1:
            cache_branches[0]()
            return
        if cfgs.tiles.buckets:
            cache_idx = sum(
                (m_end_local > b).astype(jnp.int32) for b in bucket_sizes[:-1]
            )
        else:
            cache_idx = (m_end_local - 1) // cfgs.tiles.bucket_base
        lax.switch(cache_idx, cache_branches)
        return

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


def w8a8_rhs_cache(cfgs: "GmmConfigs") -> bool:
    """TPU_GMM_V2_W8A8_RHS_CACHE applies to this call: one k tile covering all
    of size_k, and every bucket fp8 x fp8 (TPU_GMM_FP8_W8A8 prefill). The
    requantized rhs tile then depends only on (n tile, group), so consecutive
    grid steps of one group can reuse it."""
    return bool(
        envs.TPU_GMM_V2_W8A8_RHS_CACHE
        and cfgs.dims.size_k == cfgs.tiles.tile_k
        and not cfgs.rhs_cfgs.has_bias
        # bf16-pair scales are widened through scale_buf_ref, not cached.
        and not cfgs.rhs_cfgs.packed_scale
        and cfgs.tiles.bucket_sizes
        and all(cfgs.uses_fp8_w8a8(b) for b in cfgs.tiles.bucket_sizes)
    )


def rhs_cache_scratch_shapes(cfgs: "GmmConfigs") -> list:
    """VMEM for w8a8_rhs_cache: the e4m3 tile and its f32 column scale."""
    rhs_n = cfgs.tiles.tile_n * (2 if cfgs.fuse_act is not None else 1)
    return [
        pltpu.VMEM((cfgs.tiles.tile_k, rhs_n), jnp.float8_e4m3fn),
        pltpu.VMEM((1, rhs_n), jnp.float32),
    ]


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


def _short_tail_tile_m(cfgs: "GmmConfigs") -> int | None:
    """Rows of a group's next-to-last tile when its last tile would be short.

    A fp8 x fp8 tile costs about as much at its smallest buckets as at a few
    hundred rows (the whole rhs tile is requantized per grid step), so a group
    that would end on a short tile ends instead on a tile of the
    next-to-largest bucket and then the rest: 448 + 32 rows run as 320 + 160
    under TPU_GMM_V2_PREFILL_TILES=448:128/192/256/320/448. Same tile count;
    each row's result does not depend on its tile.
    """
    buckets = cfgs.tiles.bucket_sizes
    if len(buckets) < 2 or not all(cfgs.uses_fp8_w8a8(b) for b in buckets):
        return None
    return buckets[-2]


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
    short_tail_tile_m = _short_tail_tile_m(cfgs)

    @jax.named_scope("inner_tm_loop")
    def inner_tm_loop(tm_id, curr_m_offset, *, end_m_offset, group_id, short_gm):
        local_offset = curr_m_offset % cfgs.dims.size_lhs_sublane
        tile_m = cfgs.tiles.tile_m
        if short_tail_tile_m is not None:
            tile_m = jnp.where(tm_id == short_gm, short_tail_tile_m, tile_m)
        tm_size = jnp.minimum(tile_m - local_offset, end_m_offset - curr_m_offset)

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

        # The grid step that takes short_tail_tile_m rows, or -1 for none.
        short_gm = -1
        if short_tail_tile_m is not None:
            tail = aligned_group_size - (curr_num_gm - 1) * cfgs.tiles.tile_m
            short = jnp.logical_and(
                curr_num_gm >= 2,
                tail <= 2 * short_tail_tile_m - cfgs.tiles.tile_m,
            )
            short_gm = jnp.where(short, next_num_gm - 2, -1)

        tm_loop_fn = functools.partial(
            inner_tm_loop,
            end_m_offset=end_m_offset,
            group_id=group_id,
            short_gm=short_gm,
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
    lhs_ref: jax.Array,  # [size_m, size_k]; lhs_row_scale: (lhs, f32[size_m, 1])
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
    - gm: Batch tiling dimension. Aligned to size_lhs_sublane, tiles of up to
        tile_m rows. Skips over empty groups and accounts for revisited tiles.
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
    )

    if cfgs.zero_init:
        zero_out_end(out_ref, cast(jax.Array, semaphore_ref), zero_size, dims=cfgs.dims)


def run_gmm_pipeline(
    lhs_ref: jax.Array,  # [size_m, size_k]; lhs_row_scale: (lhs, f32[size_m, 1])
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
):
    """Runs the grouped matmul over the gm tiles that fill_metadata laid out.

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
    if cfgs.n_offset:
        window = slice(cfgs.n_offset, cfgs.n_offset + cfgs.dims.size_n)
        scale = rhs_ref.scale
        if cfgs.scale_half >= 0:
            words = slice(cfgs.scale_offset, cfgs.scale_offset + cfgs.dims.size_n)
            scale = scale.at[..., words]
            rhs_ref = dataclasses.replace(rhs_ref, scale=None)
        rhs_ref = jax.tree.map(lambda x: x.at[..., window], rhs_ref)
        if cfgs.scale_half >= 0:
            rhs_ref = dataclasses.replace(rhs_ref, scale=scale)

    (lhs_spec, rhs_spec), out_spec = generate_block_specs(metadata_ref, cfgs)

    if cfgs.fuse_act is not None:
        def up_half(x):
            return x.at[..., cfgs.out_size_n :]

        if cfgs.rhs_cfgs.packed_scale:
            # Word n holds gate column n and up column n (out_size_n apart):
            # the gate block's words carry both.
            rhs_up_ref = dataclasses.replace(
                rhs_ref,
                weight=up_half(rhs_ref.weight),
                scale=None,
                bias=None if rhs_ref.bias is None else up_half(rhs_ref.bias),
            )
            rhs_up_spec = dataclasses.replace(rhs_spec, scale=None)
        else:
            rhs_up_ref = jax.tree.map(up_half, rhs_ref)
            rhs_up_spec = rhs_spec
        rhs_ref = FusedWeightsRef(gate=rhs_ref, up=rhs_up_ref)

        rhs_spec = FusedWeightsRef(
            gate=rhs_spec,
            up=rhs_up_spec,
        )

    # Bounded slice requires second last dim to be aligned to the sublane size.
    # rhs_ref uses static tiling thus reshape is not needed.
    if cfgs.lhs_row_scale:
        lhs_ref, lhs_scale_ref = lhs_ref
        lhs_in = (
            lhs_ref.reshape(-1, cfgs.dims.size_lhs_sublane, lhs_ref.shape[-1]),
            lhs_scale_ref.reshape(-1, cfgs.dims.size_lhs_sublane, 1),
        )
    else:
        lhs_in = lhs_ref.reshape(-1, cfgs.dims.size_lhs_sublane, lhs_ref.shape[-1])
    out_in = out_ref.reshape(-1, cfgs.dims.size_lhs_sublane, out_ref.shape[-1])
    scratches = [partial_out_ref, acc_ref, metadata_ref]
    grid = (num_n, num_gm, num_k)
    body = functools.partial(inner_kernel, cfgs=cfgs)
    if w8a8_rhs_cache(cfgs):
        _log_once(
            ("w8a8_rhs_cache", cfgs.dims.size_k, cfgs.dims.size_n),
            "gmm_v2 TPU_GMM_V2_W8A8_RHS_CACHE on (size_m=%d k=%d n=%d tiles %s)",
            cfgs.dims.size_m, cfgs.dims.size_k, cfgs.dims.size_n, cfgs.tiles,
        )

        def with_cache(rhs8_ref, col_scale_ref):
            # By keyword: inner_kernel's positional scratch slot after
            # metadata_ref is scale_buf_ref.
            _run_gmm_emit(
                lhs_in, rhs_ref, out_in, lhs_spec, rhs_spec, out_spec,
                scratches, grid,
                functools.partial(
                    body, rhs8_ref=rhs8_ref, col_scale_ref=col_scale_ref
                ),
                rhs_weight_window, last_step_hook, cfgs,
            )

        pl.run_scoped(with_cache, *rhs_cache_scratch_shapes(cfgs))
        return
    _run_gmm_emit(
        lhs_in, rhs_ref, out_in, lhs_spec, rhs_spec, out_spec, scratches, grid,
        body, rhs_weight_window, last_step_hook, cfgs,
    )


def _run_gmm_emit(
    lhs_in, rhs_ref, out_in, lhs_spec, rhs_spec, out_spec, scratches, grid, body,
    rhs_weight_window, last_step_hook, cfgs,
):
    """run_gmm_pipeline's emit_pipeline (scratches may carry the rhs cache)."""
    if last_step_hook is not None:
        inner_body = body

        def body(*refs):
            is_last = functools.reduce(
                jnp.logical_and,
                [pl.program_id(i) == pl.num_programs(i) - 1 for i in range(3)],
            )
            pl.when(is_last)(last_step_hook)
            inner_body(*refs)

    if cfgs.rhs_cfgs.packed_scale or (
        _w8a8_buckets(cfgs) and rhs_weight_window is None and not w8a8_rhs_cache(cfgs)
    ):
        # kernel_mlp reads f32 scales; unfused calls unpack (gmm_v2). The
        # buffer holds the widened scales and/or the fp8 x fp8 requant ratios
        # (without it, requantize_fp8_colscale broadcasts the ratio value).
        assert rhs_weight_window is None
        assert (
            cfgs.fuse_act is not None
            or not cfgs.rhs_cfgs.packed_scale
            or cfgs.scale_half >= 0
            or _widens_whole_row_scale(cfgs)
        )
        rhs_tile_n = cfgs.tiles.tile_n * (2 if cfgs.fuse_act is not None else 1)

        def with_scale_buf(scale_buf_ref):
            pltpu.emit_pipeline(
                body, grid=grid, in_specs=(lhs_spec, rhs_spec), out_specs=out_spec
            )(lhs_in, rhs_ref, out_in, scratches=[*scratches, scale_buf_ref])

        pl.run_scoped(
            with_scale_buf,
            pltpu.VMEM((cfgs.num_quant_blocks_per_tile_k, 1, rhs_tile_n), jnp.float32),
        )
        return
    if rhs_weight_window is None:
        pltpu.emit_pipeline(
            body, grid=grid, in_specs=(lhs_spec, rhs_spec), out_specs=out_spec
        )(lhs_in, rhs_ref, out_in, scratches=scratches)
        return

    assert cfgs.fuse_act is None and not cfgs.lhs_row_scale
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
    lhs_scale_vmem = 0
    if lhs_cfgs.dtype == jnp.float8_e4m3fn:
        # e4m3 rows with row scales (gmm_v2's lhs_scale): bf16 out, and the
        # double-buffered f32 [tm, 1] scale blocks, lane-padded.
        out_dtype_bytes = 2
        lhs_scale_vmem = 2 * tm * pltpu.get_tpu_info().num_lanes * 4
    out_vmem = 2 * tm * tn * out_dtype_bytes

    return lhs_vmem + rhs_vmem + acc_vmem + out_vmem + lhs_scale_vmem


# Opt-in tile overrides for fp4-rhs (NVFP4 W4A16) calls on one k tile, read
# once per process (default off: tiles unchanged).
#   TPU_GMM_V2_PREFILL_TILES="<tile_m>:<bucket>,...,<tile_m>": calls above
#     FP8_DECODE_MAX_M rows (prefill / mixed steps). Buckets of at most
#     FP8_RHS_MAX_BUCKET_M rows take the fp8 rhs feed (as decode tiles do);
#     larger ones dequantize before the matmul. "256:128,256" (or
#     "256:128/256") keeps every bucket on the default numerics. An optional
#     "@<max size_m>" suffix limits it to calls of at most that many rows.
#   TPU_GMM_V2_DECODE_W13="<tile_n>:<gate_up buffers>[:<down buffers>]":
#     decode-sized buffers. Up to FP8_SMALL_DECODE_MAX_M rows the gate_up
#     (fused activation) call takes tile_n and its rhs pipeline depth and the
#     down call its own depth; above it, up to FP8_DECODE_MAX_M rows, only
#     the gate_up depth applies (a wider tile_n stops kernel_mlp's fusion,
#     which costs more there than it saves).
_PREFILL_TILES_ENV = "TPU_GMM_V2_PREFILL_TILES"
_DECODE_W13_ENV = "TPU_GMM_V2_DECODE_W13"


@functools.cache
def _tile_env() -> (
    tuple[tuple[int, tuple[int, ...], int | None] | None, tuple[int, int, int] | None]
):
    prefill = decode_w13 = None
    raw = os.environ.get(_PREFILL_TILES_ENV, "").strip()
    if raw:
        spec, _, max_m = raw.partition("@")
        tm, _, bks = spec.partition(":")
        # "," or "/" between buckets ("/" fits comma-separated env lists).
        buckets = tuple(
            sorted({int(b) for b in bks.replace("/", ",").split(",") if b.strip()})
        )
        if not buckets or buckets[-1] != int(tm):
            raise ValueError(f"{_PREFILL_TILES_ENV}={raw!r}: buckets must end at tile_m")
        prefill = (int(tm), buckets, int(max_m) if max_m else None)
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
    if (prefill is None and decode_w13 is None) or (
        tiles.tile_k != align_to(dims.size_k, pltpu.get_tpu_info().num_lanes)
        or fp8_rhs_feed_dtype(lhs_cfgs, rhs_cfgs) is None
    ):
        return tiles
    new, name = None, None
    if prefill is not None and dims.size_m > FP8_DECODE_MAX_M:
        tile_m, buckets, max_m = prefill
        sublane = _get_lhs_sublane_size(lhs_cfgs.dtype, dims.size_m)
        if all(b % sublane == 0 for b in buckets) and (
            max_m is None or dims.size_m <= max_m
        ):
            new = dataclasses.replace(
                tiles, tile_m=tile_m, bucket_base=buckets[0], buckets=buckets
            )
            name = _PREFILL_TILES_ENV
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
        assert scale_pairs.columns(rhs_scale) == size_n, (rhs_scale.shape, size_n)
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
    lhs_row_scale: bool = False,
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
        packed_scale=rhs_scale is not None and scale_pairs.is_packed(rhs_scale),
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
        out_dtype = jnp.bfloat16 if lhs_row_scale else lhs.dtype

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

    cfgs = GmmConfigs(
        dims=dims,
        tiles=tiles,
        lhs_cfgs=lhs_cfgs,
        rhs_cfgs=rhs_cfgs,
        out_dtype=jnp.dtype(out_dtype),
        acc_dtype=jnp.dtype(acc_dtype),
        zero_init=zero_initialize,
        fuse_act=fuse_act,
        lhs_row_scale=lhs_row_scale,
    )
    if (
        not isinstance(tile_info, TileSizes)
        and cfgs.tiles.rhs_buffer_count > 2
        and w8a8_rhs_cache(cfgs)
    ):
        # The rhs cache takes one e4m3 tile of VMEM; a group's steps reuse
        # it, so a 2-deep weight pipeline is enough to hide the next block.
        cfgs = dataclasses.replace(
            cfgs, tiles=dataclasses.replace(cfgs.tiles, rhs_buffer_count=2)
        )
    return cfgs


def get_metadata(cfgs: GmmConfigs) -> dict[str, str | int | float]:
    cfgs_dict = dataclasses.asdict(cfgs)
    if not cfgs.lhs_row_scale:
        del cfgs_dict["lhs_row_scale"]  # calls without lhs scales keep their key
    if not cfgs.n_offset:
        del cfgs_dict["n_offset"]  # whole-rhs calls keep their key
    if cfgs.scale_half < 0:
        del cfgs_dict["scale_half"], cfgs_dict["scale_offset"]
    ret = {}
    for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
        key = jax.tree_util.keystr(path, simple=True, separator=".")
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
        "n_block",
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
    lhs_scale: jax.Array | None = None,  # f32[size_m, 1]
    n_block: tuple[int, int] = (0, 1),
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
        lhs_scale: Optional f32 [size_m, 1] row scales of an e4m3 lhs: row i
            stands for ``lhs[i] * lhs_scale[i]``, which the fp8 x fp8 buckets
            (TPU_GMM_FP8_W8A8) contract as is in place of their per-row lhs
            quantization. Every bucket of the call must run fp8 x fp8. The
            output defaults to bf16.
        n_block: (j, n): only output columns [j N / n, (j + 1) N / n) (no
            fused activation), read from that column window of rhs, its
            scale and bias in place; with bf16-pair scales the window must
            lie in one half of the columns, whose scale half each fp8 x fp8
            step widens in place (other calls unpack them to f32 first).
            Each element is computed as in the whole call while the
            window tiles K as the whole call does (the K accumulation order
            follows tile_k; tests/kernels/test_gmm_v2.py checks the bits).

    Returns:
        Output of shape [size_m, size_n].
    """

    del precision
    lhs_row_scale = lhs_scale is not None
    if lhs_row_scale:
        assert lhs.dtype == jnp.float8_e4m3fn, lhs.dtype
        assert lhs_scale.shape == (lhs.shape[0], 1), lhs_scale.shape
        lhs_scale = lhs_scale.astype(jnp.float32)

    # The kernel reshapes lhs by its sublane block, so pad the rows up to it.
    # The extra rows sit past every group, so they add no work, and they are
    # sliced back off the output below.
    size_m = lhs.shape[0]
    size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m)
    padded_size_m = align_to(size_m, size_lhs_sublane)
    if padded_size_m != size_m:
        lhs = jnp.pad(lhs, ((0, padded_size_m - size_m), (0, 0)))
        if lhs_row_scale:
            lhs_scale = jnp.pad(lhs_scale, ((0, padded_size_m - size_m), (0, 0)))

    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    else:
        if jnp.isscalar(group_offset):
            group_offset = group_offset[None]

    if vmem_limit_bytes is None:
        vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)

    block, num_blocks = n_block
    scale_half = -1
    if num_blocks > 1:
        assert fuse_act is None, "column blocks of a fused activation"
        width = rhs.shape[-1] // num_blocks
        assert width * num_blocks == rhs.shape[-1] and 0 <= block < num_blocks
        half = rhs.shape[-1] // 2
        first, last = block * width // half, (block * width + width - 1) // half
        if rhs_scale is not None and scale_pairs.is_packed(rhs_scale):
            # A block across the halfway column unpacks to f32 below.
            scale_half = first if first == last else -1
    rhs_full, rhs_bias_full = rhs, rhs_bias

    def n_window(x, pair_words: bool = False):
        if x is None or num_blocks == 1:
            return x
        cols = width // 2 if pair_words else width
        return jax.ShapeDtypeStruct((*x.shape[:-1], cols), x.dtype)

    def scale_window(scale):
        return n_window(scale, scale is not None and scale_pairs.is_packed(scale))

    make_cfgs = functools.partial(
        make_gmm_configs,
        lhs,
        n_window(rhs),
        rhs_bias=n_window(rhs_bias),
        group_sizes=group_sizes,
        group_offset=group_offset,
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

    def windowed(cfgs):
        if num_blocks == 1:
            return cfgs
        cfgs = dataclasses.replace(cfgs, n_offset=block * width)
        # Any fp8 x fp8 bucket forces every bucket onto the widened f32
        # scale buffer (_k1_body_mode), which each step refills.
        if scale_half < 0 or not (cfgs.rhs_cfgs.packed_scale and _w8a8_buckets(cfgs)):
            return cfgs  # bf16-pair scales without fp8 x fp8 buckets: f32 below
        return dataclasses.replace(
            cfgs,
            scale_half=scale_half,
            scale_offset=block * width - scale_half * (rhs.shape[-1] // 2),
        )

    cfgs = windowed(make_cfgs(rhs_scale=scale_window(rhs_scale)))
    # A column window not in place (scale_half < 0) never widens whole pair
    # words: they would pair its columns with the wrong ones.
    whole_words = num_blocks == 1 or cfgs.scale_half >= 0
    if cfgs.rhs_cfgs.packed_scale and not (
        whole_words and _tiles_widen_packed_scale(cfgs)
    ):
        rhs_scale = _f32_scale(rhs_scale, rhs)
        cfgs = windowed(make_cfgs(rhs_scale=scale_window(rhs_scale)))
    rhs, rhs_bias = rhs_full, rhs_bias_full
    dims = cfgs.dims
    if lhs_row_scale and _w8a8_buckets(cfgs) != cfgs.tiles.bucket_sizes:
        raise ValueError(
            f"lhs_scale needs every bucket fp8 x fp8 (TPU_GMM_FP8_W8A8): buckets "
            f"{cfgs.tiles.bucket_sizes}, fp8 x fp8 {_w8a8_buckets(cfgs)}"
        )

    # Prepare block specs.
    rhs_scale_spec = rhs_bias_spec = None
    if rhs_scale is not None:
        if not cfgs.rhs_cfgs.packed_scale:
            rhs_scale = rhs_scale.astype(jnp.float32)
        if _w8a8_buckets(cfgs) and cfgs.fuse_act is not None:
            # Otherwise XLA prefetches the whole scale array into VMEM right
            # before the call, a copy the TensorCore waits on; the pipeline
            # fetches each step's block itself. The unfused (down) call's
            # prefetch overlaps the gate_up call before it, and its per-step
            # blocks come faster from that VMEM copy than from HBM.
            rhs_scale = pltpu.with_memory_space_constraint(rhs_scale, pltpu.HBM)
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

    return tight_vmem.pallas_call(
        functools.partial(kernel_main, cfgs=cfgs),
        out_shape=out_init,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                (pl.BlockSpec(memory_space=pltpu.HBM),) * 2
                if lhs_row_scale
                else pl.BlockSpec(memory_space=pltpu.HBM),
                WeightsRef(
                    weight=pl.BlockSpec(memory_space=pltpu.HBM),
                    scale=rhs_scale_spec,
                    bias=rhs_bias_spec,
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
    )(
        group_sizes,
        group_offset,
        (lhs, lhs_scale) if lhs_row_scale else lhs,
        rhs_weights,
    )[:size_m, : cfgs.out_size_n]


def lhs_scale_supported(
    size_m: int,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    num_lhs_groups: int,
    *,
    fuse_act: str | None = None,
) -> bool:
    """Whether `gmm_v2` takes an e4m3 lhs of ``size_m`` rows with its
    ``lhs_scale`` against this rhs (as `gmm_v2_mlp` passes it, lhs not
    quantized): every bucket of that call runs fp8 x fp8."""
    if not envs.TPU_GMM_FP8_W8A8:
        return False
    fp8 = jnp.float8_e4m3fn
    size_k = rhs.shape[1] * get_packing_factor(rhs.dtype, None)
    lhs = jax.ShapeDtypeStruct(
        (align_to(size_m, _get_lhs_sublane_size(fp8, size_m)), size_k), fp8
    )
    make_cfgs = functools.partial(
        make_gmm_configs,
        lhs,
        rhs,
        rhs_bias=None,
        group_sizes=jax.ShapeDtypeStruct((num_lhs_groups,), jnp.int32),
        group_offset=jax.ShapeDtypeStruct((1,), jnp.int32),
        tile_info=calculate_tiling,
        vmem_limit_bytes=int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9),
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=False,
        zero_initialize=False,
        fuse_act=fuse_act,
        lhs_row_scale=True,
    )
    cfgs = make_cfgs(rhs_scale=rhs_scale)
    if cfgs.rhs_cfgs.packed_scale and not _tiles_widen_packed_scale(cfgs):
        cfgs = make_cfgs(rhs_scale=jax.eval_shape(_f32_scale, rhs_scale, rhs))
    return _w8a8_buckets(cfgs) == cfgs.tiles.bucket_sizes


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
        cache = 0
        if w8a8_rhs_cache(cfgs):  # run_gmm_pipeline's scoped rhs cache
            cache = sum(
                math.prod(x.shape) * jnp.dtype(x.dtype).itemsize
                for x in rhs_cache_scratch_shapes(cfgs)
            )
        return cache + gmm_vmem_estimate(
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


def _decode_stream_spec(size_m: int | None = None) -> tuple[int, int, int] | None:
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream

    if size_m is None:
        return gmm_decode_stream.parse_spec(envs.TPU_GMM_V2_DECODE_STREAM)
    return gmm_decode_stream.select_spec(envs.TPU_GMM_V2_DECODE_STREAM, size_m)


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
    size_m = lhs.shape[0]
    padded = align_to(size_m, _get_lhs_sublane_size(lhs.dtype, size_m))
    stream = _decode_stream_spec(padded)
    if stream is None:
        return False
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream

    chunk, _, max_m = stream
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
    lhs_scale: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """gmm_v2(gmm_v2(lhs, rhs1, fuse_act), rhs2) for an MoE expert MLP.

    For decode-sized tiles the two run in one kernel (kernel_mlp), which loads
    the second gmm's first weight block under the first gmm's compute: as two
    calls, each exposes its first block's DMA. Otherwise it is two gmm_v2 calls.
    With TPU_GMM_V2_DECODE_STREAM, decode-sized fp4 calls run
    gmm_decode_stream instead. max_group_size bounds the rows of one group
    (the token count of a top-k routing); None means size_m. zero_tail is
    passed to gmm_decode_stream (`decode_stream_applies` says whether it
    runs); the other kernels ignore it. row_mask (only where
    `decode_stream_applies`): also returns gmm_decode_stream's int32
    [size_m, 1] row mask. lhs_scale: the first gmm's (gmm_v2's, for e4m3
    rows), which then always runs as its own call.
    """

    def two_calls():
        h = gmm_v2(
            lhs,
            rhs1,
            group_sizes,
            rhs_scale=rhs1_scale,
            group_offset=group_offset,
            zero_initialize=False,
            fuse_act=fuse_act,
            maybe_quantize_lhs=maybe_quantize_lhs,
            lhs_scale=lhs_scale,
        )
        return gmm_v2(
            h[:, : rhs2.shape[1]],
            rhs2,
            group_sizes,
            rhs_scale=rhs2_scale,
            group_offset=group_offset,
            zero_initialize=False,
            preferred_element_type=preferred_element_type,
            maybe_quantize_lhs=maybe_quantize_lhs,
        )

    size_m = lhs.shape[0]
    padded_size_m = align_to(size_m, _get_lhs_sublane_size(lhs.dtype, size_m))
    if padded_size_m != size_m:
        lhs = jnp.pad(lhs, ((0, padded_size_m - size_m), (0, 0)))
    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    elif jnp.isscalar(group_offset):
        group_offset = group_offset[None]
    if lhs_scale is not None:
        assert not row_mask
        if padded_size_m != size_m:
            lhs_scale = jnp.pad(lhs_scale, ((0, padded_size_m - size_m), (0, 0)))
        return two_calls()[:size_m]
    stream = _decode_stream_spec(padded_size_m)
    if stream is not None:
        from vllm_torchtpu.kernels.megablox import gmm_decode_stream

        chunk, slots, max_m = stream
        if (
            gmm_decode_stream.eligible(
                lhs, rhs1, rhs2, rhs1_scale, rhs2_scale, fuse_act, chunk, max_m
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
            )
            if row_mask:
                return out[0][:size_m], out[1][:size_m]
            return out[:size_m]
    if row_mask:
        raise ValueError("row_mask needs the gmm_decode_stream path")
    vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)

    # kernel_mlp reads the scales as f32; two_calls lets gmm_v2 decide.
    f32_scale1 = None if rhs1_scale is None else _f32_scale(rhs1_scale, rhs1)
    f32_scale2 = None if rhs2_scale is None else _f32_scale(rhs2_scale, rhs2)
    common = dict(
        tile_info=calculate_tiling,
        vmem_limit_bytes=vmem_limit_bytes,
        acc_dtype=None,
        maybe_quantize_lhs=maybe_quantize_lhs,
        zero_initialize=False,
    )
    cfgs1 = make_gmm_configs(
        lhs,
        rhs1,
        f32_scale1,
        None,
        group_sizes,
        group_offset,
        out_dtype=None,
        fuse_act=fuse_act,
        **common,
    )
    if cfgs1.out_size_n != rhs2.shape[1] or not _HAS_PIPELINE_PREFETCH:
        return two_calls()[:size_m]
    h_shape = jax.ShapeDtypeStruct((padded_size_m, cfgs1.out_size_n), cfgs1.out_dtype)
    cfgs2 = make_gmm_configs(
        h_shape,
        rhs2,
        f32_scale2,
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

    rhs1_ref, rhs1_spec = weights_ref(rhs1, f32_scale1)
    rhs2_ref, rhs2_spec = weights_ref(rhs2, f32_scale2)
    num_lanes = pltpu.get_tpu_info().num_lanes
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    cost1, cost2 = get_cost_estimate(cfgs1), get_cost_estimate(cfgs2)
    out, _ = tight_vmem.pallas_call(
        functools.partial(kernel_mlp, cfgs1=cfgs1, cfgs2=cfgs2),
        out_shape=(
            jax.ShapeDtypeStruct(
                (padded_size_m, align_to(cfgs2.out_size_n, num_lanes)),
                cfgs2.out_dtype,
            ),
            h_shape,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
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
    )(group_sizes, group_offset, lhs, rhs1_ref, rhs2_ref)
    return out[:size_m, : cfgs2.out_size_n]
