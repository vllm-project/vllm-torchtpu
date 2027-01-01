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
"""Decode linears over a whole e4m3 weight held in VMEM: the split-e4m3 terms
of a few activation rows (`split_dot`, for `fp8_split`), and bf16 rows
against the weight widened to bf16 in VMEM (`widen_matmul`).

XLA compiles the decode qkv dot as one fusion that copies the whole weight
from HBM into VMEM and only then runs the MXU over it. Asking for the weight
in VMEM instead lets XLA stage it with an async copy that its scheduler
starts under earlier ops, so the call itself only runs the matmul. The split
kernel also forms the ``[hi; lo]`` terms from the rows, which XLA otherwise
writes out in two small fusions of their own; the widening kernel converts
the weight once per call where the XLA dot fusion converts it inside the dot.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.compilation import cost_hint

# Head room over the operands for Mosaic's internal scratch.
_VMEM_MARGIN = 8 << 20
# Largest VMEM footprint the kernels take on: above 32 MiB a pallas_call's
# limit costs time per call (`kernels/tight_vmem.py`).
MAX_VMEM_LIMIT = 32 << 20
# A call's vmem_limit_bytes is VMEM that XLA reserves for the whole call
# (scoped memory), on top of the operand buffers it places in VMEM itself, and
# that memory-space assignment then cannot use to keep or prefetch buffers
# across the call. So the kernels ask for their own scratch only, with this
# head room: on tpu7x (deviceless compiles of the decode shapes) Mosaic needs
# about the f32 product (`split_dot`) or the bf16 result (`widen_matmul`)
# plus the stated terms, 0.2-6.7 MiB, where the footprints run 11-32 MiB.
# The formulas below are fitted to that observed need, not derived from the
# kernel bodies (tests: test_scoped_limits_compile_for_tpu7x).
_SCOPED_MARGIN = 2 << 20
# The low term's scale; must equal `fp8_split._SPLIT_LO` (kernels/ stays JAX-only).
_SPLIT_LO = 16.0


def vmem_limit_bytes(rows: int, k: int, n: int) -> int:
    """VMEM footprint of `split_dot` for ``rows`` bf16 rows of ``k`` and an
    e4m3 ``[k, n]`` weight: the rows, the stacked f32 ``x / s`` and low term,
    the e4m3 terms, the weight and the f32 ``[2 * rows, n]`` result."""
    return rows * k * (2 + 8 + 8 + 2) + k * n + 2 * rows * n * 4 + _VMEM_MARGIN


def split_dot_scoped_bytes(rows: int, k: int, n: int) -> int:
    """`split_dot`'s vmem_limit_bytes: a copy of the rows and the f32 ``[2 *
    rows, n]`` product (`_SCOPED_MARGIN`)."""
    return rows * k * 2 + 2 * rows * n * 4 + _SCOPED_MARGIN


def _kernel(x_ref, s_ref, w_ref, y_ref):
    rows = x_ref.shape[0]
    # As `fp8_split.xla_split_dot`: hi = e4m3(x / s), lo = e4m3((x / s - hi) * 16).
    xs = x_ref[...].astype(jnp.float32) / s_ref[...].reshape(rows, 1)
    xs = jnp.concatenate([xs, xs], axis=0)
    lo = (xs - xs.astype(jnp.float8_e4m3fn).astype(jnp.float32)) * _SPLIT_LO
    is_hi = jax.lax.broadcasted_iota(jnp.int32, xs.shape, 0) < rows
    terms = jnp.where(is_hi, xs, lo).astype(jnp.float8_e4m3fn)
    y_ref[...] = jnp.dot(terms, w_ref[...], preferred_element_type=jnp.float32)


@jax.jit
def split_dot(x: jax.Array, s: jax.Array, w: jax.Array) -> jax.Array:
    """f32 ``[hi; lo] @ w`` for rows ``x [T, K]``, their power-of-two scales
    ``s [T, 1]`` and an e4m3 ``w [K, N]``; every operand in VMEM."""
    rows, k = x.shape
    n = w.shape[1]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        _kernel,
        in_specs=[vmem, vmem, vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((2 * rows, n), jnp.float32),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=split_dot_scoped_bytes(rows, k, n)
        ),
        name="minimax_m3_split_e4m3_dot",
    )(x, s.reshape(rows), w)


# `split_dot_streamed`: column blocks of at most this many columns, each
# copied in while the previous one contracts.
_STREAM_MAX_COLS = 1024


def stream_cols(n: int) -> int | None:
    """The widest multiple of 128 lanes, at most `_STREAM_MAX_COLS`, that
    divides ``n`` into at least two column blocks; None when none does."""
    widths = [
        w for w in range(128, min(n // 2, _STREAM_MAX_COLS) + 1, 128) if n % w == 0
    ]
    return widths[-1] if widths else None


def _stream_scoped_bytes(rows: int, k: int, cols: int, out_bytes: int) -> int:
    """VMEM of a streamed call: its buffers, each double-buffered: the bf16
    rows, a weight block and an output block of `out_bytes` per element."""
    return (
        2 * rows * k * 2 + 2 * k * cols + 2 * rows * cols * out_bytes + _SCOPED_MARGIN
    )


def split_dot_streamed_applies(rows: int, k: int, n: int) -> bool:
    """Whether `split_dot_streamed` takes ``rows`` rows of ``k`` and an e4m3
    ``[k, n]`` weight: column blocks tile it and its buffers fit
    `MAX_VMEM_LIMIT`."""
    cols = stream_cols(n)
    return bool(cols) and _stream_scoped_bytes(rows, k, cols, 2 * 4) <= MAX_VMEM_LIMIT


@jax.jit
def split_dot_streamed(x: jax.Array, s: jax.Array, w: jax.Array) -> jax.Array:
    """`split_dot` with the weight left in HBM and streamed through VMEM in
    `stream_cols` column blocks (a grid over them, double-buffered), for a
    weight too wide to stage whole: the same f32 product, block by block."""
    rows, k = x.shape
    n = w.shape[1]
    cols = stream_cols(n)
    return pl.pallas_call(
        _kernel,
        grid=(n // cols,),
        in_specs=[
            pl.BlockSpec((rows, k), lambda j: (0, 0)),
            pl.BlockSpec((rows,), lambda j: (0,)),
            pl.BlockSpec((k, cols), lambda j: (0, j)),
        ],
        out_specs=pl.BlockSpec((2 * rows, cols), lambda j: (0, j)),
        out_shape=jax.ShapeDtypeStruct((2 * rows, n), jnp.float32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_stream_scoped_bytes(rows, k, cols, 2 * 4),
        ),
        cost_estimate=cost_hint.estimate("split_dot", rows),
        name="minimax_m3_split_e4m3_dot_streamed",
    )(x, s.reshape(rows), w)


# `widen_matmul` widens and contracts the weight this many columns at a time;
# a width past the last whole block ends with one block of a multiple of the
# lanes (TP8 qkv_proj with TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ: 1920 columns).
_WIDEN_COLS = 256
_LANES = 128
# `widen_norm_matmul` normalizes this many rows at a time (bounding its f32
# temporaries).
_NORM_ROWS = 32
_FP8_E4M3_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
# Whole-VMEM ceiling for `w8a8_matmul` before switching to single-call
# row-tiled streaming (stationary single-buffered VMEM weight).
_W8A8_WHOLE_VMEM_LIMIT = 28 << 20
# Cost-estimate MXU factor relative to bf16 (`_WIDEN_EST_MXU_FACTOR`) for
# FP8 e4m3 x e4m3 contraction.
_W8A8_EST_MXU_FACTOR = 0.65
# `widen_matmul`'s duration as XLA should see it, stated as flops at the bf16
# MXU rate (XLA times a custom call by its flops alone; a call that looks free
# gets no weight prefetch overlapped with it: kernels/collectives/
# tp_all_reduce.py). Fitted on isolated tpu7x calls at 128-512 rows of the
# TP8 qkv/o/shared-expert shapes: ~1 us + 1.3x the matmul at that rate.
_WIDEN_EST_FIXED_FLOPS = int(1.155e9)
_WIDEN_EST_MXU_FACTOR = 1.3


def _widen_est_flops(rows: int, k: int, n: int) -> int:
    return _WIDEN_EST_FIXED_FLOPS + int(_WIDEN_EST_MXU_FACTOR * 2 * rows * k * n)


def widen_matmul_vmem_bytes(rows: int, k: int, n: int) -> int:
    """VMEM footprint of `widen_matmul`: the bf16 rows, the weight and the
    column scales, plus its scoped limit (the bf16 result, two column blocks'
    f32 result and the margin). The widened column blocks need no VMEM beyond
    that: the call compiles within it (test_scoped_limits_compile_for_tpu7x)."""
    return rows * k * 2 + k * n + n * 2 * 16 + widen_matmul_scoped_bytes(rows, k, n)


def widen_matmul_scoped_bytes(rows: int, k: int, n: int) -> int:
    """`widen_matmul`'s vmem_limit_bytes: the bf16 result and two column
    blocks' f32 result (`_SCOPED_MARGIN`)."""
    return rows * n * 2 + 2 * rows * min(_WIDEN_COLS, n) * 4 + _SCOPED_MARGIN


def _widen_columns_fit(n: int) -> bool:
    """Whether `_widen_kernel`'s column blocks tile ``n`` columns."""
    return n <= _WIDEN_COLS or n % _LANES == 0


def widen_matmul_applies(rows: int, k: int, n: int) -> bool:
    """Whether `widen_matmul` takes ``rows`` rows of ``k`` and an e4m3
    ``[k, n]`` weight within `MAX_VMEM_LIMIT`."""
    return (
        _widen_columns_fit(n) and widen_matmul_vmem_bytes(rows, k, n) <= MAX_VMEM_LIMIT
    )


def _widen_kernel(x_ref, w_ref, s_ref, o_ref):
    n = o_ref.shape[1]
    cols = min(_WIDEN_COLS, n)
    # Unrolled, so a block's widening (VPU) can issue under the previous
    # block's matmul (MXU). The dot rounds to x's dtype before the column
    # scale, as XLA's dot followed by the scale multiply does.
    for c0 in range(0, n, cols):
        width = min(cols, n - c0)
        block = pl.ds(c0, width)
        w = w_ref[:, block].astype(x_ref.dtype)
        y = jnp.dot(x_ref[...], w, preferred_element_type=jnp.float32)
        o_ref[:, block] = y.astype(o_ref.dtype) * s_ref[block].reshape(1, width)


@jax.jit
def widen_matmul(x: jax.Array, w: jax.Array, w_scale: jax.Array) -> jax.Array:
    """``(x @ w.astype(x.dtype)) * w_scale`` for bf16 rows ``x [T, K]``, an
    e4m3 ``w [K, N]`` and its column scales ``w_scale [N]`` (x's dtype), with
    every operand in VMEM: the weight is widened in VMEM once per call, one
    column block at a time."""
    rows, k = x.shape
    n = w.shape[1]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        _widen_kernel,
        in_specs=[vmem, vmem, vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((rows, n), x.dtype),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=widen_matmul_scoped_bytes(rows, k, n)
        ),
        cost_estimate=pl.CostEstimate(
            flops=_widen_est_flops(rows, k, n),
            transcendentals=0,
            bytes_accessed=k * n + (rows * k + rows * n) * 2,
        ),
        name="minimax_m3_widen_e4m3_matmul",
    )(x, w, w_scale)


def widen_norm_matmul_vmem_bytes(rows: int, k: int, n: int) -> int:
    """VMEM footprint of `widen_norm_matmul`: `widen_matmul`'s, plus the
    residual rows, their (lane-padded) inverse RMS, the norm weight and one
    normalization step's f32 temporaries, plus two widened column blocks of
    head room: with less, the TP8 group-KV qkv_proj takes this call at 224
    and 256 rows, whose larger VMEM need left the weight's prefetch exposed
    there (+6.3 us/layer copy-done, T224 step +5.6%, leg microbench XProf
    j-26cc87fc)."""
    cols = min(_WIDEN_COLS, n)
    return (
        widen_matmul_vmem_bytes(rows, k, n)
        + 2 * k * cols * 2
        + rows * k * 2
        + rows * 128 * 4
        + 8 * k * 4
        + _NORM_ROWS * k * 4 * 2
    )


def widen_norm_matmul_scoped_bytes(rows: int, k: int, n: int) -> int:
    """`widen_norm_matmul`'s vmem_limit_bytes: `widen_matmul`'s, plus the
    normalized rows (its scratch) and one normalization step's f32
    temporaries."""
    return widen_matmul_scoped_bytes(rows, k, n) + rows * k * 2 + _NORM_ROWS * k * 4 * 2


def widen_norm_matmul_applies(rows: int, k: int, n: int) -> bool:
    """Whether `widen_norm_matmul` takes ``rows`` residual rows of ``k`` and an
    e4m3 ``[k, n]`` weight within `MAX_VMEM_LIMIT`."""
    return (
        rows % _NORM_ROWS == 0
        and _widen_columns_fit(n)
        and widen_norm_matmul_vmem_bytes(rows, k, n) <= MAX_VMEM_LIMIT
    )


def _widen_norm_kernel(r_ref, inv_ref, g_ref, w_ref, s_ref, o_ref, x_ref):
    rows, k = r_ref.shape
    inv = inv_ref[...].reshape(rows, 1)
    g = g_ref[...].reshape(1, k)
    # GemmaRMSNorm's multiplies (layers/adapter/ir_ops.py `_normalize_fp32`):
    # the rows times their inverse RMS, times the FP32 weight, rounded.
    for r in range(0, rows, _NORM_ROWS):
        rs = pl.ds(r, _NORM_ROWS)
        x = r_ref[rs, :].astype(jnp.float32) * inv[r : r + _NORM_ROWS]
        x_ref[rs, :] = (x * g).astype(x_ref.dtype)
    _widen_kernel(x_ref, w_ref, s_ref, o_ref)


@jax.jit
def widen_norm_matmul(
    r: jax.Array,
    inv_rms: jax.Array,
    weight: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
) -> jax.Array:
    """`widen_matmul` of the RMS-normalized rows ``bf16(r * inv_rms *
    weight)``, normalized in the kernel: residual rows ``r [T, K]`` (bf16),
    their inverse RMS ``inv_rms [T]`` and the norm's weight ``weight [K]``
    (both f32), so the normalized rows never leave VMEM."""
    rows, k = r.shape
    n = w.shape[1]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        _widen_norm_kernel,
        in_specs=[vmem] * 5,
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((rows, n), r.dtype),
        scratch_shapes=[pltpu.VMEM((rows, k), r.dtype)],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=widen_norm_matmul_scoped_bytes(rows, k, n)
        ),
        cost_estimate=pl.CostEstimate(
            flops=_widen_est_flops(rows, k, n),
            transcendentals=0,
            bytes_accessed=k * n + (rows * k + rows * n) * 2,
        ),
        name="minimax_m3_widen_norm_e4m3_matmul",
    )(r, inv_rms, weight, w, w_scale)


def _w8a8_est_flops(rows: int, k: int, n: int) -> int:
    return _WIDEN_EST_FIXED_FLOPS + int(_W8A8_EST_MXU_FACTOR * 2 * rows * k * n)


def _w8a8_quant_strip(x_ref, x8_ref, rs_ref, rows: int) -> None:
    """Per-row dynamic FP8 e4m3fn quantization in `_NORM_ROWS`-row strips so f32
    temporaries stay tiny and `x8` never leaves VMEM."""
    for r0 in range(0, rows, _NORM_ROWS):
        rb = min(_NORM_ROWS, rows - r0)
        rsl = pl.ds(r0, rb)
        xf = x_ref[rsl, :].astype(jnp.float32)
        amax = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
        rs = jnp.where(amax > 0.0, amax / _FP8_E4M3_MAX, 1.0)
        x8_ref[rsl, :] = (xf * (1.0 / rs)).astype(jnp.float8_e4m3fn)
        rs_ref[rsl, :] = rs


def _w8a8_contract_cols(x8_ref, rs_ref, w_ref, s_ref, o_ref) -> None:
    """Native 256-column FP8 e4m3fn x e4m3fn MXU contraction."""
    n = o_ref.shape[1]
    rs = rs_ref[...]
    cols = min(_WIDEN_COLS, n)
    for c0 in range(0, n, cols):
        width = min(cols, n - c0)
        csl = pl.ds(c0, width)
        y = jnp.dot(x8_ref[...], w_ref[:, csl], preferred_element_type=jnp.float32)
        scale = rs * s_ref[csl].astype(jnp.float32).reshape(1, width)
        o_ref[:, csl] = (y * scale).astype(o_ref.dtype)


def _w8a8_whole_bytes(rows: int, k: int, n: int) -> int:
    return rows * k * 3 + k * n + rows * n * 2 + (4 << 20)


def _w8a8_tiled_scoped(tile_r: int, k: int, n: int) -> int:
    """Scoped VMEM budget for row-tiled `w8a8_matmul`: double-buffered `x` and
    `o` row tiles, quantized `x8` scratch, single-buffered stationary `w`,
    accumulator temporaries, and compiler headroom."""
    return (
        2 * tile_r * k * 2
        + tile_r * k
        + 2 * tile_r * n * 2
        + k * n
        + 2 * tile_r * min(_WIDEN_COLS, n) * 4
        + (4 << 20)
    )


def _w8a8_row_tile(rows: int, k: int, n: int) -> int:
    """Pick the largest row tile dividing `rows` (multiple of 32) whose
    `_w8a8_tiled_scoped` budget fits `MAX_VMEM_LIMIT`; 0 if none."""
    for tile_r in (256, 192, 128, 64, 32):
        if (
            rows % tile_r == 0
            and tile_r < rows
            and _w8a8_tiled_scoped(tile_r, k, n) <= MAX_VMEM_LIMIT
        ):
            return tile_r
    return 0


def w8a8_matmul_applies(rows: int, k: int, n: int) -> bool:
    """Whether `w8a8_matmul` takes `[rows, k] x [k, n]` via whole-VMEM or
    single-call row-tiled FP8 e4m3fn x e4m3fn MXU."""
    if rows <= 0 or rows % 8 != 0 or k % _LANES != 0 or not _widen_columns_fit(n):
        return False
    if k * n > (24 << 20):
        return False
    if _w8a8_whole_bytes(rows, k, n) <= _W8A8_WHOLE_VMEM_LIMIT:
        return True
    return _w8a8_row_tile(rows, k, n) > 0


def _w8a8_whole_scoped(rows: int, k: int, n: int) -> int:
    need = rows * k + rows * n * 2 + 2 * rows * min(_WIDEN_COLS, n) * 4 + (8 << 20)
    return min(24 << 20, max(12 << 20, need))


@functools.partial(jax.jit, static_argnames=("interpret",))
def w8a8_matmul(
    x: jax.Array, w: jax.Array, w_scale: jax.Array, *, interpret: bool = False
) -> jax.Array:
    """Per-token dynamic FP8 e4m3fn x e4m3fn VMEM-staged matmul. Quantizes `x`
    in VMEM in `_NORM_ROWS`-row strips (zero HBM write of `x8`) and sweeps `w`
    in 256-column FP8 MXU tiles. Automatically uses a single row-tiled Pallas
    call with stationary single-buffered VMEM weight when the whole footprint
    exceeds `_W8A8_WHOLE_VMEM_LIMIT`."""
    rows, k = x.shape
    n = w.shape[1]
    if _w8a8_whole_bytes(rows, k, n) <= _W8A8_WHOLE_VMEM_LIMIT:

        def _kern(x_ref, w_ref, s_ref, o_ref, x8_ref, rs_ref):
            _w8a8_quant_strip(x_ref, x8_ref, rs_ref, rows)
            _w8a8_contract_cols(x8_ref, rs_ref, w_ref, s_ref, o_ref)

        vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
        return pl.pallas_call(
            _kern,
            in_specs=[vmem, vmem, vmem],
            out_specs=vmem,
            out_shape=jax.ShapeDtypeStruct((rows, n), x.dtype),
            scratch_shapes=[
                pltpu.VMEM((rows, k), jnp.float8_e4m3fn),
                pltpu.VMEM((rows, 1), jnp.float32),
            ],
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=_w8a8_whole_scoped(rows, k, n),
                disable_bounds_checks=True,
            ),
            cost_estimate=pl.CostEstimate(
                flops=_w8a8_est_flops(rows, k, n),
                transcendentals=0,
                bytes_accessed=k * n + (rows * k + rows * n) * 2,
            ),
            interpret=interpret,
            name="minimax_m3_w8a8_e4m3_matmul",
        )(x, w, w_scale)

    tile_r = _w8a8_row_tile(rows, k, n)
    if tile_r <= 0:
        raise ValueError(f"w8a8_matmul: unsupported shape ({rows}, {k}) x ({k}, {n})")

    def _kern_tiled(x_ref, w_ref, s_ref, o_ref, x8_ref, rs_ref):
        _w8a8_quant_strip(x_ref, x8_ref, rs_ref, tile_r)
        _w8a8_contract_cols(x8_ref, rs_ref, w_ref, s_ref, o_ref)

    return pl.pallas_call(
        _kern_tiled,
        grid=(rows // tile_r,),
        in_specs=[
            pl.BlockSpec((tile_r, k), lambda i: (i, 0)),
            pl.BlockSpec((k, n), lambda i: (0, 0), pipeline_mode=pl.Buffered(1)),
            pl.BlockSpec((n,), lambda i: (0,), pipeline_mode=pl.Buffered(1)),
        ],
        out_specs=pl.BlockSpec((tile_r, n), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, n), x.dtype),
        scratch_shapes=[
            pltpu.VMEM((tile_r, k), jnp.float8_e4m3fn),
            pltpu.VMEM((tile_r, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=max(12 << 20, _w8a8_tiled_scoped(tile_r, k, n)),
            disable_bounds_checks=True,
        ),
        cost_estimate=pl.CostEstimate(
            flops=_w8a8_est_flops(rows, k, n),
            transcendentals=0,
            bytes_accessed=k * n + (rows * k + rows * n) * 2,
        ),
        interpret=interpret,
        name="minimax_m3_w8a8_e4m3_matmul",
    )(x, w, w_scale)
