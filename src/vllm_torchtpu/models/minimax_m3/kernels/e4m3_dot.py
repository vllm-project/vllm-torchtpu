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
of a few activation rows (`split_dot`, for `fp8_split`; `split_matmul` also
takes the row scales and combines the terms), and bf16 rows against the
weight widened to bf16 in VMEM (`widen_matmul`).

XLA compiles the decode qkv dot as one fusion that copies the whole weight
from HBM into VMEM and only then runs the MXU over it. Asking for the weight
in VMEM instead lets XLA stage it with an async copy that its scheduler
starts under earlier ops, so the call itself only runs the matmul. The split
kernel also forms the ``[hi; lo]`` terms from the rows, which XLA otherwise
writes out in two small fusions of their own; the widening kernel converts
the weight once per call where the XLA dot fusion converts it inside the dot.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Head room over the operands for Mosaic's internal scratch.
_VMEM_MARGIN = 8 << 20
# Largest VMEM limit `split_dot` asks for: above 32 MiB a pallas_call's limit
# costs time per call (`kernels/tight_vmem.py`).
MAX_VMEM_LIMIT = 32 << 20
# The low term's scale; must equal `fp8_split._SPLIT_LO` (kernels/ stays JAX-only).
_SPLIT_LO = 16.0


def vmem_limit_bytes(rows: int, k: int, n: int) -> int:
    """VMEM limit of `split_dot` for ``rows`` bf16 rows of ``k`` and an e4m3
    ``[k, n]`` weight: the rows, the stacked f32 ``x / s`` and low term, the
    e4m3 terms, the weight and the f32 ``[2 * rows, n]`` result."""
    return rows * k * (2 + 8 + 8 + 2) + k * n + 2 * rows * n * 4 + _VMEM_MARGIN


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
            vmem_limit_bytes=vmem_limit_bytes(rows, k, n)
        ),
        name="minimax_m3_split_e4m3_dot",
    )(x, s.reshape(rows), w)


# `widen_matmul` widens and contracts the weight this many columns at a time;
# a width past the last whole block ends with one block of a multiple of the
# lanes (TP8 qkv_proj with TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ: 1920 columns).
_WIDEN_COLS = 256
_LANES = 128
# `widen_matmul`'s head room over the buffers it counts.
_WIDEN_MARGIN = 2 << 20
# `widen_norm_matmul` normalizes this many rows at a time (bounding its f32
# temporaries).
_NORM_ROWS = 32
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
    """VMEM limit of `widen_matmul`: the bf16 rows, the weight, the column
    scales, the bf16 result, and two column blocks' widened weight and f32
    result."""
    cols = min(_WIDEN_COLS, n)
    return (
        rows * k * 2
        + k * n
        + n * 2 * 16
        + rows * n * 2
        + 2 * (k * cols * 2 + rows * cols * 4)
        + _WIDEN_MARGIN
    )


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
            vmem_limit_bytes=widen_matmul_vmem_bytes(rows, k, n)
        ),
        cost_estimate=pl.CostEstimate(
            flops=_widen_est_flops(rows, k, n),
            transcendentals=0,
            bytes_accessed=k * n + (rows * k + rows * n) * 2,
        ),
        name="minimax_m3_widen_e4m3_matmul",
    )(x, w, w_scale)


def widen_norm_matmul_vmem_bytes(rows: int, k: int, n: int) -> int:
    """VMEM limit of `widen_norm_matmul`: `widen_matmul`'s, plus the
    residual rows, their (lane-padded) inverse RMS, the norm weight and one
    normalization step's f32 temporaries."""
    return (
        widen_matmul_vmem_bytes(rows, k, n)
        + rows * k * 2
        + rows * 128 * 4
        + 8 * k * 4
        + _NORM_ROWS * k * 4 * 2
    )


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
            vmem_limit_bytes=widen_norm_matmul_vmem_bytes(rows, k, n)
        ),
        cost_estimate=pl.CostEstimate(
            flops=_widen_est_flops(rows, k, n),
            transcendentals=0,
            bytes_accessed=k * n + (rows * k + rows * n) * 2,
        ),
        name="minimax_m3_widen_norm_e4m3_matmul",
    )(r, inv_rms, weight, w, w_scale)


# `split_matmul` forms the terms up to this many columns of K at a time
# (bounding its f32 temporaries) and contracts up to this many output columns
# at a time.
_SPLIT_TERM_COLS = 512
_SPLIT_OUT_COLS = 512
# Smallest row abs-max `_pow2_row_scales` takes as is: below it amax / 448
# is subnormal, where the XLA split's scale is not exact either.
_MIN_AMAX = 2.0**-117


def _step_cols(dim: int, most: int) -> int:
    """The widest whole number of 128-lane columns, up to ``most``, that
    divides ``dim`` (``dim`` itself when it is narrower than a lane tile)."""
    for cols in range(min(most, dim) // 128 * 128, 0, -128):
        if dim % cols == 0:
            return cols
    return dim


def split_matmul_vmem_bytes(rows: int, k: int, n: int) -> int:
    """VMEM limit of `split_matmul`: the bf16 rows, the weight, the column
    scales, the bf16 result, the e4m3 ``[hi; lo]`` terms and one step's f32
    temporaries."""
    kc = _step_cols(k, _SPLIT_TERM_COLS)
    nc = _step_cols(n, _SPLIT_OUT_COLS)
    return (
        rows * k * 2
        + k * n
        + n * 2 * 16
        + rows * n * 2
        + 2 * rows * k
        + 4 * rows * kc * 4
        + 3 * rows * nc * 4
        + _WIDEN_MARGIN
    )


def split_matmul_applies(rows: int, k: int, n: int) -> bool:
    """Whether `split_matmul` takes ``rows`` rows of ``k`` and an e4m3
    ``[k, n]`` weight: whole e4m3 row tiles (32) for each stacked term, lane
    aligned K and N, and the operands within `MAX_VMEM_LIMIT`."""
    return (
        rows % 32 == 0
        and k % 128 == 0
        and n % 128 == 0
        and split_matmul_vmem_bytes(rows, k, n) <= MAX_VMEM_LIMIT
    )


def _pow2_row_scales(amax: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The smallest power of two ``s >= amax / 448`` and ``1 / s`` (f32), per
    row of the positive row abs-max ``amax``, from its bits: with
    ``amax = m * 2^e`` (m in [1, 2)) and 448 = 1.75 * 2^8, ``s = 2^(e - 8)``
    if m <= 1.75, else ``2^(e - 7)``. Exact, as `fp8_split._pow2_scale`, for
    ``amax >= _MIN_AMAX``; smaller rows (all but zero) take ``s = 2^-125``,
    which keeps both ``s`` and ``1 / s`` normal."""
    amax = jnp.maximum(amax, _MIN_AMAX)
    bits = jax.lax.bitcast_convert_type(amax, jnp.int32)
    up = ((bits & 0x7FFFFF) > 0x600000).astype(jnp.int32)
    exp = (bits >> 23) - 8 + up
    s = jax.lax.bitcast_convert_type(exp << 23, jnp.float32)
    inv = jax.lax.bitcast_convert_type((254 - exp) << 23, jnp.float32)
    return s, inv


def _split_terms(x_ref, t_ref) -> jax.Array:
    """`fp8_split.split_e4m3_terms` (bf16) of the rows ``x_ref`` into the e4m3
    ``[hi; lo]`` scratch ``t_ref``; returns the row scales ``s`` [R, 1].
    ``x / s`` and the residual are exact in f32, so the terms are the bf16
    split's bits."""
    rows, k = x_ref.shape
    kc = _step_cols(k, _SPLIT_TERM_COLS)
    # The abs-max is exact in x's dtype: an elementwise running max over the
    # column steps, then one cross-lane reduce.
    m = jnp.abs(x_ref[:, pl.ds(0, kc)])
    for c0 in range(kc, k, kc):
        m = jnp.maximum(m, jnp.abs(x_ref[:, pl.ds(c0, kc)]))
    amax = jnp.max(m.astype(jnp.float32), axis=1, keepdims=True)
    s, inv = _pow2_row_scales(jnp.where(amax > 0, amax, 1.0))
    for c0 in range(0, k, kc):
        cols = pl.ds(c0, kc)
        xs = x_ref[:, cols].astype(jnp.float32) * inv
        hi = xs.astype(jnp.float8_e4m3fn)
        lo = (xs - hi.astype(jnp.float32)) * _SPLIT_LO
        t_ref[pl.ds(0, rows), cols] = hi
        t_ref[pl.ds(rows, rows), cols] = lo.astype(jnp.float8_e4m3fn)
    return s


def _split_block(t_ref, w, s, ws_ref, o_ref, c0: int) -> None:
    """Output columns ``c0 :`` + w's width: as `fp8_split._combine`, one dot
    over [hi; lo], (y_hi + y_lo / 16) * s in f32, rounded to the output dtype,
    then the power-of-two column scale."""
    rows = o_ref.shape[0]
    nc = w.shape[1]
    block = pl.ds(c0, nc)
    y = jnp.dot(t_ref[...], w, preferred_element_type=jnp.float32)
    out = (y[:rows] + y[rows:] * (1.0 / _SPLIT_LO)) * s
    o_ref[:, block] = out.astype(o_ref.dtype) * ws_ref[block].reshape(1, nc)


def _split_kernel(x_ref, w_ref, ws_ref, o_ref, t_ref):
    nc = _step_cols(o_ref.shape[1], _SPLIT_OUT_COLS)
    s = _split_terms(x_ref, t_ref)
    for c0 in range(0, o_ref.shape[1], nc):
        _split_block(t_ref, w_ref[:, pl.ds(c0, nc)], s, ws_ref, o_ref, c0)


@jax.jit
def split_matmul(x: jax.Array, w: jax.Array, w_scale: jax.Array) -> jax.Array:
    """`fp8_split.split_e4m3_matmul` (bf16 split) of bf16 rows ``x [T, K]``,
    an e4m3 ``w [K, N]`` and its power-of-two column scales ``w_scale [N]``
    (x's dtype) as one kernel over VMEM operands: the row scales, the
    ``[hi; lo]`` terms, the fp8 dot and the combine never leave VMEM."""
    rows, k = x.shape
    n = w.shape[1]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        _split_kernel,
        in_specs=[vmem, vmem, vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((rows, n), x.dtype),
        scratch_shapes=[pltpu.VMEM((2 * rows, k), jnp.float8_e4m3fn)],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=split_matmul_vmem_bytes(rows, k, n)
        ),
        # `widen_matmul`'s fit on purpose: the fp8 dot over 2R rows is the
        # bf16 dot's MXU time over R, and the fixed part covers the terms.
        cost_estimate=pl.CostEstimate(
            flops=_widen_est_flops(rows, k, n),
            transcendentals=0,
            bytes_accessed=k * n + (rows * k + rows * n) * 2,
        ),
        name="minimax_m3_split_e4m3_matmul",
    )(x, w, w_scale)
