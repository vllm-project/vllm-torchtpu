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
"""Per-row e4m3 quantization with power-of-two scales
(sp_quant_pallas), the Pallas form of
sp_o_proj._quantize_rows_pow2.

XLA splits the chain into an abs-max reduce, an f32 relayout and a divide +
convert (~94 us per bf16 [8192, 1024] on tpu7x, against ~10 us for one read
of x and one e4m3 write).

Modes: "2k" reads x twice (amax pass; XLA's own scale expression on the
[T, 1] amax; divide-and-convert pass) and keeps the XLA chain's bits. "jnp"
evaluates the expression in the kernel (Mosaic's log2 / exp2 / divide). In
"exact" the scale ``2 ** ceil(log2(max(amax, 1e-30) / 448))`` comes from
amax's exponent and mantissa bits (448 = 1.75 * 2**8: the ceil steps up when
amax's mantissa exceeds 1.75) and ``x / scale`` is ``x * 2 ** -k``: exact,
but XLA on TPU evaluates ``log2(amax / 448)`` a hair above k at amax = 448 *
2**k (about one row in 128) and doubles that row's scale.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP8 = jnp.float8_e4m3fn
FP8_MAX = 448.0
MAX_BLOCK_ROWS = 512
# Mantissa bits of 1.75 (448 = 1.75 * 2**8).
_M175 = 0x600000
# Rows per lane row of a row amax handed from one op to another: row t at
# [t // AMAX_ROW, t % AMAX_ROW]. A [T, 1] column pads each value to its own
# 128-lane tile row (128x the bytes to write and read). The unrotation
# kernel writes one such row per grid step: msa_fp4._ROT_BLOCK rows.
AMAX_ROW = 1024


def amax_shape(rows: int) -> tuple[int, int]:
    """The shape of the row amax of ``rows`` rows handed between ops: lane-
    dense ``[rows / AMAX_ROW, AMAX_ROW]``, or ``[rows, 1]`` where that does
    not tile."""
    return (rows // AMAX_ROW, AMAX_ROW) if rows % AMAX_ROW == 0 else (rows, 1)


def _pow2_exponent(amax: jax.Array) -> jax.Array:
    """k = ceil(log2(max(amax, 1e-30) / 448)), int32, for amax >= 0."""
    a = jnp.maximum(amax, jnp.float32(1e-30))
    bits = jax.lax.bitcast_convert_type(a, jnp.int32)
    e = jnp.right_shift(bits, 23) - 127
    mant = jnp.bitwise_and(bits, 0x7FFFFF)
    return e - 8 + (mant > _M175).astype(jnp.int32)


def _pow2(k: jax.Array) -> jax.Array:
    """2 ** k as f32, for normal-range int32 k."""
    return jax.lax.bitcast_convert_type(jnp.left_shift(k + 127, 23), jnp.float32)


def _kernel(x_ref, q_ref, s_ref):
    xf = x_ref[...].astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    k = _pow2_exponent(amax)
    q_ref[...] = (xf * _pow2(-k)).astype(FP8)
    s_ref[...] = _pow2(k)


def _kernel_heads(x_ref, q_ref, s_ref):
    """``x [tm, H, D]`` (token-major heads, read in their own layout) ->
    e4m3 rows ``[tm, H * D]``."""
    heads, d = x_ref.shape[1], x_ref.shape[2]
    amax = None
    for i in range(heads):
        m = jnp.max(jnp.abs(x_ref[:, i, :].astype(jnp.float32)), axis=-1, keepdims=True)
        amax = m if amax is None else jnp.maximum(amax, m)
    k = _pow2_exponent(amax)
    inv = _pow2(-k)
    for i in range(heads):
        q_ref[:, i * d : (i + 1) * d] = (x_ref[:, i, :].astype(jnp.float32) * inv).astype(FP8)
    s_ref[...] = _pow2(k)


def _xla_scale(amax: jax.Array) -> jax.Array:
    """sp_o_proj._quantize_rows_pow2's scale expression."""
    return jnp.exp2(jnp.ceil(jnp.log2(jnp.maximum(amax, 1e-30) / FP8_MAX)))


# `_xla_scale` of a bf16-valued amax depends only on its exponent and on how
# its mantissa compares with 1.75's (below, equal, above: the class): XLA's
# log2 and exp2 are not exact at every such value (see the module doc), so
# the scales are looked up from XLA's own values, one per (class, exponent).
_CLASS_MANTISSAS = (0, _M175, _M175 + (1 << 16))
SCALE_TABLE_SHAPE = (8, 128)


def scale_table_input() -> np.ndarray:
    """f32 [3, 256]: one bf16 amax per (class, exponent), the input of
    `scale_table`."""
    e = np.arange(256, dtype=np.uint32) << 23
    return np.stack([e | m for m in _CLASS_MANTISSAS]).view(np.float32)


@jax.jit
def scale_table(reps: jax.Array) -> jax.Array:
    """`_xla_scale` of ``reps`` (`scale_table_input`), laid out for
    `lookup_scales`: f32 [8, 128], row ``2 * class + h`` the scales of
    exponents ``128 h .. 128 h + 127``. Run it on the device whose XLA
    computes the scales (an argument, so XLA cannot fold it on the host)."""
    t = _xla_scale(reps).reshape(6, 128)
    return jnp.concatenate([t, jnp.zeros((2, 128), jnp.float32)])


def lookup_scales(amax: jax.Array, table: jax.Array) -> jax.Array:
    """`_xla_scale(amax)` of finite, bf16-valued ``amax >= 0`` f32 ``[...,
    128]`` from `scale_table` (also inside a kernel: lane gathers)."""
    bits = jax.lax.bitcast_convert_type(amax, jnp.int32)
    e = jnp.right_shift(bits, 23)
    mant = jnp.bitwise_and(bits, 0x7FFFFF)
    cls = (mant >= _M175).astype(jnp.int32) + (mant > _M175).astype(jnp.int32)
    row = 2 * cls + jnp.right_shift(e, 7)
    lane = jnp.bitwise_and(e, 127)
    out = jnp.zeros(amax.shape, jnp.float32)
    for r in range(6):
        t = jnp.broadcast_to(table[r : r + 1, :], amax.shape)
        out = jnp.where(row == r, jnp.take_along_axis(t, lane, axis=-1), out)
    return out


def _kernel_jnp(x_ref, q_ref, s_ref):
    xf = x_ref[...].astype(jnp.float32)
    scale = _xla_scale(jnp.max(jnp.abs(xf), axis=-1, keepdims=True))
    q_ref[...] = (xf / scale).astype(FP8)
    s_ref[...] = scale


def _amax_kernel(x_ref, a_ref):
    a_ref[...] = jnp.max(jnp.abs(x_ref[...].astype(jnp.float32)), axis=-1, keepdims=True)


def _div_kernel(x_ref, s_ref, q_ref):
    q_ref[...] = (x_ref[...].astype(jnp.float32) / s_ref[...]).astype(FP8)


def _mul_kernel(x_ref, s_ref, q_ref):
    q_ref[...] = (x_ref[...].astype(jnp.float32) * s_ref[...]).astype(FP8)


def block_rows(rows: int) -> int | None:
    """Row block for ``rows``, or None if the kernel cannot tile them (the
    caller then keeps the XLA chain)."""
    if rows <= MAX_BLOCK_ROWS:
        return rows
    for tm in (512, 256, 128, 64, 32):
        if rows % tm == 0:
            return tm
    return None


def _params() -> pltpu.CompilerParams:
    return pltpu.CompilerParams(
        dimension_semantics=("parallel",), vmem_limit_bytes=32 << 20
    )


@functools.partial(jax.jit, static_argnames=("interpret",))
def row_amax(x: jax.Array, *, interpret: bool = False) -> jax.Array:
    """Each row's max |x|, f32 ``[T, 1]``, of rows ``x [T, K]``: one Pallas
    pass where the rows tile (`block_rows`), else XLA's reduce."""
    rows, k = x.shape
    tm = block_rows(rows)
    if tm is None:
        return jnp.max(jnp.abs(x.astype(jnp.float32)), axis=-1, keepdims=True)
    return pl.pallas_call(
        _amax_kernel,
        grid=(rows // tm,),
        in_specs=[pl.BlockSpec((tm, k), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((tm, 1), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        compiler_params=_params(),
        interpret=interpret,
        name="minimax_m3_sp_rows_amax",
    )(x)


def pow2_scales(amax: jax.Array) -> jax.Array:
    """`row_scales_pow2` of rows whose `row_amax` is ``amax`` (elementwise:
    ``amax``'s shape)."""
    return _xla_scale(amax)


@functools.partial(jax.jit, static_argnames=("interpret",))
def row_scales_pow2(x: jax.Array, *, interpret: bool = False) -> jax.Array:
    """The power-of-two f32 scales ``[T, 1]`` of bf16 rows ``x [T, K]``, as
    "2k" computes them: an amax pass, then XLA's scale expression."""
    assert block_rows(x.shape[0]) is not None, x.shape
    return _xla_scale(row_amax(x, interpret=interpret))


@functools.partial(jax.jit, static_argnames=("mode", "interpret"))
def quantize_rows_pow2(
    x: jax.Array,
    amax: jax.Array | None = None,
    *,
    mode: str = "2k",
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """(e4m3 rows of bf16 x [T, K], their power-of-two f32 scales [T, 1]).
    A token-major ``x [T, H, D]`` is read in that layout (rows [T, H * D];
    "exact" only). `mode` (sp_quant_pallas): "2k" / "2ki" an
    amax pass, XLA's scale expression on [T, 1], then a pass dividing by
    the scale ("2ki": multiplying by XLA's reciprocal); "jnp" one pass with
    the expression in the kernel; "exact" one pass, scale from amax's bits.
    ``amax`` ("2k" / "2ki"): x's `row_amax`, given (no amax pass), in any
    row-major shape (`amax_shape`)."""
    rows, k = x.shape[0], math.prod(x.shape[1:])
    tm = block_rows(rows)
    assert tm is not None, rows
    row = pl.BlockSpec((tm, k), lambda i: (i, 0))
    col = pl.BlockSpec((tm, 1), lambda i: (i, 0))
    params = _params()
    if mode in ("2k", "2ki", "jnp"):
        assert x.ndim == 2, x.shape
    if mode in ("2k", "2ki"):
        if amax is None:
            amax = row_amax(x, interpret=interpret)
        scale = _xla_scale(amax.reshape(rows, 1))
        q = pl.pallas_call(
            _div_kernel if mode == "2k" else _mul_kernel,
            grid=(rows // tm,),
            in_specs=[row, col],
            out_specs=row,
            out_shape=jax.ShapeDtypeStruct((rows, k), FP8),
            compiler_params=params,
            interpret=interpret,
            name="minimax_m3_sp_rows_quant",
        )(x, scale if mode == "2k" else 1.0 / scale)
        return q, scale
    if x.ndim == 3:
        kernel = _kernel_heads
        in_spec = pl.BlockSpec((tm, *x.shape[1:]), lambda i: (i, 0, 0))
    else:
        kernel = _kernel_jnp if mode == "jnp" else _kernel
        in_spec = row
    return pl.pallas_call(
        kernel,
        grid=(rows // tm,),
        in_specs=[in_spec],
        out_specs=[row, col],
        out_shape=[
            jax.ShapeDtypeStruct((rows, k), FP8),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ],
        compiler_params=params,
        interpret=interpret,
        name="minimax_m3_sp_rows_quant1",
    )(x)


def _fp8_quant_kernel(x_ref, q_ref, s_ref):
    """One-pass per-row dynamic e4m3 quantization matching
    `quantized_matmul.util.quantize_block`: ``scale = where(amax == 0, 1.0,
    amax / 448.0)``, ``q = clip(x * (1 / scale), -448, 448).astype(e4m3)``."""
    xf = x_ref[...].astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    scale = amax / FP8_MAX
    safe_scale = jnp.where(scale == 0.0, 1.0, scale)
    q_ref[...] = jnp.clip(xf * (1.0 / safe_scale), -FP8_MAX, FP8_MAX).astype(FP8)
    s_ref[...] = safe_scale


# Cap per-tile elements at 2M (~14 MiB VMEM including f32 work + double-buffered IO),
# covering K up to 12288 (tm=128) cleanly inside VMEM.
_FP8_QUANT_MAX_TILE_ELEMS = 2 * 1024 * 1024


def fp8_block_rows(rows: int, width: int) -> int | None:
    """Row tile for 1-pass `quantize_rows_fp8`, or None when the shape does
    not tile cleanly (caller falls back to XLA)."""
    if width % 128 != 0 or rows < 8:
        return None
    for tm in (512, 256, 128, 64, 32, 16, 8):
        if rows % tm == 0 and tm * width <= _FP8_QUANT_MAX_TILE_ELEMS:
            return tm
    return None


@functools.partial(jax.jit, static_argnames=("interpret",))
def quantize_rows_fp8(
    x: jax.Array, *, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """One-pass Pallas per-row dynamic e4m3 quantization of 2D ``x [T, K]``:
    returns ``(q [T, K] float8_e4m3fn, scale [T, 1] float32)`` matching
    `quantized_matmul.util.quantize_block` without XLA's multi-pass
    ``abs_reduce`` + ``clamp/div`` + ``multiply_convert`` chain."""
    rows, k = x.shape
    tm = fp8_block_rows(rows, k)
    assert tm is not None, x.shape
    vmem = min(32 << 20, max(8 << 20, tm * k * 10 + (4 << 20)))
    return pl.pallas_call(
        _fp8_quant_kernel,
        grid=(rows // tm,),
        in_specs=[pl.BlockSpec((tm, k), lambda i: (i, 0))],
        out_specs=[
            pl.BlockSpec((tm, k), lambda i: (i, 0)),
            pl.BlockSpec((tm, 1), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, k), FP8),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=vmem
        ),
        interpret=interpret,
        name="minimax_m3_sp_rows_quant_fp8",
    )(x)


def _rescale_rotated_kernel(rank_ref, q_ref, r_ref, o_ref):
    """One row tile of block ``j``: source block ``(rank + j) % E``'s e4m3
    rows shifted onto their largest scale over the E blocks. The scales come
    lane-dense (``[E, tm]``, rows on lanes) and are turned into a column once
    per tile."""
    blocks, tm = r_ref.shape
    src = (pl.program_id(1) + rank_ref[0]) % blocks
    r = r_ref[...]
    top = jnp.max(r, axis=0, keepdims=True)
    mine = jax.lax.broadcasted_iota(jnp.int32, r.shape, 0) == src
    shift = jnp.sum(jnp.where(mine, r, 0.0), axis=0, keepdims=True) / top
    col = jnp.transpose(jnp.broadcast_to(shift, (128, tm)))
    for c in range(o_ref.shape[2] // 128):
        lanes = slice(c * 128, (c + 1) * 128)
        x = q_ref[0, :, lanes].astype(jnp.float32)
        o_ref[0, :, lanes] = (x * col).astype(FP8)


# Elements of one e4m3 row tile (in and out blocks, each double-buffered: 2 MiB).
_RESCALE_TILE_ELEMS = 512 * 1024


def rescale_rotated_tile(rows: int, width: int) -> int | None:
    """Row tile of `rescale_rotated` for ``[E, rows, width]`` blocks, or None
    where it does not tile (the caller keeps the XLA gather + rescale)."""
    if width % 128:
        return None
    for tm in (512, 256, 128):
        if rows % tm == 0 and tm * width <= _RESCALE_TILE_ELEMS:
            return tm
    return None


@functools.partial(jax.jit, static_argnames=("interpret",))
def rescale_rotated(
    q: jax.Array, r: jax.Array, rank: jax.Array, *, interpret: bool = False
) -> jax.Array:
    """e4m3 rows ``q [E, R, K]`` with power-of-two scales ``r [E, R, 1]``,
    block ``e`` from source rank ``e``, as the blocks of a weight replicated
    from ``rank`` on: block ``j`` is source ``(rank + j) % E``'s, each row
    shifted onto ``top = max(r, axis=0)``: ``e4m3(q * (r / top))``, the bits
    of the XLA gather + rescale. The rotation is the input DMA's index map,
    so the blocks are read and written once."""
    blocks, rows, width = q.shape
    tm = rescale_rotated_tile(rows, width)
    assert tm is not None, q.shape
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(rows // tm, blocks),
        in_specs=[
            pl.BlockSpec((1, tm, width), lambda i, j, rk: ((j + rk[0]) % blocks, i, 0)),
            pl.BlockSpec((blocks, tm), lambda i, j, rk: (0, i)),
        ],
        out_specs=pl.BlockSpec((1, tm, width), lambda i, j, rk: (j, i, 0)),
    )
    return pl.pallas_call(
        _rescale_rotated_kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct(q.shape, FP8),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"), vmem_limit_bytes=32 << 20
        ),
        interpret=interpret,
        name="minimax_m3_sp_rows_rescale_rotated",
    )(jnp.reshape(rank, (-1,)).astype(jnp.int32), q, r.reshape(blocks, rows))
