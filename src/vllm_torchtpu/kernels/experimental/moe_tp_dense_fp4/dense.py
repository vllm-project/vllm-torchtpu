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
"""Dense (non-routed) fp4 weights on the TP-dense decode MoE kernel, for decode-sized
row counts.

- `dense_mlp`: a gated MLP ``act(x @ w1) @ w2`` as `kernel.tp_dense_moe` with every
  expert hit and routing weight 1 (gw_ones). The intermediate dim is split into G slices
  of fsp columns ("pseudo-experts": slice j is gate columns [j*fsp, (j+1)*fsp) next to
  the same up columns, and rows [j*fsp, (j+1)*fsp) of w2). The activation is per column,
  so the sum of the slices' ``act(x @ w1_j) @ w2_j`` is the whole MLP. Several slices
  let the weight DMA of slice j+1 overlap the matmuls of slice j, and keep one VMEM slot
  small.
- `dense_matmul`: one matmul ``x @ w`` (no activation, no w2), weight-stationary: all
  rows resident in VMEM, the weight streamed once in column tiles (the auto-pipelined
  grid double-buffers them).

Weights are K-major native fp4 with one f32 scale per ``block`` rows
(``fused_moe_gmm.quantize_to_native_fp4_kmajor`` layout, the scale's singleton axis
dropped). Activations stay bf16 and meet the weight as e4m3 (exact for fp4) on the fp8
MXU with f32 accumulation, as the MoE kernel does."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import kernel as moe_kernel

QB = moe_kernel.QB  # the MLP kernel's block (rows per scale)
ROW_ALIGN = 16
# Both kernels compile with this scoped VMEM limit (`kernel.tp_dense_moe` sets it).
VMEM_LIMIT = 48 << 20
# The estimates below cover the kernels' buffers plus their largest in-kernel f32
# temporaries, times _VMEM_SAFETY. Calibration (v7x, 2026-12-17): tp_dense_moe_ones at
# Mp 512, fsp 384, 3 slots, K = N = 6144 allocated 53.95 MB; `mlp_vmem_bytes` gives
# 56.4 MB for it (>= the measured, so it is refused).
_VMEM_SAFETY = 1.05
VMEM_BUDGET = VMEM_LIMIT
_FP4_BYTES = 0.5
# Fused MLP calls take at most this many (padded) rows; more rows run as several fused
# calls of up to this many rows (each streams the weights once). x, out and the f32
# accumulator stay whole (Mp x 6144 each); above FUSED_UNTILED_ROWS the kernel computes
# at most FUSED_ROW_TILE rows at a time against the resident weight slot (row_tile), so
# its f32 temporaries are [tile, *] instead of [Mp, *].
FUSED_MAX_ROWS = 512
FUSED_UNTILED_ROWS = 256
FUSED_ROW_TILE = 128
# `dense_matmul` row chunk when all rows do not fit at once (M tiling: one call per
# chunk, so the weight streams once per chunk).
MATMUL_CHUNK_ROWS = 256


def pad_rows(t: int) -> int:
    return -(-t // ROW_ALIGN) * ROW_ALIGN


def pick_fsp(fs: int, min_slices: int = 3) -> int:
    """Slice width of an MLP with per-rank intermediate size ``fs``: 384 when that gives
    at least ``min_slices`` slices, else the widest multiple of 128 that does (128 at
    worst), else ``fs``."""
    for fsp in (384, 256, 128):
        if fs % fsp == 0 and fs // fsp >= min_slices:
            return fsp
    return 128 if fs % 128 == 0 else fs


def mlp_rows(t: int) -> tuple[int, int | None]:
    """(padded rows, row tile or None) of a fused MLP call on ``t`` rows. Tiled calls
    use the fewest tiles of at most FUSED_ROW_TILE rows, each a multiple of ROW_ALIGN,
    so the padding stays small (264 rows: 3 tiles of 96, Mp 288)."""
    mp = pad_rows(t)
    if mp <= FUSED_UNTILED_ROWS:
        return mp, None
    nt = -(-mp // FUSED_ROW_TILE)
    rt = pad_rows(-(-mp // nt))
    return nt * rt, rt


def mlp_vmem_bytes(
    mp: int, k: int, fsp: int, n: int, slots: int, rt: int | None = None
) -> int:
    """Estimated VMEM of one `dense_mlp` call (`kernel.tp_dense_moe`, gw_ones; row tile
    ``rt`` or untiled)."""
    f2 = 2 * fsp
    ring = slots * (
        (k * f2 + fsp * n) * _FP4_BYTES + (k // QB * f2 + fsp // QB * n) * 4
    )
    ring += slots * 8 * 128 * 4  # gw scratch (gw_ones)
    io = mp * k * 2 + mp * n * 2  # x and out (VMEM operands)
    acc = mp * n * 4
    # f32 temporaries: the down-projection block product [Mp, N]; g, the gate/up block
    # product and the activation [Mp, 2 fsp] (rt rows instead of Mp when tiled, plus the
    # tile's bf16 output store).
    r = rt or mp
    temps = r * n * 4 + 3 * r * f2 * 4 + (r * n * 2 if rt else 0)
    return int((ring + io + acc + temps) * _VMEM_SAFETY)


def mlp_slots(g: int, slots: int = 3) -> int:
    return max(1, min(slots, g))


def mlp_fits(t: int, k: int, fsp: int, n: int, g: int = 3, slots: int = 3) -> bool:
    """One fused call on ``t`` rows compiles within the VMEM budget."""
    mp, rt = mlp_rows(t)
    return (
        fsp % QB == 0
        and k % QB == 0
        and mp <= FUSED_MAX_ROWS
        and mlp_vmem_bytes(mp, k, fsp, n, mlp_slots(g, slots), rt) <= VMEM_BUDGET
    )


def mlp_chunk_rows(t: int, k: int, fsp: int, n: int, g: int = 3) -> int | None:
    """Rows per fused call for ``t`` rows: all of them when they fit, else
    FUSED_MAX_ROWS (one call per chunk) when that fits, else None (no fused kernel)."""
    if mlp_fits(t, k, fsp, n, g):
        return t
    if t > FUSED_MAX_ROWS and mlp_fits(FUSED_MAX_ROWS, k, fsp, n, g):
        return FUSED_MAX_ROWS
    return None


def dense_mlp(x, w1, s1, w2, s2, *, act="swigluoai", slots=3, interpret=False):
    """x [T, K] bf16; w1 [G, K, 2fsp] fp4 (slice j = [gate_j | up_j]); s1 [G, K/128,
    2fsp] f32; w2 [G*fsp, N] fp4 (rows in slice order, i.e. the plain [F, N] weight); s2
    [G*fsp/128, N] f32. Returns bf16 [T, N] (f32 accumulation over all slices, one
    rounding)."""
    t, k = x.shape
    g, _, f2 = w1.shape
    fsp = f2 // 2
    n = w2.shape[-1]
    mp, rt = mlp_rows(t)
    xp = jnp.pad(x, ((0, mp - t), (0, 0))) if mp != t else x
    w2g = w2.reshape(g, fsp, n)
    s2g = s2.reshape(g, fsp // QB, n)
    hit = jnp.arange(g, dtype=jnp.int32)
    nhit = jnp.full((1,), g, jnp.int32)
    gw = jnp.zeros((g, 8, 128), jnp.float32)  # not read (gw_ones)
    out = moe_kernel.tp_dense_moe(
        xp,
        gw,
        w1,
        s1,
        w2g,
        s2g,
        hit,
        nhit,
        slots=mlp_slots(g, slots),
        act=act,
        gw_ones=True,
        row_tile=rt,
        interpret=interpret,
    )
    return out[:t]


def _pick_tn(ng: int, mp: int, k: int, qb: int) -> int | None:
    for tn in (1024, 512, 256, 128):
        if ng % tn == 0 and matmul_vmem_bytes(mp, k, tn, qb) <= VMEM_BUDGET:
            return tn
    if ng % 128 and matmul_vmem_bytes(mp, k, ng, qb) <= VMEM_BUDGET:
        return ng  # one full-width tile (a width that is not a multiple of 128)
    return None


def matmul_vmem_bytes(mp: int, k: int, tn: int, qb: int) -> int:
    """Estimated VMEM of one `dense_matmul` grid step: double-buffered x (resident,
    fetched once), weight / scale tiles and output tiles, plus three [Mp, tn] f32
    temporaries (accumulator, block product, scaled product)."""
    buffers = (
        2 * mp * k * 2 + 2 * (k * tn * _FP4_BYTES + k // qb * tn * 4) + 2 * mp * tn * 2
    )
    return int((buffers + 3 * mp * tn * 4) * _VMEM_SAFETY)


def matmul_fits(t: int, k: int, ng: int, qb: int) -> bool:
    return k % qb == 0 and _pick_tn(ng, pad_rows(t), k, qb) is not None


def matmul_chunk_rows(t: int, k: int, ng: int, qb: int) -> int | None:
    """Rows per `dense_matmul` call for ``t`` rows: all of them when they fit, else
    `MATMUL_CHUNK_ROWS` (M tiling) when that fits, else None (no kernel)."""
    if k % qb:
        return None
    if matmul_fits(t, k, ng, qb):
        return t
    if t > MATMUL_CHUNK_ROWS and matmul_fits(MATMUL_CHUNK_ROWS, k, ng, qb):
        return MATMUL_CHUNK_ROWS
    return None


def _matmul_kernel(x_ref, w_ref, s_ref, o_ref, *, qb):
    k = x_ref.shape[1]
    acc = None
    for kb in range(k // qb):
        blk = jnp.matmul(
            x_ref[:, kb * qb : (kb + 1) * qb],
            w_ref[kb * qb : (kb + 1) * qb, :].astype(jnp.float8_e4m3fn),
            preferred_element_type=jnp.float32,
        )
        blk = blk * s_ref[kb : kb + 1, :]
        acc = blk if acc is None else acc + blk
    o_ref[...] = acc.astype(o_ref.dtype)


def dense_matmul(x, w, s, *, block=QB, tn=None, interpret=False):
    """x [T, K] bf16; w [K, N] or [G, K, Ng] fp4; s [K/block, N] or [G, K/block, Ng]
    f32. Returns bf16 [T, N] or [T, G*Ng] (group g's columns at [g*Ng, (g+1)*Ng)). f32
    accumulation over K, one rounding."""
    t, k = x.shape
    w3 = w if w.ndim == 3 else w[None]
    s3 = s if s.ndim == 3 else s[None]
    g, _, ng = w3.shape
    mp = pad_rows(t)
    xp = jnp.pad(x, ((0, mp - t), (0, 0))) if mp != t else x
    tn = tn or _pick_tn(ng, mp, k, block)
    assert tn is not None and ng % tn == 0, (t, k, ng, tn)
    nt = ng // tn
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    out = pl.pallas_call(
        functools.partial(_matmul_kernel, qb=block),
        **extra,
        out_shape=jax.ShapeDtypeStruct((mp, g * ng), x.dtype),
        grid=(g, nt),
        in_specs=[
            pl.BlockSpec((mp, k), lambda gi, j: (0, 0)),
            pl.BlockSpec((None, k, tn), lambda gi, j: (gi, 0, j)),
            pl.BlockSpec((None, k // block, tn), lambda gi, j: (gi, 0, j)),
        ],
        out_specs=pl.BlockSpec((mp, tn), lambda gi, j: (0, gi * nt + j)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"), vmem_limit_bytes=VMEM_LIMIT
        ),
        name=f"dense_fp4_matmul-b{block}-m{mp}-k{k}-n{g * ng}-tn{tn}",
    )(xp, w3, s3)
    return out[:t]


def dequantize(w, s, block):
    """f32 [.., K, N] of a K-major fp4 weight and its [.., K/block, N] scales."""
    *lead, k, n = w.shape
    wf = w.astype(jnp.float32).reshape(*lead, k // block, block, n)
    return (wf * s.reshape(*lead, k // block, 1, n)).reshape(*lead, k, n)


def reference_matmul(x, w, s, block=QB):
    """f32 ``x @ dequantize(w)`` ([T, G*Ng] for a grouped weight)."""
    wd = dequantize(w, s, block)
    if wd.ndim == 3:
        wd = jnp.transpose(wd, (1, 0, 2)).reshape(wd.shape[1], -1)
    return x.astype(jnp.float32) @ wd


def reference_mlp(x, w1, s1, w2, s2, act="swigluoai"):
    """f32 MLP on the dequantized weights, with h rounded to x's dtype as the kernel
    rounds it."""
    g, k, f2 = w1.shape
    fsp = f2 // 2
    w1d = dequantize(w1, s1, QB)
    w2d = dequantize(w2, s2, QB).reshape(g, fsp, -1)
    out = 0.0
    for j in range(g):
        h = moe_kernel._act(x.astype(jnp.float32) @ w1d[j], fsp, act)
        out = out + h.astype(x.dtype).astype(jnp.float32) @ w2d[j]
    return out
