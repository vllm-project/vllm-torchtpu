"""Routed-expert MoE for the fast path: local experts on all-gathered tokens.

Pallas kernels with dynamic trip counts (scalar prefetch), so worst-case static buffers cost
nothing at run time:
  invert: slot -> (token, j) for the local pairs (scalar pass; XLA scatter is ~10x slower).
  expert_ffn: per local expert, fp8 block-128 weights -> VMEM, then its row tiles: rows gathered
    by per-row DMA, GEMM1 -> SwiGLU -> act requant -> GEMM2, each output row DMA'd to its
    token-major pair position.
  combine: per token tile, its pairs are contiguous: bulk DMA, weighted sum on the MXU.
Rows are bf16 pairs packed into uint32 (column j with column j + H/2) so per-row DMAs are 32-bit.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax import config as C
from q38jax.config import BF16, F32, FP8

U32 = jnp.uint32
TT = 128  # combine token tile
CH = 128  # combine pair chunk
_VMEM_LIMIT = 56 * 1024 * 1024


def tile_rows() -> int:
    """Expert row tile (env read at trace time). The fp8 kernel's cost scales with rows computed
    (per-K-block pops), so it takes small tiles; the bf16 kernel is MXU-push bound and wants 128."""
    return int(os.environ.get("Q38JAX_MOE_TM", "64" if fp8_mxu() else "128"))


def fp8_mxu() -> bool:
    """fp8 x fp8 MXU expert kernel (default) or bf16 dequant kernel; env read at trace time."""
    return os.environ.get("Q38JAX_MOE_FP8", "1") == "1"


def nsplit() -> int:
    """Combine parts, so each part's reduce-scatter overlaps the next part's combine."""
    return int(os.environ.get("Q38JAX_MOE_SPLIT", "2"))


def _interpret() -> pltpu.InterpretParams | None:
    # Compiles run on CPU hosts against a TPU target, so the backend cannot decide this.
    return pltpu.InterpretParams() if os.environ.get("Q38JAX_PALLAS_INTERPRET") == "1" else None


def pack_rows(x: jax.Array) -> jax.Array:
    """bf16 [N, K] -> uint32 [N, K/2]: low half = column j, high half = column j + K/2."""
    k = x.shape[1]
    bits = jax.lax.bitcast_convert_type(x.astype(BF16), jnp.uint16).astype(U32)
    return bits[:, : k // 2] | (bits[:, k // 2 :] << 16)


def unpack_rows(u: jax.Array) -> tuple[jax.Array, jax.Array]:
    """uint32 [N, K/2] -> two exact bf16 halves (columns [0, K/2) and [K/2, K))."""
    lo = jax.lax.bitcast_convert_type(u << 16, F32)
    hi = jax.lax.bitcast_convert_type(u & U32(0xFFFF0000), F32)
    return lo.astype(BF16), hi.astype(BF16)


def _pack_f32(a: jax.Array, b: jax.Array) -> jax.Array:
    """Round two f32 halves to bf16 and pack them into uint32 (a low, b high)."""
    ab = jax.lax.bitcast_convert_type(a.astype(BF16).astype(F32), U32)
    bb = jax.lax.bitcast_convert_type(b.astype(BF16).astype(F32), U32)
    return (ab >> 16) | (bb & U32(0xFFFF0000))


# ---------------------------------------------------------------------------------------------
# Router: softmax -> top-k -> renormalize (XLA top_k over 512 experts is a sort, ~50 us/layer)

RB = 128  # router row block


def _route_kernel(r_ref, tw_ref, ti_ref):
    k = tw_ref.shape[1]
    r = r_ref[...]
    e = jnp.exp(r - jnp.max(r, -1, keepdims=True))
    p = e / jnp.sum(e, -1, keepdims=True)
    lane = jax.lax.broadcasted_iota(jnp.int32, p.shape, 1)
    ws, ids = [], []
    for _ in range(k):  # ties go to the lower expert id, as in lax.top_k
        m = jnp.max(p, -1, keepdims=True)
        i = jnp.min(jnp.where(p == m, lane, p.shape[1]), -1, keepdims=True)
        ws.append(m)
        ids.append(i)
        p = jnp.where(lane == i, -1.0, p)
    tot = sum(ws)
    for j in range(k):
        tw_ref[:, j : j + 1] = ws[j] / tot
        ti_ref[:, j : j + 1] = ids[j]


def route(r: jax.Array) -> tuple[jax.Array, jax.Array]:
    """r f32 [T, E] router logits -> renormalized top-k weights f32 [T, K], expert ids [T, K]."""
    t, ne = r.shape
    blk = min(RB, t)
    return pl.pallas_call(
        _route_kernel, grid=(t // blk,),
        in_specs=[pl.BlockSpec((blk, ne), lambda i: (i, 0))],
        out_specs=[pl.BlockSpec((blk, C.TOPK), lambda i: (i, 0)),
                   pl.BlockSpec((blk, C.TOPK), lambda i: (i, 0))],
        out_shape=[jax.ShapeDtypeStruct((t, C.TOPK), F32),
                   jax.ShapeDtypeStruct((t, C.TOPK), jnp.int32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=_interpret(),
    )(r)


# ---------------------------------------------------------------------------------------------
# Routing metadata (int arrays sized by T * TOPK; no data-sized XLA work)


@dataclass(frozen=True)
class Plan:
    ntile: jax.Array  # [E_loc] row tiles per local expert
    toff: jax.Array  # [E_loc] first tile of each expert
    tvalid: jax.Array  # [NT] valid rows per tile (a prefix)
    total: jax.Array  # [1] tiles in use
    ct: jax.Array  # [T] local pairs per token
    slot: jax.Array  # [K, T] expert-major slot of a token's j-th local pair (dump if j >= ct)
    w: jax.Array  # [K, T] its routing weight (0 if j >= ct)
    gstart: jax.Array  # [T] first token-major pair position of each token
    startl: jax.Array  # [1, T] the same, relative to the token's combine tile
    tile_n: jax.Array  # [T / TT] pairs per combine tile
    tm: int  # expert row tile
    nbuf: int  # expert-major slots (NT * tm)
    npair: int  # token-major pair rows, with CH rows of over-read slack


def _ceil(a: int | jax.Array, b: int) -> int | jax.Array:
    return (a + b - 1) // b


def _cumsum_lanes(x: jax.Array) -> jax.Array:
    """Inclusive cumsum along the last axis of a small non-negative int [R, T] (T % 128 == 0).

    On the MXU per 128 lanes (0/1 triangle, exact in f32) plus a cumsum of block totals; XLA's
    reduce-window cumsum over 8192 lanes costs ~20 us.
    """
    r, t = x.shape
    nb = t // 128
    i = jnp.arange(128)
    tri = (i[:, None] <= i[None, :]).astype(BF16)
    within = jnp.dot(x.reshape(r * nb, 128).astype(BF16), tri,
                     preferred_element_type=F32).reshape(r, nb, 128)
    tot = within[:, :, -1]
    return (within + (jnp.cumsum(tot, 1) - tot)[:, :, None]).reshape(r, t).astype(jnp.int32)


def plan(ti: jax.Array, tw: jax.Array, first: jax.Array, e_loc: int) -> Plan:
    """ti / tw [T, K]: global expert ids / weights; local experts are [first, first + e_loc).

    Only forward maps are built here (XLA scatter costs ~300 us per 80k indices); the inverse,
    slot -> pair, comes from the invert kernel.
    """
    t, k = ti.shape
    tm = tile_rows()
    kk = min(k, e_loc)
    nt = min(e_loc * _ceil(t, tm), _ceil(t * kk, tm) + e_loc)
    ntt = t // TT
    # T on lanes throughout: [T, K] or [T, E_loc] int arrays would pad the minor dim to 128.
    le = ti.T - first  # [K, T]
    mine = (le >= 0) & (le < e_loc)
    ar = jnp.arange(e_loc, dtype=jnp.int32)[:, None]
    hit = [le[j][None, :] == ar for j in range(k)]  # each [E_loc, T]
    m = sum(h.astype(jnp.int32) for h in hit)  # 0/1: experts of a token are distinct
    cnt = jnp.sum(m, 1)
    ntile = _ceil(cnt, tm)
    toff = jnp.cumsum(ntile) - ntile
    total = jnp.sum(ntile)
    base = _cumsum_lanes(m) - m + (toff * tm)[:, None]
    slot = jnp.stack([jnp.sum(jnp.where(h, base, 0), 0) for h in hit])  # [K, T]
    # Tiny tables: masks over [NT, E_loc] (XLA searchsorted / small gathers cost ~70 us here).
    g = jnp.arange(nt, dtype=jnp.int32)[:, None]
    own = (g >= toff[None, :]) & (g < (toff + ntile)[None, :])
    left = jnp.clip(cnt[None, :] - (g - toff[None, :]) * tm, 0, tm)
    tvalid = jnp.sum(jnp.where(own, left, 0), 1)

    mi = mine.astype(jnp.int32)
    pos = jnp.cumsum(mi, 0) - mi  # rank of a pair among its token's local pairs
    wf = tw.T.astype(F32)
    sel = [mine & (pos == j) for j in range(k)]
    slot_s = jnp.stack([jnp.sum(jnp.where(sj, slot, 0), 0) for sj in sel])
    w_s = jnp.stack([jnp.sum(jnp.where(sj, wf, 0.0), 0) for sj in sel])
    ct = jnp.sum(mi, 0)
    slot_s = jnp.where(jnp.arange(k)[:, None] < ct[None, :], slot_s, nt * tm)
    gstart = _cumsum_lanes(ct[None, :])[0] - ct
    startl = (gstart.reshape(ntt, TT) - gstart[::TT][:, None]).reshape(1, t)
    i32 = jnp.int32
    return Plan(ntile=ntile.astype(i32), toff=toff.astype(i32), tvalid=tvalid.astype(i32),
                total=total.reshape(1).astype(i32), ct=ct.astype(i32), slot=slot_s.astype(i32),
                w=w_s, gstart=gstart.astype(i32), startl=startl.astype(i32),
                tile_n=jnp.sum(ct.reshape(ntt, TT), 1).astype(i32), tm=tm, nbuf=nt * tm,
                npair=t * kk + CH)


CODE = 16  # rows[slot] = token * CODE + j (j < TOPK <= CODE)


def _invert_kernel(kmax_ref, slot_ref, rows_ref):
    n_t = slot_ref.shape[0] // C.TOPK

    def jloop(j, c):
        def t8(i, c2):  # pairs with j >= ct hit the dump slot, so no branch
            for u in range(8):
                tok = i * 8 + u
                rows_ref[slot_ref[j * n_t + tok]] = tok * CODE + j
            return c2
        return jax.lax.fori_loop(0, n_t // 8, t8, c)
    jax.lax.fori_loop(0, kmax_ref[0], jloop, 0)


def invert(p: Plan) -> jax.Array:
    """rows[slot] = token * CODE + j over the local pairs (SMEM in, SMEM out, dump at nbuf)."""
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    return pl.pallas_call(
        _invert_kernel, in_specs=[smem, smem], out_specs=smem,
        out_shape=jax.ShapeDtypeStruct((p.nbuf + 8,), jnp.int32),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=_interpret(),
    )(jnp.max(p.ct).reshape(1), p.slot.reshape(-1))


# ---------------------------------------------------------------------------------------------
# Expert FFN kernel


def _row_dma(src_hbm, dst, sem, src_row: int | jax.Array, dst_row: int | jax.Array,
             n: int = 1):
    return pltpu.make_async_copy(src_hbm.at[pl.ds(src_row, n)], dst.at[pl.ds(dst_row, n)], sem)


def _rows8(n: jax.Array, body: Callable[[jax.Array], None]) -> None:
    """body(j) for j < n, unrolled by 8 (DMA issue is scalar-bound)."""
    def b8(i, c):
        for u in range(8):
            body(i * 8 + u)
        return c
    jax.lax.fori_loop(0, n // 8, b8, 0)

    def b1(j, c):
        body(j)
        return c
    jax.lax.fori_loop(n // 8 * 8, n, b1, 0)


def _wait_rows(src_hbm, dst, sem, n: jax.Array) -> None:
    """Wait for n one-row copies; DMA semaphores count bytes, so one 8-row wait absorbs 8."""
    def w8(i, c):
        _row_dma(src_hbm, dst, sem, 0, 0, 8).wait()
        return c
    jax.lax.fori_loop(0, n // 8, w8, 0)

    def w1(i, c):
        _row_dma(src_hbm, dst, sem, 0, 0).wait()
        return c
    jax.lax.fori_loop(0, n % 8, w1, 0)


def _quant_dequant(h: jax.Array) -> jax.Array:
    """reference.quant_act then dequant, per 128 columns: f32 [M, K] -> bf16."""
    parts = []
    for b in range(h.shape[1] // C.QBLOCK):
        hb = h[:, b * C.QBLOCK : (b + 1) * C.QBLOCK]
        sc = jnp.maximum(jnp.max(jnp.abs(hb), -1, keepdims=True), 1e-12) / C.FP8_MAX
        parts.append(((hb / sc).astype(FP8).astype(F32) * sc).astype(BF16))
    return jnp.concatenate(parts, -1)


def _ffn_driver(scal, x_hbm, y_hbm, xbuf, obuf, sem_x, sem_o, prologue, compute):
    """Tile loop shared by the bf16 and fp8 kernels. Tiles form one global sequence across
    experts, so the next tile's row gather always overlaps this tile's compute."""
    ntile_ref, toff_ref, tvalid_ref, total_ref, rows_ref, gstart_ref = scal
    e = pl.program_id(0)
    total = total_ref[0]
    tm = xbuf.shape[1]

    def start_x(g, s):
        def one(j):
            code = rows_ref[g * tm + j]
            _row_dma(x_hbm, xbuf.at[s], sem_x.at[s], code // CODE, j).start()
        _rows8(tvalid_ref[g], one)

    def start_y(g, s):
        def one(j):
            code = rows_ref[g * tm + j]
            dst = gstart_ref[code // CODE] + code % CODE
            _row_dma(obuf.at[s], y_hbm, sem_o.at[s], j, dst).start()
        _rows8(tvalid_ref[g], one)

    def wait_y(g, s):
        _wait_rows(obuf.at[s], y_hbm, sem_o.at[s], tvalid_ref[g])

    @pl.when(e == 0)
    def _():
        xbuf[...] = jnp.zeros_like(xbuf)

        @pl.when(total > 0)
        def _():
            start_x(0, 0)

    n = ntile_ref[e]

    @pl.when(n > 0)
    def _():
        prologue()

    def tile(i, c):
        g = toff_ref[e] + i
        s = g % 2
        _wait_rows(x_hbm, xbuf.at[s], sem_x.at[s], tvalid_ref[g])

        @pl.when(g + 1 < total)
        def _():
            start_x(g + 1, 1 - s)

        y = compute(xbuf.at[s])

        @pl.when(g >= 2)
        def _():
            wait_y(g - 2, s)

        half = C.H // 2
        obuf[s] = _pack_f32(y[:, :half], y[:, half:])
        start_y(g, s)
        return c

    jax.lax.fori_loop(0, n, tile, 0)

    @pl.when(e == pl.num_programs(0) - 1)
    def _():
        @pl.when(total >= 2)
        def _():
            wait_y(total - 2, total % 2)

        @pl.when(total >= 1)
        def _():
            wait_y(total - 1, (total - 1) % 2)


def _ffn_kernel(ntile_ref, toff_ref, tvalid_ref, total_ref, rows_ref, gstart_ref, w13s_ref,
                w2s_ref, x_hbm, w13_ref, w2_ref, y_hbm, w13b, w2b, xbuf, obuf, sem_x, sem_o):
    e = pl.program_id(0)
    half = C.H // 2

    def prologue():  # dequant this expert's weights once; every row tile reuses them
        for wq, ws, wb in ((w13_ref, w13s_ref, w13b), (w2_ref, w2s_ref, w2b)):
            nk, nn = wb.shape[0] // C.QBLOCK, wb.shape[1] // C.QBLOCK

            def deq(kb, c, wq=wq, ws=ws, wb=wb, nk=nk, nn=nn):
                r = pl.multiple_of(kb * C.QBLOCK, C.QBLOCK)
                for nb in range(nn):
                    sc = ws[(e * nk + kb) * nn + nb]
                    cols = slice(nb * C.QBLOCK, (nb + 1) * C.QBLOCK)
                    wb[pl.ds(r, C.QBLOCK), cols] = (
                        wq[0, pl.ds(r, C.QBLOCK), cols].astype(F32) * sc).astype(BF16)
                return c
            jax.lax.fori_loop(0, nk, deq, 0)

    def compute(xref):
        xlo, xhi = unpack_rows(xref[...])
        gu = (jnp.dot(xlo, w13b[:half], preferred_element_type=F32)
              + jnp.dot(xhi, w13b[half:], preferred_element_type=F32))
        h = (jax.nn.silu(gu[:, : C.FF]) * gu[:, C.FF :]).astype(BF16).astype(F32)
        return jnp.dot(_quant_dequant(h), w2b[...], preferred_element_type=F32)

    _ffn_driver((ntile_ref, toff_ref, tvalid_ref, total_ref, rows_ref, gstart_ref),
                x_hbm, y_hbm, xbuf, obuf, sem_x, sem_o, prologue, compute)


def expert_ffn(xp: jax.Array, p: Plan, rows: jax.Array, w13: jax.Array, w13_s: jax.Array,
               w2: jax.Array, w2_s: jax.Array, layer: int) -> jax.Array:
    """xp uint32 [T, H/2] packed tokens -> uint32 [npair, H/2] expert outputs, token-major.

    Weights are the layer-stacked arrays; the BlockSpecs pick the layer, so no per-layer copy.
    """
    e_loc = w13.shape[1]
    half = C.H // 2
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=8,
        grid=(e_loc,),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY),
                  pl.BlockSpec((None, 1, C.H, 2 * C.FF), lambda e, *_: (layer, e, 0, 0)),
                  pl.BlockSpec((None, 1, C.FF, C.H), lambda e, *_: (layer, e, 0, 0))],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=[pltpu.VMEM((C.H, 2 * C.FF), BF16), pltpu.VMEM((C.FF, C.H), BF16),
                        pltpu.VMEM((2, p.tm, half), U32), pltpu.VMEM((2, p.tm, half), U32),
                        pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA((2,))])
    return pl.pallas_call(
        _ffn_kernel, grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((p.npair, half), U32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=_VMEM_LIMIT,
                                             disable_bounds_checks=True),
        interpret=_interpret(),
    )(p.ntile, p.toff, p.tvalid, p.total, rows, p.gstart, w13_s[layer].reshape(-1),
      w2_s[layer].reshape(-1), xp, w13, w2)


# ---------------------------------------------------------------------------------------------
# Expert FFN kernel, fp8 x fp8 on the MXU with block scales applied to each K-block's product

XW = C.H // 4  # fp8 bytes of a row, packed 4 per uint32
XROW = XW + 128  # + 20 f32 activation scales, lane padded


def pack_fp8_rows(xq: jax.Array, xs: jax.Array) -> jax.Array:
    """fp8 [N, H] + f32 scales [N, H/128] -> uint32 [N, XROW]; byte b of word j: column b*H/4+j."""
    n = xq.shape[0]
    u8 = jax.lax.bitcast_convert_type(xq, jnp.uint8).astype(U32)
    words = sum(u8[:, b * XW : (b + 1) * XW] << (8 * b) for b in range(4))
    sc = jax.lax.bitcast_convert_type(xs.astype(F32), U32)
    return jnp.concatenate([words, sc, jnp.zeros((n, XROW - XW - sc.shape[1]), U32)], 1)


def _ffn8_kernel(ntile_ref, toff_ref, tvalid_ref, total_ref, rows_ref, gstart_ref,
                 x_hbm, w13_ref, s13_ref, w2_ref, s2_ref, y_hbm, xbuf, obuf, sem_x, sem_o):
    nk1, nk2 = C.H // C.QBLOCK, C.FF // C.QBLOCK
    half = C.H // 2

    def compute(xref):
        # Full-width dots per K-block: narrow (128-column) dots measured slower on the MXU.
        u = xref[...]
        tm = u.shape[0]
        gu = jnp.zeros((tm, 2 * C.FF), F32)
        for k in range(nk1):
            b, wc = divmod(k * C.QBLOCK, XW)
            xk = pltpu.bitcast((u[:, wc : wc + C.QBLOCK] >> (8 * b)).astype(jnp.uint8), FP8)
            xs = jax.lax.bitcast_convert_type(u[:, XW + k : XW + k + 1], F32)
            q = jnp.dot(xk, w13_ref[0, k * C.QBLOCK : (k + 1) * C.QBLOCK, :],
                        preferred_element_type=F32)
            gu = gu + q * (xs * s13_ref[0, k : k + 1, :])
        h = (jax.nn.silu(gu[:, : C.FF]) * gu[:, C.FF :]).astype(BF16).astype(F32)
        y = jnp.zeros((tm, C.H), F32)
        for b in range(nk2):  # reference.quant_act per 128 columns
            hb = h[:, b * C.QBLOCK : (b + 1) * C.QBLOCK]
            sc = jnp.maximum(jnp.max(jnp.abs(hb), -1, keepdims=True), 1e-12) / C.FP8_MAX
            q = jnp.dot((hb / sc).astype(FP8), w2_ref[0, b * C.QBLOCK : (b + 1) * C.QBLOCK, :],
                        preferred_element_type=F32)
            y = y + q * (sc * s2_ref[0, b : b + 1, :])
        return y

    _ffn_driver((ntile_ref, toff_ref, tvalid_ref, total_ref, rows_ref, gstart_ref),
                x_hbm, y_hbm, xbuf, obuf, sem_x, sem_o, lambda: None, compute)


def expert_ffn8(xp: jax.Array, p: Plan, rows: jax.Array, w13: jax.Array, w13_s: jax.Array,
                w2: jax.Array, w2_s: jax.Array, layer: int) -> jax.Array:
    """xp uint32 [T, XROW] packed fp8 tokens -> uint32 [npair, H/2] expert outputs, token-major."""
    e_loc = w13.shape[1]
    half = C.H // 2
    s13 = jnp.repeat(w13_s[layer], C.QBLOCK, -1)  # [E, H/128, 2FF]: lane-dense scale rows
    s2 = jnp.repeat(w2_s[layer], C.QBLOCK, -1)  # [E, FF/128, H]
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=6,
        grid=(e_loc,),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY),
                  pl.BlockSpec((None, 1, C.H, 2 * C.FF), lambda e, *_: (layer, e, 0, 0)),
                  pl.BlockSpec((1, C.H // C.QBLOCK, 2 * C.FF), lambda e, *_: (e, 0, 0)),
                  pl.BlockSpec((None, 1, C.FF, C.H), lambda e, *_: (layer, e, 0, 0)),
                  pl.BlockSpec((1, C.FF // C.QBLOCK, C.H), lambda e, *_: (e, 0, 0))],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=[pltpu.VMEM((2, p.tm, XROW), U32), pltpu.VMEM((2, p.tm, half), U32),
                        pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA((2,))])
    return pl.pallas_call(
        _ffn8_kernel, grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((p.npair, half), U32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=_VMEM_LIMIT,
                                             disable_bounds_checks=True),
        interpret=_interpret(),
    )(p.ntile, p.toff, p.tvalid, p.total, rows, p.gstart, xp, w13, s13, w2, s2)


# ---------------------------------------------------------------------------------------------
# Combine kernel


def _combine_kernel(tiles_ref, gstart_ref, tn_ref, startl_ref, w_ref, y_hbm, out_ref, stage, acc,
                    sem):
    i = pl.program_id(0)
    half = C.H // 2
    k = w_ref.shape[0]

    def chunk_copy(tile, s, c):
        p0 = gstart_ref[tile * TT]
        r0 = pl.multiple_of(p0 - p0 % 8 + c * CH, 8)  # multi-row DMA offsets: sublane aligned
        return pltpu.make_async_copy(y_hbm.at[pl.ds(r0, CH)],
                                     stage.at[s, pl.ds(c * CH, CH)], sem.at[s])

    def nchunk(tile):
        return _ceil(tn_ref[tile] + gstart_ref[tile * TT] % 8, CH)

    def start(tile, s):
        def one(c, carry):
            chunk_copy(tile, s, c).start()
            return carry
        jax.lax.fori_loop(0, nchunk(tile), one, 0)

    @pl.when(i == 0)
    def _():
        start(tiles_ref[0], 0)

    s = i % 2
    tile = tiles_ref[i]
    n = tn_ref[tile]
    delta = gstart_ref[tile * TT] % 8

    def wait(c, carry):
        chunk_copy(tile, s, c).wait()
        return carry
    jax.lax.fori_loop(0, nchunk(tile), wait, 0)

    @pl.when(i + 1 < pl.num_programs(0))
    def _():
        start(tiles_ref[i + 1], 1 - s)

    acc[...] = jnp.zeros_like(acc)
    st = startl_ref[...]  # [1, TT]
    wt = w_ref[...]  # [K, TT]

    def chunk(c, carry):
        p = jax.lax.broadcasted_iota(jnp.int32, (CH, TT), 0) + (c * CH - delta)
        at = jnp.zeros((CH, TT), F32)
        for j in range(k):  # A^T[p, t] = weight of token t's pair at tile position p
            at = at + jnp.where(p == st + j, wt[j : j + 1, :], 0.0)
        a = at.T
        a_hi = a.astype(BF16)
        a_lo = (a - a_hi.astype(F32)).astype(BF16)  # split keeps the f32 routing weight
        r = pl.multiple_of(c * CH, CH)
        q = jax.lax.broadcasted_iota(jnp.int32, (CH, 1), 0) + (c * CH - delta)
        live = (q >= 0) & (q < n)
        lo, hi = unpack_rows(stage[s, pl.ds(r, CH), :])
        for col, v in ((slice(0, half), lo), (slice(half, C.H), hi)):
            v = jnp.where(live, v, jnp.zeros_like(v))  # over-read rows are never written
            acc[:, col] += (jnp.dot(a_hi, v, preferred_element_type=F32)
                            + jnp.dot(a_lo, v, preferred_element_type=F32))
        return carry

    jax.lax.fori_loop(0, nchunk(tile), chunk, 0)
    out_ref[...] = acc[...].astype(out_ref.dtype)


def combine(y: jax.Array, p: Plan, t: int, tiles: np.ndarray | None = None,
            out_dtype: jnp.dtype = BF16) -> jax.Array:
    """Weighted sum of each token's local expert rows -> [len(tiles) * TT, H] partial, for the
    token tiles listed (default all, in order); zero rows for tokens with no local pair."""
    if tiles is None:
        tiles = np.arange(t // TT)
    k = p.w.shape[0]
    rmax = _ceil(TT * min(k, (p.npair - CH) // t) + 8, CH) * CH  # a tile's pairs + alignment
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(len(tiles),),
        in_specs=[pl.BlockSpec((1, TT), lambda i, tl, *_: (0, tl[i])),
                  pl.BlockSpec((k, TT), lambda i, tl, *_: (0, tl[i])),
                  pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec((TT, C.H), lambda i, *_: (i, 0)),
        scratch_shapes=[pltpu.VMEM((2, rmax, C.H // 2), U32), pltpu.VMEM((TT, C.H), F32),
                        pltpu.SemaphoreType.DMA((2,))])
    return pl.pallas_call(
        _combine_kernel, grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((len(tiles) * TT, C.H), out_dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=_VMEM_LIMIT,
                                             disable_bounds_checks=True),
        interpret=_interpret(),
    )(jnp.asarray(tiles, jnp.int32), p.gstart, p.tile_n, p.startl, p.w, y)
