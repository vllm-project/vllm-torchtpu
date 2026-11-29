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
"""Exact QSA indexer top-512 group selection: one Pallas kernel per block of 128
queries.

Per block: stream kc tiles once (only as many as the block's widest query sees), score
on the MXU into a VMEM key array [groups, 128 queries] (queries on lanes, so every
per-query reduction is elementwise), search each query's threshold over the int32 bits
of its nonnegative scores (interpolated bisection), then compact the chosen groups to
indices with per-chunk bitmaps.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax import config as C
from q38jax.config import BF16, F32

BQ = 128  # queries per block (lanes)
TG = 2048  # kc rows per DMA tile
_SUB = 256  # kc rows per scoring matmul
_CNT = 64  # key rows per counting step
_CH = 128  # key rows per compaction chunk (one 128-bit bitmap)
_SG = 32  # slot rows per extraction group
_UNROLL = 8  # chunks per phase-3 iteration
_K = C.TOPK_BLOCKS
_MIN_NORMAL = 0x00800000
_MIN_NORMAL_F = float(np.float32(np.finfo(np.float32).tiny))
_EB = 10  # bits of a chunk's exclusive slot offset (<= 512) below its chunk id
I32 = jnp.int32


def _interpret() -> pltpu.InterpretParams | None:
    # Compiles run on CPU hosts against a TPU target, so the backend cannot decide this.
    return (
        pltpu.InterpretParams()
        if os.environ.get("Q38JAX_PALLAS_INTERPRET") == "1"
        else None
    )


def _key(sc: jax.Array) -> jax.Array:
    """Order-preserving int32 key of a score >= 0; -0 and denormals -> 0 (f32 compares
    flush)."""
    key = lax.bitcast_convert_type(sc, I32) & 0x7FFFFFFF
    return jnp.where(key < _MIN_NORMAL, 0, key)


def _thr(t: jax.Array) -> jax.Array:
    """f32 threshold counting like int t over keys in {0} | [min normal, inf)."""
    return lax.bitcast_convert_type(
        jnp.where(t > 0, jnp.maximum(t, _MIN_NORMAL), 0), F32
    )


def _kernel(
    nt_ref,
    qt_ref,
    vis_ref,
    kc_hbm,
    out_ref,
    bits_ref,
    keys,
    bmax,
    buf,
    sem,
    ce,
    ccnt,
    slots,
    c_end,
    c_beg,
):
    cw = bits_ref.at[
        0
    ]  # [4, chunks, BQ]: word w of chunk c covers groups 128c + 32w .. + 31
    i = pl.program_id(0)
    nt = nt_ref[i]
    vis = vis_ref[0]  # [1, BQ]
    qt = qt_ref[0]  # [DIDX, NIDX * BQ]

    def dma(t, slot):
        return pltpu.make_async_copy(
            kc_hbm.at[pl.ds(t * TG, TG)], buf.at[slot], sem.at[slot]
        )

    dma(0, 0).start()
    bmax[...] = jnp.full(bmax.shape, -1, I32)
    rows = lax.broadcasted_iota(I32, (_SUB, BQ), 0)

    # Phase 1: keys = sum_h relu(score) as f32 (-0 / denormals -> 0, -1 past vis); their
    # int bits are monotone. bmax keeps 512 bucket maxima (bucket = group % 512): their
    # min L has >= 512 keys >= L.
    vmin = jnp.min(vis)

    def score(slot, t, masked):
        for j in range(TG // _SUB):
            s = jnp.dot(
                buf[slot, j * _SUB : (j + 1) * _SUB, :], qt, preferred_element_type=F32
            )
            sc = jnp.maximum(s[:, :BQ], 0.0)
            for h in range(1, C.NIDX):
                sc = sc + jnp.maximum(s[:, h * BQ : (h + 1) * BQ], 0.0)
            sc = jnp.where(sc < _MIN_NORMAL_F, 0.0, sc)
            g0 = t * TG + j * _SUB
            if masked:
                sc = jnp.where(rows + g0 < vis, sc, -1.0)
            keys[pl.ds(pl.multiple_of(g0, _SUB), _SUB), :] = sc
            b = (j % 2) * _SUB
            bmax[b : b + _SUB, :] = jnp.maximum(
                bmax[b : b + _SUB, :], lax.bitcast_convert_type(sc, I32)
            )

    def tile(t, carry):
        slot = t % 2
        dma(t, slot).wait()

        @pl.when(t + 1 < nt)
        def _():
            dma(t + 1, 1 - slot).start()

        full = (t + 1) * TG <= vmin  # every query sees the whole tile: no mask

        @pl.when(full)
        def _():
            score(slot, t, False)

        @pl.when(jnp.logical_not(full))
        def _():
            score(slot, t, True)

        return carry

    lax.fori_loop(0, nt, tile, 0)
    # Rows past the widest query hold -1 keys; skip them (multiple of 1024 for the loops
    # below).
    nrows = (jnp.max(vis) + 1023) // 1024 * 1024

    # Phase 2: per query, lo/hi with count(>= lo) >= k > count(>= hi) = c_hi. Stop once
    # [lo, hi) is one value (ties) or is taken whole (count(>= lo) == k).
    k = jnp.minimum(vis, _K)
    bm = bmax[...]
    big = vis > _K
    lo0 = jnp.where(big, jnp.maximum(jnp.min(bm, 0, keepdims=True), 0), 0)
    hi0 = jnp.max(bm, 0, keepdims=True) + 1
    chi0 = jnp.zeros_like(vis)

    def is_done(lo, hi, c_lo):
        return ((c_lo == k) | (hi - lo <= 1)).astype(I32)

    def count_ge(t):
        tb = jnp.broadcast_to(_thr(t), (_CNT, BQ))

        def body(r, acc):
            for u in range(4):
                kk = keys[pl.ds(pl.multiple_of(r * 4 * _CNT + u * _CNT, _CNT), _CNT), :]
                acc = acc + jnp.where(kk >= tb, 1, 0)
            return acc

        acc = lax.fori_loop(0, nrows // (4 * _CNT), body, jnp.zeros((_CNT, BQ), I32))
        return jnp.sum(acc, 0, keepdims=True)

    def cond(st):
        return jnp.min(st[5]) == 0

    def step(st):
        lo, hi, c_lo, c_hi, prev, done = st
        # Interpolate log(count) linearly in score value; bisect when the last step
        # shrank the bracket by less than half (keeps the worst case logarithmic).
        vl = lax.bitcast_convert_type(lo, F32)
        vh = lax.bitcast_convert_type(hi, F32)
        llo = jnp.log(jnp.maximum(c_lo, 1).astype(F32))
        f = (llo - jnp.log(k.astype(F32) + 0.5)) / (
            llo - jnp.log(jnp.maximum(c_hi, 0.5))
        )
        span = hi - lo
        m = jnp.maximum(span >> 4, 1)
        mid = jnp.clip(
            lax.bitcast_convert_type(vl + (vh - vl) * f, I32), lo + m, hi - m
        )
        mid = jnp.where(span > prev - span, lo + (span >> 1), mid)
        c = count_ge(mid)
        act = done == 0
        up = act & (c >= k)
        dn = act & (c < k)
        lo, c_lo = jnp.where(up, mid, lo), jnp.where(up, c, c_lo)
        hi, c_hi = jnp.where(dn, mid, hi), jnp.where(dn, c, c_hi)
        return lo, hi, c_lo, c_hi, span, is_done(lo, hi, c_lo)

    clo0 = jnp.where(big, count_ge(lo0), vis)
    big_span = jnp.full_like(vis, 0x7FFFFFFF)
    lo, hi, c_lo, c_hi, _, _ = lax.while_loop(
        cond, step, (lo0, hi0, clo0, chi0, big_span, is_done(lo0, hi0, clo0))
    )
    need = k - c_hi  # taken from [lo, hi) in index order

    # Phase 3: per 128-row chunk, selection bitmap (4 words) and exclusive slot offset.
    ri = lax.broadcasted_iota(I32, (_CH, _CH), 0)
    ci = lax.broadcasted_iota(I32, (_CH, _CH), 1)
    ltri = jnp.where(ci <= ri, 1.0, 0.0).astype(BF16)  # inclusive prefix along rows
    wr = lax.broadcasted_iota(I32, (16, _CH), 0)
    wc = lax.broadcasted_iota(I32, (16, _CH), 1)
    # Rows 0..7: 16-bit halfwords (exact in f32); row 8: chunk count.
    wbits = jnp.where(
        wc // 16 == wr, jnp.left_shift(jnp.ones_like(wc), wc % 16), 0
    ).astype(F32)
    wbits = jnp.where(wr == 8, 1.0, wbits).astype(BF16)

    def store(c, sel):
        hw = jnp.dot(wbits, sel.astype(BF16), preferred_element_type=F32).astype(I32)
        for w in range(4):
            cw[w, pl.ds(c, 1), :] = hw[2 * w : 2 * w + 1] | (
                hw[2 * w + 1 : 2 * w + 2] << 16
            )
        ccnt[pl.ds(c, 1), :] = hw[8:9]

    def chunk_keys(c):
        return keys[pl.ds(pl.multiple_of(c * _CH, _CH), _CH), :]

    lof, hif = _thr(lo), _thr(hi)

    nch = nrows // _CH

    # Every query takes [lo, hi) whole: no carried tie rank, chunks independent.
    @pl.when(jnp.max(jnp.where(c_lo == k, 0, 1)) == 0)
    def _():
        def chunk(c8, carry):
            for u in range(_UNROLL):  # independent small matmuls overlap
                c = c8 * _UNROLL + u
                store(c, chunk_keys(c) >= lof)
            return carry

        lax.fori_loop(0, nch // _UNROLL, chunk, 0)

    @pl.when(jnp.max(jnp.where(c_lo == k, 0, 1)) != 0)
    def _():
        def chunk(c, ecar):
            kk = chunk_keys(c)
            eq = (kk >= lof) & (kk < hif)
            ecum = jnp.dot(ltri, eq.astype(BF16), preferred_element_type=F32).astype(
                I32
            )
            store(c, (kk >= hif) | (eq & (ecar + ecum <= need)))
            return ecar + ecum[_CH - 1 : _CH]

        lax.fori_loop(0, nch, chunk, jnp.zeros_like(vis))

    def offsets(c, e_off):
        ce[pl.ds(c, 1), :] = (c << _EB) | e_off
        return e_off + ccnt[pl.ds(c, 1), :]

    lax.fori_loop(0, nch, offsets, jnp.zeros_like(vis))
    live_c = lax.broadcasted_iota(I32, (ce.shape[0], BQ), 0) < nch
    for w in range(4):  # the bitset output: chunks past the widest query are stale
        cw[w] = jnp.where(live_c, cw[w], 0)
    # Per slot group: chunks some query may still need, and chunks every query has
    # reached.
    emask = (1 << _EB) - 1
    eoff = ce[...] & emask
    live = lax.broadcasted_iota(I32, (ce.shape[0], 1), 0) < nch
    emin = jnp.where(live, jnp.min(eoff, 1, keepdims=True), _K + 1)
    emax = jnp.where(live, jnp.max(eoff, 1, keepdims=True), _K + 1)
    for g in range(_K // _SG):
        c_end[g] = jnp.sum(jnp.where(emin < (g + 1) * _SG, 1, 0))
        c_beg[g] = jnp.sum(jnp.where(emax <= g * _SG, 1, 0))

    # Phase 4: slot s lives in the last chunk whose exclusive offset is <= s; then pick
    # the (s - offset)-th set bit of that chunk's bitmap.
    for g in range(_K // _SG):
        s = lax.broadcasted_iota(I32, (_SG, BQ), 0) + g * _SG

        def pick(c, carry, s=s):
            packed, w0, w1, w2, w3 = carry
            ec = jnp.broadcast_to(ce[pl.ds(c, 1), :], (_SG, BQ))
            m = (ec & emask) <= s
            ws = [
                jnp.where(m, jnp.broadcast_to(cw[w, pl.ds(c, 1), :], (_SG, BQ)), x)
                for w, x in enumerate((w0, w1, w2, w3))
            ]
            return (jnp.where(m, ec, packed), *ws)

        z = jnp.zeros((_SG, BQ), I32)
        # Chunks before c_beg[g] - 1 are overwritten for every slot of the group; from
        # c_end[g] on none applies.
        packed, *ws = lax.fori_loop(
            jnp.maximum(c_beg[g] - 1, 0), c_end[g], pick, (z, z, z, z, z)
        )
        r = s - (packed & emask)
        pc = [lax.population_count(w) for w in ws]
        word, off, rem = ws[3], 96, r - (pc[0] + pc[1] + pc[2])
        for w in (2, 1, 0):
            before = sum(pc[:w], start=jnp.zeros_like(r))
            take = r < before + pc[w]
            word = jnp.where(take, ws[w], word)
            off = jnp.where(take, 32 * w, off)
            rem = jnp.where(take, r - before, rem)
        for width in (16, 8, 4, 2, 1):
            pcl = lax.population_count(word & ((1 << width) - 1))
            go = rem >= pcl
            rem = jnp.where(go, rem - pcl, rem)
            word = jnp.where(go, lax.shift_right_logical(word, width), word)
            off = jnp.where(go, off + width, off)
        gidx = (packed >> _EB) * _CH + off  # packed >= 0
        slots[g * _SG : (g + 1) * _SG, :] = jnp.where(s < k, gidx, 0)
    out_ref[0] = slots[...].T


def select_groups(
    qi: jax.Array, pos: jax.Array, kc: jax.Array, n_valid: jax.Array | int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact top-min(512, visible) groups per query (score ties: lower group index
    first).

    qi [Tq, NIDX, DIDX] bf16 (Tq % 128 == 0), pos [Tq] absolute positions, kc [G, DIDX]
    bf16 (G % 2048 == 0), n_valid: complete groups present in kc. visible =
    min((pos+1)//4, n_valid).
    Scores below the smallest normal f32 count as 0 (TPU f32 compares flush denormals).
    Returns groups, ok [Tq, 512] (the selected set in increasing group order, ok = slot
    < k) and bits [Tq // 128, G // 32, 128] int32: bit b of word j, lane q = group 32j +
    b selected for query 128 * block + q (word-major, queries on lanes).
    """
    tq = qi.shape[0]
    g = kc.shape[0]
    if tq % BQ or g % TG:
        raise ValueError(f"need Tq % {BQ} == 0 and G % {TG} == 0, got {tq}, {g}")
    nb = tq // BQ
    vis = jnp.minimum((pos.astype(I32) + 1) // C.COMPRESS, jnp.asarray(n_valid, I32))
    vb = vis.reshape(nb, 1, BQ)
    nt = jnp.maximum((jnp.max(vb, axis=(1, 2)) + TG - 1) // TG, 1).astype(I32)
    qt = (
        qi.reshape(nb, BQ, C.NIDX, C.DIDX)
        .transpose(0, 3, 2, 1)
        .reshape(nb, C.DIDX, C.NIDX * BQ)
    )
    out, bits = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nb,),
            in_specs=[
                pl.BlockSpec((1, C.DIDX, C.NIDX * BQ), lambda i, nt: (i, 0, 0)),
                pl.BlockSpec((1, 1, BQ), lambda i, nt: (i, 0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=[
                pl.BlockSpec((1, BQ, _K), lambda i, nt: (i, 0, 0)),
                pl.BlockSpec((1, 4, g // _CH, BQ), lambda i, nt: (i, 0, 0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((g, BQ), F32),
                pltpu.VMEM((_K, BQ), I32),
                pltpu.VMEM((2, TG, C.DIDX), BF16),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.VMEM((g // _CH, BQ), I32),
                pltpu.VMEM((g // _CH, BQ), I32),
                pltpu.VMEM((_K, BQ), I32),
                pltpu.SMEM((_K // _SG,), I32),
                pltpu.SMEM((_K // _SG,), I32),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((nb, BQ, _K), I32),
            jax.ShapeDtypeStruct((nb, 4, g // _CH, BQ), I32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=60 * 1024 * 1024
        ),
        interpret=_interpret(),
    )(nt, qt, vb, kc)
    groups = out.reshape(tq, _K)
    ok = jnp.arange(_K, dtype=I32)[None, :] < jnp.minimum(vis, _K)[:, None]
    bits = bits.transpose(0, 2, 1, 3).reshape(nb, g // 32, BQ)
    return groups, ok, bits


def reference_select(
    qi: jax.Array, pos: jax.Array, kc: jax.Array, n_valid: jax.Array | int
) -> tuple[jax.Array, jax.Array]:
    """lax.top_k on the same scores (head sum in the kernel's order), sorted by group
    index."""
    vis = jnp.minimum((pos.astype(I32) + 1) // C.COMPRESS, jnp.asarray(n_valid, I32))
    s = jnp.einsum("thd,gd->thg", qi, kc, preferred_element_type=F32)
    sc = jnp.maximum(s[:, 0], 0.0)
    for h in range(1, C.NIDX):
        sc = sc + jnp.maximum(s[:, h], 0.0)
    key = jnp.where(
        jnp.arange(kc.shape[0], dtype=I32)[None, :] < vis[:, None], _key(sc), -1
    )
    k = jnp.minimum(vis, _K)
    _, idx = lax.top_k(key, _K)
    ok = jnp.arange(_K, dtype=I32)[None, :] < k[:, None]
    big = jnp.int32(kc.shape[0])
    groups = jnp.sort(jnp.where(ok, idx, big), axis=1)
    return jnp.where(ok, groups, 0), ok
