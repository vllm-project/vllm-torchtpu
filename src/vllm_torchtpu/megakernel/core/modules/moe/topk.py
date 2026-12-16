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
"""MoE router top-k: packed-key / Batcher lane top-k and the routing tables."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax
from jax.experimental.pallas import tpu as pltpu

from ...live_rows import live_on, log_moe_live, row_live
from ...ops import BF16, F32, I32
from .context import MoEEmit
from .params import DEDUP_BIG

NT = (((1,), (1,)), ((), ()))
TOPK_NL = 16
# `place_copies` (`MoETunables.copy_rounds`): a marked pick packs
# `expert | slot << SLOT_BIT | first << FIRST_BIT` (expert < 512, slot < 128).
SLOT_BIT = 9
FIRST_BIT = 16


def _batcher_net(n: int) -> list[tuple[int, int]]:
    """Batcher odd-even mergesort comparators `(i, j)` (`i < j`, `i` takes max)."""
    out: list[tuple[int, int]] = []
    p = 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        out.append((i + j, i + j + k))
            k //= 2
        p *= 2
    return out


def topk_rows_on_lanes(
    key, topk: int, em: int, need_ids: bool = True, nl: int = TOPK_NL
):
    """Exact top-k of distinct f32 keys `[MR, E]` (`MR <= 128`)."""
    mr, e = key.shape
    kp = (
        key
        if mr == 128
        else jnp.concatenate([key, jnp.zeros((128 - mr, e), F32)], axis=0)
    )
    kt = kp.T  # [E, 128]
    sl = 128 // nl
    lev = [
        jnp.concatenate(
            [kt[bk * 128 + i * sl : bk * 128 + (i + 1) * sl] for bk in range(e // 128)],
            axis=0,
        )
        for i in range(nl)
    ]
    for i, j in _batcher_net(nl):
        lev[i], lev[j] = jnp.maximum(lev[i], lev[j]), jnp.minimum(lev[i], lev[j])
    ks = []
    for k in range(topk):
        m = jnp.max(lev[0], axis=0, keepdims=True)
        ks.append(m)
        nup = min(nl, topk - 1 - k)
        if nup == 0:
            break
        hit = lev[0] == m
        for j in range(nup):
            lev[j] = jnp.where(hit, lev[j + 1] if j + 1 < nl else -1.0, lev[j])
    thr = jnp.broadcast_to(ks[topk - 1], (128, 128)).T[0:mr, :]
    sel = key >= jnp.concatenate([thr] * (e // 128), axis=1)
    ids = None
    if need_ids:
        rows = jnp.concatenate(ks + [jnp.zeros((128 - topk, 128), F32)], axis=0)
        kk = rows.T[0:mr, :]
        lane = lax.broadcasted_iota(I32, (mr, 128), 1)
        ids = jnp.where(lane < topk, em - (lax.bitcast_convert_type(kk, I32) & em), 0)
    return ids, sel


def dedup_rows_vec(
    ids: Any, B: Any, TOPK: int, base: Any, ER: int, row_mask: Any = None
) -> Any:
    """Vectorized `dedup_local` (EP, no redundant copies): `[8, 128]` int32 rows.

    `ids[b, k]` (`b < B`, `k < TOPK`) is row `b`'s k-th expert. Row 0 lane `r`
    is the `r`-th distinct local expert (`base <= e < base + ER`) in the
    first-appearance order of the scalar loop (`b` major, `k` minor); row 1
    holds the count `n_hit`. Lanes `r >= n_hit` are 0 (never read).
    """
    mr = ids.shape[0]
    row = lax.broadcasted_iota(I32, (mr, 128), 0)
    tgt = lax.broadcasted_iota(I32, (mr, 128), 1) + base
    big = jnp.int32(DEDUP_BIG)
    first_k = jnp.full((mr, 128), big, I32)
    for k in reversed(range(TOPK)):
        first_k = jnp.where(ids[:, k : k + 1] == tgt, k, first_k)
    valid_row = (
        row < B
        if row_mask is None
        else jnp.logical_and(row < B, row_mask != 0)
    )
    pos = jnp.where(
        jnp.logical_and(first_k < big, valid_row), row * TOPK + first_k, big
    ).astype(F32)
    fp = jnp.min(pos, axis=0, keepdims=True)  # [1, 128] first pick per slot
    lane1 = lax.broadcasted_iota(I32, (1, 128), 1)
    fp = jnp.where(lane1 < ER, fp, float(DEDUP_BIG))
    f_t = jnp.broadcast_to(fp, (128, 128))  # [s, t] = fp[t]
    f_s = f_t.T  # [s, t] = fp[s]
    hit_s = f_s[:, 0:1] < float(DEDUP_BIG)
    rank_s = jnp.sum(jnp.where(f_t < f_s, 1.0, 0.0), axis=1, keepdims=True)
    sub = lax.broadcasted_iota(I32, (128, 128), 0)
    lane = lax.broadcasted_iota(I32, (128, 128), 1)
    elist = jnp.sum(
        jnp.where(
            jnp.logical_and(hit_s, rank_s == lane.astype(F32)),
            (sub + base).astype(F32),
            0.0,
        ),
        axis=0,
        keepdims=True,
    )
    n_hit = jnp.sum(jnp.where(fp < float(DEDUP_BIG), 1.0, 0.0), axis=1, keepdims=True)
    r8 = lax.broadcasted_iota(I32, (8, 128), 0)
    out = jnp.where(r8 == 0, elist, jnp.where(r8 == 1, n_hit, 0.0))
    return out.astype(I32)


def place_copies(m: MoEEmit, ids: Any, sel: Any, cpi: Any, n_valid: Any) -> Any:
    """`ids` `[MR, 128]` (row `b`'s picks in lanes `k < TOPK`), each pick marked with
    `FIRST_BIT` when it is the first live appearance of an expert this rank streams
    once the redundant copies are placed, and carrying that expert's slot
    (`SLOT_BIT`): the scalar walk (`dedup.dedup_slots`) then needs no Po2C passes.

    `cpi` `[1, E]`: the `ecopy` codes (`1 + r1 * EXTRA + k` for an expert with a copy
    in slot `ER + k` of rank `r1`, else 0). A hit expert with a copy can move from its
    owner `r0` to `r1` in round `s = (r1 - r0) % R`, `s = 1 .. R - 1`: each round moves,
    per owner, `floor((load - load of rank owner + s) / 2)` of its hit copies of that
    round, with the loads the previous rounds left. Per-owner values sit on sublanes
    (row `i`: owner `i % R`), so a sublane roll pairs each owner with its round's
    partner. Every rank computes the same placement. Rows `>= n_valid` are not live."""
    ex, mp = m.ex, m.mp
    R = ex.R
    E, ER, EXTRA = mp.E, mp.ER, mp.EXTRA
    # [1, E] masks stay int32 0 / 1 (Mosaic has no layout for i1 selects of one row).
    lane_e = lax.broadcasted_iota(I32, (1, E), 1)
    r0 = lane_e // ER
    row = lax.broadcasted_iota(I32, sel.shape, 0)
    live = sel & (row < n_valid)
    hit = jnp.max(jnp.where(live, 1, 0), axis=0, keepdims=True)
    c0 = jnp.maximum(cpi - 1, 0)
    r1 = c0 // EXTRA
    kk = c0 - r1 * EXTRA
    cand = hit * jnp.where(cpi > 0, 1, 0)
    shift = cand * ((r1 - r0 + R) % R)
    # Per owner `o`, a column `[8, 1]`: row 0 its hits, row s its hit copies of round s.
    row8 = lax.broadcasted_iota(I32, (8, E), 0)
    lhs = jnp.where(row8 == 0, hit, jnp.where(row8 == shift, cand, 0)).astype(F32)
    cols = [
        jnp.sum(jnp.where(r0 == o, lhs, 0.0), axis=1, keepdims=True) for o in range(R)
    ]
    # cnt[s] `[8, 128]`: row i holds owner i % R's row-s count on every lane.
    sub_r = lax.broadcasted_iota(I32, (8, 128), 0) % R
    cnt = [jnp.zeros((8, 128), F32) for _ in range(R)]
    for o, col in enumerate(cols):
        for s_ in range(R):
            cnt[s_] = jnp.where(sub_r == o, col[s_ : s_ + 1, :], cnt[s_])
    load = cnt[0]
    moved = {}
    for s_ in range(1, R):
        part = pltpu.roll(load, 8 - s_, 0)  # load of rank o + s at row o
        mv = jnp.floor((load - part) * 0.5)
        mv = jnp.minimum(jnp.maximum(mv, 0.0), cnt[s_])
        load = load - mv + pltpu.roll(mv, s_, 0)
        moved[s_] = mv
    # Per expert (lanes): its owner's moves and hit copies in the expert's round.
    row_col = lax.broadcasted_iota(I32, (8, 1), 0)
    mv_o = jnp.zeros((8, E), F32)
    n_o = jnp.zeros((8, E), F32)
    for o, col in enumerate(cols):
        mv_col = jnp.zeros((8, 1), F32)
        for s_, mv in moved.items():
            mv_col = jnp.where(row_col == s_, mv[o : o + 1, 0:1], mv_col)
        mv_o = jnp.where(r0 == o, mv_col, mv_o)
        n_o = jnp.where(r0 == o, col, n_o)
    at_s = row8 == shift
    mv_e = jnp.sum(jnp.where(at_s, mv_o, 0.0), axis=0, keepdims=True).astype(I32)
    n_e = jnp.sum(jnp.where(at_s, n_o, 0.0), axis=0, keepdims=True).astype(I32)
    # A round's copies are the owner's experts in one rank's copy slots, in the order
    # `k // (R - 1)`; with fewer than all of them hit, the hit ones move first.
    per_pair = -(-EXTRA // (R - 1))
    rank_est = jnp.maximum(kk // (R - 1) - (per_pair - n_e), 0)
    move = cand * jnp.where(rank_est < mv_e, 1, 0)
    on_me = move * jnp.where(r1 == m.me, 1, 0) + (1 - move) * jnp.where(
        r0 == m.me, 1, 0
    )
    slot = move * (ER + kk) + (1 - move) * (lane_e - r0 * ER)
    # 1 + slot on the first live appearance of an expert this rank streams, else 0.
    top = jnp.min(jnp.where(live, row, ex.MR), axis=0, keepdims=True)
    val = jnp.where(live & (row == top), 1, 0) * (hit * on_me) * (1 + slot)
    flags = jnp.zeros(ids.shape, I32)
    slots = jnp.zeros(ids.shape, I32)
    for k in range(mp.TOPK):
        pick_k = m.lane_e8 == ids[:, k : k + 1]
        v_k = jnp.max(jnp.where(pick_k, val, 0), axis=1, keepdims=True)
        flags = jnp.where(m.lane128 == k, jnp.minimum(v_k, 1), flags)
        slots = jnp.where(m.lane128 == k, jnp.maximum(v_k - 1, 0), slots)
    return ids | jnp.left_shift(slots, SLOT_BIT) | jnp.left_shift(flags, FIRST_BIT)


def route_topk(
    m: MoEEmit,
    choice: Any,
    p8: Any,
    VEC: bool,
    slot_ec: Any,
    NCP: int,
    MROW: int,
) -> None:
    """Pick each row's top-k experts; write `hitv` and normalized weights `wn`."""
    ctx, ex, mp, stream, scr = m.ctx, m.ex, m.mp, m.stream, m.scr
    EM, FLT_MIN, lane128, lane_e8, row8 = m.EM, m.FLT_MIN, m.lane128, m.lane_e8, m.row8
    B, MR, R = ex.B, ex.MR, ex.R
    E, ER, TOPK = mp.E, mp.ER, mp.TOPK
    ids = jnp.zeros((MR, 128), I32)
    if mp.topk_packed:
        kb = lax.bitcast_convert_type(jnp.maximum(choice, FLT_MIN), I32)
        key = lax.bitcast_convert_type((kb & ~EM) | (EM - lane_e8), F32)
        if mp.topk_lanes and E % 128 == 0 and MR <= 128 and TOPK <= 128:
            ids_l, sel = topk_rows_on_lanes(key, TOPK, EM, need_ids=not VEC)
            if not VEC:
                ids = ids_l
        else:
            for k in range(TOPK):
                kmax = jnp.max(key, axis=-1, keepdims=True)
                if not VEC:
                    am_ = EM - (lax.bitcast_convert_type(kmax, I32) & EM)
                    ids = jnp.where(lane128 == k, am_, ids)
                key = jnp.where(key == kmax, -1.0, key)
            sel = key < 0.0
    else:
        sel = jnp.zeros((MR, E), jnp.bool_)
        for k in range(TOPK):
            cmax = jnp.max(choice, axis=-1, keepdims=True)
            am_ = jnp.min(
                jnp.where(choice == cmax, lane_e8, E),
                axis=-1,
                keepdims=True,
            )
            ids = jnp.where(lane128 == k, am_, ids)
            hit = lane_e8 == am_
            sel = jnp.logical_or(sel, hit)
            choice = jnp.where(hit, -jnp.inf, choice)
    n_valid = jnp.clip(ctx.extra["moe_valid_rows"][0], 0, B) if mp.skip_pad else B
    if VEC:
        hitf = jnp.max(
            jnp.where(jnp.logical_and(sel, row8 < n_valid), 1, 0).astype(I32),
            axis=0,
            keepdims=True,
        )
        cpi = ctx.sm(slot_ec, "ecopy").astype(I32)
        fixed = jnp.where(cpi > 0, 0, hitf)
        for j in range(MROW):
            scr["hitv"][j : j + 1, :] = fixed[:, j * 128 : (j + 1) * 128]
        lane_1e = lax.broadcasted_iota(I32, (1, E), 1)
        v1 = (lane_1e + 1) * hitf
        row_a = lax.broadcasted_iota(I32, (16, E), 0)
        a = jnp.where(
            row_a == 0,
            lax.shift_right_logical(v1, 5),
            jnp.where(
                row_a == 1,
                lax.bitwise_and(v1, 31),
                jnp.where(row_a == 2, hitf, 0),
            ),
        )
        a = a.astype(F32).astype(BF16)
        row_b = lax.broadcasted_iota(I32, (128, E), 0)
        lane_b = lax.broadcasted_iota(I32, (128, E), 1)
        rr = row_b - NCP
        in_rank = jnp.logical_and(lane_b >= rr * ER, lane_b < (rr + 1) * ER)
        bm = jnp.where(
            row_b < NCP,
            jnp.where(cpi == row_b + 1, 1.0, 0.0),
            jnp.where(
                rr < R,
                jnp.where(in_rank, 1.0, 0.0),
                jnp.where(rr == R, 1.0, 0.0),
            ),
        )
        bm = bm.astype(BF16)
        res = stream.mm(a, bm, NT)
        lane_r = lax.broadcasted_iota(I32, (1, 128), 1)
        meta = jnp.where(lane_r < NCP, res[0:1] * 32.0 + res[1:2], res[2:3])
        scr["hitv"][MROW : MROW + 1, :] = meta.astype(I32)
    elif mp.copy_rounds:  # redundant copies placed in vector code (`place_copies`)
        scr["hitv"][...] = place_copies(
            m, ids, sel, ctx.sm(slot_ec, "ecopy").astype(I32), n_valid
        )
    elif mp.dedup_vec:
        rmask = None
        if live_on(ctx):
            log_moe_live(ex)
            r2 = lax.broadcasted_iota(I32, (MR, 128), 0)
            rmask = jnp.zeros((MR, 128), I32)
            for b in range(B):
                on_b = jnp.where(row_live(ctx, b), 1, 0).astype(I32)
                rmask = jnp.where(r2 == b, on_b, rmask)
        scr["hitv"][0:8, :] = dedup_rows_vec(
            ids, n_valid, TOPK, m.me * ER, ER, row_mask=rmask
        )
    else:
        scr["hitv"][...] = ids
    wsel = jnp.where(sel, p8, 0.0)
    wn_full = jnp.where(
        row8 < n_valid, wsel / jnp.sum(wsel, axis=-1, keepdims=True), 0.0
    )
    if mp.local_wn:
        blk = lax.shift_right_logical(m.me * ER, 7)
        wn_loc = wn_full[:, 0:128]
        for j in range(1, E // 128):
            wn_loc = jnp.where(
                jnp.broadcast_to(blk == j, (MR, 128)),
                wn_full[:, j * 128 : (j + 1) * 128],
                wn_loc,
            )
        scr["wn"][...] = wn_loc
    else:
        scr["wn"][...] = wn_full
