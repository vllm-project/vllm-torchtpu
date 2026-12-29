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
# pyrefly: ignore-errors
"""MoE router top-k: packed-key / Batcher lane top-k and the routing tables."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax
from jax.experimental.pallas import tpu as pltpu

from ...ops import BF16, F32, I32
from .context import MoEEmit

NT = (((1,), (1,)), ((), ()))
TOPK_NL = 16
# `mark_first`: a pick's id carries this bit when it is the first appearance of an expert
# the rank routes to (ids are < 512).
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


def mark_first(m: MoEEmit, ids: Any, sel: Any) -> Any:
    """`ids` `[MR, 128]` (row `b`'s picks in lanes `k < TOPK`) with `FIRST_BIT` set on each
    pick that is the first appearance, in the row-major pick order of `dedup_local`, of an
    expert this rank owns (EP; any expert under MoE TP). A row's picks are distinct (`sel`
    marks exactly them), so a pick is first iff no earlier live row selects its expert.
    (Distinct picks need TOPK finite router scores per row, which real routing has.)"""
    ex, mp = m.ex, m.mp
    row = lax.broadcasted_iota(I32, sel.shape, 0)
    live = sel & (row < ex.B)
    first = live & (row == jnp.min(jnp.where(live, row, ex.MR), axis=0, keepdims=True))
    if not mp.moe_tp:
        first = first & (m.lane_e8 // mp.ER == m.me)
    flags = jnp.zeros(ids.shape, I32)
    for k in range(mp.TOPK):
        hit = jnp.max(
            jnp.where(first & (m.lane_e8 == ids[:, k : k + 1]), 1, 0),
            axis=1,
            keepdims=True,
        )
        flags = jnp.where(m.lane128 == k, hit, flags)
    return ids | jnp.left_shift(flags, FIRST_BIT)


# `place_copies`: a marked pick packs `expert | slot << SLOT_BIT | first << FIRST_BIT`.
SLOT_BIT = 9


def place_copies(m: MoEEmit, ids: Any, sel: Any, cpi: Any) -> Any:
    """`ids` `[MR, 128]` marked like `mark_first`, for the experts this rank streams
    once the redundant copies are placed, each pick also carrying its slot (`SLOT_BIT`).

    `cpi` `[1, E]`: the `ecopy` codes (`1 + r1 * EXTRA + k` for an expert with a copy
    in slot `ER + k` of rank `r1`, else 0). A hit expert with a copy can move from its
    owner `r0` to `r1` in round `s = (r1 - r0) % R`, `s = 1 .. R - 1`: each round moves,
    per owner, `floor((load - load of rank owner + s) / 2)` of its hit copies of that
    round, with the loads the previous rounds left. Per-owner values sit on sublanes
    (row `i`: owner `i % R`), so a sublane roll pairs each owner with its round's
    partner. Every rank computes the same placement."""
    ex, mp = m.ex, m.mp
    B, R = ex.B, ex.R
    E, ER, EXTRA = mp.E, mp.ER, mp.EXTRA
    # [1, E] masks stay int32 0 / 1 (Mosaic has no layout for i1 selects of one row).
    lane_e = lax.broadcasted_iota(I32, (1, E), 1)
    r0 = lane_e // ER
    row = lax.broadcasted_iota(I32, sel.shape, 0)
    live = sel & (row < B)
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
    first: bool = False,
) -> None:
    """Pick each row's top-k experts; write `hitv` (ids or VEC meta; `first`: ids marked by
    `mark_first`) and `wn`."""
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
    if VEC:
        hitf = jnp.max(
            jnp.where(jnp.logical_and(sel, row8 < B), 1, 0).astype(I32),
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
    elif mp.copy_rounds:
        scr["hitv"][...] = place_copies(
            m, ids, sel, ctx.sm(slot_ec, "ecopy").astype(I32)
        )
    else:
        scr["hitv"][...] = mark_first(m, ids, sel) if first else ids
    wsel = jnp.where(sel, p8, 0.0)
    scr["wn"][...] = jnp.where(
        row8 < B, wsel / jnp.sum(wsel, axis=-1, keepdims=True), 0.0
    )
