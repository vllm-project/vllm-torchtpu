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

from ...ops import BF16, F32, I32
from .context import MoEEmit
from .params import DEDUP_BIG

NT = (((1,), (1,)), ((), ()))
TOPK_NL = 16
# `place_copies_rows`: a pick packs `expert | slot << SLOT_BIT | first << FIRST_BIT`
# (expert ids < 512, slots < 128).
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


def dedup_rows_vec(ids: Any, B: int, TOPK: int, base: Any, ER: int) -> Any:
    """Vectorized `dedup_local` (EP, no redundant copies): `[8, 128]` int32 rows.

    `ids[b, k]` (`b < B`, `k < TOPK`) is row `b`'s k-th expert. Row 0 lane `r`
    is the `r`-th distinct local expert (`base <= e < base + ER`) in the
    first-appearance order of the scalar loop (`b` major, `k` minor); row 1
    holds the count `n_hit`. Lanes `r >= n_hit` are 0 (never read).
    Each local slot's first pick position `b * TOPK + k` is unique per expert,
    so its rank among the hit slots is its place in the hit list. Positions,
    counts and expert ids stay below 2**24, so the f32 reductions are exact.
    """
    mr = ids.shape[0]
    row = lax.broadcasted_iota(I32, (mr, 128), 0)
    tgt = lax.broadcasted_iota(I32, (mr, 128), 1) + base
    big = jnp.int32(DEDUP_BIG)
    first_k = jnp.full((mr, 128), big, I32)
    for k in reversed(range(TOPK)):
        first_k = jnp.where(ids[:, k : k + 1] == tgt, k, first_k)
    pos = jnp.where(
        jnp.logical_and(first_k < big, row < B), row * TOPK + first_k, big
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
    n_hit = jnp.sum(
        jnp.where(fp < float(DEDUP_BIG), 1.0, 0.0), axis=1, keepdims=True
    )
    r8 = lax.broadcasted_iota(I32, (8, 128), 0)
    out = jnp.where(r8 == 0, elist, jnp.where(r8 == 1, n_hit, 0.0))
    return out.astype(I32)


def _counts_nt(a: Any, b: Any) -> Any:
    """`a [M, K] . b [N, K]^T` on the MXU in BF16 with F32 accumulation (exact for the
    0 / 1 masks and small integer tables used here)."""
    return lax.dot_general(
        a.astype(BF16), b.astype(BF16), NT, preferred_element_type=F32
    )


def place_copies_rows(
    ids: Any,
    sel: Any,
    cpi: Any,
    me: Any,
    *,
    B: int,
    R: int,
    ER: int,
    EXTRA: int,
    TOPK: int,
    roll: Any = pltpu.roll,
) -> Any:
    """Per-step placement of the redundant expert copies, marked into the picks.

    `ids` `[MR, 128]` int32 (row `b`'s top-k experts in lanes `k < TOPK`), `sel`
    `[MR, E]` (the selected experts of each row), `cpi` `[1, E]` int32 `ecopy` codes
    (`1 + r1 * EXTRA + k`: expert's copy in slot `ER + k` of rank `r1`; 0: no copy).

    A hit expert (selected by a live row, `b < B`) is streamed by its owner
    `r0 = e // ER` unless it moves to its copy rank `r1`. Round `s = (r1 - r0) % R`,
    `s = 1 .. R - 1`, moves from every owner `o` to rank `o + s` the
    `floor((load[o] - load[o + s]) / 2)` (at least 0, at most the owner's hit copies of
    that round) hit copies of round `s` with the smallest `k // (R - 1)`, all owners at
    once, with the loads (hit experts per rank) the previous rounds left. Every rank
    computes the same placement from the same routing, so each hit expert is streamed
    by exactly one rank.

    Returns `ids` with `slot << SLOT_BIT | 1 << FIRST_BIT` on the first live
    appearance (row-major pick order) of each expert this rank streams, `slot` being
    its weight slot on this rank (own: `e - me * ER`, copy: `ER + k`). `roll`:
    `pltpu.roll` in the kernel, `jnp.roll` for host reference runs.
    """
    MR, E = sel.shape
    assert E % 128 == 0 and E <= 512 and ER + EXTRA <= 128, (E, ER, EXTRA)
    assert 1 < R <= 8 and 128 % R == 0 and EXTRA >= 1, (R, EXTRA)
    NQ = -(-EXTRA // (R - 1))  # copies of one (owner, round) pair
    lane_e = lax.broadcasted_iota(I32, (1, E), 1)
    r0 = lane_e // ER
    row = lax.broadcasted_iota(I32, (MR, E), 0)
    live = jnp.logical_and(sel, row < B)
    hit = jnp.max(jnp.where(live, 1, 0), axis=0, keepdims=True)  # [1, E]
    c0 = jnp.maximum(cpi - 1, 0)
    r1 = c0 // EXTRA
    kk = c0 - r1 * EXTRA
    cand = hit * jnp.where(cpi > 0, 1, 0)
    s_e = jnp.where(cand > 0, (r1 - r0 + R) % R, 0)  # 1 .. R - 1 on candidates
    q_e = kk // (R - 1)
    # Count rows: 0 = hit experts, s = hit copies of round s, 8 (1 + q) + s = hit
    # copies of round s with k // (R - 1) == q. Lanes: owner `lane % R`.
    CR = 8 * (1 + NQ)
    rc = lax.broadcasted_iota(I32, (CR, E), 0)
    lhs = jnp.where(
        rc == 0,
        hit,
        jnp.where(
            rc < 8,
            jnp.where(s_e == rc, cand, 0),
            jnp.where(s_e + 8 * (1 + q_e) == rc, cand, 0),
        ),
    ).astype(F32)
    own_p = (
        lax.broadcasted_iota(I32, (128, E), 1) // ER
        == lax.broadcasted_iota(I32, (128, E), 0) % R
    )
    cnt = _counts_nt(lhs, jnp.where(own_p, 1.0, 0.0))  # [CR, 128]
    load = cnt[0:1]
    r8 = lax.broadcasted_iota(I32, (8, 128), 0)
    moved = jnp.zeros((8, 128), F32)  # row s: moves of round s
    for s in range(1, R):
        part = roll(load, 128 - s, 1)  # load of owner + s
        mv = jnp.floor((load - part) * 0.5)
        mv = jnp.minimum(jnp.maximum(mv, 0.0), cnt[s : s + 1])
        load = load - mv + roll(mv, s, 1)
        moved = jnp.where(r8 == s, mv, moved)
    # Rows 8 (1 + q) + s: hit copies of round s with a smaller k // (R - 1) than q.
    blocks, acc = [moved], jnp.zeros((8, 128), F32)
    for q in range(NQ):
        blocks.append(acc)
        acc = acc + cnt[8 * (1 + q) : 8 * (2 + q)]
    table = jnp.concatenate(blocks, axis=0)  # [CR, 128]
    # Per expert lane: its owner's entry of every table row.
    own_1 = (
        lax.broadcasted_iota(I32, (E, 128), 0) // ER
        == lax.broadcasted_iota(I32, (E, 128), 1)
    )
    per_e = _counts_nt(table, jnp.where(own_1, 1.0, 0.0))  # [CR, E]
    mv_e = jnp.sum(jnp.where(rc == s_e, per_e, 0.0), axis=0, keepdims=True)
    rk_e = jnp.sum(
        jnp.where(rc == s_e + 8 * (1 + q_e), per_e, 0.0), axis=0, keepdims=True
    )
    move = jnp.logical_and(cand > 0, rk_e < mv_e)
    dest = jnp.where(move, r1, r0)
    slot = jnp.where(move, ER + kk, lane_e - r0 * ER)
    mine = jnp.logical_and(hit > 0, dest == me)
    top = jnp.min(jnp.where(live, row, MR), axis=0, keepdims=True)
    first = jnp.logical_and(jnp.logical_and(live, row == top), mine)
    val = jnp.where(first, 1 + slot, 0)  # [MR, E]
    lane128 = lax.broadcasted_iota(I32, (MR, 128), 1)
    lane_e8 = lax.broadcasted_iota(I32, (MR, E), 1)
    flags = jnp.zeros((MR, 128), I32)
    slots = jnp.zeros((MR, 128), I32)
    for k in range(TOPK):
        v_k = jnp.max(
            jnp.where(lane_e8 == ids[:, k : k + 1], val, 0), axis=1, keepdims=True
        )
        flags = jnp.where(lane128 == k, jnp.minimum(v_k, 1), flags)
        slots = jnp.where(lane128 == k, jnp.maximum(v_k - 1, 0), slots)
    return ids | jnp.left_shift(slots, SLOT_BIT) | jnp.left_shift(flags, FIRST_BIT)


def route_topk(
    m: MoEEmit, choice: Any, p8: Any, VEC: bool, slot_ec: Any, NCP: int, MROW: int
) -> None:
    """Pick each row's top-k experts; write `hitv` (ids or VEC meta) and `wn`."""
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
        scr["hitv"][...] = place_copies_rows(
            ids, sel, ctx.sm(slot_ec, "ecopy").astype(I32), m.me,
            B=B, R=R, ER=ER, EXTRA=mp.EXTRA, TOPK=TOPK,
        )
    elif mp.dedup_vec:
        scr["hitv"][0:8, :] = dedup_rows_vec(ids, B, TOPK, m.me * ER, ER)
    else:
        scr["hitv"][...] = ids
    wsel = jnp.where(sel, p8, 0.0)
    scr["wn"][...] = jnp.where(
        row8 < B, wsel / jnp.sum(wsel, axis=-1, keepdims=True), 0.0
    )
