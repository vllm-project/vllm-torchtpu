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
"""Vectorized EP hit-list construction (`MoETunables.kern_route_vec`, default off).

Builds the MoE hit list from an order-preserving vector pass on `hitv` before
copying rows 0..7 to SMEM (`hits`), matching `dedup_local`'s exact expert
first-appearance order without walking all `B * TOPK` picks on the scalar unit.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ...live_rows import live_on, log_moe_live, row_live
from ...ops import I32
from .context import MoEEmit
from .params import KERN_ROUTE_BIG as BIG

# (B, MR, ER, TOPK) per traced flag-on route (tests / engagement).
KERN_ROUTE_TRACES: list[tuple[int, int, int, int]] = []


def kern_route_vec(m: MoEEmit) -> bool:
    """True when `MoETunables.kern_route_vec` is active for this MoE emit."""
    return m.mp.kern_route_vec


def _row_on(m: MoEEmit, b: Any) -> Any:
    """Whether row `b` adds routed experts to the hit list."""
    if live_on(m.ctx):
        log_moe_live(m.ex)
        return row_live(m.ctx, b)
    return m.ctx.extra["moe_rows"][b] != 0


def vec_list(
    ids: Any,
    live: Any,
    me: Any,
    ER: int,
    TOPK: int,
    valid: Any | None = None,
) -> tuple[Any, Any]:
    """Build `(elist [1, 128] int32, n_hit [1, 128] int32 broadcast)` on VPU.

    `ids` is `[MR, 128]` int32 (lanes `< TOPK` valid) and `live` is `[MR, 128]`
    int32, lane-dense (`row b live <=> live[b, :] != 0`). When `valid` (`[MR, 128]`
    int32) is given, `valid != 0` rows determine each expert's first-appearance
    order while `live != 0` decides whether the expert is kept in `elist`
    (preserving `dedup_local`'s all-rows ordering under `live_rows`/`row_mask`).
    Uses full-tile int32 compares for Mosaic TPU lowering rather than `[MR, 1]`
    bool broadcasts.
    """
    MR = ids.shape[0]
    row = lax.broadcasted_iota(I32, (MR, 128), 0)
    lane = lax.broadcasted_iota(I32, (MR, 128), 1)
    loc = ids - me * ER
    order_rows = live if valid is None else valid
    ok = jnp.logical_and(
        jnp.logical_and(order_rows != 0, lane < TOPK),
        jnp.logical_and(loc >= 0, loc < ER),
    )
    key = jnp.where(ok, row * TOPK + lane, BIG)
    acc = jnp.full((MR, 128), BIG, I32)
    if valid is not None:
        ok_live = jnp.logical_and(ok, live != 0)
        live_i = jnp.where(ok_live, 1, 0).astype(I32)
        acc_live = jnp.zeros((MR, 128), I32)
        for k in range(TOPK):
            lk = jnp.sum(jnp.where(lane == k, loc, 0), axis=1, keepdims=True)
            kk = jnp.sum(jnp.where(lane == k, key, 0), axis=1, keepdims=True)
            lv = jnp.sum(jnp.where(lane == k, live_i, 0), axis=1, keepdims=True)
            m_k = lane == lk
            acc = jnp.minimum(acc, jnp.where(m_k, kk, BIG))
            acc_live = jnp.maximum(acc_live, jnp.where(m_k, lv, 0))
        first_pick = jnp.min(acc, axis=0, keepdims=True)
        has_live = jnp.max(acc_live, axis=0, keepdims=True) > 0
        first_pick = jnp.where(has_live, first_pick, BIG)
    else:
        for k in range(TOPK):
            lk = jnp.sum(jnp.where(lane == k, loc, 0), axis=1, keepdims=True)
            kk = jnp.sum(jnp.where(lane == k, key, 0), axis=1, keepdims=True)
            acc = jnp.minimum(acc, jnp.where(lane == lk, kk, BIG))
        first_pick = jnp.min(acc, axis=0, keepdims=True)
    a = jnp.broadcast_to(first_pick, (128, 128))
    at = jnp.transpose(a)
    rank = jnp.sum(
        jnp.where(jnp.logical_and(a < BIG, a < at), 1, 0), axis=1, keepdims=True
    )
    rr = lax.broadcasted_iota(I32, (128, 128), 1)
    gid = lax.broadcasted_iota(I32, (128, 128), 0) + me * ER
    el = jnp.sum(
        jnp.where(jnp.logical_and(at < BIG, rank == rr), gid, 0),
        axis=0,
        keepdims=True,
    )
    n = jnp.sum(jnp.where(first_pick < BIG, 1, 0), axis=1, keepdims=True)
    return el.astype(I32), jnp.broadcast_to(n, (1, 128)).astype(I32)


def kern_route_list(m: MoEEmit, row_on: Any = _row_on) -> Any:
    """Flag-on replacement of `route_dma` + `dedup_local`; returns `n_hit`."""
    ex, mp, scr, sc, me = m.ex, m.mp, m.scr, m.sc, m.me
    B, MR, ER, TOPK = ex.B, ex.MR, mp.ER, mp.TOPK
    KERN_ROUTE_TRACES.append((B, MR, ER, TOPK))
    with sc("route_dedup", 3):
        r2 = lax.broadcasted_iota(I32, (MR, 128), 0)
        n_rows = jnp.clip(m.ctx.extra["moe_valid_rows"][0], 0, B) if mp.skip_pad else B
        in_batch = jnp.where(r2 < n_rows, 1, 0).astype(I32)
        if live_on(m.ctx) or m.dbg.row_mask:
            live = in_batch
            for b in range(B):
                on_b = jnp.where(row_on(m, b), 1, 0).astype(I32)
                live = jnp.where(r2 == b, live * on_b, live)
            el, n = vec_list(scr["hitv"][...], live, me, ER, TOPK, valid=in_batch)
        else:
            el, n = vec_list(scr["hitv"][...], in_batch, me, ER, TOPK)
        scr["hitv"][0:1, :] = el
        scr["hitv"][1:2, :] = n
    with sc("route_dma", 3):
        cp = pltpu.make_async_copy(
            scr["hitv"].at[pl.ds(0, 8)],
            scr["hits"].at[pl.ds(0, 8)],
            scr["misc_sem"],
        )
        cp.start()
        cp.wait()
    n_hit = scr["hits"][1, 0]

    def mv(k: Any, c: Any) -> Any:
        scr["elist"][k] = scr["hits"][0, k]
        return c

    lax.fori_loop(0, n_hit, mv, 0)
    return n_hit
