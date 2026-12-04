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
"""HIX-KERN K3 RC-VEC (`VLLM_TPU_MK_KERN_ROUTE_VEC=1`, default off).

Builds the MoE hit list from an order-preserving vector pass on `hitv` before
copying rows 0..7 to SMEM (`hits`), matching `dedup_local`'s exact expert
first-appearance order without walking all `B * TOPK` picks on the scalar unit.
"""

from __future__ import annotations

import os
from typing import Any

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ...ops import I32
from .context import MoEEmit

KERN_ROUTE_VEC_ENV = "VLLM_TPU_MK_KERN_ROUTE_VEC"
BIG = 1 << 12  # > every pick index (B * TOPK <= 64 * 10 at the buckets this runs at)
# (B, MR, ER, TOPK) per traced flag-on route (tests / engagement).
KERN_ROUTE_TRACES: list[tuple[int, int, int, int]] = []


def route_vec_enabled() -> bool:
    """Reader for `VLLM_TPU_MK_KERN_ROUTE_VEC` (default off; strict bool)."""
    value = os.environ.get(KERN_ROUTE_VEC_ENV, "").strip().lower()
    if value in ("", "0", "false"):
        return False
    if value in ("1", "true"):
        return True
    raise ValueError(
        f"{KERN_ROUTE_VEC_ENV}={value!r}: must be unset, 0/false, or 1/true"
    )


def kern_route_vec(m: MoEEmit) -> bool:
    """True when `VLLM_TPU_MK_KERN_ROUTE_VEC=1` is active for this MoE emit."""
    if not route_vec_enabled():
        return False
    mp = m.mp
    if (
        mp.ECOPY
        or mp.route_vec
        or mp.dedup_vec
        or getattr(mp, "PG", False)
        or mp.moe_tp
        or mp.ER > 128
        or m.ex.B * mp.TOPK >= BIG
        or m.ex.MR < 8
    ):
        raise ValueError(
            f"{KERN_ROUTE_VEC_ENV}=1 needs EP routing without ECOPY / route_vec / "
            "dedup_vec / PREGATE, ER <= 128, MR >= 8 "
            f"(ECOPY={mp.ECOPY} route_vec={mp.route_vec} dedup_vec={mp.dedup_vec} "
            f"PG={getattr(mp, 'PG', False)} moe_tp={mp.moe_tp} ER={mp.ER} "
            f"B={m.ex.B} MR={m.ex.MR})"
        )
    return True


def _row_on(m: MoEEmit, b: Any) -> Any:
    """Whether row `b` adds routed experts to the hit list."""
    if getattr(m.ex, "live_rows", 0) and "live_rows" in m.ctx.extra:
        return m.ctx.extra["live_rows"][b] != 0
    return m.ctx.extra["moe_rows"][b] != 0


def vec_list(
    ids: Any, live: Any, me: Any, ER: int, TOPK: int
) -> tuple[Any, Any]:
    """Build `(elist [1, 128] int32, n_hit [1, 128] int32 broadcast)` on VPU.

    `ids` is `[MR, 128]` int32 (lanes `< TOPK` valid) and `live` is `[MR, 128]`
    int32, lane-dense (`row b live <=> live[b, :] != 0`). Uses full-tile int32
    compares (K3-MOSAIC fix) rather than `[MR, 1]` bool broadcasts.
    """
    MR = ids.shape[0]
    row = lax.broadcasted_iota(I32, (MR, 128), 0)
    lane = lax.broadcasted_iota(I32, (MR, 128), 1)
    loc = ids - me * ER
    ok = jnp.logical_and(
        jnp.logical_and(live != 0, lane < TOPK),
        jnp.logical_and(loc >= 0, loc < ER),
    )
    key = jnp.where(ok, row * TOPK + lane, BIG)
    acc = jnp.full((MR, 128), BIG, I32)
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
        n_rows = (
            jnp.clip(m.ctx.extra["moe_valid_rows"][0], 0, B) if mp.skip_pad else B
        )
        live = jnp.where(r2 < n_rows, 1, 0).astype(I32)
        has_live = bool(getattr(ex, "live_rows", 0) and "live_rows" in m.ctx.extra)
        if has_live or m.dbg.row_mask:
            for b in range(B):
                on_b = jnp.where(row_on(m, b), 1, 0).astype(I32)
                live = jnp.where(r2 == b, live * on_b, live)
        el, n = vec_list(scr["hitv"][...], live, me, ER, TOPK)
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
