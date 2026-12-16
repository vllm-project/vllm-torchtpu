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
"""MoE routing: router top-k, dedup into hit lists, first expert-ring fetches."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .context import MoEEmit
from .dedup import dedup_ecopy, dedup_local, dedup_local_vec, dedup_slots, dedup_vec
from .kern_route import (
    kern_route_list,
    kern_route_vec,
    kern_route_vec_vpu,
    row52_async_route_active,
)
from .ring import fetch_e, fetch_loop, fetch_loop_experts
from .rowbucket import rb_tables
from .topk import route_topk


def can_overlap_small_batch_route(m: MoEEmit) -> bool:
    """True when `route_dma` + `route_fetch` can overlap with `moe_shared`."""
    mp = m.mp
    if not (
        mp.small_batch_sparse
        and not mp.RB
        and not mp.ECOPY
        and not m.dbg.forced_routing
    ):
        return False
    if kern_route_vec(m):
        return row52_async_route_active(m.ex)
    return bool(mp.dedup_vec)


def route_start_async(m: MoEEmit, l_idx: Any, p8: Any) -> Any:
    """Run `route_topk` on VPU and launch async `hitv[0:8] -> hits[0:8]` DMA."""
    ex, mp, scr, sc = m.ex, m.mp, m.scr, m.sc
    R = ex.R
    E, EXTRA = mp.E, mp.EXTRA
    slot_ec = l_idx % 2
    NCP = R * EXTRA
    MROW = E // 128
    with sc("route_topk", 3):
        route_topk(m, p8, p8, False, slot_ec, NCP, MROW)
    if kern_route_vec(m):
        kern_route_vec_vpu(m)
    with sc("route_dma_start", 3):
        cp = pltpu.make_async_copy(
            scr["hitv"].at[pl.ds(0, 8)],
            scr["hits"].at[pl.ds(0, 8)],
            scr["misc_sem"],
        )
        cp.start()
    return cp


def route_finish_and_fetch(m: MoEEmit, l_idx: Any, cp: Any) -> Any:
    """Finish `route_dma`, copy `n_hit` hits, and issue first active expert DMAs."""
    mp, scr, sc, skip = m.mp, m.scr, m.sc, m.skip
    NBE, TE = mp.NBE, mp.TE
    with sc("route_dma_wait", 3):
        cp.wait()
    n_hit = dedup_local_vec(m)
    if "experts" in skip:
        n_hit = jnp.int32(0)
    scr["st"][0] = n_hit * TE
    with sc("route_fetch", 3):
        if mp.stack_e:
            for k in range(NBE):

                @pl.when(k < n_hit * TE)
                def _(k=k):
                    fetch_e(m, k, l_idx)
        elif mp.NBE % mp.TE == 0:
            fetch_loop_experts(m, n_hit, l_idx)
        elif mp.unroll and mp.group_rel:
            fetch_loop(m, jnp.minimum(NBE, n_hit * TE), l_idx)
        else:
            lax.fori_loop(
                0,
                jnp.minimum(NBE, n_hit * TE),
                lambda k, _: (fetch_e(m, k, l_idx), 0)[1],
                0,
            )
    return n_hit


def route(m: MoEEmit, l_idx: Any, p8: Any) -> Any:
    """Route layer `l_idx`'s rows; returns this rank's routed-expert count."""
    ctx, ex, mp, scr, sc, sp, skip = m.ctx, m.ex, m.mp, m.scr, m.sc, m.sp, m.skip
    MR, R = ex.MR, ex.R
    E, ECOPY, EXTRA, NBE, TE = mp.E, mp.ECOPY, mp.EXTRA, mp.NBE, mp.TE
    choice = p8
    if m.dbg.forced_routing:
        # `MoEModule.prologue` issues the initial `rbias[0] -> rb[0]` DMA;
        # `wait()` only consumes the destination shape and `rb_sem[rs]`.
        rs = l_idx % 2
        pltpu.make_async_copy(
            ctx.extra["rbias"].at[0], scr["rb"].at[rs], scr["rb_sem"].at[rs]
        ).wait()

        @pl.when(l_idx + 1 < sp.L)
        def _():
            pltpu.make_async_copy(
                ctx.extra["rbias"].at[l_idx + 1],
                scr["rb"].at[1 - rs],
                scr["rb_sem"].at[1 - rs],
            ).start()

        choice = scr["rb"][rs, 0:MR, :]
    # Note on ordering: when `VEC` (`route_vec=True`) is active,
    # `elist`/`wlist` are populated in ascending local slot order
    # (`0..ER-1`) and `cplist` is populated in ascending replica-slot
    # order (`0..NCP-1`). When `VEC` is False (`ecopy_opt` 0 or 1),
    # both lists are populated in token/pick first-appearance order
    # (`b=0..B-1, k=0..TOPK-1`). Because Po2C is greedy and expert
    # partial sums accumulate into `part` in `elist` order, `route_vec`
    # is a distinct routing/Po2C policy (the default `route_vec=False`
    # preserves first-appearance order).
    nb_picks = scr["elist"].shape[0]
    VEC = mp.route_vec
    slot_ec = l_idx % 2
    NCP = R * EXTRA
    MROW = E // 128
    with sc("route_topk", 3):
        route_topk(m, choice, p8, VEC, slot_ec, NCP, MROW)
        if mp.RB:
            rb_tables(m)
    kv = kern_route_vec(m)
    if not kv:
        with sc("route_dma", 3):
            if mp.dedup_vec:  # hit list + count only (`dedup_rows_vec`)
                cp = pltpu.make_async_copy(
                    scr["hitv"].at[pl.ds(0, 8)],
                    scr["hits"].at[pl.ds(0, 8)],
                    scr["misc_sem"],
                )
            else:
                cp = pltpu.make_async_copy(scr["hitv"], scr["hits"], scr["misc_sem"])
            cp.start()
            cp_rb = None
            if mp.RB:
                cp_rb = pltpu.make_async_copy(scr["rbcv"], scr["rbcs"], scr["rbc_sem"])
                cp_rb.start()
            cp.wait()
            if cp_rb is not None:
                cp_rb.wait()
    elif mp.RB:
        with sc("route_dma", 3):
            cp_rb = pltpu.make_async_copy(scr["rbcv"], scr["rbcs"], scr["rbc_sem"])
            cp_rb.start()
            cp_rb.wait()
    # `MoEModule.prologue` / `init_buffers` zeroes `scr["seen"]` before layer 0
    # of every step, so `stamp = l_idx + 1` (`1..L`) is unique per layer.
    stamp = l_idx + 1
    n_tot: Any = jnp.int32(0)
    n_hit: Any = jnp.int32(0)
    n_cp: Any = jnp.int32(0)
    if VEC:
        n_tot, n_hit, n_cp = dedup_vec(m, NCP, MROW, nb_picks)
    if kv:
        n_hit = kern_route_list(m)
    elif mp.dedup_vec:
        n_hit = dedup_local_vec(m)
    elif mp.copy_rounds:  # copies placed by `place_copies` (vector code)
        n_hit = dedup_slots(m)
    elif ECOPY:
        n_hit = dedup_ecopy(m, VEC, slot_ec, stamp, n_tot, n_hit, n_cp)
    else:
        n_hit = dedup_local(m, stamp)
    if "experts" in skip:
        n_hit = jnp.int32(0)
    scr["st"][0] = n_hit * TE
    with sc("route_fetch", 3):
        if mp.stack_e:
            for k in range(NBE):

                @pl.when(k < n_hit * TE)
                def _(k=k):
                    fetch_e(m, k, l_idx)
        else:
            if mp.small_batch_sparse and not mp.ECOPY and mp.NBE % mp.TE == 0:
                fetch_loop_experts(m, n_hit, l_idx)
            elif mp.unroll and mp.group_rel:
                fetch_loop(m, jnp.minimum(NBE, n_hit * TE), l_idx)
            else:
                lax.fori_loop(
                    0,
                    jnp.minimum(NBE, n_hit * TE),
                    lambda k, _: (fetch_e(m, k, l_idx), 0)[1],
                    0,
                )
    return n_hit
