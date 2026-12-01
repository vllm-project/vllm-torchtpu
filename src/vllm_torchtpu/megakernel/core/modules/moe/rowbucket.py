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
"""Routed-row bucketing for the `PIPE_EP` expert loop (`MoETunables.row_bucket`).

Each expert runs its `e13` and `e2` matmuls on its gathered routed rows only,
in one `rb_small`-row block or in `rb_chunk`-row chunks, then scatters weighted
outputs back into `part` via a one-hot transpose matmul.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ...ops import BF16, F32, I32, round_bf16, round_up
from .context import MoEEmit
from .experts import _expert_wcol, _release_tile, swiglu_bf16
from .ring import egive, egive_group, es_wait, etake


def rb_scratch(ex: Any, mp: Any) -> dict[str, Any]:
    """Scratch of the row-bucketed expert loop (row codes are small exact ints)."""
    nrow = round_up(mp.E // 128, 8)
    return {
        "rbpre": pltpu.VMEM((ex.MR, mp.E), BF16),
        "rbpreT": pltpu.VMEM((mp.E, 128), F32),  # f32: dynamic single-row loads
        "rbcv": pltpu.VMEM((nrow, 128), I32),
        "rbcs": pltpu.SMEM((nrow, 128), I32),
        "rbc_sem": pltpu.SemaphoreType.DMA(()),
    }


def rb_tables(m: MoEEmit) -> None:
    """Routed-row counts (`rbcv`, DMA'd to `rbcs`) and row codes from `wn`."""
    ex, mp, scr, stream = m.ex, m.mp, m.scr, m.stream
    MR, E = ex.MR, mp.E
    mk = jnp.where(scr["wn"][...] != 0.0, 1.0, 0.0)  # [MR, E] routed (row, expert)
    cnt = jnp.sum(mk, axis=0, keepdims=True).astype(I32)  # [1, E]
    nrow = scr["rbcv"].shape[0]
    for j in range(E // 128):
        scr["rbcv"][j : j + 1, :] = cnt[:, j * 128 : (j + 1) * 128]
    if nrow > E // 128:
        scr["rbcv"][E // 128 :, :] = jnp.zeros((nrow - E // 128, 128), I32)
    r_i = lax.broadcasted_iota(I32, (MR, MR), 0)
    c_i = lax.broadcasted_iota(I32, (MR, MR), 1)
    lstrict = jnp.where(c_i < r_i, 1.0, 0.0).astype(BF16)
    # pre[r, e] = routed rows of expert e above row r (exact 0/1 bf16 products).
    pre = stream.mm(lstrict, mk.astype(BF16))
    code = jnp.where(mk > 0.0, pre, -1.0)  # [MR, E]
    scr["rbpre"][...] = code.astype(BF16)
    pad = 128 - MR  # transpose a full 128-row tile (as `topk_rows_on_lanes`)
    if pad:
        code = jnp.concatenate([code, jnp.full((pad, E), -1.0, F32)], axis=0)
    scr["rbpreT"][...] = code.T  # [E, 128]


def experts_piped_ep_rb(m: MoEEmit, l_idx: Any, n_hit: Any) -> None:
    """`experts_piped_ep` with each expert's matmuls on its routed rows only."""
    ex, lane_e8, mp, scr, stream, tk = m.ex, m.lane_e8, m.mp, m.scr, m.stream, m.tk
    MB, MR = ex.MB, ex.MR
    H, IR, NSS, T13, T2, TE = mp.H, mp.IR, mp.NSS, mp.T13, mp.T2, mp.TE
    G0, GC = mp.rb_small, mp.rb_chunk
    RBLK = 32  # scatter row block (bounds the [rows, H] temporaries)

    @pl.when(n_hit > 0)
    def _():
        acc, acc13 = scr["acc"], scr["acc13"]
        xb, xb2, part = scr["xb"], scr["xb2"], scr["part"]
        BN = 2 * IR
        TK13, TK2 = tk["e13"], tk["e2"]
        DIRECT0 = mp.r2_direct_store
        has_es = "es" in m.W

        def count(e):
            return scr["rbcs"][lax.shift_right_logical(e, 7), lax.bitwise_and(e, 127)]

        def blocks(cnt, body):
            """`body(G, r0)` over the row blocks holding `cnt` gathered rows."""
            pl.when(cnt <= G0)(lambda: body(G0, 0))

            @pl.when(cnt > G0)
            def _():
                def blk(c, carry):
                    body(GC, pl.multiple_of(c * GC, GC))
                    return carry

                lax.fori_loop(0, (cnt + (GC - 1)) // GC, blk, 0)

        def gather_mat(e, G, r0):
            """One-hot `P [G, MB]`: P[j, r] = 1 iff row r is expert e's row r0 + j."""
            crow = scr["rbpreT"][pl.ds(e, 1), pl.ds(0, MB)]  # [1, MB]
            want = (lax.broadcasted_iota(I32, (G, MB), 0) + r0).astype(F32)
            return jnp.where(crow == want, 1.0, 0.0).astype(BF16)

        def code_col(e):
            """Row codes of expert e as a column `[MR, 1]` (-1 = not routed)."""
            return jnp.sum(
                jnp.where(lane_e8 == e, scr["rbpre"][...].astype(F32), 0.0),
                axis=1,
                keepdims=True,
            )

        def e13_tile(e, cnt, t, w13):
            k0 = t * TK13

            def body(G, r0):
                rows = pl.ds(r0, G)
                xg = stream.mm(gather_mat(e, G, r0), xb[:, k0 : k0 + TK13]).astype(BF16)
                mm13 = stream.mm(xg, w13[...])
                if DIRECT0 and t == 0:
                    acc13[rows, :BN] = mm13
                else:
                    if t == 0:
                        acc13[rows, :BN] = jnp.zeros((G, BN), F32)
                    acc13[rows, :BN] += mm13

            blocks(cnt, body)

        def e2_tile(cnt, s_step, w2):
            k2 = s_step * TK2

            def body(G, r0):
                rows = pl.ds(r0, G)
                mm2 = stream.mm(xb2[rows, k2 : k2 + TK2], w2[...])
                if DIRECT0 and s_step == 0:
                    acc[rows, :H] = mm2
                else:
                    if s_step == 0:
                        acc[rows, :H] = jnp.zeros((G, H), F32)
                    acc[rows, :H] += mm2

            blocks(cnt, body)

        def mid(cnt, s):
            def body(G, r0):
                rows = pl.ds(r0, G)
                h = (
                    acc13[rows, :BN] * scr["es"][s, :, :BN]
                    if has_es
                    else acc13[rows, :BN]
                )
                xb2[rows, :IR] = swiglu_bf16(h, IR).astype(BF16)

            blocks(cnt, body)

        def finish(e, cnt, s):
            """`part[r] += wcol[r] * y[r]` on expert e's routed rows (scatter of y)."""
            wcol = _expert_wcol(m, e)
            ccol = code_col(e)

            def body(G, r0):
                y_raw = (
                    acc[pl.ds(r0, G), :H] * scr["es"][s, :, BN:]
                    if has_es
                    else acc[pl.ds(r0, G), :H]
                )
                y = round_bf16(y_raw).astype(BF16)
                want = (lax.broadcasted_iota(I32, (1, G), 1) + r0).astype(F32)
                for b0 in range(0, MR, RBLK):
                    nb = min(RBLK, MR - b0)
                    cc = ccol[b0 : b0 + nb]
                    pt = jnp.where(cc == want, 1.0, 0.0).astype(BF16)  # [nb, G]
                    ys = stream.mm(pt, y)
                    part[b0 : b0 + nb, :] += wcol[b0 : b0 + nb] * ys

            blocks(cnt, body)

        def rel(items, l_idx):
            if mp.group_rel:
                egive_group(m, items, l_idx)
            else:
                for u, t in items:
                    egive(m, u, l_idx, t)

        e0 = scr["elist"][0]
        c0 = count(e0)
        for t in range(T13):
            w13 = etake(m, "e13", t)
            e13_tile(e0, c0, t, w13)
            _release_tile(m, t, l_idx, t, T13)
        es_wait(m, 0)
        mid(c0, 0)

        def body_ep(i, _):
            e = scr["elist"][i]
            e_n = scr["elist"][i + 1]
            c, c_n = count(e), count(e_n)
            s_cur = i % NSS
            s_nxt = (i + 1) % NSS
            base_w2 = i * TE + T13
            base_nxt13 = (i + 1) * TE
            for s_step in range(T2):
                u2 = base_w2 + s_step
                t0, t1 = 2 * s_step, 2 * s_step + 1
                u13_0, u13_1 = base_nxt13 + t0, base_nxt13 + t1
                w2 = etake(m, "e2", u2)
                w13_0 = etake(m, "e13", u13_0)
                e2_tile(c, s_step, w2)
                e13_tile(e_n, c_n, t0, w13_0)
                rel([(u2, T13 + s_step), (u13_0, t0)], l_idx)
                w13_1 = etake(m, "e13", u13_1)
                e13_tile(e_n, c_n, t1, w13_1)
                egive(m, u13_1, l_idx, t1)
            finish(e, c, s_cur)
            es_wait(m, i + 1)
            mid(c_n, s_nxt)
            return 0

        lax.fori_loop(0, n_hit - 1, body_ep, 0)

        i_last = n_hit - 1
        e_last = scr["elist"][i_last]
        c_last = count(e_last)
        s_last = i_last % NSS
        base_last_w2 = i_last * TE + T13
        for s_step in range(T2):
            u2 = base_last_w2 + s_step
            w2 = etake(m, "e2", u2)
            e2_tile(c_last, s_step, w2)
            _release_tile(m, u2, l_idx, s_step, T2, T13)
        finish(e_last, c_last, s_last)
