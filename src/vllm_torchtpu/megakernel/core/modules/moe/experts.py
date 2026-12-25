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
"""MoE routed experts: rolled / unrolled, `PIPE` and `PIPE_EP` schedules."""

from __future__ import annotations

import functools
import logging
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

from ...ops import BF16, F32, round_bf16
from .context import MoEEmit
from .ring import egive, egive_group, es_wait, etake


def swiglu_bf16(h: Any, dim: int) -> jax.Array:
    """BF16-rounded SwiGLU activation matching `moe_reference`."""
    return round_bf16(
        round_bf16(jax.nn.silu(round_bf16(h[:, :dim]))) * round_bf16(h[:, dim:])
    )


def _expert_wcol(m: MoEEmit, e: Any) -> jax.Array:
    if m.mp.local_wn:
        return jnp.sum(
            jnp.where(m.lane128 == lax.bitwise_and(e, 127), m.scr["wn"][...], 0.0),
            axis=1,
            keepdims=True,
        )
    return jnp.sum(
        jnp.where(m.lane_e8 == e, m.scr["wn"][...], 0.0), axis=1, keepdims=True
    )


def _release_tile(
    m: MoEEmit, u: Any, l_idx: Any, step: int, total: int, t_off: int = 0
) -> None:
    t_cur = t_off + step
    if m.mp.group_rel:
        if step % 2 == 1:
            egive_group(m, [(u - 1, t_cur - 1), (u, t_cur)], l_idx)
        elif step == total - 1:
            egive(m, u, l_idx, t_cur)
    else:
        egive(m, u, l_idx, t_cur)


def gate_up(m: MoEEmit, i, w13):
    mp, scr, stream = m.mp, m.scr, m.stream
    IR, NSS = mp.IR, mp.NSS
    h = stream.mm(scr["xb"][...], w13[...])
    if "es" in m.W:
        h = h * scr["es"][i % NSS, :, : 2 * IR]
    return swiglu_bf16(h, IR).astype(BF16)


def down(m: MoEEmit, i, mid, w2):
    ex, mp, scr, stream = m.ex, m.mp, m.scr, m.stream
    MR = ex.MR
    CH, H, IR, NSS = mp.CH, mp.H, mp.IR, mp.NSS
    e, s, part = scr["elist"][i], i % NSS, scr["part"]
    has_es = "es" in m.W
    wcol = _expert_wcol(m, e)
    for j in range(H // CH):
        lo = 2 * IR + j * CH
        y = stream.mm(mid, w2[:, j * CH : (j + 1) * CH])[0:MR]
        y = round_bf16(y * scr["es"][s, :, lo : lo + CH]) if has_es else round_bf16(y)
        part[0:MR, j * CH : (j + 1) * CH] += wcol * y


def expert(m: MoEEmit, l_idx, i, carry):
    ex, mp, scr, stream, tk = m.ex, m.mp, m.scr, m.stream, m.tk
    MB, MR = ex.MB, ex.MR
    CH, H, IR, NSS, T13, T2, TE = mp.CH, mp.H, mp.IR, mp.NSS, mp.T13, mp.T2, mp.TE
    e = scr["elist"][i]
    s = i % NSS
    base = i * TE
    acc, xb, xb2, part = scr["acc"], scr["xb"], scr["xb2"], scr["part"]
    DIRECT0 = mp.r2_direct_store
    if T13 == 1:
        h = stream.mm(xb[...], etake(m, "e13", base)[...])
        egive(m, base, l_idx)
    elif not mp.unroll:
        # Default path: rolled tile loop with per-tile refill.
        acc[:, : 2 * IR] = jnp.zeros((MB, 2 * IR), F32)

        def b13(t, cc):
            u = base + t
            w = etake(m, "e13", u)
            k0 = pl.multiple_of(t * tk["e13"], tk["e13"])
            acc[:, : 2 * IR] += stream.mm(xb[:, pl.ds(k0, tk["e13"])], w[...])
            egive(m, u, l_idx)
            return cc

        lax.fori_loop(0, T13, b13, 0)
        h = acc[:, : 2 * IR]
    else:
        TK13 = tk["e13"]
        if not DIRECT0:
            acc[:, : 2 * IR] = jnp.zeros((MB, 2 * IR), F32)
        for t in range(T13):
            u = base + t
            w = etake(m, "e13", u)
            m13 = stream.mm(xb[:, t * TK13 : (t + 1) * TK13], w[...])
            if DIRECT0 and t == 0:
                acc[:, : 2 * IR] = m13
            else:
                acc[:, : 2 * IR] += m13
            _release_tile(m, u, l_idx, t, T13)
        h = acc[:, : 2 * IR]
    es_wait(m, i)
    has_es = "es" in m.W
    if has_es:
        h = h * scr["es"][s, :, : 2 * IR]
    xb2[:, :IR] = swiglu_bf16(h, IR).astype(BF16)
    wcol = _expert_wcol(m, e)
    u2 = base + T13
    if T2 == 1:
        w2 = etake(m, "e2", u2)[...]
        xm = xb2[:, :IR]
        for j in range(H // CH):
            lo = 2 * IR + j * CH
            y = stream.mm(xm, w2[:, j * CH : (j + 1) * CH])[0:MR]
            y = (
                round_bf16(y * scr["es"][s, :, lo : lo + CH])
                if has_es
                else round_bf16(y)
            )
            part[0:MR, j * CH : (j + 1) * CH] += wcol * y
        egive(m, u2, l_idx)
    elif not mp.unroll:
        acc[:, :H] = jnp.zeros((MB, H), F32)

        def b2(t, cc):
            u = u2 + t
            w = etake(m, "e2", u)
            k0 = pl.multiple_of(t * tk["e2"], tk["e2"])
            acc[:, :H] += stream.mm(xb2[:, pl.ds(k0, tk["e2"])], w[...])
            egive(m, u, l_idx)
            return cc

        lax.fori_loop(0, T2, b2, 0)
        y = (
            round_bf16(acc[0:MR, :H] * scr["es"][s, :, 2 * IR :])
            if has_es
            else round_bf16(acc[0:MR, :H])
        )
        part[0:MR, :] += wcol * y
    else:
        TK2 = tk["e2"]
        if not DIRECT0:
            acc[:, :H] = jnp.zeros((MB, H), F32)
        for t in range(T2):
            u = u2 + t
            w = etake(m, "e2", u)
            m2 = stream.mm(xb2[:, t * TK2 : (t + 1) * TK2], w[...])
            if DIRECT0 and t == 0:
                acc[:, :H] = m2
            else:
                acc[:, :H] += m2
            _release_tile(m, u, l_idx, t, T2, T13)
        y = (
            round_bf16(acc[0:MR, :H] * scr["es"][s, :, 2 * IR :])
            if has_es
            else round_bf16(acc[0:MR, :H])
        )
        part[0:MR, :] += wcol * y
    return carry


def experts_piped(m: MoEEmit, l_idx, n_hit):
    mp, scr = m.mp, m.scr
    IR, T13, TE = mp.IR, mp.T13, mp.TE
    xb2 = scr["xb2"]

    @pl.when(n_hit > 0)
    def _():
        w13 = etake(m, "e13", 0)
        es_wait(m, 0)
        xb2[:, :IR] = gate_up(m, 0, w13)
        egive(m, 0, l_idx, 0)

        def body(i, carry):
            u13, u2 = (i + 1) * TE, i * TE + T13
            w13 = etake(m, "e13", u13)
            es_wait(m, i + 1)
            w2 = etake(m, "e2", u2)[...]
            mid = xb2[:, :IR]
            nxt = gate_up(m, i + 1, w13)
            down(m, i, mid, w2)
            xb2[:, :IR] = nxt
            egive(m, u13, l_idx, 0)
            egive(m, u2, l_idx, T13)
            return carry

        lax.fori_loop(0, n_hit - 1, body, 0)
        last = n_hit - 1
        u2 = last * TE + T13
        down(m, last, xb2[:, :IR], etake(m, "e2", u2)[...])
        egive(m, u2, l_idx, T13)


def experts_piped_ep(m: MoEEmit, l_idx, n_hit):
    ex, mp, scr, stream, tk = m.ex, m.mp, m.scr, m.stream, m.tk
    MB, MR = ex.MB, ex.MR
    R_ACT = MR if (mp.exact_width and MR < MB) else MB
    H, IR, NSS, T13, T2, TE = mp.H, mp.IR, mp.NSS, mp.T13, mp.T2, mp.TE

    @pl.when(n_hit > 0)
    def _():
        acc, acc13 = scr["acc"], scr["acc13"]
        xb, xb2, part = scr["xb"], scr["xb2"], scr["part"]
        BN = 2 * IR
        TK13, TK2 = tk["e13"], tk["e2"]
        DIRECT0 = mp.r2_direct_store

        if not DIRECT0:
            acc13[0:R_ACT, :BN] = jnp.zeros((R_ACT, BN), F32)
        for t in range(T13):
            w13 = etake(m, "e13", t)
            k0 = t * TK13
            mm13 = stream.mm(xb[0:R_ACT, k0 : k0 + TK13], w13[...])
            if DIRECT0 and t == 0:
                acc13[0:R_ACT, :BN] = mm13
            else:
                acc13[0:R_ACT, :BN] += mm13
            _release_tile(m, t, l_idx, t, T13)
        es_wait(m, 0)
        has_es = "es" in m.W
        h0 = (
            acc13[0:R_ACT, :BN] * scr["es"][0, :, :BN]
            if has_es
            else acc13[0:R_ACT, :BN]
        )
        xb2[0:R_ACT, :IR] = swiglu_bf16(h0, IR).astype(BF16)

        def body_ep(i, _):
            e = scr["elist"][i]
            s_cur = i % NSS
            s_nxt = (i + 1) % NSS
            base_w2 = i * TE + T13
            base_nxt13 = (i + 1) * TE

            if not DIRECT0:
                acc[0:R_ACT, :H] = jnp.zeros((R_ACT, H), F32)
                acc13[0:R_ACT, :BN] = jnp.zeros((R_ACT, BN), F32)

            for s_step in range(T2):
                u2 = base_w2 + s_step
                t0 = 2 * s_step
                t1 = 2 * s_step + 1
                u13_0 = base_nxt13 + t0
                u13_1 = base_nxt13 + t1

                w2 = etake(m, "e2", u2)
                w13_0 = etake(m, "e13", u13_0)
                k2 = s_step * TK2
                k13_0 = t0 * TK13
                mm2 = stream.mm(xb2[0:R_ACT, k2 : k2 + TK2], w2[...])
                mm13_0 = stream.mm(xb[0:R_ACT, k13_0 : k13_0 + TK13], w13_0[...])
                if DIRECT0 and s_step == 0:
                    acc[0:R_ACT, :H] = mm2
                    acc13[0:R_ACT, :BN] = mm13_0
                else:
                    acc[0:R_ACT, :H] += mm2
                    acc13[0:R_ACT, :BN] += mm13_0
                if mp.group_rel:
                    egive_group(m, [(u2, T13 + s_step), (u13_0, t0)], l_idx)
                else:
                    egive(m, u2, l_idx, T13 + s_step)
                    egive(m, u13_0, l_idx, t0)

                w13_1 = etake(m, "e13", u13_1)
                k13_1 = t1 * TK13
                acc13[0:R_ACT, :BN] += stream.mm(
                    xb[0:R_ACT, k13_1 : k13_1 + TK13], w13_1[...]
                )
                egive(m, u13_1, l_idx, t1)

            wcol = _expert_wcol(m, e)
            y = (
                round_bf16(acc[0:MR, :H] * scr["es"][s_cur, :, BN:])
                if has_es
                else round_bf16(acc[0:MR, :H])
            )
            part[0:MR, :] += wcol * y

            es_wait(m, i + 1)
            h_nxt = (
                acc13[0:R_ACT, :BN] * scr["es"][s_nxt, :, :BN]
                if has_es
                else acc13[0:R_ACT, :BN]
            )
            xb2[0:R_ACT, :IR] = swiglu_bf16(h_nxt, IR).astype(BF16)
            return 0

        lax.fori_loop(0, n_hit - 1, body_ep, 0)

        i_last = n_hit - 1
        e_last = scr["elist"][i_last]
        s_last = i_last % NSS
        base_last_w2 = i_last * TE + T13
        if not DIRECT0:
            acc[0:R_ACT, :H] = jnp.zeros((R_ACT, H), F32)
        for s_step in range(T2):
            u2 = base_last_w2 + s_step
            w2 = etake(m, "e2", u2)
            k2 = s_step * TK2
            mm2 = stream.mm(xb2[0:R_ACT, k2 : k2 + TK2], w2[...])
            if DIRECT0 and s_step == 0:
                acc[0:R_ACT, :H] = mm2
            else:
                acc[0:R_ACT, :H] += mm2
            _release_tile(m, u2, l_idx, s_step, T2, T13)
        wcol_last = _expert_wcol(m, e_last)
        y_last = (
            round_bf16(acc[0:MR, :H] * scr["es"][s_last, :, BN:])
            if has_es
            else round_bf16(acc[0:MR, :H])
        )
        part[0:MR, :] += wcol_last * y_last


_AR0S_ENGAGED: set[int] = set()


def ar0s_supported(mp: Any) -> bool:
    """True when the unrolled ``expert()`` path can split the last expert's down
    projection at the HIER == 2 column half."""
    if not (bool(mp.unroll) and mp.T13 > 1 and not mp.PIPE and not mp.PIPE_EP):
        return False
    if mp.T2 == 1:
        return (mp.H // 2) % mp.CH == 0
    return mp.T2 <= mp.NBE


def experts_ar0s(m: MoEEmit, l_idx: Any, n_hit: Any, hook: Any) -> None:
    """Run experts ``0..n_hit-2`` normally, then split expert ``n_hit-1`` by output
    column half so the twin half launches HIER == 2 round 0 before the own half."""
    if m.ex.B not in _AR0S_ENGAGED:
        _AR0S_ENGAGED.add(m.ex.B)
        logging.getLogger("vllm." + __name__).info(
            "MoE AR0S-T (early round-0 all-reduce split) engaged: B=%d: last routed "
            "expert finishes twin column half, starts hier=2 round 0, then own half "
            "(T13=%d, T2=%d)",
            m.ex.B,
            m.mp.T13,
            m.mp.T2,
        )
    lax.fori_loop(0, n_hit - 1, functools.partial(expert, m, l_idx), 0)

    @pl.when(n_hit > 0)
    def _():
        _expert_last_ar0s(m, l_idx, n_hit - 1, hook)

    @pl.when(n_hit == 0)
    def _():
        c_idx = lax.rem(m.me, 2)
        for k in (0, 1):
            pl.when(c_idx == k)(functools.partial(hook.start, m.scr["part"], k))


def _expert_last_ar0s(m: MoEEmit, l_idx: Any, i: Any, hook: Any) -> None:
    """Unrolled ``expert()`` with down projection split across twin/own halves."""
    ex, mp, scr, stream, tk = m.ex, m.mp, m.scr, m.stream, m.tk
    MB, MR = ex.MB, ex.MR
    H, IR, NSS, T13, T2, TE = mp.H, mp.IR, mp.NSS, mp.T13, mp.T2, mp.TE
    e = scr["elist"][i]
    s = i % NSS
    base = i * TE
    acc, xb, xb2, part = scr["acc"], scr["xb"], scr["xb2"], scr["part"]
    DIRECT0 = mp.r2_direct_store
    TK13 = tk["e13"]
    if not DIRECT0:
        acc[:, : 2 * IR] = jnp.zeros((MB, 2 * IR), F32)
    for t in range(T13):
        u = base + t
        w = etake(m, "e13", u)
        m13 = stream.mm(xb[:, t * TK13 : (t + 1) * TK13], w[...])
        if DIRECT0 and t == 0:
            acc[:, : 2 * IR] = m13
        else:
            acc[:, : 2 * IR] += m13
        _release_tile(m, u, l_idx, t, T13)
    h = acc[:, : 2 * IR]
    es_wait(m, i)
    has_es = "es" in m.W
    if has_es:
        h = h * scr["es"][s, :, : 2 * IR]
    xb2[:, :IR] = swiglu_bf16(h, IR).astype(BF16)
    wcol = _expert_wcol(m, e)
    u2 = base + T13
    TK2 = tk["e2"]
    HC2 = H // 2
    c_idx = lax.rem(m.me, 2)
    if T2 == 1:
        CH = mp.CH
        w2 = etake(m, "e2", u2)[...]
        xm = xb2[:, :IR]
        hc = HC2 // CH

        def chunks(js: range) -> None:
            for j in js:
                lo = 2 * IR + j * CH
                y = stream.mm(xm, w2[:, j * CH : (j + 1) * CH])[0:MR]
                y = (
                    round_bf16(y * scr["es"][s, :, lo : lo + CH])
                    if has_es
                    else round_bf16(y)
                )
                part[0:MR, j * CH : (j + 1) * CH] += wcol * y

        for k in (0, 1):

            @pl.when(c_idx == k)
            def _(k=k):
                chunks(range((1 - k) * hc, (2 - k) * hc))
                hook.start(part, k)
                chunks(range(k * hc, (k + 1) * hc))

        egive(m, u2, l_idx)
        return

    def half(lo: int, take: bool) -> None:
        hi = lo + HC2
        if not DIRECT0:
            acc[:, lo:hi] = jnp.zeros((MB, HC2), F32)
        for t in range(T2):
            u = u2 + t
            w = etake(m, "e2", u) if take else stream.eview("e2", u % mp.NBE)
            m2 = stream.mm(xb2[:, t * TK2 : (t + 1) * TK2], w[:, lo:hi])
            if DIRECT0 and t == 0:
                acc[:, lo:hi] = m2
            else:
                acc[:, lo:hi] += m2
            if not take:
                _release_tile(m, u, l_idx, t, T2, T13)
        y = (
            round_bf16(acc[0:MR, lo:hi] * scr["es"][s, :, 2 * IR + lo : 2 * IR + hi])
            if has_es
            else round_bf16(acc[0:MR, lo:hi])
        )
        part[0:MR, lo:hi] += wcol * y

    for k in (0, 1):

        @pl.when(c_idx == k)
        def _(k=k):
            half((1 - k) * HC2, True)
            hook.start(part, k)
            half(k * HC2, False)
