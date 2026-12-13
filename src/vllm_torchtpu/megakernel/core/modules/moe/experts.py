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
from jax.experimental.pallas import tpu as pltpu

from ...ops import BF16, F32, FP8, round_bf16
from .context import MoEEmit
from .ring import egive, egive_group, es_wait, etake

# fp4 experts (`MoEParams.fp4`): weight tiles are uint32 carriers of 8
# float4_e2m1fn contraction rows each, with one fp32 scale row per FP4_BLOCK
# contraction rows (`es13` / `es2` slots).
FP4_PACK = 8
FP4_BLOCK = 128
_FP4_BLOCK_ROWS = FP4_BLOCK // FP4_PACK  # carrier rows per scale block


def _kp(m: MoEEmit) -> int:
    """Contraction rows per weight-tile row: 8 for fp4 carriers, else 1."""
    return FP4_PACK if m.mp.fp4 else 1


def emm(m: MoEEmit, kind: str, x: Any, w: Any, t: Any, s: Any, cols=None):
    """`x @ tile` for routed-expert tile `t` of `kind` (`e13` / `e2`) in scale slot `s`.

    `w` is the tile's VMEM view and `x` its contraction slice. fp8 / bf16
    tiles take one dot (`es`, if any, is applied by the caller after the full
    reduction). fp4 tiles widen one FP4_BLOCK at a time to fp8 (e2m1 is exact
    in e4m3), take the same bf16 x fp8 dot as fp8 experts, and scale each
    block's partial by its row of block scales. `cols` = (lo, width) selects
    output columns, static.
    """
    c0, cw = (0, w.shape[-1]) if cols is None else cols
    if not m.mp.fp4:
        wv = w[...] if cols is None else w[:, c0 : c0 + cw]
        return m.stream.mm(x, wv)
    es = m.scr["es13" if kind == "e13" else "es2"]
    n_blk = w.shape[0] // _FP4_BLOCK_ROWS
    kb0 = t * n_blk
    acc = None
    for b in range(n_blk):
        wq = pltpu.bitcast(
            w[b * _FP4_BLOCK_ROWS : (b + 1) * _FP4_BLOCK_ROWS, c0 : c0 + cw],
            jnp.float4_e2m1fn,
        ).astype(FP8)
        part = m.stream.mm(x[:, b * FP4_BLOCK : (b + 1) * FP4_BLOCK], wq)
        part = part * es[s, pl.ds(kb0 + b, 1), c0 : c0 + cw]
        acc = part if acc is None else acc + part
    return acc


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
    mp, scr = m.mp, m.scr
    IR, NSS = mp.IR, mp.NSS
    h = emm(m, "e13", scr["xb"][...], w13, 0, i % NSS)
    if "es" in m.W:
        h = h * scr["es"][i % NSS, :, : 2 * IR]
    return swiglu_bf16(h, IR).astype(BF16)


def down(m: MoEEmit, i, mid, w2):
    ex, mp, scr = m.ex, m.mp, m.scr
    MR = ex.MR
    CH, H, IR, NSS = mp.CH, mp.H, mp.IR, mp.NSS
    e, s, part = scr["elist"][i], i % NSS, scr["part"]
    has_es = "es" in m.W
    wcol = _expert_wcol(m, e)
    for j in range(H // CH):
        lo = 2 * IR + j * CH
        y = emm(m, "e2", mid, w2, 0, s, cols=(j * CH, CH))[0:MR]
        y = round_bf16(y * scr["es"][s, :, lo : lo + CH]) if has_es else round_bf16(y)
        part[0:MR, j * CH : (j + 1) * CH] += wcol * y


def expert(m: MoEEmit, l_idx, i, carry):
    ex, mp, scr, tk = m.ex, m.mp, m.scr, m.tk
    MB, MR = ex.MB, ex.MR
    CH, H, IR, NSS, T13, T2, TE = mp.CH, mp.H, mp.IR, mp.NSS, mp.T13, mp.T2, mp.TE
    e = scr["elist"][i]
    s = i % NSS
    base = i * TE
    acc, xb, xb2, part = scr["acc"], scr["xb"], scr["xb2"], scr["part"]
    DIRECT0 = mp.r2_direct_store
    KP = _kp(m)
    if mp.fp4:
        es_wait(m, i)  # block scales are applied per tile
    if T13 == 1:
        h = emm(m, "e13", xb[...], etake(m, "e13", base), 0, s)
        egive(m, base, l_idx)
    elif not mp.unroll:
        # Default path: rolled tile loop with per-tile refill.
        acc[:, : 2 * IR] = jnp.zeros((MB, 2 * IR), F32)

        def b13(t, cc):
            u = base + t
            w = etake(m, "e13", u)
            kt = tk["e13"] * KP
            k0 = pl.multiple_of(t * kt, kt)
            acc[:, : 2 * IR] += emm(m, "e13", xb[:, pl.ds(k0, kt)], w, t, s)
            egive(m, u, l_idx)
            return cc

        lax.fori_loop(0, T13, b13, 0)
        h = acc[:, : 2 * IR]
    else:
        TK13 = tk["e13"] * KP
        if not DIRECT0:
            acc[:, : 2 * IR] = jnp.zeros((MB, 2 * IR), F32)
        for t in range(T13):
            u = base + t
            w = etake(m, "e13", u)
            m13 = emm(m, "e13", xb[:, t * TK13 : (t + 1) * TK13], w, t, s)
            if DIRECT0 and t == 0:
                acc[:, : 2 * IR] = m13
            else:
                acc[:, : 2 * IR] += m13
            _release_tile(m, u, l_idx, t, T13)
        h = acc[:, : 2 * IR]
    if not mp.fp4:
        es_wait(m, i)
    has_es = "es" in m.W
    if has_es:
        h = h * scr["es"][s, :, : 2 * IR]
    xb2[:, :IR] = swiglu_bf16(h, IR).astype(BF16)
    wcol = _expert_wcol(m, e)
    u2 = base + T13
    if T2 == 1:
        w2 = etake(m, "e2", u2)
        xm = xb2[:, :IR]
        for j in range(H // CH):
            lo = 2 * IR + j * CH
            y = emm(m, "e2", xm, w2, 0, s, cols=(j * CH, CH))[0:MR]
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
            kt = tk["e2"] * KP
            k0 = pl.multiple_of(t * kt, kt)
            acc[:, :H] += emm(m, "e2", xb2[:, pl.ds(k0, kt)], w, t, s)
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
        TK2 = tk["e2"] * KP
        if not DIRECT0:
            acc[:, :H] = jnp.zeros((MB, H), F32)
        for t in range(T2):
            u = u2 + t
            w = etake(m, "e2", u)
            m2 = emm(m, "e2", xb2[:, t * TK2 : (t + 1) * TK2], w, t, s)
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
            w2 = etake(m, "e2", u2)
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
        down(m, last, xb2[:, :IR], etake(m, "e2", u2))
        egive(m, u2, l_idx, T13)


def _init_acc(x: jax.Array, direct_store: bool) -> jax.Array:
    """Match `0.0 + x` (`-0.0 -> +0.0`) when `not direct_store`, else identity."""
    return x if direct_store else jnp.where(x == 0.0, 0.0, x)


def _experts_piped_ep_vreg_2x1(m: MoEEmit, l_idx: Any, n_hit: Any) -> None:
    """Zero-VMEM-accumulator `PIPE_EP` fast path for Native FP8 (`T13=2, T2=1`)."""
    ex, mp, scr, tk = m.ex, m.mp, m.scr, m.tk
    MB, MR = ex.MB, ex.MR
    R_ACT = MR if (mp.exact_width and MR < MB) else MB
    IR, NSS, T13, TE = mp.IR, mp.NSS, mp.T13, mp.TE
    DIRECT0 = mp.r2_direct_store

    @pl.when(n_hit > 0)
    def _():
        xb, xb2, part = scr["xb"], scr["xb2"], scr["part"]
        BN = 2 * IR
        TK13, TK2 = tk["e13"], tk["e2"]
        has_es = "es" in m.W

        w13_0 = etake(m, "e13", 0)
        mm13_0 = _init_acc(emm(m, "e13", xb[0:R_ACT, 0:TK13], w13_0, 0, 0), DIRECT0)
        _release_tile(m, 0, l_idx, 0, T13)
        w13_1 = etake(m, "e13", 1)
        h0 = mm13_0 + emm(m, "e13", xb[0:R_ACT, TK13 : 2 * TK13], w13_1, 1, 0)
        _release_tile(m, 1, l_idx, 1, T13)
        es_wait(m, 0)
        if has_es:
            h0 = h0 * scr["es"][0, :, :BN]
        xb2[0:R_ACT, :IR] = swiglu_bf16(h0, IR).astype(BF16)

        def body_ep(i, _):
            e = scr["elist"][i]
            s_cur = i % NSS
            s_nxt = (i + 1) % NSS
            u2 = i * TE + T13
            u13_0 = (i + 1) * TE
            u13_1 = u13_0 + 1

            w2 = etake(m, "e2", u2)
            if mp.ep_early_e2:
                mm2 = _init_acc(
                    emm(m, "e2", xb2[0:R_ACT, 0:TK2], w2, 0, s_cur), DIRECT0
                )
                w13_n0 = etake(m, "e13", u13_0)
            else:
                w13_n0 = etake(m, "e13", u13_0)
                mm2 = _init_acc(
                    emm(m, "e2", xb2[0:R_ACT, 0:TK2], w2, 0, s_cur), DIRECT0
                )
            wcol = _expert_wcol(m, e)
            y = (
                round_bf16(mm2[0:MR, :] * scr["es"][s_cur, :, BN:])
                if has_es
                else round_bf16(mm2[0:MR, :])
            )
            part[0:MR, :] += wcol * y

            mm13_n0 = _init_acc(
                emm(m, "e13", xb[0:R_ACT, 0:TK13], w13_n0, 0, s_nxt), DIRECT0
            )
            if mp.group_rel:
                egive_group(m, [(u2, T13), (u13_0, 0)], l_idx)
            else:
                egive(m, u2, l_idx, T13)
                egive(m, u13_0, l_idx, 0)

            w13_n1 = etake(m, "e13", u13_1)
            h_nxt = mm13_n0 + emm(
                m, "e13", xb[0:R_ACT, TK13 : 2 * TK13], w13_n1, 1, s_nxt
            )
            egive(m, u13_1, l_idx, 1)

            es_wait(m, i + 1)
            if has_es:
                h_nxt = h_nxt * scr["es"][s_nxt, :, :BN]
            xb2[0:R_ACT, :IR] = swiglu_bf16(h_nxt, IR).astype(BF16)
            return 0

        lax.fori_loop(0, n_hit - 1, body_ep, 0)

        i_last = n_hit - 1
        e_last = scr["elist"][i_last]
        s_last = i_last % NSS
        u2_last = i_last * TE + T13
        w2_last = etake(m, "e2", u2_last)
        mm2_last = _init_acc(
            emm(m, "e2", xb2[0:R_ACT, 0:TK2], w2_last, 0, s_last), DIRECT0
        )
        _release_tile(m, u2_last, l_idx, 0, 1, T13)
        wcol_last = _expert_wcol(m, e_last)
        y_last = (
            round_bf16(mm2_last[0:MR, :] * scr["es"][s_last, :, BN:])
            if has_es
            else round_bf16(mm2_last[0:MR, :])
        )
        part[0:MR, :] += wcol_last * y_last


def experts_piped_ep(m: MoEEmit, l_idx, n_hit):
    mp = m.mp
    if mp.small_batch_sparse and not mp.fp4 and mp.T13 == 2 and mp.T2 == 1:
        _experts_piped_ep_vreg_2x1(m, l_idx, n_hit)
        return
    ex, mp, scr, tk = m.ex, m.mp, m.scr, m.tk
    MB, MR = ex.MB, ex.MR
    R_ACT = MR if (mp.exact_width and MR < MB) else MB
    H, IR, NSS, T13, T2, TE = mp.H, mp.IR, mp.NSS, mp.T13, mp.T2, mp.TE

    @pl.when(n_hit > 0)
    def _():
        acc, acc13 = scr["acc"], scr["acc13"]
        xb, xb2, part = scr["xb"], scr["xb2"], scr["part"]
        BN = 2 * IR
        KP = _kp(m)
        TK13, TK2 = tk["e13"] * KP, tk["e2"] * KP
        DIRECT0 = mp.r2_direct_store
        FP4 = mp.fp4

        if FP4:
            es_wait(m, 0)  # block scales are applied per tile
        if not DIRECT0:
            acc13[0:R_ACT, :BN] = jnp.zeros((R_ACT, BN), F32)
        for t in range(T13):
            w13 = etake(m, "e13", t)
            k0 = t * TK13
            mm13 = emm(m, "e13", xb[0:R_ACT, k0 : k0 + TK13], w13, t, 0)
            if DIRECT0 and t == 0:
                acc13[0:R_ACT, :BN] = mm13
            else:
                acc13[0:R_ACT, :BN] += mm13
            _release_tile(m, t, l_idx, t, T13)
        if not FP4:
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
            if FP4:
                es_wait(m, i + 1)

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
                k2 = s_step * TK2
                k13_0 = t0 * TK13
                if mp.ep_early_e2:
                    mm2 = emm(m, "e2", xb2[0:R_ACT, k2 : k2 + TK2], w2, s_step, s_cur)
                    w13_0 = etake(m, "e13", u13_0)
                else:
                    w13_0 = etake(m, "e13", u13_0)
                    mm2 = emm(m, "e2", xb2[0:R_ACT, k2 : k2 + TK2], w2, s_step, s_cur)
                mm13_0 = emm(
                    m, "e13", xb[0:R_ACT, k13_0 : k13_0 + TK13], w13_0, t0, s_nxt
                )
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
                acc13[0:R_ACT, :BN] += emm(
                    m, "e13", xb[0:R_ACT, k13_1 : k13_1 + TK13], w13_1, t1, s_nxt
                )
                egive(m, u13_1, l_idx, t1)

            wcol = _expert_wcol(m, e)
            y = (
                round_bf16(acc[0:MR, :H] * scr["es"][s_cur, :, BN:])
                if has_es
                else round_bf16(acc[0:MR, :H])
            )
            part[0:MR, :] += wcol * y

            if not FP4:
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
            mm2 = emm(m, "e2", xb2[0:R_ACT, k2 : k2 + TK2], w2, s_step, s_last)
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
        logging.getLogger("vllm.vllm_torchtpu.hxsmall").info(
            "q38 HXSMALL VLLM_TPU_HXS_AR0ST engaged: MoE b%d: last routed expert "
            "finishes twin column half, starts hier=2 round 0, then own half "
            "(T13 %d T2 %d)",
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
