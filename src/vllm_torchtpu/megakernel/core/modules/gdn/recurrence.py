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
"""GDN gated delta rule: key-major whole state and `NRB`-buffered row chunks."""

from __future__ import annotations

import os
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

from ...ops import BF16, F32, I32, round_bf16, round_up
from .gate import gdn_gate_act
from .params import GDNParams
from .states import rec_chunk


def _qk_norms(x: Any, kh: int, KD: int, l2_eps: float) -> tuple[list[Any], list[Any]]:
    """Per-head L2-normed queries (scaled by `KD**-0.5`) and keys of every row of `x
    [..., QKV]`: one lane reduction over all rows instead of one per row."""

    def l2n(y):
        return y * lax.rsqrt(jnp.sum(y * y, axis=-1, keepdims=True) + l2_eps)

    qn = [l2n(x[..., j * KD : (j + 1) * KD]) * KD**-0.5 for j in range(kh)]
    kn = [l2n(x[..., (kh + j) * KD : (kh + j + 1) * KD]) for j in range(kh)]
    return qn, kn


def _row_order(n: int, T: int, VER: bool) -> list[int]:
    """Verify rows request-interleaved (every request's row t, then t + 1): consecutive
    rows are independent state chains, so their updates overlap."""
    if not VER or n % T:
        return list(range(n))
    return [r * T + t for t in range(T) for r in range(n // T)]


def _gated_norm(out: Any, zz: Any, gnw: Any, eps: float, gate: str) -> Any:
    """Gated RMS norm of one head's outputs `out [rows, VD]` (gate input `zz`)."""
    val = out * lax.rsqrt(jnp.mean(out * out, axis=-1, keepdims=True) + eps)
    val = (gnw[None, :] * val.astype(BF16)).astype(F32)
    return round_bf16(val * gdn_gate_act(gate)(zz))


def _head_update(
    st: Any, src: int, dst: int, eg: Any, kc: Any, qc: Any, v: Any, beta: Any
) -> Any:
    """Delta-rule update of one head's state `st[src]` into `st[dst]`, kept in vregs;
    returns the head's output `[1, VD]`."""
    s_h = st[src : src + 1].astype(F32) * eg
    pred = jnp.sum(s_h * kc, axis=1)
    s_h = s_h + kc * ((v - pred) * beta)[:, None, :]
    st[dst : dst + 1] = s_h.astype(BF16)
    return jnp.sum(s_h * qc, axis=1)


def gdn_rec(ctx: Any, gp: GDNParams, u: Any, ybuf: Any, slot: Any) -> None:
    """Gated delta rule on key-major `recb [B * vh, KD, VD]` (`GCH=False`).

    Rows run in `_row_order`, each head's update in vregs (`_head_update`); the raw
    outputs are staged in `mix` and gated-normed for all rows after the loop.
    """
    if _k8_rec_skip(ctx):
        gdn_rec_kskip(ctx, gp, u, ybuf, slot)
        return
    ex = ctx.ex
    scr = ctx.scr
    B, T, VER = ex.B, ex.T, ex.VER
    kh, vh, KD, VD = gp.kh, gp.vh, gp.KD, gp.VD
    QKV, Z, BA, A_OFF = gp.QKV, gp.Z, gp.BA, gp.A_OFF
    recb, sb, mix = scr["recb"], scr["sbuf"], scr["mix"]
    alog = ctx.sm(slot, "alog")[0, :vh]
    dtb = ctx.sm(slot, "dtb")[0, :vh]
    gnw = ctx.sm(slot, "gnorm")[0, :].astype(BF16)
    expand = vh // kh

    def cols(x):
        xc = jnp.swapaxes(jnp.broadcast_to(x[:, None, :], (kh, VD, KD)), 1, 2)
        return jnp.broadcast_to(xc[:, None], (kh, expand, KD, VD)).reshape(vh, KD, VD)

    vec_small_b = (
        gp.vec_small and VER and (B * kh) % 8 == 0 and (B * vh) % 8 == 0
    )
    if gp.vec_rec and (B % 8 == 0 or vec_small_b):
        if B % 8 == 0:
            u_all = scr["ub"][:, 0:T, :].reshape(B, QKV) if VER else u[0:B, 0:QKV]
            yb_ba = ybuf[0:B, BA : BA + gp.BA_PAD]
        else:
            u_all = scr["ub"][:, :, :][:, :T, :].reshape(B, QKV)
            yb_8 = ybuf[0 : ex.MR, :]
            yb_ba = yb_8[:B, BA : BA + gp.BA_PAD]
        q_all = u_all[:, : kh * KD].reshape(B * kh, KD)
        k_all = u_all[:, kh * KD : 2 * kh * KD].reshape(B * kh, KD)
        q_all = (
            q_all
            * lax.rsqrt(jnp.sum(q_all * q_all, axis=-1, keepdims=True) + gp.l2_eps)
            * (KD**-0.5)
        ).reshape(B, kh, KD)
        k_all = (
            k_all
            * lax.rsqrt(jnp.sum(k_all * k_all, axis=-1, keepdims=True) + gp.l2_eps)
        ).reshape(B, kh, KD)
        v_all = u_all[:, 2 * kh * KD :].reshape(B, vh, VD)
        a_rel = A_OFF - BA
        beta_all = round_bf16(jax.nn.sigmoid(yb_ba[:, 0:vh]))
        eg_all = jnp.exp(
            -jnp.exp(alog[None, :])
            * jax.nn.softplus(yb_ba[:, a_rel : a_rel + vh] + dtb[None, :])
        )
        outs_list = []
        if VER:
            for s_ in range(B // T):
                b0 = s_ * T
                st_cur = recb[b0 * vh : (b0 + 1) * vh].astype(F32)
                for t_ in range(T):
                    b = b0 + t_
                    qc, kc_ = cols(q_all[b]), cols(k_all[b])
                    st_cur = st_cur * eg_all[b, :, None, None]
                    pred = jnp.sum(st_cur * kc_, axis=1)
                    delta = (v_all[b] - pred) * beta_all[b, :, None]
                    st_cur = st_cur + kc_ * delta[:, None, :]
                    outs_list.append(jnp.sum(st_cur * qc, axis=1))
                    s_rec = st_cur.astype(BF16)
                    recb[b * vh : (b + 1) * vh] = s_rec
                    st_cur = s_rec.astype(F32)
        else:
            for b in range(B):
                qc, kc_ = cols(q_all[b]), cols(k_all[b])
                sb[...] = (
                    recb[b * vh : (b + 1) * vh].astype(F32) * eg_all[b, :, None, None]
                )
                pred = jnp.sum(sb[...] * kc_, axis=1)
                delta = (v_all[b] - pred) * beta_all[b, :, None]
                sb[...] = sb[...] + kc_ * delta[:, None, :]
                outs_list.append(jnp.sum(sb[...] * qc, axis=1))
                recb[b * vh : (b + 1) * vh] = sb[...].astype(BF16)
        out_all = round_bf16(jnp.stack(outs_list, axis=0))
        val = out_all * lax.rsqrt(
            jnp.mean(out_all * out_all, axis=-1, keepdims=True) + gp.eps
        )
        val = (gnw[None, None, :] * val.astype(BF16)).astype(F32)
        if B % 8 == 0:
            zz = ybuf[0:B, QKV : QKV + Z].reshape(B, vh, VD)
            mix[0:B, 0:Z] = round_bf16(val * gdn_gate_act(gp.gate)(zz)).reshape(B, Z)
        else:
            zz = yb_8[:B, QKV : QKV + Z].reshape(B, vh, VD)
            mix_rows = round_bf16(val * gdn_gate_act(gp.gate)(zz)).reshape(B, Z)
            for b in range(B):
                mix[b, 0:Z] = mix_rows[b]
        return

    qn, kn = _qk_norms(scr["ub"][:, 0:T, :] if VER else u[0:B], kh, KD, gp.l2_eps)
    for b in _row_order(B, T, VER):
        src = b
        row: Any
        if VER:
            s_, t_ = divmod(b, T)
            row = (s_, slice(t_, t_ + 1))
            v = scr["ub"][s_, t_ : t_ + 1, 2 * kh * KD :].reshape(vh, VD)
            src = b if t_ == 0 else b - 1
        else:
            row = slice(b, b + 1)
            v = u[b, 2 * kh * KD :].reshape(vh, VD)
        q = jnp.concatenate([x[row] for x in qn], axis=0)
        k = jnp.concatenate([x[row] for x in kn], axis=0)
        qc, kc_ = cols(q), cols(k)
        beta = round_bf16(jax.nn.sigmoid(ybuf[b, BA : BA + vh]))
        a = ybuf[b, A_OFF : A_OFF + vh]
        decay = -jnp.exp(alog) * jax.nn.softplus(a + dtb)
        eg = jnp.exp(decay)[:, None, None]
        outs = [
            _head_update(
                recb,
                src * vh + h,
                b * vh + h,
                eg[h : h + 1],
                kc_[h : h + 1],
                qc[h : h + 1],
                v[h : h + 1],
                beta[h : h + 1, None],
            )
            for h in range(vh)
        ]
        mix[b, :Z] = round_bf16(jnp.concatenate(outs, axis=0)).reshape(Z)
    for h in range(vh):
        cs = slice(h * VD, (h + 1) * VD)
        mix[0:B, cs] = _gated_norm(
            mix[0:B, cs],
            ybuf[0:B, QKV + h * VD : QKV + (h + 1) * VD],
            gnw,
            gp.eps,
            gp.gate,
        )


def gdn_rec_chunked(ctx: Any, gp: GDNParams, o: Any, slot: Any) -> None:
    """Gated delta rule over `NRB`-buffered row chunks (`GCH=True`)."""
    ex = ctx.ex
    scr, skip, sc = ctx.scr, ctx.skip, ctx.sc
    T, VER = ex.T, ex.VER
    kh, vh, KD, VD = gp.kh, gp.vh, gp.KD, gp.VD
    QKV, Z, BA, A_REL, BA_PAD = (
        gp.QKV,
        gp.Z,
        gp.BA,
        gp.A_OFF - gp.BA,
        gp.BA_PAD,
    )
    l2_eps = gp.l2_eps
    CB, NF, TR, NCH, NRB = gp.CB, gp.NF, gp.TR, gp.NCH, gp.NRB
    recb, sb, ybuf = scr["recb"], scr["sbuf"], scr["ybuf"]
    alog = ctx.sm(slot, "alog")[0, :vh]
    dtb = ctx.sm(slot, "dtb")[0, :vh]
    gnw = ctx.sm(slot, "gnorm")[0, :].astype(BF16)
    expand = vh // kh

    def colsk(x):
        return jnp.swapaxes(jnp.broadcast_to(x[:, None, :], (kh, VD, KD)), 1, 2)

    def cols(x):
        return jnp.broadcast_to(colsk(x)[:, None], (kh, expand, KD, VD)).reshape(
            vh, KD, VD
        )

    HEAD_MAJOR = gp.head_major
    assert not HEAD_MAJOR or 2 * kh <= vh, (kh, vh)
    NCB = 2 if 4 * kh <= vh else 1

    def rows(r0, n: int, s):
        n_pad = round_up(n, 8)
        uc = ybuf[pl.ds(r0, n_pad), 0:QKV]
        bac = ybuf[pl.ds(r0, n_pad), BA : BA + BA_PAD]
        zc = ybuf[pl.ds(r0, n_pad), QKV : QKV + Z]
        st = recb.at[s]
        if gp.vec_rec:
            q_all = uc[:, : kh * KD].reshape(n_pad * kh, KD)
            k_all = uc[:, kh * KD : 2 * kh * KD].reshape(n_pad * kh, KD)
            q_all = (
                q_all
                * lax.rsqrt(jnp.sum(q_all * q_all, axis=-1, keepdims=True) + l2_eps)
                * (KD**-0.5)
            ).reshape(n_pad, kh, KD)
            k_all = (
                k_all
                * lax.rsqrt(jnp.sum(k_all * k_all, axis=-1, keepdims=True) + l2_eps)
            ).reshape(n_pad, kh, KD)
            v_all = uc[:, 2 * kh * KD :].reshape(n_pad, vh, VD)
            beta_all = round_bf16(jax.nn.sigmoid(bac[:, 0:vh]))
            eg_all = jnp.exp(
                -jnp.exp(alog[None, :])
                * jax.nn.softplus(bac[:, A_REL : A_REL + vh] + dtb[None, :])
            )
            if not HEAD_MAJOR:
                outs_list = []
                if VER and n % T == 0:
                    for sq in range(n // T):
                        b0 = sq * T
                        src0 = (n - n // T + sq) * vh
                        st_cur = st[src0 : src0 + vh].astype(F32)
                        for t in range(T):
                            bb = b0 + t
                            h0 = bb * vh
                            qc, kc_ = cols(q_all[bb]), cols(k_all[bb])
                            st_cur = st_cur * eg_all[bb, :, None, None]
                            pred = jnp.sum(st_cur * kc_, axis=1)
                            delta = (v_all[bb] - pred) * beta_all[bb, :, None]
                            st_cur = st_cur + kc_ * delta[:, None, :]
                            outs_list.append(jnp.sum(st_cur * qc, axis=1))
                            s_rec = st_cur.astype(BF16)
                            st[h0 : h0 + vh] = s_rec
                            st_cur = s_rec.astype(F32)
                else:
                    for bb in range(n):
                        h0 = bb * vh
                        src = (
                            ((n - n // T + bb // T) if bb % T == 0 else bb - 1) * vh
                            if VER
                            else h0
                        )
                        qc, kc_ = cols(q_all[bb]), cols(k_all[bb])
                        sb[...] = (
                            st[src : src + vh].astype(F32) * eg_all[bb, :, None, None]
                        )
                        pred = jnp.sum(sb[...] * kc_, axis=1)
                        delta = (v_all[bb] - pred) * beta_all[bb, :, None]
                        sb[...] = sb[...] + kc_ * delta[:, None, :]
                        outs_list.append(jnp.sum(sb[...] * qc, axis=1))
                        st[h0 : h0 + vh] = sb[...].astype(BF16)
                out_all = round_bf16(jnp.stack(outs_list, axis=0))
            elif VER and n % T == 0:
                outs_by_h: list[list[Any]] = [[None] * n for _ in range(vh)]
                n_k_cache = min(T, vh)
                n_q_cache = min(T, max(0, vh - n_k_cache))
                for sq in range(n // T):
                    b0 = sq * T
                    src0 = (n - n // T + sq) * vh
                    for j in range(kh):
                        if n_k_cache > 0:
                            sb[0:n_k_cache] = jnp.swapaxes(
                                jnp.broadcast_to(
                                    k_all[b0 : b0 + n_k_cache, j][:, None, :],
                                    (n_k_cache, VD, KD),
                                ),
                                1,
                                2,
                            )
                        if n_q_cache > 0:
                            sb[n_k_cache : n_k_cache + n_q_cache] = jnp.swapaxes(
                                jnp.broadcast_to(
                                    q_all[b0 : b0 + n_q_cache, j][:, None, :],
                                    (n_q_cache, VD, KD),
                                ),
                                1,
                                2,
                            )
                        kc_sq = [
                            sb[t : t + 1]
                            if t < n_k_cache
                            else jnp.swapaxes(
                                jnp.broadcast_to(
                                    k_all[b0 + t, j][None, None, :], (1, VD, KD)
                                ),
                                1,
                                2,
                            )
                            for t in range(T)
                        ]
                        qc_sq = [
                            sb[n_k_cache + t : n_k_cache + t + 1]
                            if t < n_q_cache
                            else jnp.swapaxes(
                                jnp.broadcast_to(
                                    q_all[b0 + t, j][None, None, :], (1, VD, KD)
                                ),
                                1,
                                2,
                            )
                            for t in range(T)
                        ]
                        for e in range(expand):
                            h = j * expand + e
                            s_h = st[src0 + h : src0 + h + 1].astype(F32)
                            for t in range(T):
                                bb = b0 + t
                                h0 = bb * vh
                                kc_h = kc_sq[t]
                                qc_h = qc_sq[t]
                                s_h = s_h * eg_all[bb : bb + 1, h : h + 1, None]
                                pred_h = jnp.sum(s_h * kc_h, axis=1)
                                delta_h = (v_all[bb, h : h + 1] - pred_h) * beta_all[
                                    bb, h : h + 1, None
                                ]
                                s_h = s_h + kc_h * delta_h[:, None, :]
                                outs_by_h[h][bb] = jnp.sum(s_h * qc_h, axis=1)
                                s_rec = s_h.astype(BF16)
                                st[h0 + h : h0 + h + 1] = s_rec
                                s_h = s_rec.astype(F32)
                out_all = round_bf16(
                    jnp.stack(
                        [jnp.concatenate(outs_by_h[h], axis=0) for h in range(vh)],
                        axis=1,
                    )
                )
            else:
                outs_by_h = [[None] * n for _ in range(vh)]
                for bb in range(n):
                    h0 = bb * vh
                    src = (
                        ((n - n // T + bb // T) if bb % T == 0 else bb - 1) * vh
                        if VER
                        else h0
                    )
                    cb = (bb % NCB) * 2 * kh
                    sb[cb : cb + kh] = colsk(k_all[bb])
                    sb[cb + kh : cb + 2 * kh] = colsk(q_all[bb])
                    eg = eg_all[bb, :, None, None]
                    beta2 = beta_all[bb, :, None]
                    v = v_all[bb]
                    for h in range(vh):
                        j = h // expand
                        kc_h = sb[cb + j : cb + j + 1]
                        s_h = st[src + h : src + h + 1].astype(F32) * eg[h : h + 1]
                        pred_h = jnp.sum(s_h * kc_h, axis=1)
                        delta_h = (v[h : h + 1] - pred_h) * beta2[h : h + 1]
                        s_h = s_h + kc_h * delta_h[:, None, :]
                        qc_h = sb[cb + kh + j : cb + kh + j + 1]
                        outs_by_h[h][bb] = jnp.sum(s_h * qc_h, axis=1)
                        st[h0 + h : h0 + h + 1] = s_h.astype(BF16)
                out_all = round_bf16(
                    jnp.stack(
                        [jnp.concatenate(outs_by_h[h], axis=0) for h in range(vh)],
                        axis=1,
                    )
                )
            if n < n_pad:
                out_all = jnp.pad(out_all, ((0, n_pad - n), (0, 0), (0, 0)))
            val = out_all * lax.rsqrt(
                jnp.mean(out_all * out_all, axis=-1, keepdims=True) + gp.eps
            )
            val = (gnw[None, None, :] * val.astype(BF16)).astype(F32)
            zz = zc.reshape(n_pad, vh, VD)
            scr["mix"][pl.ds(r0, n_pad), 0:Z] = round_bf16(
                val * gdn_gate_act(gp.gate)(zz)
            ).reshape(n_pad, Z)
            return
        row_i = lax.broadcasted_iota(I32, (n_pad, 1), 0)
        blk = jnp.zeros((n_pad, Z), F32)
        qn, kn = _qk_norms(uc, kh, KD, l2_eps)
        for bb in _row_order(n, T, VER):
            h0 = bb * vh
            q = jnp.concatenate([x[bb : bb + 1] for x in qn], axis=0)
            k = jnp.concatenate([x[bb : bb + 1] for x in kn], axis=0)
            v = uc[bb, 2 * kh * KD :].reshape(vh, VD)
            beta = round_bf16(jax.nn.sigmoid(bac[bb, 0:vh]))
            a = bac[bb, A_REL : A_REL + vh]
            decay = -jnp.exp(alog) * jax.nn.softplus(a + dtb)
            src = (
                ((n - n // T + bb // T) if bb % T == 0 else bb - 1) * vh if VER else h0
            )
            if not HEAD_MAJOR:
                # Default recurrence: whole-state update staged in `sb`.
                qc, kc_ = cols(q), cols(k)
                sb[...] = st[src : src + vh].astype(F32) * jnp.exp(decay)[:, None, None]
                pred = jnp.sum(sb[...] * kc_, axis=1)
                delta = (v - pred) * beta[:, None]
                sb[...] = sb[...] + kc_ * delta[:, None, :]
                out = round_bf16(jnp.sum(sb[...] * qc, axis=1))
                st[h0 : h0 + vh] = sb[...].astype(BF16)
            else:
                # Head-major recurrence (opt-in `GDNTunables.gdn_head_major`):
                # per-head update with `colsk` K/Q double-buffered in `sb`.
                cb = (bb % NCB) * 2 * kh
                sb[cb : cb + kh] = colsk(k)
                sb[cb + kh : cb + 2 * kh] = colsk(q)
                eg = jnp.exp(decay)[:, None, None]
                outs = []
                for h in range(vh):
                    j = h // expand
                    outs.append(
                        _head_update(
                            st,
                            src + h,
                            h0 + h,
                            eg[h : h + 1],
                            sb[cb + j : cb + j + 1],
                            sb[cb + kh + j : cb + kh + j + 1],
                            v[h : h + 1],
                            beta[h : h + 1, None],
                        )
                    )
                out = round_bf16(jnp.concatenate(outs, axis=0))
            blk = jnp.where(row_i == bb, out.reshape(1, Z), blk)
        # The gated norm of every row at once, after the state chains; pad rows stay 0.
        blk = jnp.concatenate(
            [
                _gated_norm(
                    blk[:, h * VD : (h + 1) * VD],
                    zc[:, h * VD : (h + 1) * VD],
                    gnw,
                    gp.eps,
                    gp.gate,
                )
                for h in range(vh)
            ],
            axis=1,
        )
        scr["mix"][pl.ds(r0, n_pad), 0:Z] = jnp.where(row_i < n, blk, 0.0)

    def chunk(j, carry):
        s = lax.rem(j, NRB)
        if "gdn_state" not in skip:
            with sc("gdn_rec_wait"):
                rec_chunk(ctx, gp, o, j, s, False).wait()
        if "gdn" not in skip:
            rows(pl.multiple_of(j * CB, CB), CB, s)
        if "gdn_state" not in skip:
            rec_chunk(ctx, gp, o, j, s, True).start()
            jp, jn = j - 1, j - 1 + NRB

            @pl.when(jnp.logical_and(j >= 1, jn < NCH))
            def _():
                sp = lax.rem(jp, NRB)
                rec_chunk(ctx, gp, o, jp, sp, True).wait()
                if TR:

                    @pl.when(jn == NF)
                    def _():
                        rec_chunk(ctx, gp, o, NF, sp, False).start()

                    @pl.when(jn < NF)
                    def _():
                        rec_chunk(ctx, gp, o, jn, sp, False).start()
                else:
                    rec_chunk(ctx, gp, o, jn, sp, False).start()

        return carry

    lax.fori_loop(0, NF, chunk, 0)
    if TR:
        s = NF % NRB
        if "gdn_state" not in skip:
            with sc("gdn_rec_wait"):
                rec_chunk(ctx, gp, o, NF, s, False).wait()
        if "gdn" not in skip:
            rows(NF * CB, TR, s)
        if "gdn_state" not in skip:
            rec_chunk(ctx, gp, o, NF, s, True).start()


# HIX-KERN K8 (`VLLM_TPU_MK_KERN_REC_SKIP`, default off): under live-row mode 1
# (`ExecSpec.live_rows == 1`, `VER=True`), skips pad requests' recurrence work
# using static per-request row offsets guarded by `pl.when(live)`.
KERN_REC_SKIP_ENV = "VLLM_TPU_MK_KERN_REC_SKIP"
# (B, T, vh) per traced flag-on recurrence (tests / engagement).
GDN_KSKIP_TRACES: list[tuple[int, int, int]] = []


def rec_skip_enabled() -> bool:
    """Reader for `VLLM_TPU_MK_KERN_REC_SKIP` (default off; strict bool)."""
    value = os.environ.get(KERN_REC_SKIP_ENV, "").strip().lower()
    if value in ("", "0", "false"):
        return False
    if value in ("1", "true"):
        return True
    raise ValueError(
        f"{KERN_REC_SKIP_ENV}={value!r}: must be unset, 0/false, or 1/true"
    )


def _k8_rec_skip(ctx: Any) -> bool:
    return (
        rec_skip_enabled()
        and int(getattr(ctx.ex, "live_rows", 0)) == 1
        and bool(ctx.ex.VER)
        and "live_rows" in ctx.extra
    )


def gdn_rec_kskip(ctx: Any, gp: GDNParams, u: Any, ybuf: Any, slot: Any) -> None:
    """Verify-row `gdn_rec` with pad requests skipped under `pl.when`."""
    del u
    ex = ctx.ex
    scr = ctx.scr
    B, T = ex.B, ex.T
    kh, vh, KD, VD = gp.kh, gp.vh, gp.KD, gp.VD
    QKV, Z, BA, A_OFF = gp.QKV, gp.Z, gp.BA, gp.A_OFF
    l2_eps = gp.l2_eps
    recb, sb = scr["recb"], scr["sbuf"]
    alog = ctx.sm(slot, "alog")[0, :vh]
    dtb = ctx.sm(slot, "dtb")[0, :vh]
    gnw = ctx.sm(slot, "gnorm")[0, :].astype(BF16)
    expand = vh // kh
    assert B % T == 0, (B, T)
    GDN_KSKIP_TRACES.append((B, T, vh))

    def cols(x):
        xc = jnp.swapaxes(jnp.broadcast_to(x[:, None, :], (kh, VD, KD)), 1, 2)
        return jnp.broadcast_to(xc[:, None], (kh, expand, KD, VD)).reshape(vh, KD, VD)

    use_vec_req = (
        gp.vec_rec and gp.vec_small and (T * kh) % 8 == 0 and (T * vh) % 8 == 0
    )

    def rows_vec(s_: int) -> None:
        b0 = s_ * T
        b0_blk = (b0 // 8) * 8
        off = b0 - b0_blk
        u_req = scr["ub"][s_, :, :][:T, :]
        q_req = u_req[:, : kh * KD].reshape(T * kh, KD)
        k_req = u_req[:, kh * KD : 2 * kh * KD].reshape(T * kh, KD)
        q_req = (
            q_req
            * lax.rsqrt(jnp.sum(q_req * q_req, axis=-1, keepdims=True) + l2_eps)
            * (KD**-0.5)
        ).reshape(T, kh, KD)
        k_req = (
            k_req * lax.rsqrt(jnp.sum(k_req * k_req, axis=-1, keepdims=True) + l2_eps)
        ).reshape(T, kh, KD)
        v_req = u_req[:, 2 * kh * KD :].reshape(T, vh, VD)
        yb_blk = ybuf[b0_blk : b0_blk + 8, :]
        yb_ba = yb_blk[off : off + T, BA : BA + gp.BA_PAD]
        a_rel = A_OFF - BA
        beta_req = round_bf16(jax.nn.sigmoid(yb_ba[:, 0:vh]))
        eg_req = jnp.exp(
            -jnp.exp(alog[None, :])
            * jax.nn.softplus(yb_ba[:, a_rel : a_rel + vh] + dtb[None, :])
        )
        st_cur = recb[b0 * vh : (b0 + 1) * vh].astype(F32)
        outs_req = []
        for t_ in range(T):
            b = b0 + t_
            qc, kc_ = cols(q_req[t_]), cols(k_req[t_])
            st_cur = st_cur * eg_req[t_, :, None, None]
            pred = jnp.sum(st_cur * kc_, axis=1)
            delta = (v_req[t_] - pred) * beta_req[t_, :, None]
            st_cur = st_cur + kc_ * delta[:, None, :]
            outs_req.append(jnp.sum(st_cur * qc, axis=1))
            s_rec = st_cur.astype(BF16)
            recb[b * vh : (b + 1) * vh] = s_rec
            if t_ + 1 < T:
                st_cur = s_rec.astype(F32)
        out_req = round_bf16(jnp.stack(outs_req, axis=0))
        val = out_req * lax.rsqrt(
            jnp.mean(out_req * out_req, axis=-1, keepdims=True) + gp.eps
        )
        val = (gnw[None, None, :] * val.astype(BF16)).astype(F32)
        zz = yb_blk[off : off + T, QKV : QKV + Z].reshape(T, vh, VD)
        mix_req = round_bf16(val * gdn_gate_act(gp.gate)(zz)).reshape(T, Z)
        for t_ in range(T):
            scr["mix"][b0 + t_, :Z] = mix_req[t_]

    def rows(s_: int) -> None:
        if use_vec_req:
            rows_vec(s_)
            return
        for t_ in range(T):
            b = s_ * T + t_
            urow_ = scr["ub"][s_, t_ : t_ + 1, :]
            q = urow_[0, : kh * KD].reshape(kh, KD)
            k = urow_[0, kh * KD : 2 * kh * KD].reshape(kh, KD)
            v = urow_[0, 2 * kh * KD :].reshape(vh, VD)
            src = b if t_ == 0 else b - 1
            q = q * lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + l2_eps)
            q = q * KD**-0.5
            k = k * lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + l2_eps)
            qc, kc_ = cols(q), cols(k)
            beta = round_bf16(jax.nn.sigmoid(ybuf[b, BA : BA + vh]))
            a = ybuf[b, A_OFF : A_OFF + vh]
            decay = -jnp.exp(alog) * jax.nn.softplus(a + dtb)
            sb[...] = (
                recb[src * vh : (src + 1) * vh].astype(F32)
                * jnp.exp(decay)[:, None, None]
            )
            pred = jnp.sum(sb[...] * kc_, axis=1)
            delta = (v - pred) * beta[:, None]
            sb[...] = sb[...] + kc_ * delta[:, None, :]
            out = round_bf16(jnp.sum(sb[...] * qc, axis=1))
            recb[b * vh : (b + 1) * vh] = sb[...].astype(BF16)
            val = out * lax.rsqrt(
                jnp.mean(out * out, axis=-1, keepdims=True) + gp.eps
            )
            val = (gnw[None, :] * val.astype(BF16)).astype(F32)
            zz = ybuf[b, QKV : QKV + Z].reshape(vh, VD)
            scr["mix"][b, :Z] = round_bf16(val * gdn_gate_act(gp.gate)(zz)).reshape(Z)

    for s in range(B // T):
        live = ctx.extra["live_rows"][s * T] != 0
        pl.when(live)(lambda s=s: rows(s))

        @pl.when(jnp.logical_not(live))
        def _(s=s):
            for t_ in range(T):
                scr["mix"][s * T + t_, :Z] = jnp.zeros((Z,), scr["mix"].dtype)
