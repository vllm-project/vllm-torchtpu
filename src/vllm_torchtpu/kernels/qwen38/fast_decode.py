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
"""Fast MTP verify step (decode): one shard_map over the 8 devices, sequence-owner
layout (decode_layout). Each device runs its own B / 8 sequences' VERIFY tokens through
HC, GDN, QSA and PLE locally; only MoE crosses devices (qsa_decode, moe_decode).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38 import decode_layout as D
from vllm_torchtpu.kernels.qwen38 import hc_kernel, layout
from vllm_torchtpu.kernels.qwen38.config import BF16, F32
from vllm_torchtpu.kernels.qwen38.decode_layout import VERIFY, Geom
from vllm_torchtpu.kernels.qwen38.layout import AX
from vllm_torchtpu.kernels.qwen38.moe_decode import moe_decode
from vllm_torchtpu.kernels.qwen38.numerics import bf16, gemma_rms, hc_combine, l2n, mm
from vllm_torchtpu.kernels.qwen38.qsa_decode import qsa_decode
from vllm_torchtpu.kernels.qwen38.stacked_mm import wmm, wmm_many

_HI = jax.lax.Precision.HIGHEST

# GDN: replay + verify as one chunk of 2 * VERIFY tokens (WY form; masked log tokens
# are no-ops)


def conv_rows(xp: jax.Array, cw: jax.Array) -> jax.Array:
    """Causal depthwise conv + silu: xp [Bl, CONV_HIST + n, D] (history first), cw
    [4, D]."""
    n = xp.shape[1] - D.CONV_HIST
    acc = sum(cw[j].astype(F32) * xp[:, j : j + n].astype(F32) for j in range(C.CONV_K))
    return bf16(jax.nn.silu(acc))


def split_qkv(xc: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Conv outputs [..., CONV_DIM] -> l2-normed q, k [..., HK, DK], v [..., HV, DV]."""
    lead = xc.shape[:-1]
    q = l2n(xc[..., : C.KEY_DIM].reshape(lead + (C.HK, C.DK)))
    k = l2n(xc[..., C.KEY_DIM : 2 * C.KEY_DIM].reshape(lead + (C.HK, C.DK)))
    return q, k, xc[..., 2 * C.KEY_DIM :].reshape(lead + (C.HV, C.DV))


def gate_beta(ba: jax.Array, w: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
    """ba [..., 2 * HV] bf16 (b | a projections) -> decay g, beta [..., HV] f32."""
    b, a = ba[..., : C.HV].astype(F32), ba[..., C.HV :].astype(F32)
    g = -jnp.exp(w["A_log"].astype(F32)) * jax.nn.softplus(a + w["dt_bias"].astype(F32))
    return g, jax.nn.sigmoid(b)


def _split_dot(st: jax.Array, x: jax.Array) -> jax.Array:
    """st [Bl, HV, DV, DK] f32 times bf16-exact x [Bl, n, HV, DK] -> [Bl, n, HV, DV]:
    two single bf16 passes (hi / lo halves of st) instead of a six-pass f32 dot."""
    hi = st.astype(BF16)
    lo = (st - hi.astype(F32)).astype(BF16)
    xb = x.astype(BF16)

    def dot(a: jax.Array) -> jax.Array:
        return jnp.einsum("bhvk,bthk->bthv", a, xb, preferred_element_type=F32)

    return dot(hi) + dot(lo)


def _mm_hi(x: jax.Array, y: jax.Array) -> jax.Array:
    return jnp.einsum("bhts,bhsr->bhtr", x, y, precision=_HI)


def delta_chunk(
    ssm: jax.Array,
    k_log: jax.Array,
    v_log: jax.Array,
    g_log: jax.Array,
    b_log: jax.Array,
    n_acc: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """ssm [Bl, HV, DV, DK]; log / verify q, k [Bl, VERIFY, HK, DK] (bf16, l2-normed),
    v [Bl, VERIFY, HV, DV], g, beta [Bl, VERIFY, HV]. Returns (state after the n_acc
    accepted log tokens, verify o bf16). (I + A)^-1 of the strictly lower A by its exact
    product form (A^8 = 0)."""
    rep = C.HV // C.HK
    n = 2 * VERIFY
    kk = jnp.repeat(jnp.concatenate([k_log, k], 1), rep, axis=2)  # [Bl, n, HV, DK]
    qq = jnp.repeat(q, rep, axis=2)
    vv = jnp.concatenate([v_log, v], 1).astype(F32)
    live = jnp.concatenate(
        [
            jnp.arange(VERIFY)[None] < n_acc[:, None],
            jnp.ones((n_acc.shape[0], VERIFY), bool),
        ],
        1,
    )[:, :, None]
    gg = jnp.where(live, jnp.concatenate([g_log, g], 1), 0.0)
    bb = jnp.where(live, jnp.concatenate([b_log, beta], 1), 0.0)
    cum = jnp.cumsum(gg, 1)  # [Bl, n, HV]
    sp = _split_dot(ssm, jnp.concatenate([kk, qq], 1))
    sk, sq = sp[:, :n], sp[:, n:] * C.DK**-0.5
    kf, qf = kk.astype(F32), qq.astype(F32) * C.DK**-0.5
    ti = jnp.arange(n)
    dec = jnp.exp(cum[:, :, None, :] - cum[:, None, :, :])  # [Bl, t, s, HV]
    a = jnp.einsum("bthk,bshk->bhts", kf, kf, precision=_HI) * jnp.moveaxis(
        dec * bb[:, :, None, :], 3, 1
    )
    a = jnp.where((ti[:, None] > ti[None, :])[None, None], a, 0.0)  # [Bl, HV, t, s]
    eye = jnp.eye(n, dtype=F32)
    a2 = _mm_hi(a, a)
    tinv = _mm_hi(_mm_hi(eye - a, eye + a2), eye + _mm_hi(a2, a2))
    rhs = bb[..., None] * (vv - jnp.exp(cum)[..., None] * sk)  # [Bl, n, HV, DV]
    uu = jnp.einsum("bhts,bshv->bthv", tinv, rhs, precision=_HI)
    qk = jnp.einsum("bthk,bshk->btsh", qf, kf, precision=_HI) * dec[:, VERIFY:]
    qk = jnp.where((ti[VERIFY:, None] >= ti[None, :])[None, :, :, None], qk, 0.0)
    o = jnp.exp(cum[:, VERIFY:])[..., None] * sq + jnp.einsum(
        "btsh,bshv->bthv", qk, uu, precision=_HI
    )
    c = VERIFY - 1
    wu = jnp.exp(cum[:, c : c + 1] - cum[:, :VERIFY])[..., None] * uu[:, :VERIFY]
    st = jnp.exp(cum[:, c])[:, :, None, None] * ssm
    for s_ in range(VERIFY):  # rank-1 updates: a K = 4 dot would run 6 MXU passes
        st = st + wu[:, s_, :, :, None] * kf[:, s_, :, None, :]
    return st, o.astype(BF16)


def gdn_decode(
    a_in: jax.Array,
    w: dict[str, jax.Array],
    gi: int | jax.Array,
    conv: jax.Array,
    ba: jax.Array,
    ssm: jax.Array,
    n_acc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """GDN layer gi of stacked weights w (wb_t / wa_t as [L, HV, H]). Returns (out
    [T, H], new conv, new ba, committed ssm)."""
    bl = n_acc.shape[0]
    x = jnp.concatenate([wmm(a_in, w[n], gi, BF16) for n in ("wq", "wk", "wv")], -1)
    x = x.reshape(bl, VERIFY, C.CONV_DIM)
    z = wmm(a_in, w["wz"], gi, BF16).reshape(bl, VERIFY, C.HV, C.DV)
    ba_new = jnp.concatenate(wmm_many(a_in, (w["wb_t"], w["wa_t"]), gi, BF16), -1)
    ba_new = ba_new.reshape(bl, VERIFY, 2 * C.HV)
    lw = {
        k: w[k][gi] for k in ("conv_q", "conv_k", "conv_v", "A_log", "dt_bias", "norm")
    }
    cw = jnp.concatenate([lw["conv_q"], lw["conv_k"], lw["conv_v"]], -1)
    _, k_log, v_log = split_qkv(conv_rows(conv, cw))
    c3 = D.committed(conv, n_acc, D.CONV_HIST)
    xp = jnp.concatenate([c3, x], 1)
    q, k, v = split_qkv(conv_rows(xp, cw))
    g_log, b_log = gate_beta(ba, lw)
    g, beta = gate_beta(ba_new, lw)
    ssm, o = delta_chunk(ssm, k_log, v_log, g_log, b_log, n_acc, q, k, v, g, beta)
    of = o.astype(F32)
    y = of * jax.lax.rsqrt(jnp.mean(of * of, -1, keepdims=True) + C.EPS)
    y = y * lw["norm"].astype(F32)
    y = bf16(y * jax.nn.sigmoid(z.astype(F32))).reshape(bl * VERIFY, C.VAL_DIM)
    return wmm(y, w["wout"], gi, BF16), xp, ba_new, ssm


# PLE (layer 1): per sequence on its committed conv inputs


def _ple_seq(
    x: jax.Array, ple_e: jax.Array, w: dict[str, jax.Array], conv_state: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """x [T, HS], ple_e [T, H], conv_state [PLE_HIST, HS] bf16 (oldest first)."""
    t = x.shape[0]
    key = bf16(mm(ple_e, w["wkey"])).reshape(t, C.S, C.H)
    value = bf16(mm(ple_e, w["wval"]))  # [T, H]
    kn = bf16(gemma_rms(key, w["norm_key"].reshape(C.S, C.H)))
    qn = bf16(gemma_rms(x.reshape(t, C.S, C.H), w["norm_query"].reshape(C.S, C.H)))
    dot = bf16(jnp.sum(bf16(kn.astype(F32) * qn.astype(F32)).astype(F32), -1))
    d = bf16(dot.astype(F32) / C.H**0.5).astype(F32)
    mag = bf16(jnp.sqrt(jnp.maximum(jnp.abs(d), 1e-6))).astype(F32)
    gs = bf16(jax.nn.sigmoid(jnp.sign(d) * mag))
    gated = bf16(gs.astype(F32)[:, :, None] * value.astype(F32)[:, None, :])
    cin = bf16(gemma_rms(gated, w["norm_conv"].reshape(C.S, C.H))).reshape(t, C.HS)
    cp = jnp.concatenate([conv_state, cin], 0)  # [PLE_HIST + T, HS]
    cw = w["conv"].astype(F32)  # [4, HS]; tap 3 is the current token
    acc = sum(
        cw[k] * cp[k * C.PLE_DIL : k * C.PLE_DIL + t].astype(F32)
        for k in range(C.PLE_CONV_K)
    )
    conv = jax.nn.silu(bf16(acc).astype(F32))
    out = bf16(
        bf16(gated.reshape(t, C.HS).astype(F32) + conv).astype(F32) + x.astype(F32)
    )
    return out, cp[t:]


def ple_layer(
    x: jax.Array,
    ple_e: jax.Array,
    w: dict[str, jax.Array],
    hist: jax.Array,
    n_acc: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """x [Bl * VERIFY, HS], ple_e [Bl * VERIFY, H], hist [Bl, PLE_HIST + VERIFY, HS].
    Returns (out, new hist)."""
    bl = n_acc.shape[0]
    c9 = D.committed(hist, n_acc, D.PLE_HIST)

    def sp(a: jax.Array) -> jax.Array:
        return a.reshape((bl, VERIFY) + a.shape[1:])

    out, tail = jax.vmap(lambda xb, eb, cb: _ple_seq(xb, eb, w, cb))(
        sp(x), sp(ple_e), c9
    )
    return out.reshape(x.shape), jnp.concatenate([c9, tail[:, -VERIFY:]], 1)


# Whole step


class _Carry(NamedTuple):
    x: jax.Array
    pend: tuple[jax.Array, jax.Array] | None
    kv: jax.Array  # flat_pages caches, written in place
    kc: jax.Array
    kr: jax.Array
    conv: jax.Array
    ba: jax.Array
    ssm: jax.Array


def _layer(
    c: _Carry,
    weights: dict,
    geom: Geom,
    li: int | jax.Array,
    j: int,
    ctx: jax.Array,
    n_acc: jax.Array,
) -> _Carry:
    """Layer li = QSA_EVERY * p + j (li may be traced; j, its place in the period, is
    static)."""
    pi = li // C.QSA_EVERY
    pend = c.pend or (None, None)
    with jax.named_scope("hc"):
        x, a_in, inj_a = hc_kernel.combine_mix(c.x, *pend, weights["hc"], (li, 0))
    if C.is_qsa(j):
        with jax.named_scope("qsa"):
            out, kv, kc, kr_p = qsa_decode(
                a_in, weights["qsa"], pi, c.kv, c.kc, geom, c.kr[pi], ctx, n_acc
            )
        kr = jax.lax.dynamic_update_index_in_dim(c.kr, kr_p, pi, 0)
        c = c._replace(kv=kv, kc=kc, kr=kr)
    else:
        gi = (C.QSA_EVERY - 1) * pi + j
        with jax.named_scope("gdn"):
            out, cv, ba, ss = gdn_decode(
                a_in, weights["gdn"], gi, c.conv[gi], c.ba[gi], c.ssm[gi], n_acc
            )

        def upd(a: jax.Array, v: jax.Array) -> jax.Array:
            return jax.lax.dynamic_update_index_in_dim(a, v, gi, 0)

        c = c._replace(conv=upd(c.conv, cv), ba=upd(c.ba, ba), ssm=upd(c.ssm, ss))
    with jax.named_scope("hc"):
        x, m_in, inj_m = hc_kernel.combine_mix(x, out, inj_a, weights["hc"], (li, 1))
    with jax.named_scope("moe"):
        moe = moe_decode(m_in, weights["moe"], li)
    return c._replace(x=x, pend=(moe, inj_m))


def _body(
    weights: dict,
    state: dict[str, jax.Array],
    ids: jax.Array,
    ple_e: jax.Array,
    ctx: jax.Array,
    n_acc: jax.Array,
    bad: jax.Array,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    nq = weights["qsa"]["wo"].shape[0]
    bl = ctx.shape[0]
    kv, kc = D.flat_pages(state["kv"]), D.flat_pages(state["kc"])
    geom = Geom.of(kv, kc, nq, bl)
    with jax.named_scope("embed"):
        e = jax.lax.all_to_all(weights["embed"][ids.reshape(-1)], AX, 0, 1, tiled=True)
    nl = weights["hc"]["norm"].shape[0]
    per = C.QSA_EVERY
    moe = weights["moe"]
    gdn = weights["gdn"]

    def sc(a: jax.Array) -> jax.Array:  # expert scales [L, slots, 1, N]: one row each
        return a[:, :, None, :]

    weights = dict(
        weights,
        hc=dict(weights["hc"], norm=weights["hc"]["norm"][..., None, :]),
        gdn=dict(
            gdn, wb_t=jnp.swapaxes(gdn["wb"], 1, 2), wa_t=jnp.swapaxes(gdn["wa"], 1, 2)
        ),
        moe=dict(
            moe,
            sgate=jnp.swapaxes(moe["sgate"], 1, 2),
            w13_s=sc(moe["w13_s"]),
            w2_s=sc(moe["w2_s"]),
        ),
    )
    c = _Carry(
        jnp.tile(layout.poison(e, bad), (1, C.S)),
        None,
        kv,
        kc,
        state["kr"],
        state["conv"],
        state["gdn_ba"],
        state["gdn_ssm"],
    )
    ple_hist = state["ple"]
    for li in range(per):
        if li == C.PLE_LAYER:
            with jax.named_scope("ple"):
                xp = c.x if c.pend is None else hc_combine(c.x, *c.pend)
                xp, ple_hist = ple_layer(xp, ple_e, weights["ple"], ple_hist, n_acc)
            c = c._replace(x=xp, pend=None)
        c = _layer(c, weights, geom, li, li, ctx, n_acc)

    def period(p: jax.Array, c: _Carry) -> _Carry:
        for j in range(per):
            c = _layer(c, weights, geom, per * p + j, j, ctx, n_acc)
        return c

    c = jax.lax.fori_loop(1, nl // per, period, c)
    for li in range(nl // per * per, nl):
        c = _layer(c, weights, geom, li, li % per, ctx, n_acc)
    if c.pend is None:
        raise ValueError(f"{nl} layers: no MoE output to combine")
    moe_out, inj = c.pend
    with jax.named_scope("hc"):
        _, h, _ = hc_kernel.combine_mix(
            c.x, moe_out, inj, weights["final"], emit_x=False
        )
    new = dict(
        state,
        kv=c.kv.reshape(state["kv"].shape),
        kc=c.kc.reshape(state["kc"].shape),
        kr=c.kr,
        conv=c.conv,
        gdn_ba=c.ba,
        gdn_ssm=c.ssm,
        ple=ple_hist,
    )
    return layout.poison(h, bad), new


def decode_step(
    weights: dict,
    state: dict[str, jax.Array],
    ids: jax.Array,
    ple_e: jax.Array,
    ctx: jax.Array,
    n_acc: jax.Array,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Under the caller's mesh. ids [B, VERIFY]. Returns (h [B * VERIFY, H], new
    state)."""
    layers = weights["hc"]["norm"].shape[0]
    batch = ids.shape[0]
    max_len = state["kv"].shape[2] * layout.SP_PAGE // D.slots_of(batch)
    sspec = D.state_specs(None, batch, max_len, layers)
    wspec = layout.weight_specs(None, layers, weights["moe"]["router"].shape[-1])
    bad = D.check_step(ctx, n_acc, ids, max_len)
    f = jax.shard_map(
        _body,
        in_specs=(wspec, sspec, P(), P(AX), P(AX), P(AX), P()),
        out_specs=(P(AX), sspec),
        check_vma=False,
    )
    return f(weights, state, ids, ple_e, ctx, n_acc, bad)
