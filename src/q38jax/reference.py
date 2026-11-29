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
"""Pure-JAX reference of one Qwen3.8 prefill chunk (single request, prior context c0).

The math definition the fast path is checked against.
Plain jnp, partitioned by GSPMD from the weight / state shardings; not tuned.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from q38jax import config as C
from q38jax import layout
from q38jax.config import BF16, F32, FP8


def _bf(x: jax.Array) -> jax.Array:
    return x.astype(BF16)


def to_fp8(x: jax.Array) -> jax.Array:
    """e4m3 with unit scale, saturating: a plain cast turns |x| > FP8_MAX into NaN.
    Calibrated k_scale / v_scale (real FP8 KV checkpoints) are not plumbed yet."""
    return jnp.clip(x, -C.FP8_MAX, C.FP8_MAX).astype(FP8)


def gemma_rms(x: jax.Array, w: jax.Array) -> jax.Array:
    """y = x * rsqrt(mean x^2 + eps) * (1 + w), fp32, over the last dim."""
    xf = x.astype(F32)
    return (
        xf
        * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + C.EPS)
        * (1.0 + w.astype(F32))
    )


def mm(x: jax.Array, w: jax.Array) -> jax.Array:
    return jnp.dot(x, w, preferred_element_type=F32)


# --------------------------------------------------------------------------------------
# Hyper-connections


def hc_norm(x: jax.Array, w: jax.Array) -> jax.Array:
    """Per-stream Gemma RMSNorm: x [T, HS] -> bf16 [T, S, H]."""
    t = x.shape[0]
    return _bf(gemma_rms(x.reshape(t, C.S, C.H), w.reshape(C.S, C.H)))


def hc_mix(x: jax.Array, p: dict, inject: bool = True):
    xn = hc_norm(x, p["norm"])
    flat = xn.reshape(x.shape[0], C.HS)
    u = _bf(jax.nn.silu(_bf(mm(flat, p["wd"])).astype(F32) / C.S))
    gate = jax.nn.sigmoid(_bf(mm(u, p["wu"])).astype(F32)).reshape(xn.shape)
    block_in = _bf(jnp.sum(gate * xn.astype(F32), axis=1) / C.S)
    inj = _bf(mm(flat, p["wi"])) if inject else None
    return block_in, inj


def hc_combine(x: jax.Array, out: jax.Array, inj: jax.Array) -> jax.Array:
    t = x.shape[0]
    alpha = 2.0 * jax.nn.sigmoid(inj.astype(F32) / C.S)  # [T, S]
    xs = (
        x.reshape(t, C.S, C.H).astype(F32)
        + out.astype(F32)[:, None, :] * alpha[:, :, None]
    )
    return _bf(xs).reshape(t, C.HS)


# --------------------------------------------------------------------------------------
# RoPE (NeoX on the first 64 dims)


def rope(x: jax.Array, pos: jax.Array) -> jax.Array:
    """x [T, ..., D] (D >= 64), pos [T] int32."""
    inv = 1.0 / (C.ROPE_THETA ** (jnp.arange(0, C.ROT, 2, dtype=F32) / C.ROT))
    ang = pos.astype(F32)[:, None] * inv[None, :]
    cos, sin = _bf(jnp.cos(ang)).astype(F32), _bf(jnp.sin(ang)).astype(F32)
    shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (C.ROT // 2,)
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    xf = x.astype(F32)
    x1, x2 = xf[..., : C.ROT // 2], xf[..., C.ROT // 2 : C.ROT]
    out = jnp.concatenate(
        [x1 * cos - x2 * sin, x2 * cos + x1 * sin, xf[..., C.ROT :]], -1
    )
    return out.astype(x.dtype)


# --------------------------------------------------------------------------------------
# QSA


def qsa_select(
    qib: jax.Array, kc: jax.Array, pb: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Top-min(512, G) groups per query (ties: lowest index): qib [Bq, NIDX, DIDX], kc
    [G, DIDX], pb [Bq] positions. Returns (groups, ok) [Bq, min(512, G)]."""
    n_groups = kc.shape[0]
    vis = (pb + 1) // C.COMPRESS
    sc = jnp.einsum("bhd,gd->bhg", qib.astype(F32), kc.astype(F32))
    sc = jnp.sum(jax.nn.relu(sc), 1)  # [Bq, G]
    gid = jnp.arange(n_groups, dtype=jnp.int32)
    sc = jnp.where(gid[None, :] < vis[:, None], sc, -jnp.inf)
    top_s, top_g = jax.lax.top_k(sc, min(C.TOPK_BLOCKS, n_groups))
    return top_g, top_s > -jnp.inf


def qsa_layer(a_in, w, kv_k, kv_v, kc, c0, pos, q_block: int = 256):
    """a_in [T, H] bf16; kv_k / kv_v [L, NKV, HD] fp8; kc [L/4, DIDX] bf16; returns out,
    caches."""
    t = a_in.shape[0]
    q_all = mm(a_in, w["wq"]).reshape(t, C.NQ, 2, C.HD)
    q = rope(_bf(gemma_rms(_bf(q_all[:, :, 0]), w["q_norm"])), pos)
    gate = _bf(q_all[:, :, 1])
    k = rope(
        _bf(gemma_rms(_bf(mm(a_in, w["wk"]).reshape(t, C.NKV, C.HD)), w["k_norm"])), pos
    )
    v = _bf(mm(a_in, w["wv"]).reshape(t, C.NKV, C.HD))
    kv_k = jax.lax.dynamic_update_slice(kv_k, to_fp8(k), (c0, 0, 0))
    kv_v = jax.lax.dynamic_update_slice(kv_v, to_fp8(v), (c0, 0, 0))

    idx = mm(a_in, w["widx"])
    qi = _bf(
        rope(
            _bf(
                gemma_rms(
                    _bf(idx[:, : C.NIDX * C.DIDX].reshape(t, C.NIDX, C.DIDX)),
                    w["iq_norm"],
                )
            ),
            pos,
        )
    )
    k_raw = _bf(idx[:, C.NIDX * C.DIDX :])  # [T, DIDX]
    # c0 % 4 == 0 (enforced by the caller): the chunk's groups start fresh.
    g = t // C.COMPRESS
    pooled = _bf(jnp.mean(k_raw.astype(F32).reshape(g, C.COMPRESS, C.DIDX), 1))
    gpos = c0 + jnp.arange(g, dtype=jnp.int32) * C.COMPRESS
    kc_new = _bf(rope(_bf(gemma_rms(pooled, w["ik_norm"])), gpos))
    kc = jax.lax.dynamic_update_slice(kc, kc_new, (c0 // C.COMPRESS, 0))

    n_groups = kc.shape[0]
    q8 = to_fp8(q).astype(F32)  # Q cast to e4m3 with unit scale against an fp8 KV cache
    scale = C.HD**-0.5
    kb = min(C.TOPK_BLOCKS, n_groups)

    def one_block(args):
        qb, qib, gb, pb = args  # [Bq, NQ, HD], [Bq, NIDX, DIDX], [Bq, NQ, HD], [Bq]
        vis = (pb + 1) // C.COMPRESS  # [Bq]
        top_g, ok = qsa_select(qib, kc, pb)
        toks = top_g[:, :, None] * C.COMPRESS + jnp.arange(C.COMPRESS, dtype=jnp.int32)
        toks = toks.reshape(qb.shape[0], kb * C.COMPRESS)
        tok_ok = jnp.repeat(ok, C.COMPRESS, axis=1)
        tail = vis[:, None] * C.COMPRESS + jnp.arange(C.COMPRESS - 1, dtype=jnp.int32)
        tail_ok = tail <= pb[:, None]
        toks = jnp.concatenate([toks, tail], 1)  # [Bq, SEL]
        valid = jnp.concatenate([tok_ok, tail_ok], 1)
        toks = jnp.where(valid, toks, 0)
        kk = kv_k[toks].astype(F32)  # [Bq, SEL, NKV, HD]
        vv = kv_v[toks].astype(F32)
        qg = qb.reshape(-1, C.NKV, C.NQ // C.NKV, C.HD)
        s = jnp.einsum("bjhd,bsjd->bjhs", qg, kk) * scale
        s = jnp.where(valid[:, None, None, :], s, -jnp.inf)
        o = jnp.einsum("bjhs,bsjd->bjhd", jax.nn.softmax(s, -1), vv)
        o = _bf(o.reshape(-1, C.NQ, C.HD))
        return _bf(o.astype(F32) * jax.nn.sigmoid(gb.astype(F32)))

    q_block = min(q_block, t)
    nb = t // q_block
    blocks = (
        q8.reshape(nb, q_block, C.NQ, C.HD),
        qi.reshape(nb, q_block, C.NIDX, C.DIDX),
        gate.reshape(nb, q_block, C.NQ, C.HD),
        pos.reshape(nb, q_block),
    )
    y = jax.lax.map(one_block, blocks).reshape(t, C.NQ * C.HD)
    return _bf(mm(y, w["wo"])), kv_k, kv_v, kc


# --------------------------------------------------------------------------------------
# GDN


def _l2n(x):
    xf = x.astype(F32)
    return _bf(xf * jax.lax.rsqrt(jnp.sum(xf * xf, -1, keepdims=True) + 1e-6))


def gdn_layer(a_in, w, conv_state, ssm_state):
    """conv_state (q, k, v) each [3, dim] bf16 (oldest first), ssm_state [HV, DV, DK]
    f32."""
    t = a_in.shape[0]
    x = _bf(
        jnp.concatenate([mm(a_in, w["wq"]), mm(a_in, w["wk"]), mm(a_in, w["wv"])], -1)
    )
    z = _bf(mm(a_in, w["wz"])).reshape(t, C.HV, C.DV)
    b = _bf(mm(a_in, w["wb"]))
    a = _bf(mm(a_in, w["wa"]))
    xp = jnp.concatenate([jnp.concatenate(conv_state, -1), x], 0)  # [3 + T, CONV_DIM]
    cw = jnp.concatenate([w["conv_q"], w["conv_k"], w["conv_v"]], -1).astype(
        F32
    )  # [4, CONV_DIM]
    acc = sum(cw[j] * xp[j : j + t].astype(F32) for j in range(C.CONV_K))
    xc = _bf(jax.nn.silu(acc))
    new_conv = (
        xp[t:, : C.KEY_DIM],
        xp[t:, C.KEY_DIM : 2 * C.KEY_DIM],
        xp[t:, 2 * C.KEY_DIM :],
    )
    q = _l2n(xc[:, : C.KEY_DIM].reshape(t, C.HK, C.DK))
    k = _l2n(xc[:, C.KEY_DIM : 2 * C.KEY_DIM].reshape(t, C.HK, C.DK))
    v = xc[:, 2 * C.KEY_DIM :].reshape(t, C.HV, C.DV)
    gl = -jnp.exp(w["A_log"].astype(F32)) * jax.nn.softplus(
        a.astype(F32) + w["dt_bias"].astype(F32)
    )
    beta = jax.nn.sigmoid(b.astype(F32))
    rep = C.HV // C.HK
    qv = (
        jnp.repeat(q, rep, axis=1).astype(F32) * C.DK**-0.5
    )  # value head j uses qk head j // 3
    kv = jnp.repeat(k, rep, axis=1).astype(F32)

    def step(st, inp):
        qt, kt, vt, gt, bt = inp  # [HV, DK], [HV, DK], [HV, DV], [HV], [HV]
        st = st * jnp.exp(gt)[:, None, None]
        u = bt[:, None] * (vt.astype(F32) - jnp.einsum("hvk,hk->hv", st, kt))
        st = st + u[:, :, None] * kt[:, None, :]
        return st, _bf(jnp.einsum("hvk,hk->hv", st, qt))

    ssm_state, o = jax.lax.scan(step, ssm_state, (qv, kv, v, gl, beta))  # o [T, HV, DV]
    of = o.astype(F32)
    y = (
        of
        * jax.lax.rsqrt(jnp.mean(of * of, -1, keepdims=True) + C.EPS)
        * w["norm"].astype(F32)
    )
    y = _bf(y * jax.nn.sigmoid(z.astype(F32))).reshape(t, C.VAL_DIM)
    return _bf(mm(y, w["wout"])), new_conv, ssm_state


# --------------------------------------------------------------------------------------
# MoE (routed experts as the q38mm baseline serves them: fp8 weights with
# per-output-channel scales; dynamic per-row fp8 activations, intermediates and expert
# outputs)


def rowquant(x: jax.Array):
    """bf16 [N, K] -> (fp8 [N, K], f32 scale [N, 1]); bf16 multiply by the bf16 inverse
    scale, zero row where the scale is unusable (the baseline kernel's rowquant_fp8)."""
    x = x.astype(BF16)
    s = jnp.max(jnp.abs(x), -1, keepdims=True).astype(F32) / C.FP8_MAX
    ok = jnp.isfinite(s) & (s > 0)
    s = jnp.where(ok, s, 0.0)
    sinv = jnp.where(ok, 1.0 / jnp.where(ok, s, 1.0), 0.0).astype(BF16)
    return jnp.where(ok, x * sinv, jnp.zeros_like(x)).astype(FP8), s


def fp8_linear_grouped(x, wq, ws, group_sizes, row_expert):
    """Rows of x sorted by expert; per-row fp8 activations x per-channel fp8 weights,
    f32 out."""
    xq, xs = rowquant(x)
    acc = jax.lax.ragged_dot(
        xq.astype(F32), wq.astype(F32), group_sizes, preferred_element_type=F32
    )
    return acc * xs * ws[row_expert]


def moe_layer(x, w):
    e = w["router"].shape[-1]
    w = {
        k: layout.canonical_experts(v, e) if k in layout.MOE_KEYS else v
        for k, v in w.items()
    }
    t = x.shape[0]
    r = _bf(mm(x, w["router"])).astype(F32)
    p = jax.nn.softmax(r, -1)
    tw, ti = jax.lax.top_k(p, C.TOPK)
    tw = tw / jnp.sum(tw, -1, keepdims=True)
    flat_e = ti.reshape(-1)
    order = jnp.argsort(flat_e)
    rows = (jnp.arange(t * C.TOPK) // C.TOPK)[order]
    gs = jnp.bincount(flat_e, length=w["w13"].shape[0]).astype(jnp.int32)
    ex = flat_e[order]
    gu = fp8_linear_grouped(x[rows], w["w13"], w["w13_s"], gs, ex)
    h = _bf(jax.nn.silu(gu[:, : C.FF]) * gu[:, C.FF :])
    y = _bf(fp8_linear_grouped(h, w["w2"], w["w2_s"], gs, ex))  # [T*K, H]
    yq, ys = rowquant(y)  # expert outputs cross the EP wire as per-row fp8
    y = yq.astype(F32) * (ys * tw.reshape(-1)[order][:, None])
    routed = _bf(jnp.zeros((t, C.H), F32).at[rows].add(y))
    sgu = mm(x, w["sw13"])
    sh = _bf(jax.nn.silu(sgu[:, : C.SHARED_FF]) * sgu[:, C.SHARED_FF :])
    shared = mm(sh, w["sw2"]) * jax.nn.sigmoid(mm(x, w["sgate"]))
    return _bf(routed.astype(F32) + shared)


# --------------------------------------------------------------------------------------
# PLE (table lookup is host-side in serving: the looked-up rows arrive as ple_e [T, H])


def ple_layer(x, ple_e, w, conv_state):
    """x [T, HS]; conv_state [9, HS] bf16 (oldest first)."""
    t = x.shape[0]
    key = _bf(mm(ple_e, w["wkey"])).reshape(t, C.S, C.H)
    value = _bf(mm(ple_e, w["wval"]))  # [T, H]
    kn = _bf(gemma_rms(key, w["norm_key"].reshape(C.S, C.H)))
    qn = _bf(gemma_rms(x.reshape(t, C.S, C.H), w["norm_query"].reshape(C.S, C.H)))
    d = _bf(
        _bf(jnp.sum(_bf(kn.astype(F32) * qn.astype(F32)).astype(F32), -1)).astype(F32)
        / C.H**0.5
    ).astype(F32)
    gs = _bf(
        jax.nn.sigmoid(
            jnp.sign(d) * _bf(jnp.sqrt(jnp.maximum(jnp.abs(d), 1e-6))).astype(F32)
        )
    )
    gated = _bf(gs.astype(F32)[:, :, None] * value.astype(F32)[:, None, :])  # [T, S, H]
    cin = _bf(gemma_rms(gated, w["norm_conv"].reshape(C.S, C.H))).reshape(t, C.HS)
    cp = jnp.concatenate([conv_state, cin], 0)  # [9 + T, HS]
    cw = w["conv"].astype(F32)  # [4, HS]; tap 3 is the current token
    acc = sum(
        cw[k] * cp[k * C.PLE_DIL : k * C.PLE_DIL + t].astype(F32)
        for k in range(C.PLE_CONV_K)
    )
    conv = jax.nn.silu(_bf(acc).astype(F32))
    out = _bf(
        _bf(gated.reshape(t, C.HS).astype(F32) + conv).astype(F32) + x.astype(F32)
    )
    return out, cp[t:]


# --------------------------------------------------------------------------------------
# Whole chunk


def prefill(
    weights: dict, state: dict, ids: jax.Array, ple_e: jax.Array, c0: jax.Array
):
    """One chunk of T tokens after c0 cached ones (c0, T multiples of 1024: QSA caches
    are written in whole DCP page pairs). Returns (h [T, H], new state)."""
    t = ids.shape[0]
    n_layers = weights["hc"]["norm"].shape[0]
    if n_layers < C.QSA_EVERY:
        raise ValueError(
            f"{n_layers} layers: needs >= {C.QSA_EVERY} (a QSA and a GDN layer)"
        )
    pos = c0 + jnp.arange(t, dtype=jnp.int32)
    bad = layout.any_bad(
        layout.check_chunk(c0, t, layout.max_len_of(state["kv"][0])),
        layout.check_ids(ids),
    )
    x = jnp.tile(layout.poison(weights["embed"][ids], bad), (1, C.S))
    st = dict(state)

    def layer(x, pend, st: dict, li, j: int):
        """Layer li = QSA_EVERY * p + j (li may be traced; j, its place in the period,
        is static)."""
        p = li // C.QSA_EVERY
        hc = jax.tree.map(lambda a: a[li], weights["hc"])
        st = dict(st)
        if pend is not None:
            x = hc_combine(x, *pend)
        if isinstance(li, int) and li == C.PLE_LAYER:
            x, st["ple_conv"] = ple_layer(x, ple_e, weights["ple"], st["ple_conv"])
        a_in, inj_a = hc_mix(x, jax.tree.map(lambda a: a[0], hc))
        if C.is_qsa(j):
            w = jax.tree.map(lambda a: a[p], weights["qsa"])
            kv, kc = st["kv"][p], st["kc"][p]
            k0, v0 = layout.kv_tokens(kv)
            out, k_, v_, kc_ = qsa_layer(a_in, w, k0, v0, layout.kc_groups(kc), c0, pos)
            k_, v_ = (jax.lax.dynamic_slice_in_dim(a, c0, t) for a in (k_, v_))
            st["kv"] = st["kv"].at[p].set(layout.kv_write(kv, k_, v_, c0))
            st["kc"] = (
                st["kc"]
                .at[p]
                .set(
                    layout.kc_write(
                        kc,
                        jax.lax.dynamic_slice_in_dim(
                            kc_, c0 // C.COMPRESS, t // C.COMPRESS
                        ),
                        c0,
                    )
                )
            )
        else:
            gi = (C.QSA_EVERY - 1) * p + j
            w = jax.tree.map(lambda a: a[gi], weights["gdn"])
            cs = (st["conv_q"][gi], st["conv_k"][gi], st["conv_v"][gi])
            out, cv_, ss_ = gdn_layer(a_in, w, cs, st["gdn_ssm"][gi])
            for name, val in zip(("conv_q", "conv_k", "conv_v"), cv_):
                st[name] = st[name].at[gi].set(val)
            st["gdn_ssm"] = st["gdn_ssm"].at[gi].set(ss_)
        x = hc_combine(x, out, inj_a)
        m_in, inj_m = hc_mix(x, jax.tree.map(lambda a: a[1], hc))
        return (
            x,
            (moe_layer(m_in, jax.tree.map(lambda a: a[li], weights["moe"])), inj_m),
            st,
        )

    # Period 0 unrolled (no pending combine at layer 0, PLE before layer 1's mix), then
    # one loop over the remaining periods: the same layer math, compiled once.
    per = C.QSA_EVERY
    pend = None
    for li in range(per):
        x, pend, st = layer(x, pend, st, li, li)

    def period(p, carry):
        x, pend, st = carry
        for j in range(per):
            x, pend, st = layer(x, pend, st, per * p + j, j)
        return x, pend, st

    x, pend, st = jax.lax.fori_loop(1, n_layers // per, period, (x, pend, st))
    for li in range(n_layers // per * per, n_layers):
        x, pend, st = layer(x, pend, st, li, li % per)
    x = hc_combine(x, *pend)
    h, _ = hc_mix(x, weights["final"], inject=False)
    return layout.poison(h, bad), st
