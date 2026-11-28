"""Fast prefill: one shard_map over the 8-device axis.

Residual stream (HC, 4 x 2560) and QSA are sequence-parallel (T/8 tokens per device; QSA keeps
all 24 heads local so the sparse KV gather is per local query). GDN is head-parallel on the
all-gathered tokens (2 qk / 6 v heads per device). MoE: experts split 64 per device.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from q38jax import config as C
from q38jax import reference as R
from q38jax.config import F32, FP8
from q38jax import layout, moe
from q38jax.layout import AX

_bf = R._bf
mm = R.mm


# ---------------------------------------------------------------------------------------------
# GDN, head-parallel, chunked delta rule (WY form)


def _conv(x, state, w):
    """Causal depthwise conv, kernel 4, then silu. x [T, D], state [3, D], w [4, D]."""
    t = x.shape[0]
    xp = jnp.concatenate([state, x], 0)
    acc = sum(w[j].astype(F32) * xp[j : j + t].astype(F32) for j in range(C.CONV_K))
    return _bf(jax.nn.silu(acc)), xp[t:]


def gdn_chunked(q, k, v, g, beta, s0, chunk: int = 64):
    """q, k [T, Hv, DK] (scaled q), v [T, Hv, DV], g/beta [T, Hv] f32, s0 [Hv, DV, DK] f32."""
    t, hv, dk = k.shape
    n = t // chunk
    rs = lambda a: a.reshape(n, chunk, *a.shape[1:]).swapaxes(1, 2)  # [n, Hv, c, ...]
    q, k, v = rs(q.astype(F32)), rs(k.astype(F32)), rs(v.astype(F32))
    g, beta = rs(g), rs(beta)  # [n, Hv, c]
    gc = jnp.cumsum(g, -1)
    tri = jnp.tril(jnp.ones((chunk, chunk), bool), -1)
    decay = jnp.exp(jnp.where(tri | jnp.eye(chunk, dtype=bool), gc[..., :, None] - gc[..., None, :], -jnp.inf))
    kk = jnp.einsum("nhid,nhjd->nhij", k, k)
    a = jnp.where(tri, beta[..., :, None] * kk * decay, 0.0)
    eye = jnp.eye(chunk, dtype=F32)
    tinv = jax.scipy.linalg.solve_triangular(eye + a, jnp.broadcast_to(eye, a.shape), lower=True)
    w = jnp.einsum("nhij,nhjd->nhid", tinv, (beta * jnp.exp(gc))[..., None] * k)
    u = jnp.einsum("nhij,nhjd->nhid", tinv, beta[..., None] * v)
    qk = jnp.einsum("nhid,nhjd->nhij", q, k) * decay  # i >= j via decay mask
    qg = q * jnp.exp(gc)[..., None]
    kd = k * jnp.exp(gc[..., -1:] - gc)[..., None]
    glast = jnp.exp(gc[..., -1])

    def step(s, xs):
        w_, u_, qk_, qg_, kd_, gl_ = xs
        vn = u_ - jnp.einsum("hid,hvd->hiv", w_, s)
        o = jnp.einsum("hid,hvd->hiv", qg_, s) + jnp.einsum("hij,hjv->hiv", qk_, vn)
        s = gl_[:, None, None] * s + jnp.einsum("hiv,hid->hvd", vn, kd_)
        return s, o

    s, o = jax.lax.scan(step, s0, (w, u, qk, qg, kd, glast))  # o [n, Hv, c, DV]
    return o.swapaxes(1, 2).reshape(t, hv, -1), s


def gdn_local(a_full, w, cq, ck, cv, ssm):
    """a_full [T, H]; local heads: 2 qk, 6 v. Returns partial out [T, H] f32 and new states."""
    t = a_full.shape[0]
    hk, hv = cq.shape[-1] // C.DK, cv.shape[-1] // C.DV
    xq, cq = _conv(_bf(mm(a_full, w["wq"])), cq, w["conv_q"])
    xk, ck = _conv(_bf(mm(a_full, w["wk"])), ck, w["conv_k"])
    xv, cv = _conv(_bf(mm(a_full, w["wv"])), cv, w["conv_v"])
    z = _bf(mm(a_full, w["wz"])).reshape(t, hv, C.DV)
    b = _bf(mm(a_full, w["wb"])).astype(F32)
    a = _bf(mm(a_full, w["wa"])).astype(F32)
    q = R._l2n(xq.reshape(t, hk, C.DK))
    k = R._l2n(xk.reshape(t, hk, C.DK))
    v = xv.reshape(t, hv, C.DV)
    g = -jnp.exp(w["A_log"].astype(F32)) * jax.nn.softplus(a + w["dt_bias"].astype(F32))
    beta = jax.nn.sigmoid(b)
    rep = hv // hk
    qv = jnp.repeat(q, rep, axis=1).astype(F32) * C.DK ** -0.5
    kv = jnp.repeat(k, rep, axis=1)
    o, ssm = gdn_chunked(qv, kv, v, g, beta, ssm)
    o = _bf(o)
    of = o.astype(F32)
    y = of * jax.lax.rsqrt(jnp.mean(of * of, -1, keepdims=True) + C.EPS) * w["norm"].astype(F32)
    y = _bf(y * jax.nn.sigmoid(z.astype(F32))).reshape(t, hv * C.DV)
    return mm(y, w["wout"]), cq, ck, cv, ssm


# ---------------------------------------------------------------------------------------------
# QSA, sequence-parallel


def qsa_local(a_in, w, kv_k, kv_v, kc, c0, pos_l, q_block: int = 128):
    """a_in [Tl, H] local tokens; caches replicated (every device writes the same chunk)."""
    tl = a_in.shape[0]
    q_all = mm(a_in, w["wq"]).reshape(tl, C.NQ, 2, C.HD)
    q = R.rope(_bf(R.gemma_rms(_bf(q_all[:, :, 0]), w["q_norm"])), pos_l)
    gate = _bf(q_all[:, :, 1])
    k = R.rope(_bf(R.gemma_rms(_bf(mm(a_in, w["wk"]).reshape(tl, C.NKV, C.HD)), w["k_norm"])), pos_l)
    v = _bf(mm(a_in, w["wv"]).reshape(tl, C.NKV, C.HD))
    idx = mm(a_in, w["widx"])
    qi = _bf(R.rope(_bf(R.gemma_rms(_bf(idx[:, : C.NIDX * C.DIDX].reshape(tl, C.NIDX, C.DIDX)),
                                    w["iq_norm"])), pos_l))
    k_raw = _bf(idx[:, C.NIDX * C.DIDX :])
    g = tl // C.COMPRESS
    pooled = _bf(jnp.mean(k_raw.astype(F32).reshape(g, C.COMPRESS, C.DIDX), 1))
    gpos = pos_l[:: C.COMPRESS]
    kc_l = _bf(R.rope(_bf(R.gemma_rms(pooled, w["ik_norm"])), gpos))
    k_all = jax.lax.all_gather(k.astype(FP8), AX, tiled=True)
    v_all = jax.lax.all_gather(v.astype(FP8), AX, tiled=True)
    kc_all = jax.lax.all_gather(kc_l, AX, tiled=True)
    kv_k = jax.lax.dynamic_update_slice(kv_k, k_all, (c0, 0, 0))
    kv_v = jax.lax.dynamic_update_slice(kv_v, v_all, (c0, 0, 0))
    kc = jax.lax.dynamic_update_slice(kc, kc_all, (c0 // C.COMPRESS, 0))

    n_groups = kc.shape[0]
    kb = min(C.TOPK_BLOCKS, n_groups)
    q8 = q.astype(FP8).astype(F32)
    scale = C.HD ** -0.5

    def one_block(args):
        qb, qib, gb, pb = args
        vis = (pb + 1) // C.COMPRESS
        sc = jnp.einsum("bhd,gd->bhg", qib, kc, preferred_element_type=F32)
        sc = jnp.sum(jax.nn.relu(sc), 1)
        gid = jnp.arange(n_groups, dtype=jnp.int32)
        sc = jnp.where(gid[None, :] < vis[:, None], sc, -jnp.inf)
        top_s, top_g = jax.lax.top_k(sc, kb)
        ok = top_s > -jnp.inf
        toks = (top_g[:, :, None] * C.COMPRESS + jnp.arange(C.COMPRESS, dtype=jnp.int32))
        toks = toks.reshape(qb.shape[0], kb * C.COMPRESS)
        tok_ok = jnp.repeat(ok, C.COMPRESS, axis=1)
        tail = vis[:, None] * C.COMPRESS + jnp.arange(C.COMPRESS - 1, dtype=jnp.int32)
        toks = jnp.concatenate([toks, tail], 1)
        valid = jnp.concatenate([tok_ok, tail <= pb[:, None]], 1)
        toks = jnp.where(valid, toks, 0)
        kk = kv_k[toks]  # [Bq, SEL, NKV, HD] fp8
        vv = kv_v[toks]
        qg = qb.reshape(-1, C.NKV, C.NQ // C.NKV, C.HD)
        s = jnp.einsum("bjhd,bsjd->bjhs", qg, kk.astype(F32)) * scale
        s = jnp.where(valid[:, None, None, :], s, -jnp.inf)
        o = jnp.einsum("bjhs,bsjd->bjhd", jax.nn.softmax(s, -1), vv.astype(F32))
        o = _bf(o.reshape(-1, C.NQ, C.HD))
        return _bf(o.astype(F32) * jax.nn.sigmoid(gb.astype(F32)))

    q_block = min(q_block, tl)
    nb = tl // q_block
    blocks = (q8.reshape(nb, q_block, C.NQ, C.HD), qi.reshape(nb, q_block, C.NIDX, C.DIDX),
              gate.reshape(nb, q_block, C.NQ, C.HD), pos_l.reshape(nb, q_block))
    y = jax.lax.map(one_block, blocks).reshape(tl, C.NQ * C.HD)
    return _bf(mm(y, w["wo"])), kv_k, kv_v, kc


# ---------------------------------------------------------------------------------------------
# MoE: all-gather fp8 tokens, local experts in Pallas (q38jax.moe), bf16 reduce-scatter


def moe_local(m_in, w, layer: int):
    """w: layer-stacked MoE weights; the Pallas BlockSpecs index the layer (no weight copy)."""
    d = jax.lax.axis_index(AX)
    e_loc = w["w13"].shape[1]
    tw, ti = moe.route(_bf(mm(m_in, w["router"][layer])).astype(F32))
    xq, xs = R.quant_act(m_in)  # per token, so quantizing before the gather matches the reference
    ti_all = jax.lax.all_gather(ti, AX, tiled=True)
    tw_all = jax.lax.all_gather(tw, AX, tiled=True)
    t = ti_all.shape[0]
    plan = moe.plan(ti_all, tw_all, d * e_loc, e_loc)
    rows = moe.invert(plan)
    if moe.fp8_mxu():
        xp = jax.lax.all_gather(moe.pack_fp8_rows(xq, xs), AX, tiled=True)
        y = moe.expert_ffn8(xp, plan, rows, w["w13"], w["w13_s"], w["w2"], w["w2_s"], layer)
    else:
        xq_all = jax.lax.all_gather(xq, AX, tiled=True)
        xs_all = jax.lax.all_gather(xs, AX, tiled=True)
        xd = _bf((xq_all.astype(F32).reshape(t, -1, C.QBLOCK) * xs_all[..., None]).reshape(t, C.H))
        y = moe.expert_ffn(moe.pack_rows(xd), plan, rows, w["w13"], w["w13_s"], w["w2"],
                           w["w2_s"], layer)
    # Part q combines the q-th slice of every device's tokens, so its reduce-scatter can run
    # while part q + 1 combines.
    tl = m_in.shape[0]
    per_dev = tl // moe.TT
    ns = moe.nsplit() if tl % moe.TT == 0 and per_dev >= moe.nsplit() else 1
    parts = []
    for q in range(ns):
        sl = range(q * per_dev // ns, (q + 1) * per_dev // ns)
        tiles = (np.arange(t // moe.TT) if ns == 1 else
                 np.array([dv * per_dev + j for dv in range(t // tl) for j in sl]))
        parts.append(jax.lax.psum_scatter(moe.combine(y, plan, t, tiles), AX,
                                          scatter_dimension=0, tiled=True))
    routed = jnp.concatenate(parts, 0)  # [Tl, H]
    sgu = mm(m_in, w["sw13"][layer])
    sh = _bf(jax.nn.silu(sgu[:, : C.SHARED_FF]) * sgu[:, C.SHARED_FF :])
    shared = mm(sh, w["sw2"][layer]) * jax.nn.sigmoid(mm(m_in, w["sgate"][layer]))
    return _bf(routed.astype(F32) + shared)


# ---------------------------------------------------------------------------------------------
# PLE, sequence-parallel (dilated conv takes a 9-row halo from the previous device)


def ple_local(x, ple_e, w, conv_state):
    tl = x.shape[0]
    d = jax.lax.axis_index(AX)
    n = jax.lax.psum(1, AX)
    key = _bf(mm(ple_e, w["wkey"])).reshape(tl, C.S, C.H)
    value = _bf(mm(ple_e, w["wval"]))
    kn = _bf(R.gemma_rms(key, w["norm_key"].reshape(C.S, C.H)))
    qn = _bf(R.gemma_rms(x.reshape(tl, C.S, C.H), w["norm_query"].reshape(C.S, C.H)))
    dd = _bf(_bf(jnp.sum(_bf(kn.astype(F32) * qn.astype(F32)).astype(F32), -1)).astype(F32)
             / C.H ** 0.5).astype(F32)
    gs = _bf(jax.nn.sigmoid(jnp.sign(dd) * _bf(jnp.sqrt(jnp.maximum(jnp.abs(dd), 1e-6))).astype(F32)))
    gated = _bf(gs.astype(F32)[:, :, None] * value.astype(F32)[:, None, :])
    cin = _bf(R.gemma_rms(gated, w["norm_conv"].reshape(C.S, C.H))).reshape(tl, C.HS)
    tail = cin[-C.PLE_STATE :]
    prev = jax.lax.ppermute(tail, AX, [(i, (i + 1) % 8) for i in range(8)])
    halo = jnp.where(d == 0, conv_state, prev)
    cp = jnp.concatenate([halo, cin], 0)
    cw = w["conv"].astype(F32)
    acc = sum(cw[k] * cp[k * C.PLE_DIL : k * C.PLE_DIL + tl].astype(F32) for k in range(C.PLE_CONV_K))
    conv = jax.nn.silu(_bf(acc).astype(F32))
    out = _bf(_bf(gated.reshape(tl, C.HS).astype(F32) + conv).astype(F32) + x.astype(F32))
    new_state = jax.lax.psum(jnp.where(d == n - 1, tail, jnp.zeros_like(tail)), AX)
    return out, new_state


# ---------------------------------------------------------------------------------------------


def _body(weights, state, e_l, ple_e_l, c0):
    tl = e_l.shape[0]
    d = jax.lax.axis_index(AX)
    pos_l = c0 + d * tl + jnp.arange(tl, dtype=jnp.int32)
    n_layers = weights["hc"]["norm"].shape[0]
    x = jnp.tile(e_l, (1, C.S))
    st = dict(state)
    pend = None
    qi = gi = 0
    for l in range(n_layers):
        hc = jax.tree.map(lambda a: a[l], weights["hc"])
        if pend is not None:
            x = R.hc_combine(x, *pend)
        if l == C.PLE_LAYER:
            with jax.named_scope("ple"):
                x, st["ple_conv"] = ple_local(x, ple_e_l, weights["ple"], st["ple_conv"])
        with jax.named_scope("hc"):
            a_in, inj_a = R.hc_mix(x, jax.tree.map(lambda a: a[0], hc))
        if C.is_qsa(l):
            w = jax.tree.map(lambda a: a[qi], weights["qsa"])
            with jax.named_scope("qsa"):
                out, k_, v_, kc_ = qsa_local(a_in, w, st["kv_k"][qi], st["kv_v"][qi],
                                             st["kc"][qi], c0, pos_l)
            st["kv_k"] = st["kv_k"].at[qi].set(k_)
            st["kv_v"] = st["kv_v"].at[qi].set(v_)
            st["kc"] = st["kc"].at[qi].set(kc_)
            qi += 1
        else:
            w = jax.tree.map(lambda a: a[gi], weights["gdn"])
            with jax.named_scope("gdn_ag"):
                a_full = jax.lax.all_gather(a_in, AX, tiled=True)
            with jax.named_scope("gdn"):
                part, cq, ck, cv, ss = gdn_local(a_full, w, st["conv_q"][gi], st["conv_k"][gi],
                                                 st["conv_v"][gi], st["gdn_ssm"][gi])
            with jax.named_scope("gdn_rs"):
                out = _bf(jax.lax.psum_scatter(part, AX, scatter_dimension=0, tiled=True))
            for name, val in zip(("conv_q", "conv_k", "conv_v", "gdn_ssm"), (cq, ck, cv, ss)):
                st[name] = st[name].at[gi].set(val)
            gi += 1
        with jax.named_scope("hc"):
            x = R.hc_combine(x, out, inj_a)
            m_in, inj_m = R.hc_mix(x, jax.tree.map(lambda a: a[1], hc))
        with jax.named_scope("moe"):
            pend = (moe_local(m_in, weights["moe"], l), inj_m)
    x = R.hc_combine(x, *pend)
    h, _ = R.hc_mix(x, weights["final"], inject=False)
    return h, st


def prefill(weights: dict, state: dict, ids: jax.Array, ple_e: jax.Array, c0: jax.Array):
    """Under the caller's mesh context (anvil sets it; tests use jax.set_mesh)."""
    layers = weights["hc"]["norm"].shape[0]
    experts = weights["moe"]["w13"].shape[1]
    max_len = state["kv_k"].shape[1]
    wspec = layout.weight_specs(None, layers, experts)
    sspec = layout.state_specs(None, max_len, layers)
    e = weights["embed"][ids]
    body_w = {k: v for k, v in weights.items() if k != "embed"}
    body_ws = {k: v for k, v in wspec.items() if k != "embed"}
    f = jax.shard_map(_body, in_specs=(body_ws, sspec, P(AX), P(AX), P()),
                      out_specs=(P(AX), sspec), check_vma=False)
    return f(body_w, state, e, ple_e, c0)
