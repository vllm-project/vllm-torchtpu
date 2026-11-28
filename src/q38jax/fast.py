"""Fast prefill: one shard_map over the 8-device axis.

Residual stream (HC, 4 x 2560) and QSA are sequence-parallel (T/8 tokens per device; QSA keeps
all 24 heads local so the sparse KV gather is per local query). GDN is head-parallel on the
all-gathered tokens (2 qk / 6 v heads per device). MoE: experts split 64 per device.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from q38jax import config as C
from q38jax import reference as R
from q38jax.config import BF16, F32, FP8
from q38jax import layout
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


_HI = jax.lax.Precision.HIGHEST
# CPU tests set this; anvil compiles for TPU on CPU hosts, so the backend can't decide it.
PALLAS_INTERPRET = False


def _tri_inv(a: jax.Array) -> jax.Array:
    """(I + a)^-1 for strictly lower a [..., c, c]: recursive block inversion, matmuls only.

    With T = D^-1 over b-blocks and E the coupling inside each 2b-block, (D + E)^-1 = T - T E T.
    """
    c = a.shape[-1]
    i = jnp.arange(c)
    t = jnp.broadcast_to(jnp.eye(c, dtype=F32), a.shape)
    b = 1
    while b < c:
        m = (i[:, None] // (2 * b) == i[None, :] // (2 * b)) & (i[:, None] // b != i[None, :] // b)
        e = jnp.where(m, a, 0.0)
        t = t - jnp.matmul(t, jnp.matmul(e, t, precision=_HI), precision=_HI)
        b *= 2
    return t


def _gdn_prep(q, k, v, g, beta, chunk: int):
    """Chunk-parallel WY terms. q, k [T, Hk, DK] (scaled q), v [T, Hv, DV], g/beta [T, Hv] f32.

    Returns w, qg [n, Hv, c, DK], u [n, Hv, c, DV], kdt [n, Hv, DK, c], qk [n, Hv, c, c] (all f32),
    glast [n * Hv] f32. v heads are grouped [Hk, rep] so q / k are never repeated.
    """
    t, hk, dk = k.shape
    hv = v.shape[1]
    rep, n = hv // hk, t // chunk
    rs = lambda a: a.reshape(n, chunk, *a.shape[1:]).swapaxes(1, 2)  # [n, H, c, ...]
    q, k = rs(q.astype(F32)), rs(k.astype(F32))  # [n, Hk, c, DK]
    v = rs(v.astype(F32)).reshape(n, hk, rep, chunk, -1)
    g, beta = rs(g).reshape(n, hk, rep, chunk), rs(beta).reshape(n, hk, rep, chunk)
    gc = jnp.cumsum(g, -1)
    low = jnp.tril(jnp.ones((chunk, chunk), bool))
    decay = jnp.exp(jnp.where(low, gc[..., :, None] - gc[..., None, :], -jnp.inf))
    kk = jnp.einsum("nhid,nhjd->nhij", k, k)[:, :, None]
    strict = jnp.tril(jnp.ones((chunk, chunk), bool), -1)
    tinv = _tri_inv(jnp.where(strict, beta[..., :, None] * kk * decay, 0.0))
    eg = jnp.exp(gc)
    w = jnp.einsum("nhrij,nhrjd->nhrid", tinv, (beta * eg)[..., None] * k[:, :, None])
    u = jnp.einsum("nhrij,nhrjd->nhrid", tinv, beta[..., None] * v)
    qk = jnp.einsum("nhid,nhjd->nhij", q, k)[:, :, None] * decay
    qg = q[:, :, None] * eg[..., None]
    kdt = jnp.swapaxes(k[:, :, None] * jnp.exp(gc[..., -1:] - gc)[..., None], -1, -2)
    hvs = lambda a: a.reshape(n, hv, *a.shape[3:])
    return hvs(w), hvs(qg), hvs(u), hvs(kdt), hvs(qk), eg[..., -1].reshape(n * hv)


def _gdn_scan_kernel(gl_ref, w_ref, qg_ref, u_ref, kdt_ref, qk_ref, s0_ref, o_ref, s_ref, st_scr):
    i = pl.program_id(0)
    nb, hv = w_ref.shape[:2]

    @pl.when(i == 0)
    def _():
        st_scr[...] = s0_ref[...]

    mx = w_ref.dtype  # MXU operand dtype; state and accumulation stay f32
    dot = lambda a, b: jnp.dot(a.astype(mx), b.astype(mx), preferred_element_type=F32)
    for c in range(nb):
        for h in range(hv):  # unrolled: the 6 independent head chains interleave
            st = st_scr[h]  # S^T [DK, DV]
            vn = u_ref[c, h] - dot(w_ref[c, h], st)
            o_ref[c, h] = (dot(qg_ref[c, h], st) + dot(qk_ref[c, h], vn)).astype(o_ref.dtype)
            st_scr[h] = gl_ref[(i * nb + c) * hv + h] * st + dot(kdt_ref[c, h], vn)

    @pl.when(i == pl.num_programs(0) - 1)
    def _():
        s_ref[...] = st_scr[...]


def gdn_chunked(q, k, v, g, beta, s0, chunk: int = 64, block: int = 4):
    """q, k [T, Hk, DK] (scaled q), v [T, Hv, DV], g/beta [T, Hv] f32, s0 [Hv, DV, DK] f32.

    Returns o [T, Hv, DV] bf16 and the new state. The serial chunk recurrence runs in one Pallas
    kernel with S^T resident in VMEM; block chunks per grid step amortize step overhead.
    """
    t, hv, dv = v.shape
    dk = k.shape[-1]
    n = t // chunk
    w, qg, u, kdt, qk, gl = _gdn_prep(q, k, v, g, beta, chunk)
    if os.environ.get("Q38JAX_GDN_BF16", "0") == "1":  # EXPERIMENT knob, remove
        w, qg, kdt, qk = (a.astype(BF16) for a in (w, qg, kdt, qk))
    blk = lambda *s: pl.BlockSpec((block, hv, *s), lambda i: (i, 0, 0, 0))
    full = pl.BlockSpec((hv, dk, dv), lambda i: (0, 0, 0))
    o, st = pl.pallas_call(
        _gdn_scan_kernel,
        grid=(n // block,),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM), blk(chunk, dk), blk(chunk, dk),
                  blk(chunk, dv), blk(dk, chunk), blk(chunk, chunk), full],
        out_specs=[blk(chunk, dv), full],
        out_shape=[jax.ShapeDtypeStruct((n, hv, chunk, dv), BF16),
                   jax.ShapeDtypeStruct((hv, dk, dv), F32)],
        scratch_shapes=[pltpu.VMEM((hv, dk, dv), F32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        interpret=PALLAS_INTERPRET,
    )(gl, w, qg, u, kdt, qk, jnp.swapaxes(s0, -1, -2))
    return o.swapaxes(1, 2).reshape(t, hv, dv), jnp.swapaxes(st, -1, -2)


def gdn_local(a_full, w, cq, ck, cv, ssm):
    """a_full [T, H]; local heads: 2 qk, 6 v. Returns gated y [T, 6 * DV] bf16 and new states."""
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
    o, ssm = gdn_chunked(q.astype(F32) * C.DK ** -0.5, k, v, g, beta, ssm)
    of = o.astype(F32)
    y = of * jax.lax.rsqrt(jnp.mean(of * of, -1, keepdims=True) + C.EPS) * w["norm"].astype(F32)
    y = _bf(y * jax.nn.sigmoid(z.astype(F32))).reshape(t, hv * C.DV)
    return y, cq, ck, cv, ssm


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
# MoE: all-gather tokens, local experts, reduce-scatter (v1)


def moe_local(m_in, w):
    tl = m_in.shape[0]
    d = jax.lax.axis_index(AX)
    e_loc = w["w13"].shape[0]
    r = _bf(mm(m_in, w["router"])).astype(F32)
    p = jax.nn.softmax(r, -1)
    tw, ti = jax.lax.top_k(p, C.TOPK)
    tw = tw / jnp.sum(tw, -1, keepdims=True)
    x_all = jax.lax.all_gather(m_in, AX, tiled=True)  # [T, H]
    ti_all = jax.lax.all_gather(ti, AX, tiled=True)
    tw_all = jax.lax.all_gather(tw, AX, tiled=True)
    t = x_all.shape[0]
    le = ti_all.reshape(-1) - d * e_loc
    mine = (le >= 0) & (le < e_loc)
    key = jnp.where(mine, le, e_loc)
    order = jnp.argsort(key)
    rows = (jnp.arange(t * C.TOPK) // C.TOPK)[order]
    gs = jnp.bincount(key, length=e_loc + 1).astype(jnp.int32)
    xs = x_all[rows]
    w13 = jnp.concatenate([R.dequant_w(w["w13"], w["w13_s"]).astype(BF16),
                           jnp.zeros((1,) + w["w13"].shape[1:], BF16)], 0)
    w2 = jnp.concatenate([R.dequant_w(w["w2"], w["w2_s"]).astype(BF16),
                          jnp.zeros((1,) + w["w2"].shape[1:], BF16)], 0)
    xq, xs_s = R.quant_act(xs)
    xd = _bf((xq.astype(F32).reshape(xs.shape[0], -1, C.QBLOCK) * xs_s[..., None]).reshape(xs.shape))
    gu = jax.lax.ragged_dot(xd, w13, gs, preferred_element_type=F32)
    h = _bf(jax.nn.silu(gu[:, : C.FF]) * gu[:, C.FF :])
    hq, hs = R.quant_act(h)
    hd = _bf((hq.astype(F32).reshape(h.shape[0], -1, C.QBLOCK) * hs[..., None]).reshape(h.shape))
    y = jax.lax.ragged_dot(hd, w2, gs, preferred_element_type=F32)
    y = y * jnp.where(mine[order], tw_all.reshape(-1)[order], 0.0)[:, None]
    routed = jnp.zeros((t, C.H), F32).at[rows].add(y)
    routed = jax.lax.psum_scatter(routed, AX, scatter_dimension=0, tiled=True)  # [Tl, H]
    sgu = mm(m_in, w["sw13"])
    sh = _bf(jax.nn.silu(sgu[:, : C.SHARED_FF]) * sgu[:, C.SHARED_FF :])
    shared = mm(sh, w["sw2"]) * jax.nn.sigmoid(mm(m_in, w["sgate"]))
    return _bf(routed + shared)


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
                y, cq, ck, cv, ss = gdn_local(a_full, w, st["conv_q"][gi], st["conv_k"][gi],
                                              st["conv_v"][gi], st["gdn_ssm"][gi])
            # y back to token-parallel (12.6 MB bf16) instead of reduce-scattering f32 partials.
            with jax.named_scope("gdn_rs"):
                y_sp = jax.lax.all_to_all(y, AX, split_axis=0, concat_axis=1, tiled=True)
            with jax.named_scope("gdn"):
                out = _bf(mm(y_sp, w["wout"]))
            for name, val in zip(("conv_q", "conv_k", "conv_v", "gdn_ssm"), (cq, ck, cv, ss)):
                st[name] = st[name].at[gi].set(val)
            gi += 1
        with jax.named_scope("hc"):
            x = R.hc_combine(x, out, inj_a)
            m_in, inj_m = R.hc_mix(x, jax.tree.map(lambda a: a[1], hc))
        with jax.named_scope("moe"):
            pend = (moe_local(m_in, jax.tree.map(lambda a: a[l], weights["moe"])), inj_m)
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
