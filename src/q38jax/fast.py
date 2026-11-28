"""Fast prefill: one shard_map over the 8-device axis.

Residual stream (HC, 4 x 2560) and QSA are sequence-parallel (T/8 tokens per device; QSA keeps
all 24 heads local so the sparse KV gather is per local query). GDN is head-parallel on the
all-gathered tokens (2 qk / 6 v heads per device). MoE: experts split 64 per device.
"""
from __future__ import annotations

import os
import itertools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from q38jax import config as C
from q38jax import reference as R
from q38jax.config import BF16, F32, FP8
from q38jax import hc_kernel, layout
from q38jax.layout import AX

_bf = R._bf
mm = R.mm


def _combine_mix(x, out, inj, p, idx: tuple[int, ...] = (), emit_x: bool = True):
    """Residual combine (skipped when out is None) then the HC mix of module p[idx]."""
    if os.environ.get("Q38JAX_HC_KERNEL", "1") == "1":  # read per trace: --env lands after import
        tm = int(os.environ.get("Q38JAX_HC_TM", "128"))
        return hc_kernel.combine_mix(x, out, inj, p, idx, emit_x, tm=tm,
                                     interpret=PALLAS_INTERPRET)
    if out is not None:
        x = R.hc_combine(x, out, inj)
    p = jax.tree.map(lambda a: a[idx], p)
    b, i = R.hc_mix(x, p, inject="wi" in p)
    return x, b, i


# ---------------------------------------------------------------------------------------------
# GDN, head-parallel, chunked delta rule (WY form)


def _conv(x, state, w):
    """Causal depthwise conv, kernel 4, then silu. x [T, D], state [3, D], w [4, D]."""
    t = x.shape[0]
    xp = jnp.concatenate([state, x], 0)
    acc = sum(w[j].astype(F32) * xp[j : j + t].astype(F32) for j in range(C.CONV_K))
    return _bf(jax.nn.silu(acc)), xp[t:]


# CPU tests set this; anvil compiles for TPU on CPU hosts, so the backend can't decide it.
PALLAS_INTERPRET = False


def _tri_inv(a: jax.Array) -> jax.Array:
    """(I + a)^-1 for strictly lower a [..., c, c]: recursive block inversion, batched matmuls.

    With T = D^-1 over b-blocks and E the coupling inside each 2b-block, (D + E)^-1 = T - T E T.
    bf16x3 (HIGH) is ~f32 here; one bf16 pass measurably raised the model's ref_err.
    """
    c = a.shape[-1]
    i = jnp.arange(c)
    r, cl = i[:, None], i[None, :]
    coupling = lambda b: (r // (2 * b) == cl // (2 * b)) & (r // b != cl // b)
    t = jnp.eye(c, dtype=F32) - jnp.where(coupling(1), a, 0.0)  # level 1: T = I, so T - E
    b = 2
    while b < c:
        e = jnp.where(coupling(b), a, 0.0)
        hi = jax.lax.Precision.HIGH
        t = t - jnp.matmul(t, jnp.matmul(e, t, precision=hi), precision=hi)
        b *= 2
    return t


def _wy_inverse(k, gc, beta):
    """T = (I + A)^-1 per chunk and v head, A = strict_lower(beta_i k_i.k_j exp(g_i - g_j)).

    k [T, Hk, DK] bf16, gc [n, c, Hv] chunk-local cumsum of g, beta [T, Hv]. Returns [n, Hv, c, c].
    """
    n, c, hv = gc.shape
    hk = k.shape[1]
    kc = k.reshape(n, c, hk, -1).swapaxes(1, 2)  # [n, Hk, c, DK]
    kk = jnp.einsum("nhid,nhjd->nhij", kc, kc, preferred_element_type=F32)  # exact: bf16 inputs
    g = gc.swapaxes(1, 2).reshape(n, hk, hv // hk, c)
    bt = beta.reshape(n, c, hv).swapaxes(1, 2).reshape(n, hk, hv // hk, c)
    strict = jnp.tril(jnp.ones((c, c), bool), -1)
    decay = jnp.exp(jnp.where(strict, g[..., :, None] - g[..., None, :], -jnp.inf))
    a = jnp.where(strict, bt[..., :, None] * kk[:, :, None] * decay, 0.0)
    return _tri_inv(a).reshape(n, hv, c, c)


def _gdn_kernel(q_ref, k_ref, v_ref, z_ref, t_ref, gr_ref, gcol_ref, bcol_ref, nw_ref, s0_ref,
                y_ref, s_ref, st_scr):
    """One grid step = nb chunks of c tokens, all heads; S^T [DK, DV] per v head stays in VMEM.

    Per chunk and v head (WY form, T from _wy_inverse): w = T (beta e^g k), u = T (beta v),
    vn = u - w S^T, o = (q e^g) S^T + (qk * decay) vn, S^T <- e^g_last S^T + (k e^(g_last-g))^T vn;
    y = rmsnorm(bf16(o)) * w_norm * sigmoid(z).
    """
    nb, hv, c = gr_ref.shape
    dk = C.DK
    rep = hv // (k_ref.shape[1] // dk)
    i = pl.program_id(0)

    @pl.when(i == 0)
    def _():
        st_scr[...] = s0_ref[...]

    row = jax.lax.broadcasted_iota(jnp.int32, (c, c), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (c, c), 1)
    low = row >= col
    dot = lambda a, b: jnp.dot(a, b, preferred_element_type=F32)
    for ci in range(nb):
        rows = pl.ds(ci * c, c)
        for hk in range(hv // rep):
            kq = k_ref[rows, pl.ds(hk * dk, dk)].astype(F32)
            qq = q_ref[rows, pl.ds(hk * dk, dk)].astype(F32) * dk ** -0.5
            qk = jax.lax.dot_general(qq, kq, (((1,), (1,)), ((), ())), preferred_element_type=F32)
            for r in range(rep):
                h = hk * rep + r
                gr = gr_ref[ci, pl.ds(h, 1), :]  # [1, c] chunk-local cumsum of g
                gcl = gcol_ref[ci, :, pl.ds(h, 1)]  # [c, 1] same values
                bc = bcol_ref[ci, :, pl.ds(h, 1)]
                decay = jnp.where(low, jnp.exp(jnp.where(low, gcl - gr, 0.0)), 0.0)
                t = t_ref[ci, h]
                eg = jnp.exp(gcl)
                w = dot(t, (bc * eg) * kq)
                u = dot(t, bc * v_ref[rows, pl.ds(h * dk, dk)].astype(F32))
                g_last = gr[:, c - 1 :]
                kd = kq * jnp.exp(g_last - gcl)
                st = st_scr[h]
                vn = u - dot(w, st)
                o = (dot(qq * eg, st) + dot(qk * decay, vn)).astype(BF16).astype(F32)
                y = o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + C.EPS) * nw_ref[...]
                zh = z_ref[rows, pl.ds(h * dk, dk)].astype(F32)
                y_ref[rows, pl.ds(h * dk, dk)] = (y * jax.nn.sigmoid(zh)).astype(y_ref.dtype)
                st_scr[h] = jnp.exp(g_last) * st + dot(kd.T, vn)

    @pl.when(i == pl.num_programs(0) - 1)
    def _():
        s_ref[...] = st_scr[...]


def gdn_chunked(q, k, v, z, g, beta, norm_w, s0, chunk: int = 128, block: int = 4):
    """q, k [T, Hk*DK] bf16 (l2-normed, q unscaled), v, z [T, Hv*DV] bf16, g/beta [T, Hv] f32,
    norm_w [DV], s0 [Hv, DV, DK] f32. Returns gated y [T, Hv*DV] bf16 and the new state.

    The WY inverse is batched over all chunks in XLA (64x64 matmuls underfill the MXU in-kernel);
    the rest runs in one Pallas kernel, block chunks per serial grid step; v head j uses qk head
    j // (Hv / Hk).
    """
    t, hv = g.shape
    dk, dv = C.DK, C.DV
    n = t // chunk
    gc = jnp.cumsum(g.reshape(n, chunk, hv), 1)  # [n, c, Hv]
    bcol = beta.reshape(n, chunk, hv)
    tinv = _wy_inverse(k.reshape(t, -1, dk), gc, beta)
    tok = lambda w: pl.BlockSpec((block * chunk, w), lambda i: (i, 0))
    per = lambda a, b: pl.BlockSpec((block, a, b), lambda i: (i, 0, 0))
    full = pl.BlockSpec((hv, dk, dv), lambda i: (0, 0, 0))
    o, st = pl.pallas_call(
        _gdn_kernel,
        grid=(n // block,),
        in_specs=[tok(q.shape[1]), tok(k.shape[1]), tok(v.shape[1]), tok(z.shape[1]),
                  pl.BlockSpec((block, hv, chunk, chunk), lambda i: (i, 0, 0, 0)),
                  per(hv, chunk), per(chunk, hv), per(chunk, hv),
                  pl.BlockSpec((1, dv), lambda i: (0, 0)), full],
        out_specs=[tok(v.shape[1]), full],
        out_shape=[jax.ShapeDtypeStruct(v.shape, BF16), jax.ShapeDtypeStruct((hv, dk, dv), F32)],
        scratch_shapes=[pltpu.VMEM((hv, dk, dv), F32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=PALLAS_INTERPRET,
    )(q, k, v, z, tinv, jnp.swapaxes(gc, 1, 2), gc, bcol, norm_w.astype(F32).reshape(1, dv),
      jnp.swapaxes(s0, -1, -2))
    return o, jnp.swapaxes(st, -1, -2)


def gdn_local(a_full, w, cq, ck, cv, ssm):
    """a_full [T, H]; local heads: 2 qk, 6 v. Returns gated y [T, 6 * DV] bf16 and new states."""
    t, hk = a_full.shape[0], cq.shape[-1] // C.DK
    names = ("wq", "wk", "wv", "wz", "wb", "wa")
    # One pass over a_full (42 MB) instead of six; the weight concat is ~10 MB.
    proj = _bf(mm(a_full, jnp.concatenate([w[n] for n in names], 1)))
    cuts = list(itertools.accumulate(w[n].shape[1] for n in names))[:-1]
    xq, xk, xv, z, b, a = jnp.split(proj, cuts, 1)
    xq, cq = _conv(xq, cq, w["conv_q"])
    xk, ck = _conv(xk, ck, w["conv_k"])
    xv, cv = _conv(xv, cv, w["conv_v"])
    b, a = b.astype(F32), a.astype(F32)
    q = R._l2n(xq.reshape(t, hk, C.DK)).reshape(t, hk * C.DK)
    k = R._l2n(xk.reshape(t, hk, C.DK)).reshape(t, hk * C.DK)
    g = -jnp.exp(w["A_log"].astype(F32)) * jax.nn.softplus(a + w["dt_bias"].astype(F32))
    beta = jax.nn.sigmoid(b)
    y, ssm = gdn_chunked(q, k, xv, z, g, beta, w["norm"], ssm)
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
        if l == C.PLE_LAYER:
            if pend is not None:
                x = R.hc_combine(x, *pend)
            with jax.named_scope("ple"):
                x, st["ple_conv"] = ple_local(x, ple_e_l, weights["ple"], st["ple_conv"])
            pend = None
        with jax.named_scope("hc"):
            x, a_in, inj_a = _combine_mix(x, *(pend or (None, None)), weights["hc"], (l, 0))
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
            x, m_in, inj_m = _combine_mix(x, out, inj_a, weights["hc"], (l, 1))
        with jax.named_scope("moe"):
            pend = (moe_local(m_in, jax.tree.map(lambda a: a[l], weights["moe"])), inj_m)
    with jax.named_scope("hc"):
        _, h, _ = _combine_mix(x, *pend, weights["final"], emit_x=False)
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
