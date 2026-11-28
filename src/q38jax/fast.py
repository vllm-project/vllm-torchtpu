"""Fast prefill: one shard_map over the 8-device axis.

Residual stream (HC, 4 x 2560) and QSA are sequence-parallel (T/8 tokens per device; QSA keeps
all 24 heads local so the sparse KV gather is per local query). GDN is head-parallel on the
all-gathered tokens (2 qk / 6 v heads per device). MoE: experts split 64 per device.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from q38jax import config as C
from q38jax import reference as R
from q38jax.config import BF16, F32, FP8
from q38jax import layout
from q38jax import qsa_kernels as K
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


_LANES = 128
_SPARSE_BUCKETS = (1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536)  # indexer width per query block


def _count_ge(key: jax.Array, t: jax.Array) -> jax.Array:
    """key [B, G] int32, t [B, n] -> [B, n] counts of key >= t."""
    return jnp.sum((key[:, :, None] >= t[:, None, :]).astype(jnp.int32), 1)


def _kth_key(key: jax.Array, kv: jax.Array) -> jax.Array:
    """Largest t >= 0 with count(key >= t) >= kv, per row; 2-bit radix search, 16 count passes."""
    t = jnp.zeros(kv.shape, jnp.int32)
    hi = t | (1 << 30)
    t = jnp.where(_count_ge(key, hi[:, None])[:, 0] >= kv, hi, t)
    digits = jnp.arange(1, 4, dtype=jnp.int32)
    for b in range(28, -1, -2):
        c = _count_ge(key, t[:, None] | (digits[None, :] << b))  # non-increasing in the digit
        t = t | (jnp.sum((c >= kv[:, None]).astype(jnp.int32), 1) << b)
    return t


def _compact(m: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
    """Indices of the first k Trues of each row of m [B, G] (G % 128 == 0). Returns (idx, ok) [B, k]."""
    b, g = m.shape
    nc = g // _LANES
    mc = m.reshape(b, nc, _LANES).astype(BF16)
    incl = jnp.cumsum(jnp.sum(mc, -1, dtype=jnp.int32), -1)  # [B, nc]
    slot = jnp.arange(k, dtype=jnp.int32)[None, :, None]
    before = incl[:, None, :] <= slot  # [B, k, nc]: chunks wholly before the slot
    j = jnp.sum(before.astype(jnp.int32), -1)
    r = slot[..., 0] - jnp.max(jnp.where(before, incl[:, None, :], 0), -1)
    onehot = (j[:, :, None] == jnp.arange(nc, dtype=jnp.int32)).astype(BF16)
    rows = jnp.einsum("bkc,bcl->bkl", onehot, mc, preferred_element_type=F32).astype(BF16)  # slot's chunk
    tri = jnp.triu(jnp.ones((_LANES, _LANES), BF16))
    cum = jnp.einsum("bkl,lm->bkm", rows, tri, preferred_element_type=F32).astype(jnp.int32)
    lane = jnp.sum((cum <= r[:, :, None]).astype(jnp.int32), -1)
    return j * _LANES + lane, slot[..., 0] < incl[:, -1:]


def select_groups(qib: jax.Array, kc: jax.Array, vis: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Exact top-min(512, vis) indexer groups per query (ties: lowest index), as an unordered set.

    qib [B, NIDX, DIDX] bf16, kc [G, DIDX] (G = width the caller bounded to cover vis), vis [B].
    Returns (groups, ok) [B, 512].
    """
    g = kc.shape[0]
    sc = jnp.einsum("bhd,gd->bhg", qib, kc, preferred_element_type=F32)
    sc = jnp.sum(jax.nn.relu(sc), 1)
    gid = jnp.arange(g, dtype=jnp.int32)
    key = jnp.where(gid[None, :] < vis[:, None],
                    jax.lax.bitcast_convert_type(sc, jnp.int32) & 0x7FFFFFFF, -1)  # +-0 -> 0
    kv = jnp.minimum(vis, C.TOPK_BLOCKS)
    t = _kth_key(key, kv)
    gt = key > t[:, None]
    eq = (key == t[:, None]).reshape(-1, g // _LANES, _LANES)
    # Ties at t fill the remaining slots in index order: rank = earlier chunks + earlier lanes.
    stri = jnp.triu(jnp.ones((_LANES, _LANES), BF16), 1)
    lane_rank = jnp.einsum("bcl,lm->bcm", eq.astype(BF16), stri, preferred_element_type=F32)
    cnt = jnp.sum(eq, -1, dtype=jnp.int32)
    rank = (jnp.cumsum(cnt, -1) - cnt)[..., None] + lane_rank.astype(jnp.int32)
    need = kv - jnp.sum(gt, -1, dtype=jnp.int32)
    m = gt | (eq & (rank < need[:, None, None])).reshape(gt.shape)
    return _compact(m, C.TOPK_BLOCKS)


def _dense_groups(vis: jax.Array) -> tuple[jax.Array, jax.Array]:
    """vis <= 512 for the whole block: every visible group is selected."""
    k = jnp.arange(C.TOPK_BLOCKS, dtype=jnp.int32)
    return jnp.broadcast_to(k, (vis.shape[0], C.TOPK_BLOCKS)), k[None, :] < vis[:, None]


def qsa_local(a_in, w, kv_k, kv_v, kc, li: int, c0, pos_l, q_block: int = 128):
    """a_in [Tl, H] local tokens; stacked caches (layer li updated in place, every device writes
    the same chunk since caches are replicated)."""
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
    rows = (1, k_all.shape[0] // C.COMPRESS, C.KV_ROW)
    kv_k = jax.lax.dynamic_update_slice(kv_k, k_all.reshape(rows), (li, c0 // C.COMPRESS, 0))
    kv_v = jax.lax.dynamic_update_slice(kv_v, v_all.reshape(rows), (li, c0 // C.COMPRESS, 0))
    kc = jax.lax.dynamic_update_slice(kc, kc_all[None], (li, c0 // C.COMPRESS, 0))

    n_groups = kc.shape[1]
    widths = tuple(b for b in _SPARSE_BUCKETS if b < n_groups) + (n_groups,)
    bounds = jnp.array((C.TOPK_BLOCKS,) + widths[:-1], jnp.int32)
    kc_li = kc[li]
    branches = [lambda qib, vis: _dense_groups(vis)] + [
        (lambda wd: lambda qib, vis: select_groups(qib, kc_li[:wd], vis))(wd) for wd in widths]
    q8 = q.astype(FP8).astype(BF16)  # exact: e4m3 fits bf16

    q_block = min(q_block, tl)
    nb = tl // q_block

    def select_block(qib, pb):
        """Groups and gathered K/V rows for one query block."""
        vis = (pb + 1) // C.COMPRESS
        # Branch 0 is the exact dense regime (vis <= 512); others bound the indexer to cover vis.
        branch = jnp.sum((jnp.max(vis) > bounds).astype(jnp.int32))
        sel, ok = jax.lax.switch(branch, branches, qib, vis)
        rows = (q_block, C.TOPK_BLOCKS, C.KV_ROW)
        dense = branch == 0
        # Dense blocks broadcast groups 0..511. The gather stays out of any conditional so it can
        # overlap the previous block; unused slots read distinct rows (duplicates serialize it).
        spread = jnp.arange(q_block * C.TOPK_BLOCKS, dtype=jnp.int32).reshape(sel.shape) % n_groups
        gid = jnp.where(ok & ~dense, sel, spread)
        kk = jnp.where(dense, jnp.broadcast_to(kv_k[li, : C.TOPK_BLOCKS], rows), kv_k[li, gid])
        vv = jnp.where(dense, jnp.broadcast_to(kv_v[li, : C.TOPK_BLOCKS], rows), kv_v[li, gid])
        tail_g = jnp.minimum(vis, n_groups - 1)
        tail_ok = vis[:, None] * C.COMPRESS + jnp.arange(C.COMPRESS, dtype=jnp.int32) <= pb[:, None]
        return kk, vv, kv_k[li, tail_g], kv_v[li, tail_g], ok, tail_ok

    def attend(qb, gb, rows):
        o = K.sparse_attention(qb, *rows)
        return _bf(o.astype(F32) * jax.nn.sigmoid(gb.astype(F32)))

    def step(cur, xs):
        qib_next, pb_next, qb, gb = xs
        # Next block's selection and gather overlap this block's attention.
        return select_block(qib_next, pb_next), attend(qb, gb, cur)

    qs = q8.reshape(nb, q_block, C.NQ, C.HD)
    qis = qi.reshape(nb, q_block, C.NIDX, C.DIDX)
    gs = gate.reshape(nb, q_block, C.NQ, C.HD)
    ps = pos_l.reshape(nb, q_block)
    last, ys = jax.lax.scan(step, select_block(qis[0], ps[0]), (qis[1:], ps[1:], qs[:-1], gs[:-1]))
    y = jnp.concatenate([ys, attend(qs[-1], gs[-1], last)[None]]).reshape(tl, C.NQ * C.HD)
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
                out, st["kv_k"], st["kv_v"], st["kc"] = qsa_local(
                    a_in, w, st["kv_k"], st["kv_v"], st["kc"], qi, c0, pos_l)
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
