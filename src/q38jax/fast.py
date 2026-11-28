"""Fast prefill: one shard_map over the 8-device axis.

Residual stream (HC, 4 x 2560) and QSA are sequence-parallel (T/8 tokens per device; QSA keeps
all 24 heads local so the sparse KV gather is per local query). GDN is head-parallel on the
all-gathered tokens (2 qk / 6 v heads per device). MoE: experts split 64 per device.
"""
from __future__ import annotations

import math
import os
import functools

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


def _combine_mix(x, out, inj, p):
    """Residual combine (skipped when out is None) then the HC mix of module p."""
    if os.environ.get("Q38JAX_HC_KERNEL", "1") == "1":  # read per trace: --env lands after import
        return hc_kernel.combine_mix(x, out, inj, p, interpret=jax.default_backend() == "cpu")
    if out is not None:
        x = R.hc_combine(x, out, inj)
    b, i = R.hc_mix(x, p, inject="wi" in p)
    return x, b, i


# ---------------------------------------------------------------------------------------------
# GDN, head-parallel, chunked delta rule (WY form)


# CPU tests set this; anvil compiles for TPU on CPU hosts, so the backend can't decide it.
PALLAS_INTERPRET = False
HALO = 16  # one bf16 sublane tile


def _conv_kernel(*refs, k: int, nqk: int, nv: int):
    """conv + silu over [q|k|v] rows, l2norm per q/k head; z and the b|a columns pass through.

    Token block i is row block i // k of piece i % k (pieces = row-split all-gathers); the conv
    halo is the end of the previous piece's block, or of the last piece's previous block.
    """
    xs, (halo_ref, st_ref, w_ref) = refs[:k], refs[k : k + 3]
    q_ref, k_ref, v_ref, z_ref, r_ref, xp_scr = refs[k + 3 :]
    i = pl.program_id(0)
    r, d = xs[0].shape[0], 2 * nqk + nv
    nz = z_ref.shape[1]

    def body(x_ref, prev):
        xp_scr[pl.ds(0, HALO), :] = prev[:, :d].astype(F32)
        xp_scr[pl.ds(HALO, r), :] = x_ref[:, :d].astype(F32)
        off = HALO - (C.CONV_K - 1)
        acc = sum(w_ref[pl.ds(j, 1), :].astype(F32) * xp_scr[pl.ds(off + j, r), :]
                  for j in range(C.CONV_K))
        y = _bf(jax.nn.silu(acc))
        for h in range(2 * nqk // C.DK):
            yh = y[:, h * C.DK : (h + 1) * C.DK].astype(F32)
            yh = _bf(yh * jax.lax.rsqrt(jnp.sum(yh * yh, -1, keepdims=True) + 1e-6))
            out, col = (q_ref, h * C.DK) if h * C.DK < nqk else (k_ref, h * C.DK - nqk)
            out[:, pl.ds(col, C.DK)] = yh
        v_ref[...] = y[:, 2 * nqk :]
        z_ref[...] = x_ref[:, d : d + nz]
        r_ref[...] = x_ref[:, d + nz :]

    for j in range(k):
        @pl.when(i % k == j)
        def _():
            if j:
                body(xs[j], xs[j - 1][pl.ds(r - HALO, HALO), :])
            else:
                body(xs[0], jnp.where(i == 0, st_ref[...], halo_ref[...]))


def conv_l2n(pieces: list[jax.Array], nd: int, nqk: int, nv: int, nz: int, state: jax.Array,
             w: jax.Array) -> tuple[jax.Array, ...]:
    """pieces: k row-split projections, piece p [nd * R, W] holding tokens d * k R + p R + [0, R)
    for d < nd; columns q|k|v (conv), z, then the rest. state [3, 2 nqk + nv], w [4, same].

    Returns, in token order, l2-normed q, k [T, nqk], v [T, nv], z [T, nz], rest [T, W - ...]
    (bf16) and the new conv state.
    """
    k = len(pieces)
    rows, wd = pieces[0].shape
    rr = rows // nd
    t, d = rows * k, 2 * nqk + nv
    st = jnp.pad(state, ((HALO - state.shape[0], 0), (0, wd - d)))
    blk = rr // HALO
    out = lambda c: pl.BlockSpec((rr, c), lambda i: (i, 0))
    widths = (nqk, nqk, nv, nz, wd - d - nz)
    outs = pl.pallas_call(
        functools.partial(_conv_kernel, k=k, nqk=nqk, nv=nv),
        grid=(t // rr,),
        in_specs=[pl.BlockSpec((rr, wd), lambda i: (i // k, 0))] * k + [
            pl.BlockSpec((HALO, wd), lambda i: (jnp.maximum((i // k) * blk - 1, 0), 0)),
            pl.BlockSpec((HALO, wd), lambda i: (0, 0)),
            pl.BlockSpec((C.CONV_K, d), lambda i: (0, 0))],
        out_specs=[out(c) for c in widths],
        out_shape=[jax.ShapeDtypeStruct((t, c), BF16) for c in widths],
        scratch_shapes=[pltpu.VMEM((rr + HALO, d), F32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=PALLAS_INTERPRET,
    )(*pieces, pieces[-1], st, w)
    return (*outs, pieces[-1][rows - state.shape[0] :, :d])


def _fs_kernel(kk_ref, g_ref, b_ref, t_ref):
    """Diagonal blocks of T = (I + A)^-1 by forward substitution, matrices on lanes (exact f32 VPU;
    MXU tiles would be tiny). kk [b, b, L], g/beta [rep, b, L], T [rep, b, b, L];
    A_ij = beta_i kk_ij exp(g_i - g_j), j < i; T[i] = e_i - sum_{j<i} A_ij T[j].
    Row j of T is zero past column j, so only its first j // 8 + 1 sublane groups are touched."""
    rep, b, lanes = g_ref.shape
    sub = jax.lax.broadcasted_iota(jnp.int32, (8, lanes), 0)
    for r in range(rep):
        for i in range(b):
            acc = [(sub + 8 * q == i).astype(F32) for q in range(i // 8 + 1)]
            if i:
                gi = g_ref[r, pl.ds(i, 1), :]
                a = b_ref[r, pl.ds(i, 1), :] * kk_ref[i, pl.ds(0, i), :] * jnp.exp(
                    gi - g_ref[r, pl.ds(0, i), :])
                for j in range(i):
                    aj = a[j : j + 1]
                    for q in range(j // 8 + 1):
                        acc[q] = acc[q] - aj * t_ref[r, j, pl.ds(8 * q, 8), :]
            nz = 8 * len(acc)
            t_ref[r, i, pl.ds(0, nz), :] = jnp.concatenate(acc, 0)
            if nz < b:
                t_ref[r, i, pl.ds(nz, b - nz), :] = jnp.zeros((b - nz, lanes), F32)


def _dot3(a: jax.Array, b: jax.Array) -> jax.Array:
    """f32 matmul as three bf16 passes (XLA's Precision.HIGH)."""
    a1, b1 = a.astype(BF16), b.astype(BF16)
    a2, b2 = (a - a1.astype(F32)).astype(BF16), (b - b1.astype(F32)).astype(BF16)
    d = lambda x, y: jnp.dot(x, y, preferred_element_type=F32)
    return d(a1, b1) + (d(a1, b2) + d(a2, b1))


def _couple_kernel(td_ref, kk_ref, gc_ref, gr_ref, bc_ref, t_ref):
    """Full T from its diagonal blocks: T21 = -T22 E21 T11, E21 = A[h:, :h] built from the
    bottom rows of k k^T; refs [nb, ...], gc/bc [nb, c, Hv] columns, gr [nb, Hv, c] rows."""
    nb, hv, _, h, _ = td_ref.shape
    rep = hv // kk_ref.shape[1]
    zero = jnp.zeros((h, h), F32)
    for ci in range(nb):
        for v in range(hv):
            gcol = gc_ref[ci, pl.ds(h, h), pl.ds(v, 1)]
            dec = jnp.exp(gcol - gr_ref[ci, pl.ds(v, 1), pl.ds(0, h)])
            e21 = bc_ref[ci, pl.ds(h, h), pl.ds(v, 1)] * kk_ref[ci, v // rep, :, pl.ds(0, h)] * dec
            t11, t22 = td_ref[ci, v, 0], td_ref[ci, v, 1]
            t21 = -_dot3(t22, _dot3(e21, t11))
            t_ref[ci, v] = jnp.concatenate([jnp.concatenate([t11, zero], 1),
                                            jnp.concatenate([t21, t22], 1)], 0)


def _wy_inverse(k: jax.Array, gc: jax.Array, beta: jax.Array) -> jax.Array:
    """T = (I + A)^-1 per chunk and v head, A = strict_lower(beta_i k_i.k_j exp(g_i - g_j)).

    k [T, Hk, DK] bf16, gc [n, c, Hv] chunk-local cumsum of g, beta [T, Hv]. Returns [n, Hv, c, c].
    Diagonal (c/2)-blocks by forward substitution, then T21 = -T22 E21 T11 (bf16x3 HIGH, ~f32).
    """
    n, c, hv = gc.shape
    hk = k.shape[1]
    rep, m, fs = hv // hk, 2, c // 2
    kc = k.reshape(n, c, hk, -1).swapaxes(1, 2)  # [n, Hk, c, DK]
    kk = jnp.einsum("nhid,nhjd->nhij", kc, kc, preferred_element_type=F32)  # exact: bf16 inputs
    g = gc.reshape(n, c, hk, rep).transpose(0, 2, 3, 1)  # [n, Hk, rep, c]
    bt = beta.reshape(n, c, hk, rep).transpose(0, 2, 3, 1)
    # Lanes = (chunk, qk head, diagonal block), padded to the lane tile.
    lanes, lt = n * hk * m, 128
    pad = lambda x: jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, -lanes % lt)])
    with jax.named_scope("fs_in"):
        kk_l = jnp.stack([kk[:, :, i * fs:(i + 1) * fs, i * fs:(i + 1) * fs] for i in range(m)], 2)
        kk_l = pad(kk_l.reshape(lanes, fs, fs).transpose(1, 2, 0))
        to_l = lambda x: pad(x.reshape(n, hk, rep, m, fs).transpose(2, 4, 0, 1, 3)
                             .reshape(rep, fs, lanes))
        g_l, b_l = to_l(g), to_l(bt)
    vec = lambda *s: pl.BlockSpec(s + (lt,), lambda i: (0,) * len(s) + (i,))
    with jax.named_scope("fs"):
        t_l = pl.pallas_call(
            _fs_kernel, grid=(kk_l.shape[-1] // lt,),
            in_specs=[vec(fs, fs), vec(rep, fs), vec(rep, fs)], out_specs=vec(rep, fs, fs),
            out_shape=jax.ShapeDtypeStruct((rep, fs, fs, kk_l.shape[-1]), F32),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            interpret=PALLAS_INTERPRET)(kk_l, g_l, b_l)
    with jax.named_scope("fs_out"):
        t = t_l[..., :lanes].reshape(rep, fs, fs, n, hk, m).transpose(3, 4, 0, 5, 1, 2)
        t = t.reshape(n, hv, m, fs, fs)
    with jax.named_scope("lvl"):
        nb = math.gcd(n, 8)
        blk = lambda *s: pl.BlockSpec((nb,) + s, lambda i: (i,) + (0,) * len(s))
        t = pl.pallas_call(
            _couple_kernel, grid=(n // nb,),
            in_specs=[blk(hv, m, fs, fs),
                      pl.BlockSpec((nb, hk, fs, c), lambda i: (i, 0, 1, 0)),
                      blk(c, hv), blk(hv, c), blk(c, hv)],
            out_specs=blk(hv, c, c),
            out_shape=jax.ShapeDtypeStruct((n, hv, c, c), F32),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            interpret=PALLAS_INTERPRET)(t, kk, gc, jnp.swapaxes(gc, 1, 2), beta.reshape(n, c, hv))
    return t


def _gdn_kernel(q_ref, k_ref, v_ref, z_ref, t_ref, gr_ref, gcol_ref, bcol_ref, nw_ref, s0_ref,
                y_ref, s_ref, st_scr):
    """One grid step = nb chunks of c tokens, all heads; S^T [DK, DV] per v head stays in VMEM.

    Per chunk and v head (WY form, T from _wy_inverse): w = T (beta e^g k), u = T (beta v),
    vn = u - w S^T, o = (q e^g) S^T + (qk * decay) vn, S^T <- e^g_last S^T + (k^T e^(g_last-g)) vn;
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
            kqt = kq.T  # [DK, c], shared by the rep v heads (their decay scales its columns)
            for r in range(rep):
                h = hk * rep + r
                gr = gr_ref[ci, pl.ds(h, 1), :]  # [1, c] chunk-local cumsum of g
                gcl = gcol_ref[ci, :, pl.ds(h, 1)]  # [c, 1] same values
                bc = bcol_ref[ci, :, pl.ds(h, 1)]
                decay = jnp.where(low, jnp.exp(jnp.where(low, gcl - gr, 0.0)), 0.0)
                eg = jnp.exp(gcl)
                # Matmuls sharing an operand are stacked: 3 MXU ops per head instead of 6.
                wu = dot(t_ref[ci, h], jnp.concatenate(
                    [(bc * eg) * kq, bc * v_ref[rows, pl.ds(h * dk, dk)].astype(F32)], 1))
                g_last = gr[:, c - 1 :]
                st = st_scr[h]
                ws = dot(jnp.concatenate([wu[:, :dk], qq * eg], 0), st)
                vn = wu[:, dk:] - ws[:c]
                od = dot(jnp.concatenate([qk * decay, kqt * jnp.exp(g_last - gr)], 0), vn)
                o = (ws[c:] + od[:c]).astype(BF16).astype(F32)
                y = o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + C.EPS) * nw_ref[...]
                zh = z_ref[rows, pl.ds(h * dk, dk)].astype(F32)
                y_ref[rows, pl.ds(h * dk, dk)] = (y * jax.nn.sigmoid(zh)).astype(y_ref.dtype)
                st_scr[h] = jnp.exp(g_last) * st + od[c:]

    @pl.when(i == pl.num_programs(0) - 1)
    def _():
        s_ref[...] = st_scr[...]


def gdn_chunked(q, k, v, z, g, beta, norm_w, s0, chunk: int = 128, block: int = 8):
    """q, k [T, Hk*DK] bf16 (l2-normed, q unscaled), v, z [T, Hv*DV] bf16, g/beta [T, Hv] f32,
    norm_w [DV], s0 [Hv, DV, DK] f32. Returns gated y [T, Hv*DV] bf16 and the new state.

    The WY inverse is batched over all chunks outside the kernel (64x64 matmuls underfill the MXU
    in-kernel); the rest runs in one Pallas kernel, block chunks per serial grid step; v head j uses
    qk head j // (Hv / Hk).
    """
    t, hv = g.shape
    dk, dv = C.DK, C.DV
    n = t // chunk
    gc = jnp.cumsum(g.reshape(n, chunk, hv), 1)  # [n, c, Hv]
    bcol = beta.reshape(n, chunk, hv)
    with jax.named_scope("inv"):
        tinv = _wy_inverse(k.reshape(t, -1, dk), gc, beta)
    tok = lambda w: pl.BlockSpec((block * chunk, w), lambda i: (i, 0))
    per = lambda a, b: pl.BlockSpec((block, a, b), lambda i: (i, 0, 0))
    full = pl.BlockSpec((hv, dk, dv), lambda i: (0, 0, 0))
    call = pl.pallas_call(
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
    )
    with jax.named_scope("kern"):
        o, st = call(q, k, v, z, tinv, jnp.swapaxes(gc, 1, 2), gc, bcol,
                     norm_w.astype(F32).reshape(1, dv), jnp.swapaxes(s0, -1, -2))
    return o, jnp.swapaxes(st, -1, -2)


def gdn_local(a_full: list[jax.Array], nd: int, w: dict, cq: jax.Array, ck: jax.Array,
              cv: jax.Array, ssm: jax.Array):
    """a_full: k row-split all-gathers of a_in, piece p [nd * Tl / k, H]; local heads: 2 qk, 6 v.
    Returns gated y [T, 6 * DV] bf16 and the new states."""
    names = ("wq", "wk", "wv", "wz", "wb", "wa")
    # One pass over a_full (42 MB) instead of six; the weight concat is ~10 MB.
    with jax.named_scope("proj"):
        wcat = jnp.concatenate([w[n] for n in names], 1)
        proj = [_bf(mm(x, wcat)) for x in a_full]
    with jax.named_scope("conv"):
        nqk, nv = cq.shape[-1], cv.shape[-1]
        cw = jnp.concatenate([w["conv_q"], w["conv_k"], w["conv_v"]], -1)
        q, k, xv, z, ba, cs = conv_l2n(proj, nd, nqk, nv, w["wz"].shape[1],
                                       jnp.concatenate([cq, ck, cv], -1), cw)
        cq, ck, cv = jnp.split(cs, [nqk, 2 * nqk], -1)
    b, a = jnp.split(ba.astype(F32), 2, -1)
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


GDN_AG_PIECES = 2  # 4 hid more of the gather but slowed the projection more (xprof)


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
        hc_a, hc_m = (jax.tree.map(lambda a: a[i], hc) for i in (0, 1))
        if l == C.PLE_LAYER:
            if pend is not None:
                x = R.hc_combine(x, *pend)
            with jax.named_scope("ple"):
                x, st["ple_conv"] = ple_local(x, ple_e_l, weights["ple"], st["ple_conv"])
            pend = None
        with jax.named_scope("hc"):
            x, a_in, inj_a = _combine_mix(x, *(pend or (None, None)), hc_a)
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
            nd = jax.lax.axis_size(AX)
            with jax.named_scope("gdn_ag"):  # row pieces: projecting one overlaps the next gather
                a_full = [jax.lax.all_gather(x, AX, tiled=True)
                          for x in jnp.split(a_in, GDN_AG_PIECES, 0)]
            with jax.named_scope("gdn"):
                y, cq, ck, cv, ss = gdn_local(a_full, nd, w, st["conv_q"][gi], st["conv_k"][gi],
                                              st["conv_v"][gi], st["gdn_ssm"][gi])
            # y back to token-parallel (12.6 MB bf16) instead of reduce-scattering f32 partials;
            # [src device, Tl, 6 * DV] needs no column interleave.
            with jax.named_scope("gdn_rs"):
                y_sp = jax.lax.all_to_all(y.reshape(nd, tl, -1), AX, 0, 0, tiled=True)
            with jax.named_scope("gdn"), jax.named_scope("out"):
                wo = w["wout"].reshape(nd, -1, C.H)
                out = _bf(jnp.einsum("dtv,dvh->th", y_sp, wo, preferred_element_type=F32))
            for name, val in zip(("conv_q", "conv_k", "conv_v", "gdn_ssm"), (cq, ck, cv, ss)):
                st[name] = st[name].at[gi].set(val)
            gi += 1
        with jax.named_scope("hc"):
            x, m_in, inj_m = _combine_mix(x, out, inj_a, hc_m)
        with jax.named_scope("moe"):
            pend = (moe_local(m_in, jax.tree.map(lambda a: a[l], weights["moe"])), inj_m)
    with jax.named_scope("hc"):
        _, h, _ = _combine_mix(x, *pend, weights["final"])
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
