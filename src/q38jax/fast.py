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
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from q38jax import config as C
from q38jax import reference as R
from q38jax.config import BF16, F32, FP8
from q38jax import hc_kernel, layout, moe
from q38jax import qsa_kernels as K
from q38jax.layout import AX

_bf = R._bf
mm = R.mm


def _combine_mix(x, out, inj, p, idx: tuple[int, ...] = (), emit_x: bool = True):
    """Residual combine (skipped when out is None) then the HC mix of module p[idx]."""
    if os.environ.get("Q38JAX_HC_KERNEL", "1") == "1":  # read per trace: --env lands after import
        return hc_kernel.combine_mix(x, out, inj, p, idx, emit_x, interpret=pallas_interpret())
    if out is not None:
        x = R.hc_combine(x, out, inj)
    p = jax.tree.map(lambda a: a[idx], p)
    b, i = R.hc_mix(x, p, inject="wi" in p)
    return x, b, i


# ---------------------------------------------------------------------------------------------
# GDN, head-parallel, chunked delta rule (WY form)


# CPU tests set this; anvil compiles for TPU on CPU hosts, so the backend can't decide it.
def pallas_interpret() -> bool:
    """Set only by CPU tests; anvil compilers are CPU hosts compiling real TPU kernels."""
    return os.environ.get("Q38JAX_PALLAS_INTERPRET", "0") == "1"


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
        interpret=pallas_interpret(),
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


def _couple_kernel(td_ref, e_ref, t_ref):
    """Full T from its diagonal blocks: T21 = -T22 E21 T11; refs [nb, Hv, ...]."""
    nb, hv, _, h, _ = td_ref.shape
    zero = jnp.zeros((h, h), F32)
    for ci in range(nb):
        for v in range(hv):
            t11, t22 = td_ref[ci, v, 0], td_ref[ci, v, 1]
            t21 = -_dot3(t22, _dot3(e_ref[ci, v], t11))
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
    with jax.named_scope("fs"):
        kk_l = jnp.stack([kk[:, :, i * fs:(i + 1) * fs, i * fs:(i + 1) * fs] for i in range(m)], 2)
        kk_l = pad(kk_l.reshape(lanes, fs, fs).transpose(1, 2, 0))
        to_l = lambda x: pad(x.reshape(n, hk, rep, m, fs).transpose(2, 4, 0, 1, 3)
                             .reshape(rep, fs, lanes))
        vec = lambda *s: pl.BlockSpec(s + (lt,), lambda i: (0,) * len(s) + (i,))
        t_l = pl.pallas_call(
            _fs_kernel, grid=(kk_l.shape[-1] // lt,),
            in_specs=[vec(fs, fs), vec(rep, fs), vec(rep, fs)], out_specs=vec(rep, fs, fs),
            out_shape=jax.ShapeDtypeStruct((rep, fs, fs, kk_l.shape[-1]), F32),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            interpret=pallas_interpret())(kk_l, to_l(g), to_l(bt))
        t = t_l[..., :lanes].reshape(rep, fs, fs, n, hk, m).transpose(3, 4, 0, 5, 1, 2)
    with jax.named_scope("lvl"):
        lo, hi_ = slice(0, fs), slice(fs, c)
        dec = jnp.exp(g[..., hi_, None] - g[..., None, lo])
        e21 = bt[..., hi_, None] * kk[:, :, None, hi_, lo] * dec
        nb = math.gcd(n, 8)
        t = pl.pallas_call(
            _couple_kernel, grid=(n // nb,),
            in_specs=[pl.BlockSpec((nb, hv, m, fs, fs), lambda i: (i, 0, 0, 0, 0)),
                      pl.BlockSpec((nb, hv, fs, fs), lambda i: (i, 0, 0, 0))],
            out_specs=pl.BlockSpec((nb, hv, c, c), lambda i: (i, 0, 0, 0)),
            out_shape=jax.ShapeDtypeStruct((n, hv, c, c), F32),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            interpret=pallas_interpret())(t.reshape(n, hv, m, fs, fs), e21.reshape(n, hv, fs, fs))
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
    block = math.gcd(n, block)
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
        interpret=pallas_interpret(),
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
                out, st["kv_k"], st["kv_v"], st["kc"] = qsa_local(
                    a_in, w, st["kv_k"], st["kv_v"], st["kc"], qi, c0, pos_l)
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
            x, m_in, inj_m = _combine_mix(x, out, inj_a, weights["hc"], (l, 1))
        with jax.named_scope("moe"):
            pend = (moe_local(m_in, weights["moe"], l), inj_m)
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
