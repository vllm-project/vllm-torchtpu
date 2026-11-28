"""Fast prefill: one shard_map over the 8-device axis.

Residual stream (HC, 4 x 2560) is sequence-parallel (T/8 tokens per device). QSA runs the q38mm
baseline's kernels and layout (3 q heads per device, DCP-paired KV; see qsa_local). GDN is
head-parallel on the all-gathered tokens (2 qk / 6 v heads per device). MoE: experts split 64 per
device.
"""
from __future__ import annotations

import contextlib
import math
import os
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from q38jax import config as C
from q38jax import reference as R
from q38jax.config import BF16, F32, FP8
from q38jax import hc_kernel, layout
from q38jax.baseline_kernels.moe import layer as moe_fused
from q38jax.baseline_kernels import dcp_select
from q38jax.baseline_kernels.block_sparse_gqa_prefill import block_sparse_gqa_prefill
from q38jax.baseline_kernels.fused_dcp_blocks import dcp_own_selection, fused_dcp_blocks
from q38jax.baseline_kernels.indexer_components import qsa_indexing
from q38jax.baseline_kernels.sparsecore_topk import BITS_NEG_INF
from q38jax.baseline_kernels.streamindex_topk.metadata import cp_local_to_global
from q38jax.baseline_kernels.streamindex_topk.streamindex_topk import streamindex_topk
from q38jax.baseline_kernels.streamindex_topk.config import slot_scheduling_group_ids
from q38jax.baseline_kernels.streamindex_topk.topk_backend import SparseCoreTopK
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


CHUNK_ALIGN = C.DCP * C.DCP_PAGE  # c0 and T: whole DCP page pairs (one dynamic_update_slice per device)


def dcp_mesh(devices) -> Mesh:
    """1-D mesh for fast.prefill; raises unless devices 2i, 2i + 1 (a DCP pair) share a chip."""
    devs = list(np.array(devices).reshape(-1))
    if len(devs) % C.DCP:
        raise ValueError(f"{len(devs)} devices do not split into DCP pairs")
    for i in range(0, len(devs), C.DCP):
        a, b = devs[i], devs[i + 1]
        if tuple(getattr(a, "coords", ())) != tuple(getattr(b, "coords", ())):
            raise ValueError(f"DCP pair {a} / {b} spans chips: _partner assumes chip-grouped order")
    return Mesh(np.array(devs), (AX,))


def check_chunk(c0, tokens: int):
    """T and c0 must be multiples of CHUNK_ALIGN (the QSA cache writes cover whole DCP page pairs).
    T and a concrete c0 raise at trace time; a traced c0 returns a flag that poisons the outputs
    with NaN (anvil executables cannot carry host callbacks, and a silent misaligned write must not
    pass)."""
    if tokens % CHUNK_ALIGN:
        raise ValueError(f"chunk of {tokens} tokens is not a multiple of {CHUNK_ALIGN}")
    if not isinstance(c0, jax.core.Tracer):
        if int(c0) % CHUNK_ALIGN:
            raise ValueError(f"chunk start c0={int(c0)} is not a multiple of {CHUNK_ALIGN}")
        return None
    return c0 % CHUNK_ALIGN != 0


def poison(x: jax.Array, bad) -> jax.Array:
    """x, or NaN everywhere when check_chunk's runtime flag is set."""
    return x if bad is None else jnp.where(bad, jnp.nan, x).astype(x.dtype)


def _partner(x: jax.Array) -> jax.Array:
    """x of the other rank of this device's DCP pair (devices 2i, 2i + 1)."""
    return jax.lax.ppermute(x, AX, [(i, i ^ 1) for i in range(jax.lax.axis_size(AX))])


def _pair_gather(x: jax.Array) -> jax.Array:
    """[2, ...]: x of both DCP-pair ranks, rank 0 first."""
    other = _partner(x)
    first = jax.lax.axis_index(AX) % C.DCP == 0
    return jnp.stack([jnp.where(first, x, other), jnp.where(first, other, x)])


def _sc_backend() -> SparseCoreTopK:
    """Q38JAX_SC_OVERLAP=1 (default): SparseCore top-k of chunk g overlaps the scoring of chunk g + 1
    (per-layer scheduling group slots). Q38JAX_SC_BOUNDED=1: copy only each row's live score prefix."""
    bounded = os.environ.get("Q38JAX_SC_BOUNDED", "0") == "1"
    if os.environ.get("Q38JAX_SC_OVERLAP", "1") == "1":
        return SparseCoreTopK(bounded_copy=bounded)
    return _SequentialSparseCoreTopK(bounded_copy=bounded)


class _SequentialSparseCoreTopK(SparseCoreTopK):
    """The baseline's DCP selector: SparseCore top-k without the scoring overlap annotations."""

    overlaps_scoring: ClassVar[bool] = False


def _proj_groups(layer: int, rows: int):
    """Q38JAX_QPROJ_GROUPS=1: put the selection-independent projections into the SparseCore top-k
    scheduling groups (section i -> group i), so they run while the SparseCore selects."""
    chunk = int(os.environ.get("Q38JAX_SC_CHUNK", "512"))
    n = rows // chunk if rows % chunk == 0 else 1
    on = (os.environ.get("Q38JAX_QPROJ_GROUPS", "1") == "1" and n > 1
          and os.environ.get("Q38JAX_SC_OVERLAP", "1") == "1")
    base = slot_scheduling_group_ids(layer, n - 1) if on else 0

    def grp(i: int):
        if not on:
            return contextlib.nullcontext()
        return xla_metadata.set_xla_metadata(_scheduling_group_id=base + min(i, n - 2))
    return grp


def _select_shard(qi_pair: jax.Array, kc: jax.Array, seq_len: jax.Array, rank: jax.Array, layer: int,
                  page_indices: jax.Array | None = None):
    """Local top-512 of this DCP rank's owned groups for its pair's token shard (the baseline's _dcp_topk).

    qi_pair [rows, NIDX, DIDX]: queries of the shard, the request's last rows up to seq_len.
    Returns (f32 scores, global group ids; EMPTY unfilled) [rows, 512].
    """
    rows = qi_pair.shape[0]
    chunk = int(os.environ.get("Q38JAX_SC_CHUNK", "512"))
    q = jnp.pad(qi_pair, ((0, 0), (0, 0), (0, C.KC_LANES - C.DIDX)))
    idx, bits = streamindex_topk(
        q, jnp.ones((rows, C.NIDX), F32),  # unit weights: score = sum_h relu(q_h . k) as the reference
        kc, seq_len.reshape(1),
        jnp.arange(kc.shape[0], dtype=jnp.int32) if page_indices is None else page_indices,
        jnp.array([0, rows], jnp.int32), jnp.array([0, 0, 1], jnp.int32),
        k=C.TOPK_BLOCKS, compression_ratio=C.COMPRESS,
        num_kv_pages_per_block=(256 // C.KC_PAGE, 1024 // C.KC_PAGE, 1024 // C.KC_PAGE),
        num_queries_per_block=(1, 128, 128), decode_req_batch_size=8,
        chunk_tokens=chunk if rows % chunk == 0 else None, cp_size=C.DCP, cp_rank=rank,
        interleave_size=C.DCP_PAGE, return_scores=True,
        components=qsa_indexing(C.COMPRESS - 1), topk_backend=_sc_backend(),
        skip_empty_seqs=True, rowlen_onehot=True, hoist_step_metadata=True,
        scheduling_group_slot=layer if rows > chunk else None)
    filled = idx >= 0
    gid = jnp.where(filled, cp_local_to_global(idx, rank, C.DCP, C.DCP_PAGE // C.COMPRESS), dcp_select.EMPTY)
    if bits.dtype != jnp.int32:
        bits = jax.lax.bitcast_convert_type(bits.astype(F32), jnp.int32)
    bits = jnp.where(filled, bits, BITS_NEG_INF)
    return jax.lax.bitcast_convert_type(bits, F32), gid.astype(jnp.int32)


def _select_sp(qi: jax.Array, kc: jax.Array, seq_len: jax.Array, layer: int) -> jax.Array:
    """Top-512 global group ids [rows, 512] (-1 unfilled, any order) of this device's rows qi
    [rows, NIDX, DIDX], the request's last rows up to seq_len, over the full indexer cache."""
    rows = qi.shape[0]
    chunk = int(os.environ.get("Q38JAX_SC_CHUNK", "512"))
    q = jnp.pad(qi, ((0, 0), (0, 0), (0, C.KC_LANES - C.DIDX)))
    return streamindex_topk(
        q, jnp.ones((rows, C.NIDX), F32), kc, seq_len.reshape(1), jnp.arange(kc.shape[0], dtype=jnp.int32),
        jnp.array([0, rows], jnp.int32), jnp.array([0, 0, 1], jnp.int32),
        k=C.TOPK_BLOCKS, compression_ratio=C.COMPRESS,
        num_kv_pages_per_block=(256 // C.KC_PAGE, 1024 // C.KC_PAGE, 1024 // C.KC_PAGE),
        num_queries_per_block=(1, 128, 128), decode_req_batch_size=8,
        chunk_tokens=chunk if rows % chunk == 0 else None,
        components=qsa_indexing(C.COMPRESS - 1), topk_backend=_sc_backend(),
        skip_empty_seqs=True, rowlen_onehot=True, hoist_step_metadata=True,
        scheduling_group_slot=layer if rows > chunk else None)


def _select_sp_pair(qi: jax.Array, kc: jax.Array, c0, d, layer: int) -> jax.Array:
    """_select_sp split over the DCP pair the way the baseline selects: each rank scores both
    ranks' rows over its half of the groups (owned kc pages through page_indices, SparseCore rows
    of half the length), keeps its winners of the pair merge, and the ranks swap the winners of
    each other's rows. Returns global group ids [Tl, 2 * 512], -1 holes."""
    tl = qi.shape[0]
    r = d % C.DCP
    per = C.DCP_PAGE // (C.COMPRESS * C.KC_PAGE)  # kc pages per owned DCP page
    j = jnp.arange(kc.shape[0] // C.DCP, dtype=jnp.int32)
    pages = (j // per) * (per * C.DCP) + r * per + j % per
    vals, gid = _select_shard(_pair_gather(qi).reshape(2 * tl, C.NIDX, C.DIDX), kc,
                              c0 + (d // C.DCP + 1) * 2 * tl, r, layer, page_indices=pages)
    own = dcp_own_selection(jnp.stack([vals, _partner(vals)]), jnp.stack([gid, _partner(gid)]),
                            C.TOPK_BLOCKS, interleave=C.DCP_PAGE // C.COMPRESS, world=C.DCP,
                            interpret=pallas_interpret())
    g = jnp.where(own >= 0, cp_local_to_global(own, r, C.DCP, C.DCP_PAGE // C.COMPRESS), -1)
    half = lambda x, i: jax.lax.dynamic_slice_in_dim(x, i * tl, tl, 0)
    return jnp.concatenate([half(g, r), _partner(half(g, 1 - r))], 1)


def qsa_local_sp(a_in, w, kv, kc, c0, pos_l, return_blocks: bool = False, layer: int = 0):
    """Sequence-parallel QSA (layout.qsa_sp): this device's tokens a_in [Tl, H] with all 24 q heads
    against full replicated caches kv [1, max_len / SP_PAGE, SP_PAGE, 1, 4, HD] (rows K0, V0, K1,
    V1) and kc [1, max_len / 128, 16, 2, KC_LANES]. Only the chunk's new K / V / indexer keys are
    all-gathered; no head exchange, pair merge or output all-to-all."""
    tl = a_in.shape[0]
    nd = jax.lax.axis_size(AX)
    d = jax.lax.axis_index(AX)
    t = tl * nd
    if t % CHUNK_ALIGN or tl % layout.SP_PAGE:
        raise ValueError(f"chunk of {t} tokens: needs multiples of {CHUNK_ALIGN} and {layout.SP_PAGE} per device")
    idx = mm(a_in, w["widx"])
    qi = _bf(R.rope(_bf(R.gemma_rms(_bf(idx[:, : C.NIDX * C.DIDX].reshape(tl, C.NIDX, C.DIDX)),
                                    w["iq_norm"])), pos_l))
    k_raw = _bf(idx[:, C.NIDX * C.DIDX :])
    pooled = _bf(jnp.mean(k_raw.astype(F32).reshape(tl // C.COMPRESS, C.COMPRESS, C.DIDX), 1))
    kc_l = _bf(R.rope(_bf(R.gemma_rms(pooled, w["ik_norm"])), pos_l[:: C.COMPRESS]))
    kc_new = layout.kc_chunk_sp(jax.lax.all_gather(kc_l, AX, tiled=True))[None]
    kc = jax.lax.dynamic_update_slice(kc, kc_new, (0, c0 // (C.COMPRESS * C.KC_PAGE), 0, 0, 0))

    grp = _proj_groups(layer, tl)
    with grp(0):
        q_all = mm(a_in, w["wq"]).reshape(tl, C.NQ, 2, C.HD)
        q = R.rope(_bf(R.gemma_rms(_bf(q_all[:, :, 0]), w["q_norm"])), pos_l)
        gate = _bf(q_all[:, :, 1])
        q8 = q.astype(FP8).astype(BF16)
    with grp(1):
        k = R.rope(_bf(R.gemma_rms(_bf(mm(a_in, w["wk"]).reshape(tl, C.NKV, C.HD)), w["k_norm"])), pos_l)
        v = _bf(mm(a_in, w["wv"]).reshape(tl, C.NKV, C.HD))
        rows = layout.kv_rows_sp(k.astype(FP8), v.astype(FP8))  # [Tl, 1, 4, HD]
    rows = jax.lax.all_gather(rows, AX, tiled=True).reshape(1, t // layout.SP_PAGE, layout.SP_PAGE, 1, C.KV_SLOTS, C.HD)
    kv = jax.lax.dynamic_update_slice(kv, rows, (0, c0 // layout.SP_PAGE, 0, 0, 0, 0))

    if os.environ.get("Q38JAX_SP_PAIR_SEL", "1") == "1":
        sel = _select_sp_pair(qi, kc[0], c0, d, layer)
    else:
        sel = _select_sp(qi, kc[0], c0 + (d + 1) * tl, layer)
        sel = jnp.where(sel >= 0, sel, -1)
    pages = kv.shape[1]
    table = jnp.broadcast_to(jnp.arange(pages, dtype=jnp.int32), (tl, pages))
    qb = int(os.environ.get("Q38JAX_SP_QB", "256"))
    o = block_sparse_gqa_prefill(
        q8, sel, pos_l + 1, table, kv[0], ratio=C.COMPRESS, kv_heads=C.NKV, query_block=qb,
        kv_tile=int(os.environ.get("Q38JAX_SP_KVT", str(layout.SP_PAGE))), bf16_io=True,
        query_tile=int(os.environ.get("Q38JAX_SP_QT", "128")))
    y = _bf(_bf(o).astype(F32) * jax.nn.sigmoid(gate.astype(F32))).reshape(tl, C.NQ * C.HD)
    out = _bf(mm(y, w["wo"]))
    if not return_blocks:
        return out, kv, kc
    big = jnp.iinfo(jnp.int32).max
    srt = jnp.sort(jnp.where(sel >= 0, sel, big), axis=1)[:, : C.TOPK_BLOCKS]
    blocks = jax.lax.all_gather(jnp.where(srt == big, -1, srt), AX, tiled=True)
    return out, kv, kc, blocks


def qsa_local(a_in, w, kv, kc, c0, pos_l, return_blocks: bool = False, layer: int = 0):
    """The q38mm baseline's QSA layout (token_shard_compressed_dcp, shard merge) on SP tokens a_in [Tl, H].

    kv [1, pages, DCP_PAGE, 1, 4, HD] fp8: this device's cache of this layer; kc [1, kpages,
    16, 2, KC_LANES] bf16: its owned compressed keys. c0 and T multiples of 1024.
    Returns (out [Tl, H], kv, kc), plus the selection [T, 512] with return_blocks (checks).
    """
    if layout.qsa_sp():
        return qsa_local_sp(a_in, w, kv, kc, c0, pos_l, return_blocks, layer)
    tl = a_in.shape[0]
    nd = jax.lax.axis_size(AX)
    d = jax.lax.axis_index(AX)
    r = d % C.DCP
    t = tl * nd
    entry = CHUNK_ALIGN
    if t % entry:
        raise ValueError(f"chunk of {t} tokens is not a multiple of {entry} (callers run check_chunk on c0)")
    # Indexer projections on the local tokens; the pair's token shard is its two ranks' rows.
    idx = mm(a_in, w["widx"])
    qi = _bf(R.rope(_bf(R.gemma_rms(_bf(idx[:, : C.NIDX * C.DIDX].reshape(tl, C.NIDX, C.DIDX)),
                                    w["iq_norm"])), pos_l))
    k_raw = _bf(idx[:, C.NIDX * C.DIDX :])
    pooled = _bf(jnp.mean(k_raw.astype(F32).reshape(tl // C.COMPRESS, C.COMPRESS, C.DIDX), 1))
    kc_l = _bf(R.rope(_bf(R.gemma_rms(pooled, w["ik_norm"])), pos_l[:: C.COMPRESS]))
    kc_new = layout.kc_chunk(jax.lax.all_gather(kc_l, AX, tiled=True))  # [DCP, T/256, 16, 2, lanes]
    kc = jax.lax.dynamic_update_slice(kc, jax.lax.dynamic_index_in_dim(kc_new, r, 0),
                                      (0, c0 // (C.DCP * C.COMPRESS * C.KC_PAGE), 0, 0, 0))

    # Head-parallel projections on all tokens: 3 q heads, and K/V of kv head d // 4 for owned rows.
    a_full = jax.lax.all_gather(a_in, AX, tiled=True)
    hq = C.NQ // nd
    grp = _proj_groups(layer, 2 * tl)
    with grp(0):
        q_all = mm(a_full, w["wq"]).reshape(t, hq, 2, C.HD)
        pos = c0 + jnp.arange(t, dtype=jnp.int32)
        q = R.rope(_bf(R.gemma_rms(_bf(q_all[:, :, 0]), w["q_norm"])), pos)
        gate = _bf(q_all[:, :, 1])
    with grp(1):
        a_own = jax.lax.dynamic_index_in_dim(a_full.reshape(t // entry, C.DCP, C.DCP_PAGE, C.H), r, 1, False)
        a_own = a_own.reshape(t // C.DCP, C.H)
        pos_own = jax.lax.dynamic_index_in_dim(pos.reshape(t // entry, C.DCP, C.DCP_PAGE), r, 1, False).reshape(-1)
        head = d // (nd // C.NKV)
        wk = jax.lax.dynamic_slice_in_dim(w["wk"], head * C.HD, C.HD, 1)
        wv = jax.lax.dynamic_slice_in_dim(w["wv"], head * C.HD, C.HD, 1)
        k = R.rope(_bf(R.gemma_rms(_bf(mm(a_own, wk)), w["k_norm"])), pos_own)
        v = _bf(mm(a_own, wv))
    with grp(2):
        kv_new = layout.kv_rows(k.astype(FP8), v.astype(FP8)).reshape(1, t // entry, C.DCP_PAGE, 1, C.KV_SLOTS, C.HD)
        kv = jax.lax.dynamic_update_slice(kv, kv_new, (0, c0 // entry, 0, 0, 0, 0))
        q8 = q.astype(FP8).astype(BF16)

    # Selection: local top-512 per pair rank over the pair's token shard; rank r merges shard rows
    # [r * Tl, (r + 1) * Tl) (its own tokens) from both ranks' lists, and an all-gather restores
    # token order. The merge is order-free in its candidates, so no rank ordering is needed.
    qi_pair = _pair_gather(qi).reshape(2 * tl, C.NIDX, C.DIDX)
    seq_len = c0 + (d // C.DCP + 1) * 2 * tl
    vals, gid = _select_shard(qi_pair, kc[0], seq_len, r, layer)
    half = lambda x, i: jax.lax.dynamic_slice_in_dim(x, i * tl, tl, 0)
    local_sel = os.environ.get("Q38JAX_QSA_LOCAL_SEL", "1") == "1"
    if local_sel:
        # Each rank keeps its own winners of the pair merge as rank-local ids (no sort, no global
        # ids), then gathers them over the ranks owning the same pages: [T, 512], -1 elsewhere.
        own = dcp_own_selection(jnp.stack([vals, _partner(vals)]), jnp.stack([gid, _partner(gid)]),
                                C.TOPK_BLOCKS, interleave=C.DCP_PAGE // C.COMPRESS, world=C.DCP,
                                interpret=pallas_interpret())
        groups = [list(range(i, nd, C.DCP)) for i in range(C.DCP)]
        sel = jax.lax.all_gather(own, AX, axis_index_groups=groups, tiled=True)
        blocks = None
        if return_blocks:  # checks only: the global ascending list of fused_dcp_blocks
            g_own = jnp.where(own >= 0, cp_local_to_global(own, r, C.DCP, C.DCP_PAGE // C.COMPRESS), -1)
            both = jnp.concatenate([g_own, _partner(g_own)], 1)
            big = jnp.iinfo(jnp.int32).max
            srt = jnp.sort(jnp.where(both >= 0, both, big), axis=1)[:, : C.TOPK_BLOCKS]
            blocks = jax.lax.all_gather(half(jnp.where(srt == big, -1, srt), r), AX, tiled=True)
    else:
        pair = lambda x: jnp.stack([half(x, r), _partner(half(x, 1 - r))])
        blocks = fused_dcp_blocks(pair(vals), pair(gid), C.TOPK_BLOCKS, interpret=pallas_interpret())
        blocks = jax.lax.all_gather(blocks, AX, tiled=True)  # [T, 512] ascending, -1 padded
        sel = blocks

    # Attention over this rank's owned pages with the pair's 6 heads (own heads first: the kernel
    # treats heads alike); Q is e4m3-rounded as in the reference.
    q_pair = jnp.concatenate([q8, _partner(q8)], 1)
    pages = kv.shape[1]
    table = jnp.broadcast_to(jnp.arange(pages, dtype=jnp.int32), (t, pages))
    out, lse = block_sparse_gqa_prefill(
        q_pair, sel, pos + 1, table, kv[0], ratio=C.COMPRESS, kv_heads=1, query_block=1024,
        kv_tile=C.DCP_PAGE, bf16_io=True, query_tile=256, return_lse=True,
        dcp_rank=r.reshape(1), dcp_world=C.DCP, local_blocks=local_sel)

    # Pair head exchange, LSE merge, then the gate (rounded as the reference).
    o0, l0 = out[:, :hq], lse[:, :hq]
    o1, l1 = _partner(out[:, hq:]), _partner(lse[:, hq:])
    top = jnp.maximum(l0, l1)
    finite = jnp.isfinite(top)
    top = jnp.where(finite, top, 0)
    w0 = jnp.where(finite, jnp.exp(l0 - top), 0)
    w1 = jnp.where(finite, jnp.exp(l1 - top), 0)
    tot = w0 + w1
    o = (w0[..., None] * o0 + w1[..., None] * o1) / jnp.where(tot > 0, tot, 1)[..., None]
    y = _bf(_bf(o).astype(F32) * jax.nn.sigmoid(gate.astype(F32)))
    y = jnp.where(finite[..., None], y, 0)

    # Back to sequence-parallel: [source device (heads), Tl, hq * HD], then the replicated o_proj.
    y_sp = jax.lax.all_to_all(y.reshape(nd, tl, hq * C.HD), AX, 0, 0, tiled=True)
    out = _bf(jnp.einsum("dtv,dvh->th", y_sp, w["wo"].reshape(nd, hq * C.HD, C.H),
                         preferred_element_type=F32))
    return (out, kv, kc, blocks) if return_blocks else (out, kv, kc)


# ---------------------------------------------------------------------------------------------
# MoE: reused q38mm-baseline fused EP kernels (fp8 row all-gather, push to token owners, combine)


def moe_local(m_in, w, layer: int):
    """Routed experts: the q38mm baseline's fused EP kernel (fp8 rows all-gathered, each
    expert's rows pushed back to their token's shard, then combined); w is layer-stacked and
    the kernel indexes the layer (no weight copy)."""
    routed = moe_fused.fused_moe_local(
        m_in, _bf(mm(m_in, w["router"][layer])).astype(F32), w["w13"], w["w2"], w["w13_s"],
        w["w2_s"], me=jax.lax.axis_index(AX), axis_name=AX, ep=jax.lax.axis_size(AX),
        topk=C.TOPK, layer=layer)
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
                st["kv"], st["kc"] = list(st["kv"]), list(st["kc"])
                out, st["kv"][qi], st["kc"][qi] = qsa_local(
                    a_in, w, st["kv"][qi], st["kc"][qi], c0, pos_l, layer=qi)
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
    max_len = layout.max_len_of(state["kv"][0])
    wspec = layout.weight_specs(None, layers, experts)
    sspec = layout.state_specs(None, max_len, layers)
    bad = check_chunk(c0, ids.shape[0])
    e = weights["embed"][ids]
    body_w = {k: v for k, v in weights.items() if k != "embed"}
    body_ws = {k: v for k, v in wspec.items() if k != "embed"}
    f = jax.shard_map(_body, in_specs=(body_ws, sspec, P(AX), P(AX), P()),
                      out_specs=(P(AX), sspec), check_vma=False)
    h, st = f(body_w, state, e, ple_e, c0)
    return poison(h, bad), st
