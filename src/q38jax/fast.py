"""Fast prefill: one shard_map over the 8-device axis.

Residual stream (HC, 4 x 2560) is sequence-parallel (T/8 tokens per device). QSA runs the q38mm
baseline's kernels and layout (3 q heads per device, DCP-paired KV; see qsa_local). GDN is
context-parallel: each device runs all heads over its own tokens and only the recurrent state
crosses devices (a scan over per-device affine state maps, sharded by head). MoE: experts split
64 per device.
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
from q38jax.config import BF16, F32
from q38jax import hc_kernel, layout
from q38jax.baseline_kernels.moe import layer as moe_fused
from q38jax.baseline_kernels import dcp_select
from q38jax.baseline_kernels.block_sparse_gqa_prefill import block_sparse_gqa_prefill
from q38jax.baseline_kernels.fused_dcp_blocks import dcp_keep_lists, dcp_own_selection, fused_dcp_blocks
from q38jax.baseline_kernels.indexer_components import qsa_indexing
from q38jax.baseline_kernels.sparsecore_topk import BITS_NEG_INF
from q38jax.baseline_kernels.streamindex_topk.metadata import cp_local_to_global
from q38jax.baseline_kernels.streamindex_topk.streamindex_topk import streamindex_topk
from q38jax.baseline_kernels.streamindex_topk.config import slot_scheduling_group_ids
from q38jax.baseline_kernels.streamindex_topk.topk_backend import SparseCoreTopK
from q38jax import ple_kernel, qsa_proj
from q38jax.env import env_bool, env_choice
from q38jax.layout import AX, CHUNK_ALIGN, any_bad, check_chunk, check_ids, poison

_bf = R._bf
mm = R.mm


def _combine_mix(x, out, inj, p, idx: tuple[int, ...] = (), emit_x: bool = True):
    """Residual combine (skipped when out is None) then the HC mix of module p[idx]."""
    if env_bool("Q38JAX_HC_KERNEL", True):  # read per trace: --env lands after import
        knobs = (("tm", "Q38JAX_HC_TM"), ("lc", "Q38JAX_HC_LC"), ("mr", "Q38JAX_HC_MR"))
        tile = {k: int(os.environ[e]) for k, e in knobs if e in os.environ}  # read at trace time
        return hc_kernel.combine_mix(x, out, inj, p, idx, emit_x, interpret=pallas_interpret(),
                                     **tile)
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
    return env_bool("Q38JAX_PALLAS_INTERPRET", False)


HALO = 16  # one bf16 sublane tile


def _conv_body(xp_scr, w_ref, o_ref, l2: bool):
    """Causal conv + silu of xp_scr rows [HALO, HALO + r), then l2norm per DK head when l2.
    xp_scr [D / 128, HALO + r, 128]: one lane tile wide, so the shifted row windows are
    contiguous."""
    r = o_ref.shape[0]
    off = HALO - (C.CONV_K - 1)
    for h in range(xp_scr.shape[0]):
        cols = pl.ds(h * 128, 128)
        acc = sum(w_ref[pl.ds(j, 1), cols].astype(F32) * xp_scr[h, pl.ds(off + j, r), :]
                  for j in range(C.CONV_K))
        y = jax.nn.silu(acc).astype(BF16)
        if l2:
            yh = y.astype(F32)
            y = _bf(yh * jax.lax.rsqrt(jnp.sum(yh * yh, -1, keepdims=True) + 1e-6))
        o_ref[:, cols] = y


def _fill_slabs(xp_scr, rows, x):
    """xp_scr[:, rows] = x [n, D] as D / 128 lane-tile slabs."""
    for h in range(xp_scr.shape[0]):
        xp_scr[h, rows, :] = x[:, h * 128 : (h + 1) * 128].astype(F32)


def _proj_conv_kernel(me_ref, a_ref, ah_ref, w_ref, cw_ref, st_ref, o_ref, tail_ref, xp_scr, *,
                      l2: bool):
    """Projection column block (bf16-rounded like _bf(mm)) then _conv_body. ah: the previous
    device's last HALO a_in rows, projected here for the halo; device 0 takes the conv state."""
    r = a_ref.shape[0]
    x = jnp.dot(a_ref[...], w_ref[...], preferred_element_type=F32).astype(BF16)
    xh = jnp.dot(ah_ref[...], w_ref[...], preferred_element_type=F32).astype(BF16)
    tail_ref[...] = x[r - HALO :]
    _fill_slabs(xp_scr, pl.ds(0, HALO), jnp.where(me_ref[0] == 0, st_ref[...], xh))
    _fill_slabs(xp_scr, pl.ds(HALO, r), x)
    _conv_body(xp_scr, cw_ref, o_ref, l2)


def proj_conv(a_in, a_halo, w, cw, st16, l2: bool, tn: int = 512):
    """Causal conv (+ l2norm) of _bf(a_in @ w) in one kernel. a_in [Tl, H], a_halo [HALO, H] the previous
    device's last rows, w (ws, gi) layer gi of stacked [L, H, D], cw (cws, gi) [L, CONV_K, D],
    st16 [HALO, D] the conv state front-padded. Returns (y [Tl, D], last HALO projected rows)."""
    (ws, gi), (cws, _) = w, cw
    t, h = a_in.shape
    d = ws.shape[-1]
    tn = math.gcd(d, tn)
    me = jax.lax.axis_index(AX).astype(jnp.int32).reshape(1)
    col = lambda rows: pl.BlockSpec((rows, tn), lambda j, m: (0, j))
    full = lambda rows: pl.BlockSpec((rows, h), lambda j, m: (0, 0))
    return pl.pallas_call(
        functools.partial(_proj_conv_kernel, l2=l2),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(d // tn,),
            in_specs=[full(t), full(HALO),
                      pl.BlockSpec((None, h, tn), lambda j, m: (gi, 0, j)),
                      pl.BlockSpec((None, C.CONV_K, tn), lambda j, m: (gi, 0, j)), col(HALO)],
            out_specs=[col(t), col(HALO)],
            scratch_shapes=[pltpu.VMEM((tn // 128, t + HALO, 128), F32)]),
        out_shape=[jax.ShapeDtypeStruct((t, d), BF16), jax.ShapeDtypeStruct((HALO, d), BF16)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=48 * 2**20),
        interpret=pallas_interpret(),
    )(me, a_in, a_halo, ws, cws, st16)


def _fs_block(kk_ref, g_ref, b_ref, t_ref):
    """One diagonal block of T = (I + A)^-1 by forward substitution, matrices on lanes (exact f32
    VPU; MXU tiles would be tiny). kk [b, b, L], g/beta [b, L], T [b, b, L];
    A_ij = beta_i kk_ij exp(g_i - g_j), j < i; T[i] = e_i - sum_{j<i} A_ij T[j].
    Row j of T is zero past column j, so only its first j // 8 + 1 sublane groups are touched."""
    b, lanes = g_ref.shape
    sub = jax.lax.broadcasted_iota(jnp.int32, (8, lanes), 0)
    for i in range(b):
        acc = [(sub + 8 * q == i).astype(F32) for q in range(i // 8 + 1)]
        if i:
            gi = g_ref[pl.ds(i, 1), :]
            a = b_ref[pl.ds(i, 1), :] * kk_ref[i, pl.ds(0, i), :] * jnp.exp(
                gi - g_ref[pl.ds(0, i), :])
            for j in range(i):
                aj = a[j : j + 1]
                for q in range(j // 8 + 1):
                    acc[q] = acc[q] - aj * t_ref[j, pl.ds(8 * q, 8), :]
        nz = 8 * len(acc)
        t_ref[i, pl.ds(0, nz), :] = jnp.concatenate(acc, 0)
        if nz < b:
            t_ref[i, pl.ds(nz, b - nz), :] = jnp.zeros((b - nz, lanes), F32)


def _fs_nat_kernel(kk_ref, g_ref, b_ref, t_ref, kkl_scr, tl_scr):
    """_fs_block for v head rep r = program id, both diagonal blocks. kk [L * c, c] rows
    (problem, i); g/beta [m, b, L]; T out [L * b, m * b]: rows (problem, i), lanes (block, j).
    Rows move to and from the lanes by sublane-strided loads / stores and full-tile transposes."""
    m, b, nh = g_ref.shape
    c = m * b

    @pl.when(pl.program_id(0) == 0)
    def _():
        for i in range(c):
            col = kk_ref[pl.ds(i, nh, stride=c), :].T  # [c, L]
            kkl_scr[i // b, i % b] = col[(i // b) * b : (i // b + 1) * b]

    for blk in range(m):
        _fs_block(kkl_scr.at[blk], g_ref.at[blk], b_ref.at[blk], tl_scr.at[blk])
    for i in range(b):
        t_ref[pl.ds(i, nh, stride=b), :] = jnp.concatenate(
            [tl_scr[blk, i] for blk in range(m)], 0).T


def _couple_kernel(td_ref, e_ref, t_ref):
    """Full T from its diagonal blocks: T21 = -T22 E21 T11. td [rep, nb, hk, h, 2h] (lanes: T11
    row | T22 row), e [nb, hv, h, h], T out [nb, hv, 2h, 2h]."""
    rep, nb, hk, h, _ = td_ref.shape
    dot = lambda a, b: jnp.dot(a, b, preferred_element_type=F32)  # Mosaic's f32 contraction
    left = jax.lax.broadcasted_iota(jnp.int32, (h, 2 * h), 1) < h
    zero = jnp.zeros((h, h), F32)
    for ci in range(nb):
        for v in range(hk * rep):
            d = td_ref[v % rep, ci, v // rep]
            t21 = -dot(d[:, h:], dot(e_ref[ci, v], d[:, :h]))
            t_ref[ci, v, :h] = jnp.where(left, d, 0.0)
            t_ref[ci, v, h:] = jnp.where(left, jnp.concatenate([t21, zero], 1), d)


def _wy_inverse(k: jax.Array, gc: jax.Array, beta: jax.Array) -> jax.Array:
    """T = (I + A)^-1 per chunk and v head, A = strict_lower(beta_i k_i.k_j exp(g_i - g_j)).

    k [T, Hk, DK] bf16, gc [n, c, Hv] chunk-local cumsum of g, beta [T, Hv]. Returns [n, Hv, c, c].
    Diagonal (c/2)-blocks by forward substitution, then T21 = -T22 E21 T11 (f32 matmuls).
    """
    n, c, hv = gc.shape
    hk = k.shape[1]
    rep, m, fs = hv // hk, 2, c // 2
    kc = k.reshape(n, c, hk, -1).swapaxes(1, 2)  # [n, Hk, c, DK]
    kk = jnp.einsum("nhid,nhjd->nhij", kc, kc, preferred_element_type=F32)  # exact: bf16 inputs
    g = gc.reshape(n, c, hk, rep).transpose(0, 2, 3, 1)  # [n, Hk, rep, c]
    bt = beta.reshape(n, c, hk, rep).transpose(0, 2, 3, 1)
    with jax.named_scope("fs"):
        nh = n * hk  # FS lanes: (chunk, qk head), one grid step per v head rep
        to_l = lambda x: x.reshape(n, hk, rep, m, fs).transpose(3, 2, 4, 0, 1).reshape(
            m, rep, fs, nh)
        vec = pl.BlockSpec((m, None, fs, nh), lambda r: (0, r, 0, 0))
        td = pl.pallas_call(
            _fs_nat_kernel, grid=(rep,),
            in_specs=[pl.BlockSpec((nh * c, c), lambda r: (0, 0)), vec, vec],
            out_specs=pl.BlockSpec((nh * fs, c), lambda r: (r, 0)),
            out_shape=jax.ShapeDtypeStruct((rep * nh * fs, c), F32),
            scratch_shapes=[pltpu.VMEM((m, fs, fs, nh), F32), pltpu.VMEM((m, fs, fs, nh), F32)],
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                                 vmem_limit_bytes=48 * 2**20),
            interpret=pallas_interpret())(kk.reshape(nh * c, c), to_l(g), to_l(bt))
    with jax.named_scope("lvl"):
        lo, hi_ = slice(0, fs), slice(fs, c)
        dec = jnp.exp(g[..., hi_, None] - g[..., None, lo])
        e21 = bt[..., hi_, None] * kk[:, :, None, hi_, lo] * dec
        nb, hb = math.gcd(n, 8), math.gcd(hv, HG)
        t = pl.pallas_call(
            _couple_kernel, grid=(n // nb, hv // hb),
            in_specs=[pl.BlockSpec((rep, nb, hb // rep, fs, c), lambda i, j: (0, i, j, 0, 0)),
                      pl.BlockSpec((nb, hb, fs, fs), lambda i, j: (i, j, 0, 0))],
            out_specs=pl.BlockSpec((nb, hb, c, c), lambda i, j: (i, j, 0, 0)),
            out_shape=jax.ShapeDtypeStruct((n, hv, c, c), F32),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
            interpret=pallas_interpret())(td.reshape(rep, n, hk, fs, c),
                                          e21.reshape(n, hv, fs, fs))
    return t


HG = 6  # v heads per recurrence grid step (2 qk heads)


def _out_body(q_ref, k_ref, v_ref, z_ref, t_ref, gr_ref, gcol_ref, bcol_ref, nw_ref, st_scr, y_ref):
    """nb chunks of c tokens, HG v heads, from S^T in st_scr [HG, DK, DV] (updated in place).

    Per chunk and v head (WY form, T from _wy_inverse): w = T (beta e^g k), u = T (beta v),
    vn = u - w S^T, o = (q e^g) S^T + (qk * decay) vn, S^T <- e^g_last S^T + (k^T e^(g_last-g)) vn;
    y = rmsnorm(bf16(o)) * w_norm * sigmoid(z).
    """
    nb, hv, c = gr_ref.shape
    dk = C.DK
    rep = hv // (k_ref.shape[1] // dk)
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
                g_last = gr[:, c - 1 :]
                st = st_scr[h]
                vb = v_ref[rows, pl.ds(h * dk, dk)]
                # Matmuls sharing an operand are stacked: 3 MXU ops per head instead of 6.
                wu = dot(t_ref[ci, h], jnp.concatenate([(bc * eg) * kq, bc * vb.astype(F32)], 1))
                ws = dot(jnp.concatenate([wu[:, :dk], qq * eg], 0), st)
                vn = wu[:, dk:] - ws[:c]
                od = dot(jnp.concatenate([qk * decay, kqt * jnp.exp(g_last - gr)], 0), vn)
                o = (ws[c:] + od[:c]).astype(BF16).astype(F32)
                upd = od[c:]
                y = o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + C.EPS) * nw_ref[...]
                zh = z_ref[rows, pl.ds(h * dk, dk)].astype(F32)
                y_ref[rows, pl.ds(h * dk, dk)] = (y * jax.nn.sigmoid(zh)).astype(y_ref.dtype)
                st_scr[h] = jnp.exp(g_last) * st + upd


def _gdn_kernel(q_ref, k_ref, v_ref, z_ref, t_ref, gr_ref, gcol_ref, bcol_ref, nw_ref, s0_ref,
                y_ref, st_scr):
    """Grid (head group, chunk block); S^T per v head stays in VMEM across the chunk axis."""
    @pl.when(pl.program_id(1) == 0)
    def _():
        st_scr[...] = s0_ref[...]

    _out_body(q_ref, k_ref, v_ref, z_ref, t_ref, gr_ref, gcol_ref, bcol_ref, nw_ref, st_scr, y_ref)


def _map_init(st_scr):
    dk, dv = C.DK, C.DV
    eye = (jax.lax.broadcasted_iota(jnp.int32, (dk, dk), 0)
           == jax.lax.broadcasted_iota(jnp.int32, (dk, dk), 1)).astype(F32)
    st_scr[...] = jnp.broadcast_to(jnp.concatenate([jnp.zeros((dk, dv), F32), eye], 1),
                                   st_scr.shape)


def _map_body(k_ref, v_ref, t_ref, gr_ref, gcol_ref, bcol_ref, st_scr):
    """The recurrence of _out_body on [S^T | P] from [0 | I] with no input for P (u = 0); the
    final [S^T | P] is [B | M] of the token range's map S^T -> M S^T + B. No q / z work."""
    nb, hv, c = gr_ref.shape
    dk, dv = C.DK, C.DV
    rep = hv // (k_ref.shape[1] // dk)
    dot = lambda a, b: jnp.dot(a, b, preferred_element_type=F32)
    for ci in range(nb):
        rows = pl.ds(ci * c, c)
        for hk in range(hv // rep):
            kq = k_ref[rows, pl.ds(hk * dk, dk)].astype(F32)
            kqt = kq.T
            for r in range(rep):
                h = hk * rep + r
                gr = gr_ref[ci, pl.ds(h, 1), :]
                gcl = gcol_ref[ci, :, pl.ds(h, 1)]
                bc = bcol_ref[ci, :, pl.ds(h, 1)]
                g_last = gr[:, c - 1 :]
                st = st_scr[h]
                vb = v_ref[rows, pl.ds(h * dk, dk)]
                wu = dot(t_ref[ci, h], jnp.concatenate(
                    [(bc * jnp.exp(gcl)) * kq, bc * vb.astype(F32)], 1))
                ws = dot(wu[:, :dk], st)
                vn = jnp.concatenate([wu[:, dk:] - ws[:, :dv], -ws[:, dv:]], 1)
                upd = dot(kqt * jnp.exp(g_last - gr), vn)
                st_scr[h] = jnp.exp(g_last) * st + upd


def _gdn_map_kernel(k_ref, v_ref, t_ref, gr_ref, gcol_ref, bcol_ref, m_ref, st_scr):
    """Per v head [B | M] of the token range; same grid as _gdn_kernel."""
    @pl.when(pl.program_id(1) == 0)
    def _():
        _map_init(st_scr)

    _map_body(k_ref, v_ref, t_ref, gr_ref, gcol_ref, bcol_ref, st_scr)

    @pl.when(pl.program_id(1) == pl.num_programs(1) - 1)
    def _():
        m_ref[...] = st_scr[...]


def _gdn_prep(g, beta, chunk: int):
    """Chunk-local cumsum of g and the per-head-group layouts the kernels block on."""
    t, hv = g.shape
    n, hg = t // chunk, math.gcd(hv, HG)
    tri = jnp.tril(jnp.ones((chunk, chunk), F32))
    # XLA's cumsum on this layout ran 23 us/layer; an f32 matmul by tril(1) is ~1.
    gc = jnp.einsum("ij,njh->nih", tri, g.reshape(n, chunk, hv),
                    precision=jax.lax.Precision.HIGHEST)  # [n, c, Hv]
    grp = lambda x: x.reshape(n, chunk, hv // hg, hg).transpose(0, 2, 1, 3)  # [n, G, c, HG]
    return gc, grp(gc), grp(beta.reshape(n, chunk, hv))


def gdn_outputs(q, k, v, z, g, beta, norm_w, s0, chunk: int = 128, block: int = 8,
                prep=None):
    """q, k [T, Hk*DK] bf16 (l2-normed, q unscaled), v, z [T, Hv*DV] bf16, g/beta [T, Hv] f32,
    norm_w [DV], s0 [Hv, DK, DV] f32 (S^T). Returns gated y [T, Hv*DV] bf16; v head j uses qk
    head j // (Hv / Hk). prep: (gc, gcol, bcol, tinv) when the caller already has them.

    The WY inverse is batched over all chunks outside the kernel (64x64 matmuls underfill the MXU
    in-kernel); the rest runs in one Pallas kernel, block chunks per serial grid step.
    """
    t, hv = g.shape
    _, gcol, bcol, tinv = prep or gdn_prep_all(k, g, beta, chunk)
    hg = gcol.shape[-1]
    dv = C.DV
    nwb = pl.BlockSpec((1, dv), lambda h, i: (0, 0))
    s0b = pl.BlockSpec((hg, C.DK, dv), lambda h, i: (h, 0, 0))
    block_ = math.gcd(t // chunk, block)
    with jax.named_scope("kern"):
        return pl.pallas_call(
            _gdn_kernel, grid=(hv // hg, t // chunk // block_),
            in_specs=[pl.BlockSpec((block_ * chunk, a.shape[1] * hg // hv), lambda h, i: (i, h))
                      for a in (q, k, v, z)] + [
                pl.BlockSpec((block_, hg, chunk, chunk), lambda h, i: (i, h, 0, 0)),
                pl.BlockSpec((block_, None, hg, chunk), lambda h, i: (i, h, 0, 0)),
                pl.BlockSpec((block_, None, chunk, hg), lambda h, i: (i, h, 0, 0)),
                pl.BlockSpec((block_, None, chunk, hg), lambda h, i: (i, h, 0, 0)), nwb, s0b],
            out_specs=pl.BlockSpec((block_ * chunk, hg * dv), lambda h, i: (i, h)),
            out_shape=jax.ShapeDtypeStruct(v.shape, BF16),
            scratch_shapes=[pltpu.VMEM((hg, C.DK, dv), F32)],
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
            interpret=pallas_interpret(),
        )(q, k, v, z, tinv, jnp.swapaxes(gcol, 2, 3), gcol, bcol,
          norm_w.astype(F32).reshape(1, dv), s0)


def gdn_prep_all(k, g, beta, chunk: int = 128):
    """(gc, gcol, bcol, tinv): cumsum layouts and the WY inverse, shared by both kernels."""
    gc, gcol, bcol = _gdn_prep(g, beta, chunk)
    with jax.named_scope("inv"):
        tinv = _wy_inverse(k.reshape(g.shape[0], -1, C.DK), gc, beta)
    return gc, gcol, bcol, tinv


def gdn_state_map(k, v, prep, chunk: int = 128, block: int = 8) -> jax.Array:
    """[Hv, DK, DV + DK]: per v head [B | M] of the token range's map S^T -> M S^T + B."""
    _, gcol, bcol, tinv = prep
    n, _, _, hg = gcol.shape
    hv = v.shape[1] // C.DV
    dk, w = C.DK, C.DV + C.DK
    block_ = math.gcd(n, block)
    with jax.named_scope("map"):
        return pl.pallas_call(
            _gdn_map_kernel, grid=(hv // hg, n // block_),
            in_specs=[pl.BlockSpec((block_ * chunk, a.shape[1] * hg // hv), lambda h, i: (i, h))
                      for a in (k, v)] + [
                pl.BlockSpec((block_, hg, chunk, chunk), lambda h, i: (i, h, 0, 0)),
                pl.BlockSpec((block_, None, hg, chunk), lambda h, i: (i, h, 0, 0)),
                pl.BlockSpec((block_, None, chunk, hg), lambda h, i: (i, h, 0, 0)),
                pl.BlockSpec((block_, None, chunk, hg), lambda h, i: (i, h, 0, 0))],
            out_specs=pl.BlockSpec((hg, dk, w), lambda h, i: (h, 0, 0)),
            out_shape=jax.ShapeDtypeStruct((hv, dk, w), F32),
            scratch_shapes=[pltpu.VMEM((hg, dk, w), F32)],
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
            interpret=pallas_interpret(),
        )(k, v, tinv, jnp.swapaxes(gcol, 2, 3), gcol, bcol)


GDN_COLLECTIVE_ID = 3  # barrier semaphore id (the reused MoE kernels take 0)


def _gdn_cp_kernel(me_ref, q_ref, k_ref, v_ref, z_ref, t_ref, gr_ref, gcol_ref, bcol_ref, nw_ref,
                   x0_ref, y_ref, maps_hbm, sin_hbm, xo_ref,
                   mst, ost, xin, mbuf, send_m, recv_m, send_s, recv_s, loc):
    """Grid (2 nd,): steps [0, nd) build the head groups' [B | M] maps, steps [nd, 2 nd) the
    outputs. Device me maps group (me + 1 + s) % nd at step s and pushes it to that group's owner
    (device g owns group g) while the next group computes; own group last, so only its local copy
    is exposed. The owner scans the nd maps and pushes each device its entering state, one push
    per step to me + 1, me + 2, ...; outputs run group me first, then me - 1, ...: arrival order."""
    s = pl.program_id(0)
    nd = pl.num_programs(0) // 2
    me = me_ref[0]
    hg, dk, w = mst.shape[1:]
    dv = C.DV
    dot = lambda a, b: jnp.dot(a, b, preferred_element_type=F32)
    dev = lambda d: dict(device_id=(d,), device_id_type=pl.DeviceIdType.MESH)
    map_push = lambda p, d: pltpu.make_async_remote_copy(
        mst.at[p], maps_hbm.at[me], send_m, recv_m, **dev(d))
    sin_push = lambda e: pltpu.make_async_remote_copy(
        xin.at[e], sin_hbm.at[me], send_s, recv_s.at[me], **dev(e))

    @pl.when(s == 0)
    def _():
        barrier = pltpu.get_barrier_semaphore()
        for i in range(nd):
            pl.semaphore_signal(barrier, inc=1, **dev(jnp.int32(i)))
        pl.semaphore_wait(barrier, nd)

    @pl.when(s < nd)
    def _():
        # One map buffer per step: pushes never wait for a buffer (reusing 2 or 3 cost 25 / 10 us).
        _map_init(mst.at[s])
        _map_body(k_ref, v_ref, t_ref, gr_ref, gcol_ref, bcol_ref, mst.at[s])

        @pl.when(s < nd - 1)
        def _():
            map_push(s, jax.lax.rem(me + 1 + s, nd)).start()

    @pl.when(s == nd - 1)
    def _():
        own = pltpu.make_async_copy(mst.at[nd - 1], maps_hbm.at[me], recv_m)
        own.start()
        for _ in range(nd - 1):
            map_push(0, 0).wait_send()  # send_m counts bytes: nd - 1 equal pushes
        for _ in range(nd):
            own.wait()  # recv_m counts bytes: nd equal slots
        x = x0_ref[...]
        fetch = lambda e: pltpu.make_async_copy(maps_hbm.at[e], mbuf.at[e % 2], loc.at[e % 2])
        fetch(0).start()
        for e in range(nd):
            xin[e] = x
            if e + 1 < nd:
                fetch(e + 1).start()
            fetch(e).wait()
            mb = mbuf.at[e % 2]
            x = jnp.stack([dot(mb[h, :, dv:], x[h]) + mb[h, :, :dv] for h in range(hg)])
        xo_ref[...] = x
        sin_push(jax.lax.rem(me + 1, nd)).start()

    @pl.when(s >= nd)
    def _():
        i = s - nd
        g = jax.lax.rem(me + nd - i, nd)

        # One push per step: concurrent pushes would share the links and all land late; device
        # me + i + 1 needs this one a step from now.
        @pl.when(jnp.logical_and(i > 0, i < nd - 1))
        def _():
            sin_push(jax.lax.rem(me + i + 1, nd)).start()

        @pl.when(i == 0)
        def _():
            ost[...] = xin[me]

        @pl.when(i > 0)
        def _():
            pltpu.make_async_remote_copy(xin.at[0], sin_hbm.at[g], send_s, recv_s.at[g],
                                         **dev(g)).wait_recv()
            cp = pltpu.make_async_copy(sin_hbm.at[g], ost, loc.at[0])
            cp.start()
            cp.wait()

        _out_body(q_ref, k_ref, v_ref, z_ref, t_ref, gr_ref, gcol_ref, bcol_ref, nw_ref, ost,
                  y_ref)

    @pl.when(s == 2 * nd - 1)
    def _():
        for _ in range(1, nd):
            sin_push(0).wait_send()


def gdn_cp_fused(q, k, v, z, norm_w, x0, prep, chunk: int = 128):
    """gdn_cp in one kernel (inside the shard_map): x0 this device's Hv/nd heads S^T
    [Hv/nd, DK, DV]. Returns (y, new S^T of those heads)."""
    nd = jax.lax.axis_size(AX)
    _, gcol, bcol, tinv = prep
    n, ng, _, hg = gcol.shape
    t = n * chunk
    dk, dv = C.DK, C.DV
    if ng != nd or x0.shape[0] != hg:
        raise ValueError(f"fused CP GDN needs one {hg}-head group per device, got {ng} on {nd}")
    me = jax.lax.axis_index(AX).astype(jnp.int32).reshape(1)

    def grp(s, m):  # head group at step s
        m = m[0]
        return jnp.where(s < nd, jax.lax.rem(m + 1 + s, nd), jax.lax.rem(m + 2 * nd - s, nd))

    qz = lambda s, m: jnp.where(s < nd, m[0], grp(s, m))
    col = lambda a, f: pl.BlockSpec((t, a.shape[1] // ng), lambda s, m: (0, f(s, m)))
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    full = lambda *sh: pl.BlockSpec(sh, lambda s, m: (0,) * len(sh))
    with jax.named_scope("cpk"):
        y, _, _, xo = pl.pallas_call(
            _gdn_cp_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, grid=(2 * nd,),
                in_specs=[col(q, qz), col(k, grp), col(v, grp), col(z, qz),
                          pl.BlockSpec((n, hg, chunk, chunk), lambda s, m: (0, grp(s, m), 0, 0)),
                          pl.BlockSpec((n, None, hg, chunk), lambda s, m: (0, grp(s, m), 0, 0)),
                          pl.BlockSpec((n, None, chunk, hg), lambda s, m: (0, grp(s, m), 0, 0)),
                          pl.BlockSpec((n, None, chunk, hg), lambda s, m: (0, grp(s, m), 0, 0)),
                          full(1, dv), full(hg, dk, dv)],
                out_specs=[col(v, qz), hbm, hbm, full(hg, dk, dv)],
                scratch_shapes=[
                    pltpu.VMEM((nd, hg, dk, dv + dk), F32), pltpu.VMEM((hg, dk, dv), F32),
                    pltpu.VMEM((nd, hg, dk, dv), F32), pltpu.VMEM((2, hg, dk, dv + dk), F32),
                    pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA,
                    pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA((nd,)),
                    pltpu.SemaphoreType.DMA((2,))]),
            out_shape=[jax.ShapeDtypeStruct(v.shape, BF16),
                       jax.ShapeDtypeStruct((nd, hg, dk, dv + dk), F32),
                       jax.ShapeDtypeStruct((nd, hg, dk, dv), F32),
                       jax.ShapeDtypeStruct((hg, dk, dv), F32)],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",), collective_id=GDN_COLLECTIVE_ID,
                vmem_limit_bytes=56 * 2**20),
            interpret=pltpu.InterpretParams() if pallas_interpret() else False,
        )(me, q, k, v, z, tinv, jnp.swapaxes(gcol, 2, 3), gcol, bcol,
          norm_w.astype(F32).reshape(1, dv), x0)
    return y, xo


def gdn_chunked(q, k, v, z, g, beta, norm_w, s0, chunk: int = 128, block: int = 8):
    """Single token range: s0 [Hv, DV, DK] f32 -> (gated y [T, Hv*DV] bf16, new state)."""
    prep = gdn_prep_all(k, g, beta, chunk)
    y = gdn_outputs(q, k, v, z, g, beta, norm_w, jnp.swapaxes(s0, -1, -2), chunk, block, prep)
    bm = gdn_state_map(k, v, prep, chunk, block)
    st = jnp.einsum("hij,hjv->hiv", bm[..., C.DV :], jnp.swapaxes(s0, -1, -2),
                    precision=jax.lax.Precision.HIGHEST) + bm[..., : C.DV]
    return y, jnp.swapaxes(st, -1, -2)


def gdn_cp(q, k, v, z, g, beta, norm_w, ssm, chunk: int = 128):
    """gdn_outputs over the token axis split across devices (inside the shard_map), see
    gdn_cp_fused. ssm: this device's Hv/nd heads [Hv/nd, DV, DK]; returns y and them updated."""
    prep = gdn_prep_all(k, g, beta, chunk)
    y, xo = gdn_cp_fused(q, k, v, z, norm_w, jnp.swapaxes(ssm, -1, -2), prep, chunk)
    return y, jnp.swapaxes(xo, -1, -2)


def gdn_local(a_in: jax.Array, w: dict, gi: int, conv: tuple[jax.Array, ...], ssm: jax.Array):
    """Context-parallel GDN on this device's Tl tokens, all heads. w: layer-stacked weights
    (replicated), layer gi; conv: replicated (q, k, v) conv states [3, D]; ssm: this device's Hv/nd
    heads of the state [Hv/nd, DV, DK]. Returns gated y [Tl, Hv*DV] bf16, this device's last
    projected rows (the new conv state if this is the last device) and the new ssm state."""
    nd = jax.lax.axis_size(AX)
    ring = [(i, (i + 1) % nd) for i in range(nd)]
    with jax.named_scope("pconv"):
        # Halo: the previous device's last a_in rows, projected in-kernel; device 0 takes the
        # carried conv state.
        a_halo = jax.lax.ppermute(a_in[-HALO:], AX, ring)
        outs, tails = [], []
        for n, st, cname, l2 in zip(("wq", "wk", "wv"), conv, ("conv_q", "conv_k", "conv_v"),
                                    (True, True, False)):
            st16 = jnp.pad(st, ((HALO - st.shape[0], 0), (0, 0)))
            y_, tail = proj_conv(a_in, a_halo, (w[n], gi), (w[cname], gi), st16, l2)
            outs.append(y_)
            tails.append(tail[-st.shape[0] :])
        q, k, v = outs
    with jax.named_scope("proj"):
        z = _bf(mm(a_in, w["wz"][gi]))
        b = _bf(mm(a_in, w["wb"][gi])).astype(F32)
        a = _bf(mm(a_in, w["wa"][gi])).astype(F32)
    g = -jnp.exp(w["A_log"][gi].astype(F32)) * jax.nn.softplus(a + w["dt_bias"][gi].astype(F32))
    beta = jax.nn.sigmoid(b)
    y, ssm = gdn_cp(q, k, v, z, g, beta, w["norm"][gi], ssm, chunk=min(128, a_in.shape[0]))
    return y, tails, ssm


# ---------------------------------------------------------------------------------------------
# QSA, sequence-parallel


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
    bounded = env_bool("Q38JAX_SC_BOUNDED", False)
    if env_bool("Q38JAX_SC_OVERLAP", True):
        return SparseCoreTopK(bounded_copy=bounded)
    return _SequentialSparseCoreTopK(bounded_copy=bounded)


class _SequentialSparseCoreTopK(SparseCoreTopK):
    """The baseline's DCP selector: SparseCore top-k without the scoring overlap annotations."""

    overlaps_scoring: ClassVar[bool] = False


def _sc_chunk(rows: int) -> int:
    """Q38JAX_SC_CHUNK selection rows per SparseCore top-k chunk; raises where the requested
    overlap (Q38JAX_SC_OVERLAP) cannot split rows into chunks."""
    chunk = int(os.environ.get("Q38JAX_SC_CHUNK", "512"))
    if rows > chunk and rows % chunk and env_bool("Q38JAX_SC_OVERLAP", True):
        raise ValueError(f"Q38JAX_SC_OVERLAP: {rows} selection rows are not a multiple of "
                         f"Q38JAX_SC_CHUNK={chunk}")
    return chunk


def _proj_groups(layer: int, rows: int):
    """Q38JAX_QPROJ_GROUPS=1: put the selection-independent projections into the SparseCore top-k
    scheduling groups (section i -> group i), so they run while the SparseCore selects."""
    chunk = _sc_chunk(rows)
    n = rows // chunk if rows % chunk == 0 else 1
    on = env_bool("Q38JAX_QPROJ_GROUPS", True) and n > 1 and env_bool("Q38JAX_SC_OVERLAP", True)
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
    chunk = _sc_chunk(rows)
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
    chunk = _sc_chunk(rows)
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


def _split_runs() -> bool:
    """Q38JAX_SP_MERGE=runs (default): the split merge keeps each half's winners in place (two
    ascending runs, [Tl, 1024] with -1 holes) instead of sorting them into one list (sort)."""
    return env_choice("Q38JAX_SP_MERGE", "runs", ("runs", "sort")) == "runs"


def _select_sp_split(qi: jax.Array, kc: jax.Array, seq_len, layer: int) -> jax.Array:
    """_select_sp as the baseline's two DCP halves on one device: SparseCore rows over each half
    of the groups (owned kc pages of DCP rank h via page_indices: half-length rows, no
    cooperative subcores), then the fused_dcp_blocks keep rule merges the two lists. Returns
    global group ids [Tl, 512] ascending, -1 padded, or with _split_runs [Tl, 1024]: each half's
    winners ascending in its own 512 columns, -1 holes."""
    per = C.DCP_PAGE // (C.COMPRESS * C.KC_PAGE)
    j = jnp.arange(kc.shape[0] // C.DCP, dtype=jnp.int32)
    vals, gids = [], []
    for h in range(C.DCP):
        pages = (j // per) * (per * C.DCP) + h * per + j % per
        v, g = _select_shard(qi, kc, seq_len, jnp.int32(h), layer * C.DCP + h, page_indices=pages)
        vals.append(v)
        gids.append(g)
    merge = dcp_keep_lists if _split_runs() else fused_dcp_blocks
    return merge(jnp.stack(vals), jnp.stack(gids), C.TOPK_BLOCKS, interpret=pallas_interpret())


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


def _indexer_proj(a_in, w, pos_l, fused: tuple | None) -> tuple[jax.Array, jax.Array]:
    """Indexer qi [Tl, NIDX, DIDX] and k_raw [Tl, DIDX]. XLA by default: the top-k flips on the
    last bit of qi, and the projection kernel's rounding is not the reference's (thousands of
    rows' selections differ); Q38JAX_QSA_IDX_KERNEL=1 uses it anyway (A/B)."""
    tl = a_in.shape[0]
    if fused is not None and env_bool("Q38JAX_QSA_IDX_KERNEL", False):
        ws, li, cos, sin = fused
        qi, k_raw = qsa_proj.proj_norm_rope(a_in, ws["widx"], li, w["iq_norm"], C.DIDX,
                                            C.NIDX * C.DIDX, C.DIDX, cos, sin)
        return qi.reshape(tl, C.NIDX, C.DIDX), k_raw
    idx = mm(a_in, w["widx"])
    qi = _bf(R.rope(_bf(R.gemma_rms(_bf(idx[:, : C.NIDX * C.DIDX].reshape(tl, C.NIDX, C.DIDX)),
                                    w["iq_norm"])), pos_l))
    return qi, _bf(idx[:, C.NIDX * C.DIDX :])


def qsa_local_sp(a_in, w, kv, kc, c0, pos_l, return_blocks: bool = False, layer: int = 0,
                 wstk: dict | None = None):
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
    fused = qsa_proj.enabled()
    if fused:  # projection + norm + rope kernels on the stacked weights (no per-layer slice copy)
        ws, li = (wstk, layer) if wstk is not None else (jax.tree.map(lambda a: a[None], w), 0)
        cos, sin = qsa_proj.rope_tables(pos_l)
    qi, k_raw = _indexer_proj(a_in, w, pos_l, (ws, li, cos, sin) if fused else None)
    pooled = _bf(jnp.mean(k_raw.astype(F32).reshape(tl // C.COMPRESS, C.COMPRESS, C.DIDX), 1))
    kc_l = _bf(R.rope(_bf(R.gemma_rms(pooled, w["ik_norm"])), pos_l[:: C.COMPRESS]))
    kc_new = layout.kc_chunk_sp(jax.lax.all_gather(kc_l, AX, tiled=True))[None]
    kc = jax.lax.dynamic_update_slice(kc, kc_new, (0, c0 // (C.COMPRESS * C.KC_PAGE), 0, 0, 0))

    sel_mode = env_choice("Q38JAX_SP_SEL", "split", ("split", "pair", "single"))
    # The SparseCore call whose scheduling groups the projections join: split mode's first half
    # (slot 2 * layer, Tl rows), pair mode's pair call (slot layer, 2 * Tl rows).
    grp = (_proj_groups(layer * C.DCP, tl) if sel_mode == "split"
           else _proj_groups(layer, 2 * tl if sel_mode == "pair" else tl))
    # Q38JAX_SP_BALANCE=1: attention rows round-robin over devices in 128-row blocks (device d
    # gets block d of every device's rows), so a dense early-token range does not land on one
    # device; a_in / selection all-to-all in, the o_proj output all-to-all back. zig: devices d
    # and nd - 1 - d swap their second halves (one ppermute each for a_in, selection, output).
    bal_mode = env_choice("Q38JAX_SP_BALANCE", "0", ("0", "1", "zig"))
    balance = bal_mode != "0"
    g_rows, hl = tl // nd, tl // 2
    if bal_mode == "1" and tl % nd:
        raise ValueError(f"Q38JAX_SP_BALANCE: {tl} rows per device do not split over {nd} devices")
    if bal_mode == "zig":
        mirror = lambda x: jax.lax.ppermute(x, AX, [(i, nd - 1 - i) for i in range(nd)])
        a2a = lambda x: jnp.concatenate([x[:hl], mirror(x[hl:])], 0)
    else:
        a2a = lambda x: jax.lax.all_to_all(x, AX, 0, 0, tiled=True)
    if bal_mode == "1":
        a_q = a2a(a_in)
        pos_q = (c0 + (jnp.arange(nd, dtype=jnp.int32)[:, None] * tl + d * g_rows
                       + jnp.arange(g_rows, dtype=jnp.int32)[None])).reshape(tl)
    elif bal_mode == "zig":
        a_q = a2a(a_in)
        pos_q = jnp.concatenate([pos_l[:hl], pos_l[hl:] + (nd - 1 - 2 * d) * tl])
    else:
        a_q, pos_q = a_in, pos_l
    with grp(0):
        if fused:  # wq blocks: one head's [q | gate]; balanced rows need their own rope tables
            cq, sq = qsa_proj.rope_tables(pos_q) if balance else (cos, sin)
            q, gate = qsa_proj.proj_norm_rope(a_q, ws["wq"], li, w["q_norm"], C.HD, C.HD, C.HD,
                                              cq, sq)
            q, gate = q.reshape(tl, C.NQ, C.HD), gate.reshape(tl, C.NQ, C.HD)
        else:
            q_all = mm(a_q, w["wq"]).reshape(tl, C.NQ, 2, C.HD)
            q = R.rope(_bf(R.gemma_rms(_bf(q_all[:, :, 0]), w["q_norm"])), pos_q)
            gate = _bf(q_all[:, :, 1])
        q8 = R.to_fp8(q).astype(BF16)
    with grp(1):
        if fused:
            k = qsa_proj.proj_norm_rope(a_in, ws["wk"], li, w["k_norm"], C.HD, C.NKV * C.HD, 0,
                                        cos, sin)[0].reshape(tl, C.NKV, C.HD)
        else:
            k = R.rope(_bf(R.gemma_rms(_bf(mm(a_in, w["wk"]).reshape(tl, C.NKV, C.HD)), w["k_norm"])), pos_l)
        v = _bf(mm(a_in, w["wv"]).reshape(tl, C.NKV, C.HD))
        rows = layout.kv_rows_sp(R.to_fp8(k), R.to_fp8(v))  # [Tl, 1, 4, HD]
    rows = jax.lax.all_gather(rows, AX, tiled=True).reshape(1, t // layout.SP_PAGE, layout.SP_PAGE, 1, C.KV_SLOTS, C.HD)
    kv = jax.lax.dynamic_update_slice(kv, rows, (0, c0 // layout.SP_PAGE, 0, 0, 0, 0))

    mode = sel_mode
    if mode == "split":
        sel = _select_sp_split(qi, kc[0], c0 + (d + 1) * tl, layer)
    elif mode == "pair":
        sel = _select_sp_pair(qi, kc[0], c0, d, layer)
    elif mode == "single":
        sel = _select_sp(qi, kc[0], c0 + (d + 1) * tl, layer)
        sel = jnp.where(sel >= 0, sel, -1)
    else:
        raise ValueError(f"Q38JAX_SP_SEL={mode}: split, pair or single")
    sel_q = a2a(sel) if balance else sel
    runs = 2 if mode == "split" and _split_runs() else 1
    pages = kv.shape[1]
    table = jnp.broadcast_to(jnp.arange(pages, dtype=jnp.int32), (tl, pages))
    kvt = int(os.environ.get("Q38JAX_SP_KVT", str(layout.SP_PAGE)))
    split = int(os.environ.get("Q38JAX_SP_HEADSPLIT", "1"))
    if split == 1:
        qb = int(os.environ.get("Q38JAX_SP_QB", "256"))
        o = block_sparse_gqa_prefill(
            q8, sel_q, pos_q + 1, table, kv[0], ratio=C.COMPRESS, kv_heads=C.NKV, query_block=qb,
            kv_tile=kvt, bf16_io=True, query_tile=int(os.environ.get("Q38JAX_SP_QT", "128")),
            selection_runs=runs)
    else:
        # Head groups of one kv head each, so the whole Tl-row block shares every decoded KV tile
        # (query_block * heads stays within the kernel's state footprint).
        per = C.NQ // split if 0 < split <= C.NQ else 0
        if per == 0 or C.NQ % split or split % C.NKV or (C.NQ // C.NKV) % per:
            raise ValueError(f"Q38JAX_SP_HEADSPLIT={split} must split each kv head's q heads")
        o = jnp.concatenate([block_sparse_gqa_prefill(
            q8[:, g * per:(g + 1) * per], sel_q, pos_q + 1, table, kv[0], ratio=C.COMPRESS, kv_heads=1,
            kv_head_offset=(g * per) // (C.NQ // C.NKV), query_block=tl, kv_tile=kvt, bf16_io=True,
            query_tile=int(os.environ.get("Q38JAX_SP_QT", "256")), selection_runs=runs)
            for g in range(split)], 1)
    y = _bf(_bf(o).astype(F32) * jax.nn.sigmoid(gate.astype(F32))).reshape(tl, C.NQ * C.HD)
    out = _bf(mm(y, w["wo"]))
    if balance:
        out = a2a(out)
    if not return_blocks:
        return out, kv, kc
    big = jnp.iinfo(jnp.int32).max
    srt = jnp.sort(jnp.where(sel >= 0, sel, big), axis=1)[:, : C.TOPK_BLOCKS]
    blocks = jax.lax.all_gather(jnp.where(srt == big, -1, srt), AX, tiled=True)
    return out, kv, kc, blocks


def qsa_local(a_in, w, kv, kc, c0, pos_l, return_blocks: bool = False, layer: int = 0,
              wstk: dict | None = None):
    """The q38mm baseline's QSA layout (token_shard_compressed_dcp, shard merge) on SP tokens a_in [Tl, H].

    kv [1, pages, DCP_PAGE, 1, 4, HD] fp8: this device's cache of this layer; kc [1, kpages,
    16, 2, KC_LANES] bf16: its owned compressed keys. c0 and T multiples of 1024.
    Returns (out [Tl, H], kv, kc), plus the selection [T, 512] with return_blocks (checks).
    """
    if layout.qsa_sp():
        return qsa_local_sp(a_in, w, kv, kc, c0, pos_l, return_blocks, layer, wstk)
    tl = a_in.shape[0]
    nd = jax.lax.axis_size(AX)
    d = jax.lax.axis_index(AX)
    r = d % C.DCP
    t = tl * nd
    entry = CHUNK_ALIGN
    if t % entry:
        raise ValueError(f"chunk of {t} tokens is not a multiple of {entry} (callers run check_chunk on c0)")
    # Indexer projections on the local tokens; the pair's token shard is its two ranks' rows.
    fused = qsa_proj.enabled()
    if fused:  # projection + norm + rope kernels on the stacked weights (no per-layer slice copy)
        ws, li = (wstk, layer) if wstk is not None else (jax.tree.map(lambda a: a[None], w), 0)
        cos, sin = qsa_proj.rope_tables(pos_l)
    qi, k_raw = _indexer_proj(a_in, w, pos_l, (ws, li, cos, sin) if fused else None)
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
        kv_new = layout.kv_rows(R.to_fp8(k), R.to_fp8(v)).reshape(1, t // entry, C.DCP_PAGE, 1, C.KV_SLOTS, C.HD)
        kv = jax.lax.dynamic_update_slice(kv, kv_new, (0, c0 // entry, 0, 0, 0, 0))
        q8 = R.to_fp8(q).astype(BF16)

    # Selection: local top-512 per pair rank over the pair's token shard; rank r merges shard rows
    # [r * Tl, (r + 1) * Tl) (its own tokens) from both ranks' lists, and an all-gather restores
    # token order. The merge is order-free in its candidates, so no rank ordering is needed.
    qi_pair = _pair_gather(qi).reshape(2 * tl, C.NIDX, C.DIDX)
    seq_len = c0 + (d // C.DCP + 1) * 2 * tl
    vals, gid = _select_shard(qi_pair, kc[0], seq_len, r, layer)
    half = lambda x, i: jax.lax.dynamic_slice_in_dim(x, i * tl, tl, 0)
    local_sel = env_bool("Q38JAX_QSA_LOCAL_SEL", True)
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
    ep = jax.lax.axis_size(AX)
    wire, x = None, m_in
    if moe_fused.dense_wire():
        # Quantize first and hold the router and shared expert behind it: the wire all-gather is
        # enqueued as early as the routing exchange allows and they run under it.
        (q_rows, row_scale), x = jax.lax.optimization_barrier((moe_fused.quant_dense_rows(m_in), m_in))
        wire = (moe_fused.gather_wire(q_rows, AX, ep), row_scale)
    gate = _bf(mm(x, w["router"][layer])).astype(F32)
    sgu = mm(x, w["sw13"][layer])
    sh = _bf(jax.nn.silu(sgu[:, : C.SHARED_FF]) * sgu[:, C.SHARED_FF :])
    shared = mm(sh, w["sw2"][layer]) * jax.nn.sigmoid(mm(x, w["sgate"][layer]))
    routed = moe_fused.fused_moe_local(
        m_in, gate, w["w13"], w["w2"], w["w13_s"], w["w2_s"], me=jax.lax.axis_index(AX),
        axis_name=AX, ep=ep, topk=C.TOPK, layer=layer, wire=wire)
    return _bf(routed.astype(F32) + shared)


# ---------------------------------------------------------------------------------------------
# PLE, sequence-parallel (dilated conv takes a 9-row halo from the previous device)


def _ple_cin(x: jax.Array, ple_e: jax.Array, value: jax.Array, w: dict) -> jax.Array:
    """Conv input rows [n, HS] of the PLE layer (the reference's math), for the halo."""
    n = x.shape[0]
    key = _bf(mm(ple_e, w["wkey"])).reshape(n, C.S, C.H)
    kn = _bf(R.gemma_rms(key, w["norm_key"].reshape(C.S, C.H)))
    qn = _bf(R.gemma_rms(x.reshape(n, C.S, C.H), w["norm_query"].reshape(C.S, C.H)))
    dd = _bf(_bf(jnp.sum(_bf(kn.astype(F32) * qn.astype(F32)).astype(F32), -1)).astype(F32)
             / C.H ** 0.5).astype(F32)
    gs = _bf(jax.nn.sigmoid(jnp.sign(dd) * _bf(jnp.sqrt(jnp.maximum(jnp.abs(dd), 1e-6))).astype(F32)))
    gated = _bf(gs.astype(F32)[:, :, None] * value.astype(F32)[:, None, :])
    return _bf(R.gemma_rms(gated, w["norm_conv"].reshape(C.S, C.H))).reshape(n, C.HS)


def ple_local(x, pend: tuple[jax.Array, jax.Array] | None, ple_e, w, conv_state):
    """pend: the pending (block output, inject) residual combine folded into the kernel, or None."""
    d = jax.lax.axis_index(AX)
    nd = jax.lax.axis_size(AX)
    value = _bf(mm(ple_e, w["wval"]))
    k = C.PLE_STATE
    xt = x[-k:] if pend is None else R.hc_combine(x[-k:], pend[0][-k:], pend[1][-k:])
    tail = _ple_cin(xt, ple_e[-k:], value[-k:], w)
    prev = jax.lax.ppermute(tail, AX, [(i, (i + 1) % nd) for i in range(nd)])
    halo = jnp.where(d == 0, conv_state, prev)
    halo = jnp.concatenate([jnp.zeros((ple_kernel.HALO - k, C.HS), BF16), halo], 0)
    out = ple_kernel.ple(x, *(pend or (None, None)), ple_e, value, halo, w,
                         interpret=pallas_interpret())
    new_state = jax.lax.psum(jnp.where(d == nd - 1, tail, jnp.zeros_like(tail)), AX)
    return out, new_state


# ---------------------------------------------------------------------------------------------


def _check_geometry(layers: int, experts: int, tokens: int) -> None:
    """Static shape invariants _body and its kernels assume; raise before tracing them."""
    if layers < C.QSA_EVERY:
        raise ValueError(f"{layers} layers: needs >= {C.QSA_EVERY} (a QSA and a GDN layer)")
    if experts % C.NDEV:
        raise ValueError(f"{experts} experts do not split over {C.NDEV} devices")
    tl = tokens // C.NDEV
    chunk = min(128, tl)  # gdn_local's WY chunk
    if tl % chunk or chunk % 16 or tl < max(HALO, C.PLE_STATE):
        raise ValueError(f"{tl} tokens per device: GDN needs multiples of a 16-aligned chunk "
                         f"and >= {max(HALO, C.PLE_STATE)} rows (conv / PLE halos)")


def embed_local(table: jax.Array, ids: jax.Array) -> jax.Array:
    """table [VOCAB, H/n] (this device's columns), ids [T] -> rows [T/n, H] of this device's tokens."""
    with jax.named_scope("embed"):
        return jax.lax.all_to_all(table[ids], AX, 0, 1, tiled=True)


def _body(weights, state, ids, ple_e_l, c0, bad):
    # A bad chunk poisons its embeddings: every output and state write of the chunk is NaN.
    e_l = poison(embed_local(weights["embed"], ids), bad)
    tl = e_l.shape[0]
    if jax.lax.axis_size(AX) != C.NDEV:
        raise ValueError(f"mesh axis {AX!r} has {jax.lax.axis_size(AX)} devices, the layouts {C.NDEV}")
    d = jax.lax.axis_index(AX)
    pos_l = c0 + d * tl + jnp.arange(tl, dtype=jnp.int32)
    n_layers = weights["hc"]["norm"].shape[0]
    x = jnp.tile(e_l, (1, C.S))
    st = dict(state)
    pend = None
    qi = gi = 0
    cnames = ("conv_q", "conv_k", "conv_v")
    conv_tails = []
    for l in range(n_layers):
        if l == C.PLE_LAYER:
            with jax.named_scope("ple"):
                x, st["ple_conv"] = ple_local(x, pend, ple_e_l, weights["ple"], st["ple_conv"])
            pend = None
        with jax.named_scope("hc"):
            x, a_in, inj_a = _combine_mix(x, *(pend or (None, None)), weights["hc"], (l, 0))
        if C.is_qsa(l):
            w = jax.tree.map(lambda a: a[qi], weights["qsa"])
            with jax.named_scope("qsa"):
                st["kv"], st["kc"] = list(st["kv"]), list(st["kc"])
                out, st["kv"][qi], st["kc"][qi] = qsa_local(
                    a_in, w, st["kv"][qi], st["kc"][qi], c0, pos_l, layer=qi, wstk=weights["qsa"])
            qi += 1
        else:
            with jax.named_scope("gdn"):
                y, tails, ss = gdn_local(a_in, weights["gdn"], gi,
                                         tuple(st[n][gi] for n in cnames), st["gdn_ssm"][gi])
                with jax.named_scope("out"):
                    out = _bf(mm(y, weights["gdn"]["wout"][gi]))
            st["gdn_ssm"] = st["gdn_ssm"].at[gi].set(ss)
            conv_tails.append(tails)
            gi += 1
        with jax.named_scope("hc"):
            x, m_in, inj_m = _combine_mix(x, out, inj_a, weights["hc"], (l, 1))
        with jax.named_scope("moe"):
            pend = (moe_local(m_in, weights["moe"], l), inj_m)
    with jax.named_scope("hc"):
        _, h, _ = _combine_mix(x, *pend, weights["final"], emit_x=False)
    # New conv states = the last device's tails; one small all-reduce for all layers (a 60 KB
    # one per layer cost ~25 us of exposed latency each).
    for i, name in enumerate(cnames):
        last = jnp.stack([t[i] for t in conv_tails])
        last = jnp.where(d == jax.lax.axis_size(AX) - 1, last, jnp.zeros_like(last))
        st[name] = jax.lax.psum(last, AX)
    return h, st


def prefill(weights: dict, state: dict, ids: jax.Array, ple_e: jax.Array, c0: jax.Array):
    """Under the caller's mesh context (anvil sets it; tests use jax.set_mesh)."""
    layers = weights["hc"]["norm"].shape[0]
    experts = weights["moe"]["w13"].shape[1]
    _check_geometry(layers, experts, ids.shape[0])
    max_len = layout.max_len_of(state["kv"][0])
    wspec = layout.weight_specs(None, layers, experts)
    sspec = layout.state_specs(None, max_len, layers)
    bad = any_bad(check_chunk(c0, ids.shape[0], max_len), check_ids(ids))
    f = jax.shard_map(_body, in_specs=(wspec, sspec, P(), P(AX), P(), P()),
                      out_specs=(P(AX), sspec), check_vma=False)
    h, st = f(weights, state, ids, ple_e, c0, bad)
    return poison(h, bad), st
