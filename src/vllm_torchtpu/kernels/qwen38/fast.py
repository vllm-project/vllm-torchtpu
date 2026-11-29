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
"""Fast prefill: one shard_map over the 8-device axis.

Residual stream (HC, 4 x 2560) is sequence-parallel (T/8 tokens per device). QSA runs
sequence-parallel with the q38mm baseline's kernels (all heads per device on its own
tokens, replicated KV; see qsa_local). GDN is context-parallel: each device runs all
heads over its own tokens; the recurrent state of each head group passes device to
device in a wavefront (gdn_cp_wave).
MoE: experts split 64 per device.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38 import (
    hc_kernel,
    layout,
    ple_kernel,
    qsa_compact,
    qsa_proj,
)
from vllm_torchtpu.kernels.qwen38.baseline_kernels import dcp_select
from vllm_torchtpu.kernels.qwen38.baseline_kernels.block_sparse_gqa_prefill import (
    block_sparse_gqa_prefill,
)
from vllm_torchtpu.kernels.qwen38.baseline_kernels.fused_dcp_blocks import (
    dcp_keep_lists,
)
from vllm_torchtpu.kernels.qwen38.baseline_kernels.indexer_components import (
    qsa_indexing,
)
from vllm_torchtpu.kernels.qwen38.baseline_kernels.moe import layer as moe_fused
from vllm_torchtpu.kernels.qwen38.baseline_kernels.sparsecore_topk import BITS_NEG_INF
from vllm_torchtpu.kernels.qwen38.baseline_kernels.streamindex_topk import (
    streamindex_topk as sit,
)
from vllm_torchtpu.kernels.qwen38.baseline_kernels.streamindex_topk import topk_backend
from vllm_torchtpu.kernels.qwen38.baseline_kernels.streamindex_topk.metadata import (
    cp_local_to_global,
)
from vllm_torchtpu.kernels.qwen38.config import BF16, F32
from vllm_torchtpu.kernels.qwen38.layout import (
    AX,
    CHUNK_ALIGN,
    any_bad,
    check_chunk,
    check_ids,
    poison,
)
from vllm_torchtpu.kernels.qwen38.moe_combine import SharedTail
from vllm_torchtpu.kernels.qwen38.numerics import (
    bf16,
    gemma_rms,
    hc_combine,
    mm,
    rope,
    to_fp8,
)
from vllm_torchtpu.kernels.qwen38.stacked_mm import fixed_layer, wmm, wmm_many, wmv


def _strong_index(a: object) -> object:
    """Int scalars as strong int32: constant and loop (weak) layer indices share a cache
    entry."""
    if type(a) is int:
        return jax.lax.convert_element_type(a, jnp.int32)
    if isinstance(a, jax.Array):
        arr = cast(jax.Array, a)
        if arr.ndim == 0 and jnp.issubdtype(arr.dtype, jnp.integer):
            return jax.lax.convert_element_type(arr, jnp.int32)
    return a


def shared_trace[R](fn: Callable[..., R]) -> Callable[..., R]:
    """jax.jit shared by a block's call sites: one trace and one Pallas lowering, not
    one per site (they dominated compile time). An int layer arg keeps the static-layer
    XLA dots."""

    def keyed(fixed: bool, *args: object) -> R:
        with fixed_layer(fixed):
            return fn(*args)

    keyed.__name__ = keyed.__qualname__ = fn.__name__
    jitted = jax.jit(keyed, static_argnums=(0,))

    @functools.wraps(fn)
    def call(*args: object) -> R:
        fixed = any(type(a) is int for a in args)
        return jitted(fixed, *(_strong_index(a) for a in args))

    return call


def _combine_mix(
    x, out, inj, p, idx: tuple[int | jax.Array, ...] = (), emit_x: bool = True
):
    """Residual combine (skipped when out is None) then the HC mix of module p[idx]."""
    return hc_kernel.combine_mix(x, out, inj, p, idx, emit_x)


def _combine_mix_moe(
    x, out, inj, p, idx: tuple[int | jax.Array, ...]
) -> tuple[jax.Array, jax.Array, jax.Array, tuple[jax.Array, jax.Array]]:
    """_combine_mix before a MoE block, also returning the block input's dense wire rows
    (moe layer.quant_dense_tile layout) from the HC kernel's epilogue."""
    xo, block_in, inj_m, wire = hc_kernel.combine_mix_wire(x, out, inj, p, idx)
    if xo is None or inj_m is None:
        raise ValueError("pre-MoE HC mix: needs the residual stream and an inject")
    return xo, block_in, inj_m, wire


# --------------------------------------------------------------------------------------
# GDN, head-parallel, chunked delta rule (WY form)


HALO = 16  # one bf16 sublane tile


def _conv_rows(xp_scr, w_ref, o_ref, l2: bool, r0: int, n: int):
    """Causal conv + silu of xp_scr rows [HALO + r0, HALO + r0 + n), then l2norm per DK
    head when l2. xp_scr [D / 128, HALO + r, 128]: one lane tile wide, so the shifted
    row windows are contiguous."""
    off = HALO - (C.CONV_K - 1) + r0
    for h in range(xp_scr.shape[0]):
        cols = pl.ds(h * 128, 128)
        acc = sum(
            w_ref[pl.ds(j, 1), cols].astype(F32) * xp_scr[h, pl.ds(off + j, n), :]
            for j in range(C.CONV_K)
        )
        y = jax.nn.silu(acc).astype(BF16)
        if l2:
            yh = y.astype(F32)
            y = bf16(yh * jax.lax.rsqrt(jnp.sum(yh * yh, -1, keepdims=True) + 1e-6))
        o_ref[pl.ds(r0, n), cols] = y


def _fill_slabs(xp_scr, rows, x):
    """xp_scr[:, rows] = x [n, D] as D / 128 lane-tile slabs."""
    for h in range(xp_scr.shape[0]):
        xp_scr[h, rows, :] = x[:, h * 128 : (h + 1) * 128].astype(F32)


def _proj_conv_kernel(
    me_ref,
    a_ref,
    ah_ref,
    w_ref,
    cw_ref,
    st_ref,
    o_hbm,
    tail_hbm,
    xp_scr,
    o_buf,
    t_buf,
    sems,
    *,
    l2: bool,
):
    """Projection column block (bf16-rounded like bf16(mm)) then _conv_rows, by row
    blocks: one block's conv only needs the rows before it, so it overlaps the next
    block's dot. ah: the previous device's last HALO a_in rows, projected here for the
    halo; device 0 takes the conv state. Outputs go to HBM by DMA from two VMEM slots
    per column block (an XLA-placed VMEM output costs an exposed copy to HBM after the
    kernel)."""
    r = a_ref.shape[0]
    rb = r // math.gcd(8, r // 16)

    def dot(rows):
        return jnp.dot(rows, w_ref[...], preferred_element_type=F32).astype(BF16)

    j, nj, tn = pl.program_id(0), pl.num_programs(0), o_buf.shape[-1]
    slot = j % 2

    def drain(s):
        return (
            pltpu.make_async_copy(o_buf.at[s], o_buf.at[s], sems.at[s]).wait(),
            pltpu.make_async_copy(t_buf.at[s], t_buf.at[s], sems.at[s]).wait(),
        )

    @pl.when(j >= 2)
    def _():
        drain(slot)

    o_vm, t_vm = o_buf.at[slot], t_buf.at[slot]
    _fill_slabs(
        xp_scr, pl.ds(0, HALO), jnp.where(me_ref[0] == 0, st_ref[...], dot(ah_ref[...]))
    )
    for r0 in range(0, r, rb):
        x = dot(a_ref[pl.ds(r0, rb)])
        if r0 + rb == r:
            t_vm[...] = x[rb - HALO :]
        _fill_slabs(xp_scr, pl.ds(HALO + r0, rb), x)
        _conv_rows(xp_scr, cw_ref, o_vm, l2, r0, rb)
    # Started once per column block: a DMA start mid-loop fences the dot / conv overlap.
    cols = pl.ds(j * tn, tn)
    pltpu.make_async_copy(t_vm, tail_hbm.at[:, cols], sems.at[slot]).start()
    pltpu.make_async_copy(o_vm, o_hbm.at[:, cols], sems.at[slot]).start()

    @pl.when(j == nj - 1)
    def _():
        drain(slot)

        @pl.when(j >= 1)
        def _():
            drain(1 - slot)


def proj_conv(a_in, a_halo, w, cw, st16, l2: bool, tn: int = 512):
    """Causal conv (+ l2norm) of bf16(a_in @ w) in one kernel. a_in [Tl, H], a_halo
    [HALO, H] the previous device's last rows, w (ws, gi) layer gi (int or traced) of
    stacked [L, H, D], cw (cws, gi) [L, CONV_K, D], st16 [HALO, D] the conv state
    front-padded. Returns (y [Tl, D], last HALO projected rows)."""
    (ws, gi), (cws, _) = w, cw
    t, h = a_in.shape
    d = ws.shape[-1]
    tn = math.gcd(d, tn)
    me = jnp.stack([jax.lax.axis_index(AX), jnp.asarray(gi)]).astype(
        jnp.int32
    )  # device, layer

    def col(rows):
        return pl.BlockSpec((rows, tn), lambda j, m: (0, j))

    def full(rows):
        return pl.BlockSpec((rows, h), lambda j, m: (0, 0))

    return pl.pallas_call(
        functools.partial(_proj_conv_kernel, l2=l2),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(d // tn,),
            in_specs=[
                full(t),
                full(HALO),
                pl.BlockSpec((None, h, tn), lambda j, m: (m[1], 0, j)),
                pl.BlockSpec((None, C.CONV_K, tn), lambda j, m: (m[1], 0, j)),
                col(HALO),
            ],
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 2,
            scratch_shapes=[
                pltpu.VMEM((tn // 128, t + HALO, 128), F32),
                pltpu.VMEM((2, t, tn), BF16),
                pltpu.VMEM((2, HALO, tn), BF16),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=[pltpu.HBM((t, d), BF16), pltpu.HBM((HALO, d), BF16)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 2**20
        ),
    )(me, a_in, a_halo, ws, cws, st16)


def _fs_block(kk_ref, g_ref, b_ref, t_ref):
    """One diagonal block of T = (I + A)^-1 by forward substitution, matrices on lanes
    (exact f32 VPU; MXU tiles would be tiny). kk [b, b, L], g/beta [b, L], T [b, b, L];
    A_ij = beta_i kk_ij exp(g_i - g_j), j < i; T[i] = e_i - sum_{j<i} A_ij T[j].
    Row j of T is zero past column j, so only its first j // 8 + 1 sublane groups are
    touched."""
    b, lanes = g_ref.shape
    sub = jax.lax.broadcasted_iota(jnp.int32, (8, lanes), 0)
    for i in range(b):
        acc = [(sub + 8 * q == i).astype(F32) for q in range(i // 8 + 1)]
        if i:
            gi = g_ref[pl.ds(i, 1), :]
            a = (
                b_ref[pl.ds(i, 1), :]
                * kk_ref[i, pl.ds(0, i), :]
                * jnp.exp(gi - g_ref[pl.ds(0, i), :])
            )
            for j in range(i):
                aj = a[j : j + 1]
                for q in range(j // 8 + 1):
                    acc[q] = acc[q] - aj * t_ref[j, pl.ds(8 * q, 8), :]
        nz = 8 * len(acc)
        t_ref[i, pl.ds(0, nz), :] = jnp.concatenate(acc, 0)
        if nz < b:
            t_ref[i, pl.ds(nz, b - nz), :] = jnp.zeros((b - nz, lanes), F32)


def _kk(k_ref, r0: int, r1: int, n: int, h: int, dk: int) -> jax.Array:
    """k_i . k_j for rows i in [r0, r0 + n), j in [r1, r1 + n) of qk head h (exact
    products)."""
    ki = k_ref[pl.ds(r0, n), pl.ds(h * dk, dk)]
    kj = k_ref[pl.ds(r1, n), pl.ds(h * dk, dk)]
    return jax.lax.dot_general(
        ki, kj, (((1,), (1,)), ((), ())), preferred_element_type=F32
    )


def _fs_couple_kernel(
    k_hbm,
    gl_ref,
    bl_ref,
    gr_ref,
    br_ref,
    t_ref,
    kk_scr,
    kkl_scr,
    tl_scr,
    td_scr,
    k_ref,
    ksem,
    *,
    kp: int,
    tp: int,
):
    """T for v head rep r = program id. _fs_block on both diagonal blocks: k [T, Hk *
    DK]; gl/bl [m, b, L]; td [L * tp, m * b]: rows (problem, i), lanes (block, j), L =
    n * Hk problems (chunk, qk head); kk rows (problem, i) (pitch kp) go to the lanes by
    sublane-strided loads and full-tile transposes, T rows back by strided stores. Then
    T21 = -T22 E21 T11, E21 = diag(beta_hi) (kk[hi, lo] * exp(g_hi - g_lo)); t out [n,
    Hk, c, c] = bf16(T diag(beta)), the operand the recurrence feeds the MXU. gr/br [n,
    Hk, rep, c] the g / beta rows."""
    m, b, nh = gl_ref.shape
    c = m * b
    n = k_ref.shape[0] // c
    hk = nh // n
    dk = k_ref.shape[1] // hk
    r = pl.program_id(0)
    if m != 2:
        raise ValueError(f"fs: {m} diagonal blocks, expected 2")
    left = jax.lax.broadcasted_iota(jnp.int32, (b, c), 1) < b

    @pl.when(r == 0)
    def _():
        # k straight from HBM, chunk by chunk under the kk dots (an XLA operand gets an
        # exposed copy into VMEM).
        kc = [
            pltpu.make_async_copy(
                k_hbm.at[pl.ds(ci * c, c)], k_ref.at[pl.ds(ci * c, c)], ksem.at[ci]
            )
            for ci in range(n)
        ]
        for cp in kc:
            cp.start()
        for p in range(nh):
            if p % hk == 0:
                kc[p // hk].wait()
            kk = _kk(k_ref, (p // hk) * c, (p // hk) * c, c, p % hk, dk)
            # Row i < b holds both diagonal blocks' row i: half the strided loads and
            # transposes.
            kk_scr[pl.ds(p * kp, b)] = jnp.where(left, kk[:b], kk[b:])
            kk_scr[pl.ds(p * kp + b, b)] = kk[b:]
        for i in range(b):
            col = kk_scr[pl.ds(i, nh, stride=kp), :].T  # [c, L]
            for blk in range(m):
                kkl_scr[blk, i] = col[blk * b : (blk + 1) * b]

    for blk in range(m):
        _fs_block(kkl_scr.at[blk], gl_ref.at[blk], bl_ref.at[blk], tl_scr.at[blk])
    for i in range(b):
        td_scr[pl.ds(i, nh, stride=tp), :] = jnp.concatenate(
            [tl_scr[blk, i] for blk in range(m)], 0
        ).T

    # The MXU rounds f32 operands to bf16 (RNE): cast first, packed operands halve the
    # pushes.
    def dot(x, y):
        return jnp.dot(x.astype(BF16), y.astype(BF16), preferred_element_type=F32)

    zero = jnp.zeros((b, b), F32)
    for p in range(nh):
        ci, h = p // hk, p % hk
        d = td_scr[pl.ds(p * tp, b), :]
        gr = gr_ref[ci, h, pl.ds(r, 1), :]
        br = br_ref[ci, h, pl.ds(r, 1), :]
        gi = jnp.broadcast_to(gr[:, b:], (b, b)).T  # [i, j] = g_(b+i)
        e = kk_scr[pl.ds(p * kp + b, b), pl.ds(0, b)] * jnp.exp(gi - gr[:, :b])
        t21 = -dot(d[:, b:] * br[:, b:], dot(e, d[:, :b]))
        lo = jnp.where(left, d, 0.0)
        hi = jnp.where(left, jnp.concatenate([t21, zero], 1), d)
        t_ref[ci, h] = (jnp.concatenate([lo, hi], 0) * br).astype(BF16)


@shared_trace
def _wy_inverse(
    k: jax.Array, g: jax.Array, bt: jax.Array, gl: jax.Array, bl: jax.Array
) -> jax.Array:
    """bf16(T diag(beta)) [rep, n, Hk, c, c] per chunk and v head, T = (I + A)^-1,
    A = strict_lower(beta_i k_i.k_j exp(g_i - g_j)).

    k [T, Hk, DK] bf16; g, bt [n, Hk, rep, c] chunk-local cumsum of g and beta; gl, bl
    the same in the FS layout (see _gdn_prep). Diagonal (c/2)-blocks by forward
    substitution, then T21 = -T22 E21 T11, in one kernel.
    """
    n, hk, rep, c = g.shape
    m, fs = 2, c // 2
    # In HBM: XLA would stage it into VMEM with an exposed copy right before the kernel.
    k2 = k.reshape(n * c, -1)
    k2 = pltpu.with_memory_space_constraint(k2, pltpu.HBM)
    with jax.named_scope("fs"):
        nh = n * hk  # FS lanes: (chunk, qk head), one grid step per v head rep
        vec = pl.BlockSpec((m, None, fs, nh), lambda r: (0, r, 0, 0))

        def full(x):
            return pl.BlockSpec(x.shape, lambda r: (0,) * x.ndim)

        # Row pitches of the strided scratches: Mosaic splits a strided access with a
        # pitch of 16k rows into 8 one-sublane ops, an odd multiple of 8 into 2.
        kp, tp = c + 8, fs + 8
        return pl.pallas_call(
            functools.partial(_fs_couple_kernel, kp=kp, tp=tp),
            grid=(rep,),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY), vec, vec, full(g), full(bt)],
            out_specs=pl.BlockSpec((None, n, hk, c, c), lambda r: (r, 0, 0, 0, 0)),
            out_shape=jax.ShapeDtypeStruct((rep, n, hk, c, c), BF16),
            scratch_shapes=[
                pltpu.VMEM((nh * kp, c), F32),
                pltpu.VMEM((m, fs, fs, nh), F32),
                pltpu.VMEM((m, fs, fs, nh), F32),
                pltpu.VMEM((nh * tp, c), F32),
                pltpu.VMEM(k2.shape, k2.dtype),
                pltpu.SemaphoreType.DMA((n,)),
            ],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 2**20
            ),
        )(k2, gl, bl, g, bt)


HG = 6  # v heads per recurrence grid step (2 qk heads)


def _gate(o: jax.Array, z: jax.Array, nw: jax.Array) -> jax.Array:
    """bf16(rmsnorm(o) * nw * sigmoid(z)) of bf16 o, z [rows, DV]."""
    o = o.astype(F32)
    y = o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + C.EPS) * nw
    return (y * jax.nn.sigmoid(z.astype(F32))).astype(BF16)


def _out_body(
    q_ref,
    k_ref,
    v_ref,
    z_ref,
    t_of: Callable[[int, int], jax.Array],
    gr_ref,
    nw: jax.Array,
    st_scr,
    y_ref,
    gate: bool = True,
):
    """nb chunks of c tokens, HG v heads, from S^T in st_scr [HG, DK, DV] (updated in
    place).
    t_of(ci, h): bf16(T diag(beta)) of chunk ci, v head h. gate False: y_ref gets
    bf16(o), gated later (_gate).
    z_ref may alias y_ref.

    Per chunk and v head (WY form, T from _wy_inverse): w = T (beta e^g k), u = T (beta
    v), vn = u - w S^T, o = (q e^g) S^T + (qk * decay) vn, S^T <- e^g_last S^T + (k^T
    e^(g_last-g)) vn (the state rows lead each dot: the chain waits only on them);
    y = rmsnorm(bf16(o)) * w_norm * sigmoid(z).
    """
    nb, hv, c = gr_ref.shape
    dk = C.DK
    rep = hv // (k_ref.shape[1] // dk)
    row = jax.lax.broadcasted_iota(jnp.int32, (c, c), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (c, c), 1)
    low = row >= col

    def dot(a, b):
        return jnp.dot(a, b, preferred_element_type=F32)

    def prep(ci: int) -> list[tuple[jax.Array, ...]]:
        """State-independent operands of chunk ci, per v head."""
        rows = pl.ds(ci * c, c)
        out: list[tuple[jax.Array, ...]] = []
        for hk in range(hv // rep):
            kq = k_ref[rows, pl.ds(hk * dk, dk)].astype(F32)
            qq = q_ref[rows, pl.ds(hk * dk, dk)].astype(F32) * dk**-0.5
            qk = jax.lax.dot_general(
                qq, kq, (((1,), (1,)), ((), ())), preferred_element_type=F32
            )
            kqt = (
                kq.T
            )  # [DK, c], shared by the rep v heads (their decay scales its columns)
            for r in range(rep):
                h = hk * rep + r
                gr = gr_ref[ci, pl.ds(h, 1), :]  # [1, c] chunk-local cumsum of g
                # Lane broadcasts run on the XLU: one per head.
                gcl = jnp.broadcast_to(gr, (c, c)).T  # [i, j] = g_i
                decay = jnp.where(low, jnp.exp(jnp.where(low, gcl - gr, 0.0)), 0.0)
                eg = jnp.exp(gcl if c == dk else jnp.broadcast_to(gcl[:, :1], (c, dk)))
                g_last = gr[:, c - 1 :]
                vb = v_ref[rows, pl.ds(h * dk, dk)]
                wu = dot(t_of(ci, h), jnp.concatenate([eg * kq, vb.astype(F32)], 1))
                out.append(
                    (
                        wu[:, :dk],
                        wu[:, dk:],
                        jnp.concatenate([kqt * jnp.exp(g_last - gr), qk * decay], 0),
                        g_last,
                        qq * eg,
                    )
                )
        return out

    # Each phase spans all heads and the next chunk's prep sits under the state chain:
    # the MXUs run in program order, so per-head order stalls on every result.
    nxt = prep(0)
    for ci in range(nb):
        rows = pl.ds(ci * c, c)
        cur = nxt
        sts = [st_scr[h] for h in range(hv)]
        ws = [dot(cur[h][0], sts[h]) for h in range(hv)]
        if ci + 1 < nb:
            nxt = prep(ci + 1)
        od = [dot(cur[h][2], cur[h][1] - ws[h]) for h in range(hv)]
        # Off the chain: queued behind the state rows, it covers their pop and the
        # update.
        qs = [dot(cur[h][4], sts[h]) for h in range(hv)]
        for h in range(hv):
            g_last = cur[h][3]
            st_scr[h] = jnp.exp(g_last) * sts[h] + od[h][:dk]
            o = (qs[h] + od[h][dk:]).astype(BF16)
            cols = pl.ds(h * dk, dk)
            y_ref[rows, cols] = _gate(o, z_ref[rows, cols], nw) if gate else o


def _g_layouts_kernel(
    gc_ref, b_ref, gr_ref, br_ref, gl_ref, bl_ref, rows_scr, *, rep: int
):
    """Per chunk [c, Hv] -> rows [Hv, c] (by groups of wg heads), and per v head rep the
    FS layout [c, (chunk, qk head)] via sublane-strided row loads and full-tile
    transposes."""
    n, ng, wg, c = gr_ref.shape
    m, _, fs, nh = gl_ref.shape
    hv = ng * wg
    for src, rows, lanes in ((gc_ref, gr_ref, gl_ref), (b_ref, br_ref, bl_ref)):
        for ci in range(n):
            xt = src[ci].T  # [Hv, c]
            rows_scr[pl.ds(ci * hv, hv)] = xt
            for gi in range(ng):
                rows[ci, gi] = xt[gi * wg : (gi + 1) * wg]
        for r in range(rep):
            xl = rows_scr[pl.ds(r, nh, stride=rep), :].T  # [c, (chunk, qk head)]
            for mi in range(m):
                lanes[mi, r] = xl[mi * fs : (mi + 1) * fs]


def _gdn_prep(g, beta, chunk: int, hk: int, wg: int):
    """Chunk-local cumsum of g; it and beta as rows [n, Hv / wg, wg, c] and in the FS
    layout [2, rep, c / 2, n * Hk] (one XLA transpose each costs more than this whole
    kernel)."""
    t, hv = g.shape
    n, rep = t // chunk, hv // hk
    tri = jnp.tril(jnp.ones((chunk, chunk), F32))
    # XLA's cumsum on this layout ran 23 us/layer; an f32 matmul by tril(1) is ~1.
    gc = jnp.einsum(
        "ij,njh->nih", tri, g.reshape(n, chunk, hv), precision=jax.lax.Precision.HIGHEST
    )  # [n, c, Hv]
    rows = jax.ShapeDtypeStruct((n, hv // wg, wg, chunk), F32)
    lanes = jax.ShapeDtypeStruct((2, rep, chunk // 2, n * hk), F32)
    return pl.pallas_call(
        functools.partial(_g_layouts_kernel, rep=rep),
        out_shape=[rows, rows, lanes, lanes],
        scratch_shapes=[pltpu.VMEM((n * hv, chunk), F32)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 2**20),
    )(gc, beta.reshape(n, chunk, hv))


def gdn_prep_all(k, g, beta, chunk: int = 128, hg: int = HG):
    """(grow, brow, tinv): g cumsum and beta rows by hg-head groups, and the WY
    inverse."""
    hk = k.shape[1] // C.DK
    grow, brow, gl, bl = _gdn_prep(g, beta, chunk, hk, hg)
    n, hv = grow.shape[0], g.shape[1]

    def by_qk(x):
        return x.reshape(n, hk, hv // hk, chunk)

    with jax.named_scope("inv"):
        tinv = _wy_inverse(
            k.reshape(g.shape[0], -1, C.DK), by_qk(grow), by_qk(brow), gl, bl
        )
    return grow, brow, tinv


GDN_COLLECTIVE_ID = 3  # barrier semaphore id (the reused MoE kernels take 0)
WG = 3  # v heads per wavefront step (one qk head)
# z projection units (of 2 head groups) each device runs before group 0 reaches it, the
# rest after its last group: what fits before the state arrives (cross-chip hops cost ~3
# us more).
ZFILL = (0, 0, 2, 3, 4, 5, 7, 8)


def _gdn_wave_kernel(
    me_ref,
    q_ref,
    k_ref,
    v_ref,
    t_ref,
    gr_ref,
    nw_ref,
    x0_ref,
    a_hbm,
    wz_hbm,
    y_hbm,
    xo_ref,
    land,
    fin,
    x0t,
    buf,
    a_scr,
    wz_buf,
    send,
    recv,
    recv_fin,
    asem,
    wsem,
    ysem,
    *,
    zg: int,
    zfill: tuple[int, ...],
):
    """Device me runs head group g = s - me at step s from its entering state in land[g]
    (device 0: x0 from the group's owner, else pushed by device me - 1) and pushes the
    state it leaves to device me + 1 (the last device: to the owner), which needs it a
    step later.

    The z projection z = bf16(a_in @ wz[layer]) runs in the wavefront's idle steps, in
    units of zg groups: the first nf units spread over the me fill steps, the rest over
    the nd - 1 - me drain steps. buf[g] holds group g's z, then its y; a group whose z
    is not ready at its step stores o there and is gated in the drain unit that computes
    its z.
    me_ref: (device, layer); nf = zfill[device]. x0 / xo: this device's heads of the
    layer's state S [Hv/nd, DV, DK] (the recurrence runs on S^T)."""
    s = pl.program_id(0)
    ng = land.shape[0]
    nd = pl.num_programs(0) - ng + 1
    nu = ng // zg
    go = fin.shape[0]  # groups per owner
    wg = land.shape[1]
    t, gw = buf.shape[1:]
    cw = zg * gw
    me, gi = me_ref[0], me_ref[1]
    nf = sum(jnp.where(me == i, f, 0) for i, f in enumerate(zfill) if f)
    nw = nw_ref[...].astype(F32)
    g = s - me

    def dev(d):
        return dict(device_id=(d,), device_id_type=pl.DeviceIdType.MESH)

    def push(src, dst, sem, d):
        return pltpu.make_async_remote_copy(src, dst, send, sem, **dev(d))

    def wz_copy(u):
        return pltpu.make_async_copy(
            wz_hbm.at[gi, :, pl.ds(u * cw, cw)], wz_buf.at[u % 2], wsem.at[u % 2]
        )

    zr = math.gcd(t, 512)  # rows per z dot: 128-row dots re-push wz per block
    a_copy = pltpu.make_async_copy(a_hbm, a_scr, asem)

    def y_copy(j):
        return pltpu.make_async_copy(buf.at[j], y_hbm.at[:, pl.ds(j * gw, gw)], ysem)

    barrier = pltpu.get_barrier_semaphore()

    # Device 0 starts group 0 at once: no z work before it, and the barrier is awaited
    # just before its first push.
    @pl.when(s == jnp.where(me == 0, 1, 0))
    def _():
        a_copy.start()
        wz_copy(0).start()

    def own_x0(j: int):
        for h in range(wg):
            land[j, h] = x0_ref[j * wg + h].T

    @pl.when(s == 0)
    def _():
        for i in range(nd):
            pl.semaphore_signal(barrier, inc=1, **dev(jnp.int32(i)))

        # Device 0's own groups go straight to land (no copy, no wait); group 0's first.
        @pl.when(me == 0)
        def _():
            own_x0(0)

        @pl.when(me != 0)
        def _():
            for j in range(go):
                for h in range(wg):
                    x0t[j, h] = x0_ref[j * wg + h].T
            pl.semaphore_wait(barrier, nd)
            for j in range(go):
                gid = me * go + j
                push(x0t.at[j], land.at[gid], recv.at[gid], 0).start()

    def unit(u, drain: bool):
        @pl.when(u == 0)
        def _():
            a_copy.wait()

        wz_copy(u).wait()

        @pl.when(u + 1 < nu)
        def _():
            wz_copy(u + 1).start()

        for r0 in range(0, t, zr):
            rows = pl.ds(r0, zr)
            zc = jnp.dot(a_scr[rows], wz_buf[u % 2], preferred_element_type=F32).astype(
                BF16
            )
            for j in range(zg):
                gg = u * zg + j
                if not drain:
                    buf[gg, rows] = zc[:, j * gw : (j + 1) * gw]
                    continue
                for h in range(wg):
                    c0 = j * gw + h * C.DV
                    cols = pl.ds(h * C.DV, C.DV)
                    buf[gg, rows, cols] = _gate(
                        buf[gg, rows, cols], zc[:, c0 : c0 + C.DV], nw
                    )
        if drain:
            for j in range(zg):
                y_copy(u * zg + j).start()

    # Idle step i of n (fill or drain) runs units base + cnt * i // n ... of its cnt.
    for drain, i, n, base, cnt in (
        (False, s, me, 0, nf),
        (True, s - me - ng, nd - 1 - me, nf, nu - nf),
    ):

        @pl.when(jnp.logical_and(i >= 0, i < n))
        def _(drain=drain, i=i, n=n, base=base, cnt=cnt):
            def body(u, carry):
                unit(u, drain)
                return carry

            n1 = jnp.maximum(n, 1)
            jax.lax.fori_loop(base + cnt * i // n1, base + cnt * (i + 1) // n1, body, 0)

    @pl.when(jnp.logical_and(s >= me, s < me + ng))
    def _():
        @pl.when(jnp.logical_or(me != 0, g >= go))
        def _():
            push(land.at[g], land.at[g], recv.at[g], me).wait_recv()

        def t_of(ci, h):
            return t_ref[h, ci]

        ready = g < nf * zg
        for gate in (True, False):

            @pl.when(ready == gate)
            def _(gate=gate):
                _out_body(
                    q_ref,
                    k_ref,
                    v_ref,
                    buf.at[g],
                    t_of,
                    gr_ref,
                    nw,
                    land.at[g],
                    buf.at[g],
                    gate=gate,
                )

        owner = g // go

        @pl.when(jnp.logical_and(me == 0, s == 0))
        def _():
            pl.semaphore_wait(barrier, nd)

        @pl.when(me < nd - 1)
        def _():
            push(land.at[g], land.at[g], recv.at[g], me + 1).start()

        @pl.when(jnp.logical_and(me == nd - 1, owner != me))
        def _():
            push(land.at[g], fin.at[g % go], recv_fin.at[g % go], owner).start()

        @pl.when(jnp.logical_and(me == nd - 1, owner == me))
        def _():
            pltpu.make_async_copy(
                land.at[g], fin.at[g % go], recv_fin.at[g % go]
            ).start()

        @pl.when(ready)
        def _():
            y_copy(g).start()

    @pl.when(jnp.logical_and(me == 0, s == 0))
    def _():
        for j in range(1, go):
            own_x0(j)

    @pl.when(s == pl.num_programs(0) - 1)
    def _():
        sends = jnp.where(me < nd - 1, ng, ng - go) + jnp.where(me != 0, go, 0)
        for i in range(ng + go):  # send counts bytes; every push is one group's state

            @pl.when(i < sends)
            def _():
                push(land.at[0], land.at[0], recv.at[0], me).wait_send()

        for j in range(go):
            push(fin.at[j], fin.at[j], recv_fin.at[j], me).wait_recv()
            for h in range(wg):
                xo_ref[j * wg + h] = fin[j, h].T
        for j in range(ng):  # every group's y leaves by one DMA of the same size
            y_copy(0).wait()


def gdn_cp_wave(
    q,
    k,
    v,
    a_in,
    wz: tuple[jax.Array, int | jax.Array],
    norm_w,
    x0,
    prep,
    chunk: int = 128,
    zfill: tuple[int, ...] = ZFILL,
    zg: int = 2,
):
    """gdn_cp in one kernel (inside the shard_map): x0 this device's Hv/nd heads of
    every layer's state S [L, Hv/nd, DV, DK]; wz (stacked [L, H, Hv*DV], layer) the z
    projection of a_in [T, H], made in the kernel; norm_w stacked [L, 1, DV]. Returns
    (y, new S of those heads)."""
    nd = jax.lax.axis_size(AX)
    grow, _, tinv = prep
    n, ng, wg, _ = grow.shape
    t = n * chunk
    dk, dv = C.DK, C.DV
    gw = wg * dv
    ws, gi = wz
    go = x0.shape[1] // wg
    if tinv.shape[0] != wg:
        raise ValueError(
            f"wavefront GDN: groups of {wg} v heads, {tinv.shape[0]} per qk head"
        )
    if go * nd != ng:
        raise ValueError(
            f"wavefront GDN: {ng} groups of {wg} heads over {nd} devices holding "
            f"{x0.shape[1]} heads each"
        )
    nu = ng // zg
    if (
        ng % zg
        or len(zfill) != nd
        or zfill[0]
        or zfill[-1] != nu
        or any(not 0 <= f <= nu for f in zfill)
    ):
        raise ValueError(
            f"wavefront GDN: z fill units {zfill} of {nu} units over {nd} devices"
        )
    d = jax.lax.axis_index(AX)
    me = jnp.stack([d, jnp.asarray(gi)]).astype(jnp.int32)  # = proj_conv's

    def grp(s, m):
        return jnp.clip(s - m[0], 0, ng - 1)

    tblk = pl.BlockSpec(
        (wg, n, None, chunk, chunk), lambda s, m: (0, 0, grp(s, m), 0, 0)
    )

    def col(a):
        return pl.BlockSpec((t, a.shape[1] // ng), lambda s, m: (0, grp(s, m)))

    def full(*sh):
        return pl.BlockSpec(sh, lambda s, m: (0,) * len(sh))

    anyb = pl.BlockSpec(memory_space=pl.ANY)
    with jax.named_scope("cpk"):
        y, xo = pl.pallas_call(
            functools.partial(_gdn_wave_kernel, zg=zg, zfill=zfill),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(nd + ng - 1,),
                in_specs=[
                    col(q),
                    col(k),
                    col(v),
                    tblk,
                    pl.BlockSpec(
                        (n, None, wg, chunk), lambda s, m: (0, grp(s, m), 0, 0)
                    ),
                    pl.BlockSpec((None, 1, dv), lambda s, m: (m[1], 0, 0)),
                    pl.BlockSpec((None, go * wg, dv, dk), lambda s, m: (m[1], 0, 0, 0)),
                    anyb,
                    anyb,
                ],
                out_specs=[anyb, full(go * wg, dv, dk)],
                scratch_shapes=[
                    pltpu.VMEM((ng, wg, dk, dv), F32),
                    pltpu.VMEM((go, wg, dk, dv), F32),
                    pltpu.VMEM((go, wg, dk, dv), F32),
                    pltpu.VMEM((ng, t, gw), BF16),
                    pltpu.VMEM(a_in.shape, BF16),
                    pltpu.VMEM((2, a_in.shape[1], zg * gw), BF16),
                    pltpu.SemaphoreType.DMA,
                    pltpu.SemaphoreType.DMA((ng,)),
                    pltpu.SemaphoreType.DMA((go,)),
                    pltpu.SemaphoreType.DMA,
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA,
                ],
            ),
            out_shape=[
                jax.ShapeDtypeStruct(v.shape, BF16),
                jax.ShapeDtypeStruct((go * wg, dv, dk), F32),
            ],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                collective_id=GDN_COLLECTIVE_ID,
                vmem_limit_bytes=60 * 2**20,
            ),
        )(me, q, k, v, tinv, grow, norm_w, x0, a_in, ws)
    return y, xo


def gdn_cp(
    q,
    k,
    v,
    a_in,
    wz: tuple[jax.Array, int | jax.Array],
    g,
    beta,
    norm_w,
    ssm,
    chunk: int = 128,
):
    """The chunked GDN over the token axis split across devices (inside the shard_map),
    see gdn_cp_wave (z = bf16(a_in @ wz), layer wz[1]). norm_w [L, 1, DV], ssm: this
    device's Hv/nd heads of every layer's state [L, Hv/nd, DV, DK]; returns y and the
    layer's new state of them."""
    prep = gdn_prep_all(k, g, beta, chunk, WG)
    return gdn_cp_wave(q, k, v, a_in, wz, norm_w, ssm, prep, chunk)


@shared_trace
def gdn_local(
    a_in: jax.Array,
    w: dict,
    gi: int | jax.Array,
    conv: tuple[jax.Array, ...],
    ssm: jax.Array,
):
    """Context-parallel GDN on this device's Tl tokens, all heads. w: layer-stacked
    weights (replicated, norm as [L, 1, DV]), layer gi; conv: replicated (q, k, v) conv
    states [3, D]; ssm: this device's Hv/nd heads of every layer's state [L, Hv/nd, DV,
    DK]. Returns gated y [Tl, Hv*DV] bf16, this device's last HALO projected rows (the
    last CONV_K - 1: the new conv state if this is the last device) and layer gi's new
    ssm state [Hv/nd, DV, DK]."""
    nd = jax.lax.axis_size(AX)
    ring = [(i, (i + 1) % nd) for i in range(nd)]
    with jax.named_scope("pconv"):
        # Halo: the previous device's last a_in rows, projected in-kernel; device 0
        # takes the carried conv state.
        a_halo = jax.lax.ppermute(a_in[-HALO:], AX, ring)
        outs, tails = [], []
        for n, st, cname, l2 in zip(
            ("wq", "wk", "wv"),
            conv,
            ("conv_q", "conv_k", "conv_v"),
            (True, True, False),
        ):
            st16 = jnp.pad(st, ((HALO - st.shape[0], 0), (0, 0)))
            y_, tail = proj_conv(a_in, a_halo, (w[n], gi), (w[cname], gi), st16, l2)
            outs.append(y_)
            tails.append(tail)
        q, k, v = outs
    with jax.named_scope("proj"):
        b, a = (v.astype(F32) for v in wmm_many(a_in, (w["wb_t"], w["wa_t"]), gi, BF16))
    g = -jnp.exp(w["A_log"][gi].astype(F32)) * jax.nn.softplus(
        a + w["dt_bias"][gi].astype(F32)
    )
    beta = jax.nn.sigmoid(b)
    y, ssm = gdn_cp(
        q,
        k,
        v,
        a_in,
        (w["wz"], gi),
        g,
        beta,
        w["norm"],
        ssm,
        chunk=min(128, a_in.shape[0]),
    )
    return y, tails, ssm


# --------------------------------------------------------------------------------------
# QSA, sequence-parallel


@dataclasses.dataclass(frozen=True)
class CacheWin:
    """QSA layer li's pages of layer-stacked caches [1, layers * pages, ...] (axis 1);
    li may be traced (the layer loop): kernels reach the layer through page ids, never a
    sliced copy."""

    li: int | jax.Array = 0
    layers: int = 1

    def span(self, cache: jax.Array) -> int:
        if cache.shape[1] % self.layers:
            raise ValueError(
                f"cache {cache.shape} does not stack {self.layers} layers on axis 1"
            )
        return cache.shape[1] // self.layers

    def off(self, cache: jax.Array) -> int | jax.Array:
        return self.li * self.span(cache)

    def ids(self, cache: jax.Array) -> jax.Array:
        return self.off(cache) + jnp.arange(self.span(cache), dtype=jnp.int32)


def dcp_mesh(devices) -> Mesh:
    """1-D mesh for fast.prefill; raises unless devices 2i, 2i + 1 (a DCP pair) share a
    chip."""
    devs = list(np.array(devices).reshape(-1))
    if len(devs) % C.DCP:
        raise ValueError(f"{len(devs)} devices do not split into DCP pairs")
    for i in range(0, len(devs), C.DCP):
        a, b = devs[i], devs[i + 1]
        if tuple(getattr(a, "coords", ())) != tuple(getattr(b, "coords", ())):
            raise ValueError(
                f"DCP pair {a} / {b} spans chips: the layouts assume chip-grouped order"
            )
    layout.check_replica_groups(devs)
    return Mesh(np.array(devs), (AX,))


SC_CHUNK = 1024  # selection rows per SparseCore top-k call
IDX_BQ = 512  # queries per indexer scoring block


SP_QUERY_BLOCK = 256  # attention query rows per block
SP_QUERY_TILE = 32
QSA_COMPACT_TILES = 250  # sampled-row tile union from which the compact kernel runs


def _sc_backend() -> topk_backend.SparseCoreTopK:
    """SparseCore top-k overlapping the next chunk's scoring, copying only each row's
    live score prefix, compacting long rows to their possible winners under the scoring
    kernel's floors (6 bisection steps over 1024 class maxima)."""
    return topk_backend.SparseCoreTopK(
        bounded_copy=True, prefilter=True, floors=True, refine=6
    )


def _sc_chunk(rows: int) -> int:
    """Selection rows per SparseCore top-k chunk: one call per split half (each call
    costs ~10 us of launch and first row load)."""
    if rows > SC_CHUNK and rows % SC_CHUNK:
        raise ValueError(f"{rows} selection rows are not a multiple of {SC_CHUNK}")
    return SC_CHUNK


def _idx_bq(rows: int) -> tuple[int, int, int]:
    """Queries per indexer scoring block: each block streams the whole kc once, so large
    blocks cut kc re-reads."""
    if rows % IDX_BQ:
        raise ValueError(f"{IDX_BQ}-query scoring blocks do not split {rows} rows")
    return (1, IDX_BQ, IDX_BQ)


def _select_shard(
    qi_pair: jax.Array,
    kc: jax.Array,
    seq_len: jax.Array,
    rank: jax.Array,
    layer: int,
    page_indices: jax.Array,
):
    """Local top-512 of this DCP rank's owned groups (kc pages page_indices) for its
    pair's token shard (the baseline's _dcp_topk).

    qi_pair [rows, NIDX, DIDX]: queries of the shard, the request's last rows up to
    seq_len.
    Returns (f32 scores, global group ids; EMPTY unfilled) [rows, 512].
    """
    rows = qi_pair.shape[0]
    chunk = _sc_chunk(rows)
    q = jnp.pad(qi_pair, ((0, 0), (0, 0), (0, C.KC_LANES - C.DIDX)))
    idx, bits = sit.streamindex_topk(
        q,
        jnp.ones(
            (rows, C.NIDX), F32
        ),  # unit weights: score = sum_h relu(q_h . k) as the reference
        kc,
        seq_len.reshape(1),
        page_indices,
        jnp.array([0, rows], jnp.int32),
        jnp.array([0, 0, 1], jnp.int32),
        k=C.TOPK_BLOCKS,
        compression_ratio=C.COMPRESS,
        num_kv_pages_per_block=(256 // C.KC_PAGE, 1024 // C.KC_PAGE, 1024 // C.KC_PAGE),
        num_queries_per_block=_idx_bq(chunk if rows % chunk == 0 else rows),
        decode_req_batch_size=8,
        chunk_tokens=chunk if rows % chunk == 0 else None,
        cp_size=C.DCP,
        cp_rank=rank,
        interleave_size=C.DCP_PAGE,
        return_scores=True,
        components=qsa_indexing(C.COMPRESS - 1, relu_sum=True),
        topk_backend=_sc_backend(),
        skip_empty_seqs=True,
        rowlen_onehot=True,
        hoist_step_metadata=True,
        scheduling_group_slot=layer if rows > chunk else None,
    )
    filled = idx >= 0
    gid = jnp.where(
        filled,
        cp_local_to_global(idx, rank, C.DCP, C.DCP_PAGE // C.COMPRESS),
        dcp_select.EMPTY,
    )
    if bits.dtype != jnp.int32:
        bits = jax.lax.bitcast_convert_type(bits.astype(F32), jnp.int32)
    bits = jnp.where(filled, bits, BITS_NEG_INF)
    return jax.lax.bitcast_convert_type(bits, F32), gid.astype(jnp.int32)


def _select_sp_split(
    qi: jax.Array, kc: jax.Array, seq_len, layer: int, kpages: jax.Array
) -> jax.Array:
    """Top-512 global group ids of this device's rows qi [rows, NIDX, DIDX] (the
    request's last rows up to seq_len) over the indexer cache pages kpages of kc, as the
    baseline's two DCP halves on one device: SparseCore rows over each half of the
    groups (owned kc pages of DCP rank h via page_indices: half-length rows, no
    cooperative subcores), merged by the dcp_keep_lists rule. Returns [Tl, 1024]: each
    half's winners ascending in its own 512 columns, -1 holes."""
    per = C.DCP_PAGE // (C.COMPRESS * C.KC_PAGE)
    j = jnp.arange(kpages.shape[0] // C.DCP, dtype=jnp.int32)
    vals, gids = [], []
    for h in range(C.DCP):
        pages = (
            kpages[0] + (j // per) * (per * C.DCP) + h * per + j % per
        )  # kpages: an iota
        v, g = _select_shard(
            qi, kc, seq_len, jnp.int32(h), layer * C.DCP + h, page_indices=pages
        )
        vals.append(v)
        gids.append(g)
    return dcp_keep_lists(jnp.stack(vals), jnp.stack(gids), C.TOPK_BLOCKS)


def _indexer_proj(a_in, w, pos_l, ws: dict, li) -> tuple[jax.Array, jax.Array]:
    """Indexer qi [Tl, NIDX, DIDX] and k_raw [Tl, DIDX], XLA norm and rope: the top-k
    flips on the last bit of qi, and the projection kernel's rounding is not the
    reference's. ws: layer-stacked weights, layer li."""
    tl = a_in.shape[0]
    idx = wmm(a_in, ws["widx"], li, BF16)
    qi = bf16(
        rope(
            bf16(
                gemma_rms(
                    bf16(idx[:, : C.NIDX * C.DIDX].reshape(tl, C.NIDX, C.DIDX)),
                    w["iq_norm"],
                )
            ),
            pos_l,
        )
    )
    return qi, bf16(idx[:, C.NIDX * C.DIDX :])


def qsa_local(
    a_in: jax.Array,
    w: dict,
    kv: jax.Array,
    kc: jax.Array,
    c0: jax.Array,
    pos_l: jax.Array,
    layer: int,
    wstk: dict,
    win: CacheWin,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sequence-parallel QSA: this device's tokens a_in [Tl, H] with all 24 q heads
    against full replicated caches kv [1, max_len / SP_PAGE, SP_PAGE, 1, 4, HD] (rows
    K0, V0, K1, V1) and kc [1, max_len / 128, 16, 2, KC_LANES]. Only the chunk's new K /
    V / indexer keys are all-gathered; no head exchange, pair merge or output
    all-to-all.

    w: this layer's weights; wstk: the layer-stacked ones (the kernels index layer
    win.li in place); layer: the static scheduling-group slot. Returns (out [Tl, H], kv,
    kc).
    """
    tl = a_in.shape[0]
    nd = jax.lax.axis_size(AX)
    d = jax.lax.axis_index(AX)
    t = tl * nd
    if t % CHUNK_ALIGN or tl % layout.SP_PAGE:
        raise ValueError(
            f"chunk of {t} tokens: needs multiples of {CHUNK_ALIGN} and "
            f"{layout.SP_PAGE} per device"
        )
    li = win.li
    cos, sin = qsa_proj.rope_tables(pos_l)
    qi, k_raw = _indexer_proj(a_in, w, pos_l, wstk, li)
    pooled = bf16(
        jnp.mean(k_raw.astype(F32).reshape(tl // C.COMPRESS, C.COMPRESS, C.DIDX), 1)
    )
    kc_l = bf16(rope(bf16(gemma_rms(pooled, w["ik_norm"])), pos_l[:: C.COMPRESS]))
    kc_new = layout.kc_chunk_sp(jax.lax.all_gather(kc_l, AX, tiled=True))[None]
    kc = jax.lax.dynamic_update_slice(
        kc, kc_new, (0, c0 // (C.COMPRESS * C.KC_PAGE) + win.off(kc), 0, 0, 0)
    )
    kpages = win.ids(kc)

    def kv_rows() -> jax.Array:
        k = qsa_proj.proj_norm_rope(
            a_in, wstk["wk"], li, w["k_norm"], C.HD, C.NKV * C.HD, 0, cos, sin
        )[0].reshape(tl, C.NKV, C.HD)
        v = wmm(a_in, wstk["wv"], li, BF16).reshape(tl, C.NKV, C.HD)
        return layout.kv_rows_sp(to_fp8(k), to_fp8(v))  # [Tl, 1, 4, HD]

    pages = win.span(kv)
    vpages = win.ids(kv)
    dyn_wo = not isinstance(li, int)  # see stacked_mm
    # The gathered rows go into the cache by one DMA kernel: aliasing the cache into the
    # projection kernel makes XLA copy the whole layer-stacked cache at the step's ends,
    # and a DUS costs 3x the DMA.
    push = qsa_proj.KvPush(kv_rows(), d, nd)
    q8, gate, rows = qsa_proj.proj_norm_rope_push(
        a_in, wstk["wq"], li, w["q_norm"], C.HD, C.HD, C.HD, cos, sin, push, fp8=True
    )
    kv = qsa_proj.kv_write(
        kv[0],
        rows.reshape(t // layout.SP_PAGE, *kv.shape[2:]),
        c0 // layout.SP_PAGE + win.off(kv),
    )[None]
    sel = _select_sp_split(qi, kc[0], c0 + (d + 1) * tl, layer, kpages)
    # The q projection must not wait for the SparseCore bitset: XLA otherwise moves it
    # there, out of the top-k window it fills.
    sel, q8, gate = jax.lax.optimization_barrier((sel, q8, gate))
    table = jnp.broadcast_to(vpages, (tl, pages))
    ow = None if dyn_wo else w["wo"]
    groups = pages * layout.SP_PAGE // C.COMPRESS

    # q and gate stay [rows, NQ * HD] and the attention kernels apply the gate, so no
    # relayout copies of q, gate or the output. q8 is reshaped inside the cond branches:
    # outside, it costs two relayout copies.
    def tiles(exact: bool = False, out_weight: jax.Array | None = ow) -> jax.Array:
        return block_sparse_gqa_prefill(
            q8.reshape(tl, C.NQ, C.HD),
            sel,
            pos_l + 1,
            table,
            kv[0],
            ratio=C.COMPRESS,
            kv_heads=C.NKV,
            query_block=SP_QUERY_BLOCK,
            kv_tile=layout.SP_PAGE,
            bf16_io=True,
            query_tile=SP_QUERY_TILE,
            selection_runs=2,  # the split halves' ascending runs
            gate=gate,
            out_weight=out_weight,
            exact=exact,
        )

    def compact(_) -> jax.Array:
        y = qsa_compact.attend(
            q8,
            gate,
            sel,
            pos_l + 1,
            kv[0],
            win.off(kv) * layout.SP_PAGE,
            groups,
            lambda: tiles(True, None),
        )
        return (
            y if ow is None else jnp.dot(y, ow, preferred_element_type=F32).astype(BF16)
        )

    # Two exact kernels, chosen by structure: the compact one where the selections
    # scatter over enough tiles that the tile kernel would walk nearly every tile.
    o = jax.lax.cond(
        qsa_compact.scattered(sel, groups, QSA_COMPACT_TILES),
        compact,
        lambda _: tiles(),
        None,
    )
    out = wmm(o, wstk["wo"], li, BF16, hbm_out=True) if dyn_wo else o
    return out, kv, kc


# --------------------------------------------------------------------------------------
# MoE: reused q38mm-baseline fused EP kernels (fp8 row all-gather, push to token owners,
# combine)


@shared_trace
def moe_local(m_in, w, layer: int | jax.Array, rows: tuple[jax.Array, jax.Array]):
    """Routed experts: the q38mm baseline's fused EP kernel (fp8 rows all-gathered, each
    expert's rows pushed back to their token's shard, then combined); w is layer-stacked
    and the kernel indexes the layer (no weight copy). rows: quant_dense_rows(m_in)."""
    ep = jax.lax.axis_size(AX)
    wire = (moe_fused.gather_wire(rows[0], AX, ep), rows[1])
    sgu = wmm(m_in, w["sw13"], layer, hbm_out=True)
    sh = bf16(jax.nn.silu(sgu[:, : C.SHARED_FF]) * sgu[:, C.SHARED_FF :])
    return _routed_moe(
        m_in, w, layer, wire, sh, jax.nn.sigmoid(wmv(m_in, w["sgate"], layer))
    )


@shared_trace
def _routed_moe(
    x: jax.Array,
    w: dict,
    layer: jax.Array,
    wire: tuple[jax.Array, jax.Array],
    sh: jax.Array,
    gate: jax.Array,
) -> jax.Array:
    """moe_local's fused EP kernel and combine (no static-layer dots: one trace for all
    sites)."""
    return moe_fused.fused_moe_local(
        x,
        w["router"],
        w["w13"],
        w["w2"],
        w["w13_s"],
        w["w2_s"],
        me=jax.lax.axis_index(AX),
        axis_name=AX,
        ep=jax.lax.axis_size(AX),
        topk=C.TOPK,
        layer=layer,
        wire=wire,
        shared=SharedTail(sh, w["sw2"], gate, layer),
    )


# --------------------------------------------------------------------------------------
# PLE, sequence-parallel (dilated conv takes a 9-row halo from the previous device)


def _ple_cin(x: jax.Array, ple_e: jax.Array, value: jax.Array, w: dict) -> jax.Array:
    """Conv input rows [n, HS] of the PLE layer (the reference's math), for the halo."""
    n = x.shape[0]
    key = bf16(mm(ple_e, w["wkey"])).reshape(n, C.S, C.H)
    kn = bf16(gemma_rms(key, w["norm_key"].reshape(C.S, C.H)))
    qn = bf16(gemma_rms(x.reshape(n, C.S, C.H), w["norm_query"].reshape(C.S, C.H)))
    dd = bf16(
        bf16(jnp.sum(bf16(kn.astype(F32) * qn.astype(F32)).astype(F32), -1)).astype(F32)
        / C.H**0.5
    ).astype(F32)
    gs = bf16(
        jax.nn.sigmoid(
            jnp.sign(dd) * bf16(jnp.sqrt(jnp.maximum(jnp.abs(dd), 1e-6))).astype(F32)
        )
    )
    gated = bf16(gs.astype(F32)[:, :, None] * value.astype(F32)[:, None, :])
    return bf16(gemma_rms(gated, w["norm_conv"].reshape(C.S, C.H))).reshape(n, C.HS)


def ple_local(x, pend: tuple[jax.Array, jax.Array] | None, ple_e, w, conv_state):
    """pend: the pending (block output, inject) residual combine folded into the kernel,
    or None."""
    d = jax.lax.axis_index(AX)
    nd = jax.lax.axis_size(AX)
    value = bf16(mm(ple_e, w["wval"]))
    k = C.PLE_STATE
    xt = x[-k:] if pend is None else hc_combine(x[-k:], pend[0][-k:], pend[1][-k:])
    tail = _ple_cin(xt, ple_e[-k:], value[-k:], w)
    prev = jax.lax.ppermute(tail, AX, [(i, (i + 1) % nd) for i in range(nd)])
    halo = jnp.where(d == 0, conv_state, prev)
    halo = jnp.concatenate([jnp.zeros((ple_kernel.HALO - k, C.HS), BF16), halo], 0)
    out = ple_kernel.ple(x, *(pend or (None, None)), ple_e, value, halo, w)
    new_state = jax.lax.psum(jnp.where(d == nd - 1, tail, jnp.zeros_like(tail)), AX)
    return out, new_state


# --------------------------------------------------------------------------------------


def _check_geometry(layers: int, experts: int, tokens: int) -> None:
    """Static shape invariants _body and its kernels assume; raise before tracing
    them."""
    if layers < C.QSA_EVERY:
        raise ValueError(
            f"{layers} layers: needs >= {C.QSA_EVERY} (a QSA and a GDN layer)"
        )
    if experts % C.NDEV:
        raise ValueError(f"{experts} experts do not split over {C.NDEV} devices")
    tl = tokens // C.NDEV
    chunk = min(128, tl)  # gdn_local's WY chunk
    if tl % chunk or chunk % 16 or tl < max(HALO, C.PLE_STATE):
        raise ValueError(
            f"{tl} tokens per device: GDN needs multiples of a 16-aligned chunk "
            f"and >= {max(HALO, C.PLE_STATE)} rows (conv / PLE halos)"
        )


def embed_local(table: jax.Array, ids: jax.Array) -> jax.Array:
    """table [VOCAB, H/n] (this device's columns), ids [T] -> rows [T/n, H] of this
    device's tokens."""
    with jax.named_scope("embed"):
        return jax.lax.all_to_all(table[ids], AX, 0, 1, tiled=True)


_CONV = ("conv_q", "conv_k", "conv_v")


class _Stack(NamedTuple):
    """What the layer loop carries: residual x, the pending (MoE output, inject)
    combine, QSA caches [1, nq * pages, ...], GDN ssm states and every GDN layer's last
    HALO projected rows [ng, HALO, CONV_DIM] (q | k | v columns; whole tiles, so the
    per-layer update is not a retile)."""

    x: jax.Array
    pend: tuple[jax.Array, jax.Array] | None
    kv: jax.Array
    kc: jax.Array
    ssm: jax.Array
    tails: jax.Array


def _layer(
    s: _Stack,
    weights: dict,
    conv: dict,
    li: int | jax.Array,
    j: int,
    slot: int,
    c0,
    pos_l,
    ssm_out: list[jax.Array],
) -> _Stack:
    """Layer li = QSA_EVERY * p + j (li may be traced; j, the position in the period, is
    static).
    A GDN layer's new ssm state goes to ssm_out; _flush writes them."""
    p = li // C.QSA_EVERY
    with jax.named_scope("hc"):
        x, a_in, inj_a = _combine_mix(
            s.x, *(s.pend or (None, None)), weights["hc"], (li, 0)
        )
    kv, kc, tails = s.kv, s.kc, s.tails
    if C.is_qsa(j):
        nq = weights["qsa"]["wo"].shape[0]
        with jax.named_scope("qsa"):
            out, kv, kc = qsa_local(
                a_in,
                jax.tree.map(lambda a: a[p], weights["qsa"]),
                kv,
                kc,
                c0,
                pos_l,
                layer=slot,
                wstk=weights["qsa"],
                win=CacheWin(p, nq),
            )
    else:
        gi = (C.QSA_EVERY - 1) * p + j
        with jax.named_scope("gdn"):
            y, new_tails, ss = gdn_local(
                a_in, weights["gdn"], gi, tuple(conv[n][gi] for n in _CONV), s.ssm
            )
            with jax.named_scope("out"):
                out = wmm(y, weights["gdn"]["wout"], gi, BF16, hbm_out=True)
        ssm_out.append(ss)
        tails = jax.lax.dynamic_update_index_in_dim(
            tails, jnp.concatenate(new_tails, -1), gi, 0
        )
    with jax.named_scope("hc"):
        x, m_in, inj_m, rows = _combine_mix_moe(x, out, inj_a, weights["hc"], (li, 1))
    with jax.named_scope("moe"):
        pend = (moe_local(m_in, weights["moe"], li, rows), inj_m)
    return s._replace(x=x, pend=pend, kv=kv, kc=kc, tails=tails)


def _flush(s: _Stack, p: int | jax.Array, outs: list[jax.Array]) -> _Stack:
    """Writes period p's GDN ssm states (stack rows (QSA_EVERY - 1) * p ..) in one
    update."""
    if not outs:
        return s
    return s._replace(
        ssm=jax.lax.dynamic_update_slice_in_dim(
            s.ssm, jnp.stack(outs), (C.QSA_EVERY - 1) * p, 0
        )
    )


def _body(weights, state, ids, ple_e_l, c0, bad):
    # A bad chunk poisons its embeddings: every output and state write of the chunk is
    # NaN.
    e_l = poison(embed_local(weights["embed"], ids), bad)
    tl = e_l.shape[0]
    if jax.lax.axis_size(AX) != C.NDEV:
        raise ValueError(
            f"mesh axis {AX!r} has {jax.lax.axis_size(AX)} devices, "
            f"the layouts {C.NDEV}"
        )
    d = jax.lax.axis_index(AX)
    pos_l = c0 + d * tl + jnp.arange(tl, dtype=jnp.int32)
    n_layers = weights["hc"]["norm"].shape[0]
    per = C.QSA_EVERY
    # Reshaped once: inside the loop XLA relayouts the whole stack on every call.
    moe = weights["moe"]
    weights = dict(
        weights,
        hc=dict(weights["hc"], norm=weights["hc"]["norm"][..., None, :]),
        gdn=dict(
            weights["gdn"],
            norm=weights["gdn"]["norm"][:, None, :],
            wb_t=jnp.swapaxes(weights["gdn"]["wb"], 1, 2),
            wa_t=jnp.swapaxes(weights["gdn"]["wa"], 1, 2),
        ),
        moe=dict(moe, sgate=jnp.swapaxes(moe["sgate"], 1, 2)),
    )

    def flat(a):
        return a.reshape(
            (1, -1) + a.shape[3:]
        )  # [nq, 1, pages, ...] -> [1, nq * pages, ...]

    conv = {n: state[n] for n in _CONV}
    s = _Stack(
        jnp.tile(e_l, (1, C.S)),
        None,
        flat(state["kv"]),
        flat(state["kc"]),
        state["gdn_ssm"],
        jnp.zeros((state["gdn_ssm"].shape[0], HALO, C.CONV_DIM), BF16),
    )
    ple_conv = state["ple_conv"]
    # Period 0 stays unrolled: layer 0 has no pending combine and PLE runs before layer
    # 1.
    # Periods 1.. run in one fori_loop (3 GDN + 1 QSA layers, compiled once).
    outs: list[jax.Array] = []
    for li in range(per):
        if li == C.PLE_LAYER:
            with jax.named_scope("ple"):
                x, ple_conv = ple_local(s.x, s.pend, ple_e_l, weights["ple"], ple_conv)
            s = s._replace(x=x, pend=None)
        s = _layer(s, weights, conv, li, li % per, li // per, c0, pos_l, outs)
    s = _flush(s, 0, outs)

    def period(p: jax.Array, s: _Stack) -> _Stack:
        outs: list[jax.Array] = []
        for j in range(
            per
        ):  # one scheduling-group slot (1) for every iteration's QSA call
            s = _layer(s, weights, conv, per * p + j, j, 1, c0, pos_l, outs)
        return _flush(s, p, outs)

    s = jax.lax.fori_loop(1, n_layers // per, period, s)
    outs = []
    for li in range(
        n_layers // per * per, n_layers
    ):  # a partial last period: GDN layers only
        s = _layer(s, weights, conv, li, li % per, 2, c0, pos_l, outs)
    s = _flush(s, n_layers // per, outs)
    if s.pend is None:
        raise ValueError(f"{n_layers} layers: no MoE output to combine")
    with jax.named_scope("hc"):
        _, h, _ = _combine_mix(s.x, *s.pend, weights["final"], emit_x=False)
    st = dict(
        state,
        kv=s.kv.reshape(state["kv"].shape),
        kc=s.kc.reshape(state["kc"].shape),
        gdn_ssm=s.ssm,
        ple_conv=ple_conv,
    )
    # New conv states = the last device's tails; one small all-reduce for all layers (a
    # 60 KB one per layer cost ~25 us of exposed latency each).
    tails = s.tails[:, HALO - (C.CONV_K - 1) :]
    tails = jax.lax.psum(jnp.where(d == jax.lax.axis_size(AX) - 1, tails, 0), AX)
    cols = (0, C.KEY_DIM, 2 * C.KEY_DIM, C.CONV_DIM)
    for i, name in enumerate(_CONV):
        st[name] = tails[..., cols[i] : cols[i + 1]]
    return h, st


def prefill(
    weights: dict, state: dict, ids: jax.Array, ple_e: jax.Array, c0: jax.Array
):
    """Under the caller's mesh context (anvil sets it; tests use jax.set_mesh)."""
    layers = weights["hc"]["norm"].shape[0]
    experts = weights["moe"]["w13"].shape[1]
    _check_geometry(layers, experts, ids.shape[0])
    max_len = layout.max_len_of(state["kv"][0])
    wspec = layout.weight_specs(None, layers, experts)
    sspec = layout.state_specs(None, max_len, layers)
    bad = any_bad(check_chunk(c0, ids.shape[0], max_len), check_ids(ids))
    f = jax.shard_map(
        _body,
        in_specs=(wspec, sspec, P(), P(AX), P(), P()),
        out_specs=(P(AX), sspec),
        check_vma=False,
    )
    h, st = f(weights, state, ids, ple_e, c0, bad)
    return poison(h, bad), st
