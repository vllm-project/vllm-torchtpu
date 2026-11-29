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
"""GDN decode recurrence: replay of the n_acc accepted log tokens plus the VERIFY verify
tokens as one WY chunk of 2 * VERIFY tokens per sequence and v head.

Everything that does not touch the state S [DV, DK] folds into per-head coefficients
(wy_coefs): with R = X @ S^T the chunk is Y = X @ S^T + YV, rows 0..VERIFY-1 the
committed update W (S' = e * S + W^T K_log), rows VERIFY.. the verify outputs. The
kernel then reads and writes each state once, in place in the layer stack.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38.config import BF16, F32

VERIFY = 4
N = 2 * VERIFY  # log tokens then verify tokens
REP = C.HV // C.HK
_HI = jax.lax.Precision.HIGHEST
_NT = (((1,), (1,)), ((), ()))
_TN = (((0,), (0,)), ((), ()))


def _mm8(x: jax.Array, y: jax.Array) -> jax.Array:
    """[..., a, b] @ [..., b, c] in exact f32 elementwise sums (tiny matrices)."""
    return jnp.sum(x[..., :, :, None] * y[..., None, :, :], axis=-2)


def _split3(x: jax.Array, axis: int) -> jax.Array:
    """f32 x as three bf16 terms stacked on axis (their sum is x to ~2^-24)."""
    hi = x.astype(BF16)
    r = x - hi.astype(F32)
    mid = r.astype(BF16)
    lo = (r - mid.astype(F32)).astype(BF16)
    return jnp.concatenate([hi, mid, lo], axis)


def wy_coefs(
    k_log: jax.Array,
    v_log: jax.Array,
    g_log: jax.Array,
    b_log: jax.Array,
    n_acc: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """q, k [Bl, VERIFY, HK, DK] bf16 (l2-normed), v [Bl, VERIFY, HV, DV], g, beta [Bl,
    VERIFY, HV] (log ones likewise). Returns xs [Bl, HV, 3N, DK] bf16 (X as three bf16
    terms), yv [Bl, HV, N, DV] f32, kw [Bl, HK, 3 VERIFY, DK] bf16 (k_log for each
    bf16 term of W), e3 [Bl, HV] f32 (the accepted tokens' total decay)."""
    bl = n_acc.shape[0]
    kk = jnp.concatenate([k_log, k], 1)  # [Bl, N, HK, DK]
    vv = jnp.concatenate([v_log, v], 1)
    live = jnp.concatenate(
        [
            jnp.arange(VERIFY)[None] < n_acc[:, None],
            jnp.ones((bl, VERIFY), bool),
        ],
        1,
    )[:, :, None]
    gg = jnp.where(live, jnp.concatenate([g_log, g], 1), 0.0)
    bb = jnp.where(live, jnp.concatenate([b_log, beta], 1), 0.0)
    cum = jnp.moveaxis(jnp.cumsum(gg, 1), 1, 2)  # [Bl, HV, N]
    bb = jnp.moveaxis(bb, 1, 2)

    def heads(x: jax.Array) -> jax.Array:  # [Bl, HK, ...] -> [Bl, HV, ...]
        return jnp.repeat(x, REP, axis=1)

    kg = heads(jnp.einsum("bthk,bshk->bhts", kk, kk, preferred_element_type=F32))
    qk = heads(jnp.einsum("bthk,bshk->bhts", q, kk, preferred_element_type=F32))
    ti = jnp.arange(N)
    dec = jnp.exp(cum[..., :, None] - cum[..., None, :])  # [Bl, HV, t, s]
    a = jnp.where(ti[:, None] > ti[None, :], kg * dec * bb[..., :, None], 0.0)
    eye = jnp.eye(N, dtype=F32)
    a2 = _mm8(a, a)
    m1 = _mm8(_mm8(eye - a, eye + a2), eye + _mm8(a2, a2)) * bb[..., None, :]
    e = jnp.exp(cum)
    gm = -m1 * e[..., None, :]
    w = jnp.exp(cum[..., VERIFY - 1 : VERIFY] - cum[..., :VERIFY])[..., None]
    qm = qk * (C.DK**-0.5) * dec[..., VERIFY:, :]
    qm = jnp.where(ti[VERIFY:, None] >= ti[None, :], qm, 0.0)  # [Bl, HV, VERIFY, N]
    cr = jnp.concatenate([w * gm[..., :VERIFY, :], _mm8(qm, gm)], 2)  # [Bl, HV, N, N]
    cv = jnp.concatenate([w * m1[..., :VERIFY, :], _mm8(qm, m1)], 2)
    cr5 = cr.reshape(bl, C.HK, REP, N, N)
    x = jnp.einsum("bgrts,bsgk->bgrtk", cr5, kk.astype(F32), precision=_HI)
    x = x.reshape(bl, C.HV, N, C.DK)
    dq = (e[..., VERIFY:] * C.DK**-0.5)[..., None]
    qv = heads(jnp.moveaxis(q, 1, 2)).astype(F32)  # [Bl, HV, VERIFY, DK]
    x = x.at[:, :, VERIFY:].add(dq * qv)
    yv = jnp.einsum("bhts,bshv->bhtv", cv, vv.astype(F32), precision=_HI)
    kl = jnp.moveaxis(k_log, 1, 2)
    return (
        _split3(x, 2),
        yv,
        jnp.concatenate([kl, kl, kl], 2),
        e[..., VERIFY - 1],
    )


def _state_kernel(gi_ref, e3_ref, xs_ref, yv_ref, kw_ref, s_ref, o_ref, so_ref):
    """One sequence, hb v heads: Y = X S^T + YV (bf16 term passes), S' = e S + W^T K."""
    del gi_ref  # read by the state BlockSpecs
    b, j = pl.program_id(0), pl.program_id(1)
    hb = s_ref.shape[0]

    def chunk(h: int) -> jax.Array:
        s = s_ref[h]
        s_hi = s.astype(BF16)
        s_lo = (s - s_hi.astype(F32)).astype(BF16)
        xs = xs_ref[h]  # [3N, DK]: hi, mid, lo rows
        y3 = jax.lax.dot_general(xs, s_hi, _NT, preferred_element_type=F32)
        y2 = jax.lax.dot_general(xs[: 2 * N], s_lo, _NT, preferred_element_type=F32)
        return yv_ref[h] + ((y3[:N] + y2[:N]) + (y3[N : 2 * N] + y2[N:]) + y3[2 * N :])

    # All heads' S^T passes first: the MXU runs them back to back instead of waiting
    # out each head's result latency before its update matmul.
    ys = [chunk(h) for h in range(hb)]
    for h, y in enumerate(ys):
        u = _split3(y[:VERIFY], 0)
        upd = jax.lax.dot_general(u, kw_ref[h // REP], _TN, preferred_element_type=F32)
        so_ref[h] = e3_ref[b, j * hb + h] * s_ref[h] + upd
        o_ref[h] = y[VERIFY:]


def state_update(
    ssm: jax.Array,
    gi: jax.Array,
    xs: jax.Array,
    yv: jax.Array,
    kw: jax.Array,
    e3: jax.Array,
    hb: int = 48,
) -> tuple[jax.Array, jax.Array]:
    """ssm [L, Bl, HV, DV, DK] f32, layer gi updated in place (aliased). Returns (ssm,
    verify outputs o [Bl, HV, VERIFY, DV] f32)."""
    _, bl, hv, dv, dk = ssm.shape
    if hv % hb or hb % REP:
        raise ValueError(f"state_update: hb {hb} for {hv} v heads, rep {REP}")
    st = pl.BlockSpec((None, None, hb, dv, dk), lambda b, j, m: (m[0], b, j, 0, 0))

    def blk(a: jax.Array, rows: int) -> pl.BlockSpec:
        return pl.BlockSpec(
            (None, rows, a.shape[2], a.shape[3]), lambda b, j, m: (b, j, 0, 0)
        )

    o, ssm = pl.pallas_call(
        _state_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(bl, hv // hb),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.SMEM),
                blk(xs, hb),
                blk(yv, hb),
                blk(kw, hb // REP),
                st,
            ],
            out_specs=[
                pl.BlockSpec((None, hb, VERIFY, dv), lambda b, j, m: (b, j, 0, 0)),
                st,
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((bl, hv, VERIFY, dv), F32),
            jax.ShapeDtypeStruct(ssm.shape, ssm.dtype),
        ],
        input_output_aliases={5: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 2**20,
        ),
        name="gdn_decode_state",
    )(jnp.asarray(gi, jnp.int32).reshape(1), e3, xs, yv, kw, ssm)
    return ssm, o


def _stream_kernel(gi_ref, x_ref, *refs, chunks, nbuf: int, nt: tuple[bool, ...]):
    """Weight column chunks stream HBM -> a VMEM ring (nbuf - 1 DMAs in flight) while
    the MXU consumes earlier ones; small lane-dense weights load whole up front."""
    nw, nn = len(nt), sum(nt)
    w_hbm, outs = refs[:nw], refs[nw : 2 * nw]
    buf, nt_bufs, sems = refs[2 * nw], refs[2 * nw + 1 : 2 * nw + 1 + nn], refs[-1]
    li = gi_ref[0]
    nt_ids = [i for i in range(nw) if nt[i]]
    nt_copies = [
        pltpu.make_async_copy(w_hbm[i].at[li], nt_bufs[n], sems.at[nbuf + n])
        for n, i in enumerate(nt_ids)
    ]

    def copy(c: int) -> pltpu.AsyncCopyDescriptor:
        i, c0, tn = chunks[c]
        return pltpu.make_async_copy(
            w_hbm[i].at[li, :, pl.ds(c0, tn)],
            buf.at[c % nbuf, :, pl.ds(0, tn)],
            sems.at[c % nbuf],
        )

    for cp in nt_copies:
        cp.start()
    for c in range(min(nbuf - 1, len(chunks))):
        copy(c).start()
    x = x_ref[...]
    for n, i in enumerate(nt_ids):
        nt_copies[n].wait()
        y = jax.lax.dot_general(x, nt_bufs[n][...], _NT, preferred_element_type=F32)
        outs[i][...] = y.astype(outs[i].dtype)
    for c, (i, c0, tn) in enumerate(chunks):
        copy(c).wait()
        if c + nbuf - 1 < len(chunks):
            copy(c + nbuf - 1).start()
        y = jnp.dot(x, buf[c % nbuf, :, pl.ds(0, tn)], preferred_element_type=F32)
        outs[i][:, pl.ds(c0, tn)] = y.astype(outs[i].dtype)


def stream_mm(
    x: jax.Array,
    ws: tuple[jax.Array, ...],
    gi: int | jax.Array,
    out_dtype=BF16,
    tn: int = 512,
    nbuf: int = 3,
) -> tuple[jax.Array, ...]:
    """x [T, K] @ w[gi] for layer-stacked weights w [L, K, N] (or lane-dense [L, N, K]
    with N < K, taken as x @ w[gi].T) in one weight stream. Returns [T, N] per
    weight."""
    t, k = x.shape
    nt = tuple(w.shape[1] != k for w in ws)
    if any(w.shape[2] != k for w, n in zip(ws, nt) if n):
        raise ValueError(f"stream_mm: x {x.shape}, w {[w.shape for w in ws]}")
    ns = [w.shape[1] if n else w.shape[2] for w, n in zip(ws, nt)]
    chunks = tuple(
        (i, c0, math.gcd(n, tn))
        for i, n in enumerate(ns)
        if not nt[i]
        for c0 in range(0, n, math.gcd(n, tn))
    )
    kern = functools.partial(_stream_kernel, chunks=chunks, nbuf=nbuf, nt=nt)
    return tuple(
        pl.pallas_call(
            kern,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=[pl.BlockSpec((t, k), lambda j, m: (0, 0))]
                + [pl.BlockSpec(memory_space=pl.ANY)] * len(ws),
                out_specs=[pl.BlockSpec((t, n), lambda j, m: (0, 0)) for n in ns],
                scratch_shapes=[pltpu.VMEM((nbuf, k, tn), ws[0].dtype)]
                + [pltpu.VMEM(w.shape[1:], w.dtype) for w, n in zip(ws, nt) if n]
                + [pltpu.SemaphoreType.DMA((nbuf + sum(nt),))],
            ),
            out_shape=[jax.ShapeDtypeStruct((t, n), out_dtype) for n in ns],
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 2**20),
            name="gdn_stream_mm",
        )(jnp.asarray(gi, jnp.int32).reshape(1), x, *ws)
    )
