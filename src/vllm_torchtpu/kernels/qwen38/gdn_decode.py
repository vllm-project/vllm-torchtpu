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


HIST = C.CONV_K - 1 + VERIFY  # conv history rows: committed, then the log
_LANES = 128


def _conv_gates(n, xs_refs, cw_refs, al_ref, dt_ref, ban_ref, h_ref, ba_ref, outs, scr):
    """Causal conv + silu of the log windows (history rows) and of the verify windows
    (committed rows n .. n + 2, then the new rows) into outs = (q [VERIFY, KEY_DIM], k
    [N, KEY_DIM], v [N, VAL_DIM], new history, new b | a), q and k l2-normed per head.
    Returns decay and beta [N, HV] (dead log tokens: 0)."""
    q_ref, k_ref, v_ref, ho_ref, bao_ref = outs
    nk = C.CONV_K
    off = 8  # verify rows start on a sublane tile
    scr[pl.ds(0, HIST), :] = h_ref[...].astype(F32)
    c3 = scr[pl.ds(0, nk - 1), :]
    for i in range(1, VERIFY + 1):  # rows n .. n + 2; a dynamic sublane offset fails
        c3 = jnp.where(n == i, scr[pl.ds(i, nk - 1), :], c3)
    scr[pl.ds(off, nk - 1), :] = c3
    col = 0
    for x_ref in xs_refs:
        d = x_ref.shape[-1]
        scr[pl.ds(off + nk - 1, VERIFY), pl.ds(col, d)] = x_ref[...].astype(F32)
        col += d
    ho_ref[...] = scr[pl.ds(off, HIST), :].astype(BF16)

    def conv(cw_ref, col: int, r0: int, l2: bool) -> jax.Array:
        d = cw_ref.shape[-1]
        w = cw_ref[...].astype(F32)
        acc = sum(
            w[j : j + 1] * scr[pl.ds(r0 + j, VERIFY), pl.ds(col, d)] for j in range(nk)
        )
        y = jax.nn.silu(acc).astype(BF16)
        if not l2:
            return y
        yf = y.astype(F32).reshape(VERIFY, d // _LANES, _LANES)
        yf = yf * jax.lax.rsqrt(jnp.sum(yf * yf, -1, keepdims=True) + 1e-6)
        return yf.reshape(VERIFY, d).astype(BF16)

    kd = C.KEY_DIM
    cq_ref, ck_ref, cv_ref = cw_refs
    q_ref[...] = conv(cq_ref, 0, off, True)
    for o_ref, cw_ref, col, l2 in (
        (k_ref, ck_ref, kd, True),
        (v_ref, cv_ref, 2 * kd, False),
    ):
        o_ref[pl.ds(0, VERIFY), :] = conv(cw_ref, col, 0, l2)
        o_ref[pl.ds(VERIFY, VERIFY), :] = conv(cw_ref, col, off, l2)
    ba_new = ban_ref[...]
    bao_ref[...] = ba_new
    ba = jnp.concatenate([ba_ref[...], ba_new], 0).astype(F32)  # [N, 2 HV]
    live = jax.lax.broadcasted_iota(jnp.int32, (N, 1), 0)
    live = (live < n) | (live >= VERIFY)
    a_ = ba[:, C.HV :] + dt_ref[...].astype(F32)
    g = -jnp.exp(al_ref[...]) * jax.nn.softplus(a_)
    return jnp.where(live, g, 0.0), jnp.where(live, jax.nn.sigmoid(ba[:, : C.HV]), 0.0)


def _rows(x: jax.Array, s: int) -> jax.Array:
    """Row s of x broadcast over its rows."""
    return jnp.broadcast_to(x[s : s + 1], x.shape)


def _lane(x: jax.Array, h: int, width: int) -> jax.Array:
    """Lane h of x broadcast over width lanes."""
    return jnp.broadcast_to(x[:, h : h + 1], (x.shape[0], width))


def _mm_cols(a: list[jax.Array], b: list[jax.Array]) -> list[jax.Array]:
    """A @ B for per-head N x N matrices held as columns [N rows, HV lanes]."""
    return [sum(a[s] * _rows(b[r], s) for s in range(N)) for r in range(N)]


def _wy_body(q_ref, k_ref, v_ref, gg, bb, xs_ref, yv_ref, kw_ref, e3_ref) -> None:
    """wy_coefs for one sequence, heads on lanes: matrices as N columns [N, HV] (row t,
    lane h), the Gram by MXU per k head, X and YV by lane-broadcast coefficients."""
    hv, dk = C.HV, C.DK
    t = jax.lax.broadcasted_iota(jnp.int32, (N, hv), 0)
    grp = jax.lax.broadcasted_iota(jnp.int32, (N + VERIFY, hv), 1) // REP
    gcol = [jnp.zeros((N + VERIFY, hv), F32) for _ in range(N)]  # [k rows; q rows]
    for g in range(C.HK):
        cols = pl.ds(g * dk, dk)
        kg = k_ref[:, cols]
        kqg = jnp.concatenate([kg, q_ref[:, cols]], 0)
        gram = jax.lax.dot_general(kqg, kg, _NT, preferred_element_type=F32)
        for s in range(N):
            gcol[s] = jnp.where(grp == g, _lane(gram, s, hv), gcol[s])
        kl = k_ref[pl.ds(0, VERIFY), cols]
        kw_ref[g] = jnp.concatenate([kl, kl, kl], 0)
    cum = sum(jnp.where(t >= s, _rows(gg, s), 0.0) for s in range(N))
    e = jnp.exp(cum)
    dec = [jnp.exp(cum - _rows(cum, s)) for s in range(N)]
    a = [jnp.where(t > s, gcol[s][:N] * dec[s] * bb, 0.0) for s in range(N)]
    eye = [(t == s).astype(F32) for s in range(N)]
    a2 = _mm_cols(a, a)
    p = _mm_cols([i - x for i, x in zip(eye, a)], [i + x for i, x in zip(eye, a2)])
    tinv = _mm_cols(p, [i + x for i, x in zip(eye, _mm_cols(a2, a2))])
    m1 = [tinv[s] * _rows(bb, s) for s in range(N)]
    gm = [-m1[s] * _rows(e, s) for s in range(N)]
    w = jnp.exp(_rows(cum, VERIFY - 1) - cum)[:VERIFY]
    tq = t[:VERIFY] + VERIFY
    qm = [
        jnp.where(s <= tq, gcol[s][N:] * dec[s][VERIFY:] * dk**-0.5, 0.0)
        for s in range(N)
    ]

    def coef(m: list[jax.Array]) -> list[jax.Array]:
        return [
            jnp.concatenate(
                [w * m[s][:VERIFY], sum(qm[u] * m[s][u : u + 1] for u in range(N))], 0
            )
            for s in range(N)
        ]

    cr, cv = coef(gm), coef(m1)
    dq = jnp.concatenate([jnp.zeros((VERIFY, hv), F32), e[VERIFY:] * dk**-0.5], 0)
    e3_ref[...] = e[VERIFY - 1 : VERIFY]
    # Per-head coefficient blocks [N rows, slot lanes] side by side (one lane gather
    # per column and vreg), then X and YV by MXU: [Cr | dq] @ [kk; q], Cv @ v.
    tq4 = jax.lax.broadcasted_iota(jnp.int32, (N, hv), 0) - VERIFY
    dqc = [jnp.where(tq4 == c, dq, 0.0) for c in range(VERIFY)]
    xb = _head_blocks(cr + dqc, 16)
    yb = _head_blocks(cv, N)
    for g in range(C.HK):
        cols = pl.ds(g * dk, dk)
        kq = jnp.concatenate([k_ref[:, cols], q_ref[:, cols]], 0)  # [N + VERIFY, DK]
        lhs = jnp.concatenate(
            [
                _split3(_head_block(xb, h, 16)[:, : N + VERIFY], 0)
                for h in range(g * REP, (g + 1) * REP)
            ],
            0,
        )
        x3 = jnp.dot(lhs, kq, preferred_element_type=F32)  # [REP * 3N, DK]
        for r in range(REP):
            xr = x3[3 * N * r : 3 * N * (r + 1)]
            xs_ref[g * REP + r] = _x_cat(xr[:N] + xr[N : 2 * N] + xr[2 * N :])
    for h in range(hv):
        lhs = _split3(_head_block(yb, h, N)[:, :N], 0)
        y3 = jnp.dot(lhs, v_ref[:, pl.ds(h * C.DV, C.DV)], preferred_element_type=F32)
        yv_ref[h] = y3[:N] + y3[N : 2 * N] + y3[2 * N :]


def _head_blocks(cols: list[jax.Array], slot: int) -> list[jax.Array]:
    """Columns c [N, HV] (row t, lane h) -> vregs [N, 128] holding 128 / slot heads,
    head h's column c at lane (h % per) * slot + c."""
    per = _LANES // slot
    lane = jax.lax.broadcasted_iota(jnp.int32, (N, _LANES), 1)
    wide = [jnp.pad(c, ((0, 0), (0, _LANES - c.shape[1]))) for c in cols]
    out = []
    for j in range(-(-C.HV // per)):
        idx = jnp.minimum(j * per + lane // slot, C.HV - 1)
        acc = jnp.zeros((N, _LANES), F32)
        for c, wc in enumerate(wide):
            got = jnp.take_along_axis(wc, idx, axis=1, mode="promise_in_bounds")
            acc = jnp.where(lane % slot == c, got, acc)
        out.append(acc)
    return out


def _head_block(blocks: list[jax.Array], h: int, slot: int) -> jax.Array:
    """Head h's slot of _head_blocks rotated to lanes 0 .. slot - 1."""
    per = _LANES // slot
    x = blocks[h // per]
    sh = (h % per) * slot
    return pltpu.roll(x, _LANES - sh, 1) if sh else x


def _prep_kernel(gi_ref, n_ref, *refs):
    """One sequence: _conv_gates, then wy_coefs in VMEM."""
    del gi_ref  # read by the layer BlockSpecs
    xs_refs, cw_refs = refs[0:3], refs[3:6]
    al_ref, dt_ref, ban_ref, h_ref, ba_ref = refs[6:11]
    xs_ref, yv_ref, kw_ref, e3_ref, ho_ref, bao_ref = refs[11:17]
    scr, q_scr, k_scr, v_scr = refs[17:]
    gg, bb = _conv_gates(
        n_ref[pl.program_id(0)],
        xs_refs,
        cw_refs,
        al_ref,
        dt_ref,
        ban_ref,
        h_ref,
        ba_ref,
        (q_scr, k_scr, v_scr, ho_ref, bao_ref),
        scr,
    )
    _wy_body(q_scr, k_scr, v_scr, gg, bb, xs_ref, yv_ref, kw_ref, e3_ref)


def _hbm(x: jax.Array) -> jax.Array:
    """XLA-staged into VMEM whole, the conv / b|a stacks gave wrong verify outputs and
    cost a stack copy each way per layer; the BlockSpecs fetch one layer from HBM."""
    return pltpu.with_memory_space_constraint(x, pltpu.HBM)


def prep(
    xq: jax.Array,
    xk: jax.Array,
    xv: jax.Array,
    ba_new: jax.Array,
    w: dict[str, jax.Array],
    gi: int | jax.Array,
    conv: jax.Array,
    ba: jax.Array,
    n_acc: jax.Array,
) -> tuple[jax.Array, ...]:
    """Conv, gates and WY coefficients of one GDN layer in one kernel. xq, xk [Bl *
    VERIFY, KEY_DIM], xv [Bl * VERIFY, VAL_DIM], ba_new [Bl * VERIFY, 2 HV]
    projections; w: layer-stacked conv_q, conv_k, conv_v [L, CONV_K, D], A_log [L, 1,
    HV] f32 and dt_bias [L, 1, HV]; conv [L, Bl, HIST, CONV_DIM] histories and ba [L,
    Bl, VERIFY, 2 HV] logged b | a, layer gi replaced in place by the committed rows +
    new rows and by ba_new. Returns (conv, ba, xs, yv, kw, e3) with xs, yv, kw, e3 as
    wy_coefs returns them."""
    bl = n_acc.shape[0]

    def per_seq(*shape: int) -> pl.BlockSpec:
        return pl.BlockSpec((None,) + shape, lambda b, gi, n: (b,) + (0,) * len(shape))

    def layer(*shape: int) -> pl.BlockSpec:
        return pl.BlockSpec((None,) + shape, lambda b, gi, n: (gi[0], 0, 0))

    def stack(a: jax.Array) -> pl.BlockSpec:
        return pl.BlockSpec(
            (None, None) + a.shape[2:], lambda b, gi, n: (gi[0], b, 0, 0)
        )

    kd, vd, hv, dk = C.KEY_DIM, C.VAL_DIM, C.HV, C.DK
    xs = [x.reshape(bl, VERIFY, -1) for x in (xq, xk, xv, ba_new)]
    in_specs = [per_seq(VERIFY, kd), per_seq(VERIFY, kd), per_seq(VERIFY, vd)]
    in_specs += [layer(C.CONV_K, kd), layer(C.CONV_K, kd), layer(C.CONV_K, vd)]
    in_specs += [
        layer(1, hv),
        layer(1, hv),
        per_seq(VERIFY, 2 * hv),
        stack(conv),
        stack(ba),
    ]
    out_shape = [
        jax.ShapeDtypeStruct((bl, hv, 2 * N, 2 * dk), BF16),
        jax.ShapeDtypeStruct((bl, hv, N, C.DV), F32),
        jax.ShapeDtypeStruct((bl, C.HK, 3 * VERIFY, dk), BF16),
        jax.ShapeDtypeStruct((bl, 1, hv), F32),
    ]
    out_specs = [per_seq(*o.shape[1:]) for o in out_shape] + [stack(conv), stack(ba)]
    out_shape += [jax.ShapeDtypeStruct(a.shape, a.dtype) for a in (conv, ba)]
    xs_, yv, kw, e3, conv, ba = pl.pallas_call(
        _prep_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(bl,),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=[
                pltpu.VMEM((16, C.CONV_DIM), F32),
                pltpu.VMEM((VERIFY, kd), BF16),
                pltpu.VMEM((N, kd), BF16),
                pltpu.VMEM((N, vd), BF16),
            ],
        ),
        out_shape=out_shape,
        input_output_aliases={11: 4, 12: 5},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 2**20
        ),
        name="gdn_decode_prep",
    )(
        jnp.asarray(gi, jnp.int32).reshape(1),
        n_acc.astype(jnp.int32),
        *xs[:3],
        w["conv_q"],
        w["conv_k"],
        w["conv_v"],
        w["A_log"],
        w["dt_bias"],
        xs[3],
        _hbm(conv),
        _hbm(ba),
    )
    return conv, ba, xs_, yv, kw, e3.reshape(bl, hv)


def _x_cat(x: jax.Array) -> jax.Array:
    """X [..., N, DK] f32 as the state pass's stationary operand [..., 2N, 2 DK] bf16:
    [[X_hi, X_hi], [X_lo, 0]] against [S_hi | S_lo] gives X_hi S^T + X_lo S_hi^T."""
    hi = x.astype(BF16)
    lo = (x - hi.astype(F32)).astype(BF16)
    top = jnp.concatenate([hi, hi], -1)
    return jnp.concatenate([top, jnp.concatenate([lo, jnp.zeros_like(lo)], -1)], -2)


def wy_coefs(
    q: jax.Array, kk: jax.Array, vv: jax.Array, gg: jax.Array, bb: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """q [Bl, VERIFY, HK, DK], kk [Bl, N, HK, DK] (log then verify; bf16, l2-normed), vv
    [Bl, N, HV, DV], gg, bb [Bl, N, HV] decay and beta (0 for dead log tokens).
    Returns xs [Bl, HV, 2N, 2 DK] bf16 (_x_cat of X), yv [Bl, HV, N, DV] f32,
    kw [Bl, HK, 3 VERIFY, DK] bf16 (k_log for each bf16 term of W), e3 [Bl, HV] f32
    (the accepted tokens' total decay)."""
    bl = q.shape[0]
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
    # q as VERIFY more contraction columns: X = [Cr | diag(dq)] @ [kk; q] in one dot
    dq = jnp.eye(VERIFY, dtype=F32) * (e[..., VERIFY:, None] * C.DK**-0.5)
    crq = jnp.concatenate(
        [cr, jnp.pad(dq, ((0, 0), (0, 0), (VERIFY, 0), (0, 0)))], -1
    )  # [Bl, HV, N, N + VERIFY]
    kq = jnp.concatenate([kk, q], 1).astype(F32)  # [Bl, N + VERIFY, HK, DK]
    x = jnp.einsum(
        "bgrts,bsgk->bgrtk",
        crq.reshape(bl, C.HK, REP, N, N + VERIFY),
        kq,
        precision=_HI,
    ).reshape(bl, C.HV, N, C.DK)
    yv = jnp.einsum("bhts,bshv->bhtv", cv, vv.astype(F32), precision=_HI)
    kl = jnp.moveaxis(kk[:, :VERIFY], 1, 2)
    return (
        _x_cat(x),
        yv,
        jnp.concatenate([kl, kl, kl], 2),
        e[..., VERIFY - 1],
    )


NC = 4  # state DMA chunks per sequence: one DMA each way is too few for HBM rate
_SLOTS = 3


def _state_heads(e3_ref, xs_ref, yv_ref, kw_ref, s_ref, done) -> list[jax.Array]:
    """One sequence: Y = X S^T + YV, S' = e S + W^T K written over S in s_ref; done(c)
    after chunk c's heads. S streams through the MXU as the [S_hi | S_lo] LHS against
    a 2N-column X (a 128 x 128 stationary S costs 16 weight pushes per pass). Returns
    each head's verify rows o of Y."""
    b = pl.program_id(0)
    hv = s_ref.shape[0]

    def chunk(h: int) -> jax.Array:
        s = s_ref[h]
        s_hi = s.astype(BF16)
        s_lo = (s - s_hi.astype(F32)).astype(BF16)
        yt = jax.lax.dot_general(
            jnp.concatenate([s_hi, s_lo], 1), xs_ref[h], _NT, preferred_element_type=F32
        )  # [DV, 2N]
        y2 = yt.T
        return yv_ref[h] + (y2[:N] + y2[N:])

    # All heads' S passes first: the MXU runs them back to back instead of waiting out
    # each head's result latency before its update matmul (smaller groups measured
    # slower despite the spills).
    ys = [chunk(h) for h in range(hv)]
    for h, y in enumerate(ys):
        u = _split3(y[:VERIFY], 0)
        upd = jax.lax.dot_general(u, kw_ref[h // REP], _TN, preferred_element_type=F32)
        s_ref[h] = e3_ref[b, h] * s_ref[h] + upd
        if (h + 1) % (hv // NC) == 0:
            done((h + 1) // (hv // NC) - 1)
    return [y[VERIFY:] for y in ys]


def _state_dma(gi_ref, s_hbm, so_hbm, sbuf, sems, body) -> None:
    """Sequence b's state through VMEM slot b % 3 in NC chunked DMAs each way: reads
    of b + 1 and writes of b - 1 run under b's compute."""
    b, nb = pl.program_id(0), pl.num_programs(0)
    hc = sbuf.shape[1] // NC
    li = gi_ref[0]

    def copy(bb, c: int, out: bool) -> pltpu.AsyncCopyDescriptor:
        sl = bb % _SLOTS
        vm, hbm = sbuf.at[sl, pl.ds(c * hc, hc)], (so_hbm if out else s_hbm)
        hbm = hbm.at[li, bb, pl.ds(c * hc, hc)]
        src, dst = (vm, hbm) if out else (hbm, vm)
        return pltpu.make_async_copy(src, dst, sems.at[int(out), sl, c])

    def each(bb, out: bool, start: bool) -> None:
        for c in range(NC):
            cp = copy(bb, c, out)
            cp.start() if start else cp.wait()

    @pl.when(b == 0)
    def _():
        each(0, False, True)

    @pl.when(b >= 2)
    def _():
        each(b - 2, True, False)  # frees slot (b + 1) % 3

    @pl.when(b + 1 < nb)
    def _():
        each(b + 1, False, True)

    each(b, False, False)
    body(sbuf.at[b % _SLOTS], lambda c: copy(b, c, True).start())

    @pl.when(b == nb - 1)
    def _():
        each(b, True, False)

        @pl.when(b >= 1)
        def _():
            each(b - 1, True, False)


def _state_kernel(
    gi_ref, e3_ref, xs_ref, yv_ref, kw_ref, s_hbm, o_ref, so_hbm, sbuf, sems
):
    def body(s_ref, done):
        for h, o in enumerate(
            _state_heads(e3_ref, xs_ref, yv_ref, kw_ref, s_ref, done)
        ):
            o_ref[h] = o

    _state_dma(gi_ref, s_hbm, so_hbm, sbuf, sems, body)


def _state_gated_kernel(
    gi_ref,
    e3_ref,
    xs_ref,
    yv_ref,
    kw_ref,
    s_hbm,
    z_ref,
    nw_ref,
    o_ref,
    so_hbm,
    sbuf,
    sems,
):
    """_state_kernel with y = rmsnorm(o) * norm * sigmoid(z) as the output."""

    def body(s_ref, done):
        os_ = _state_heads(e3_ref, xs_ref, yv_ref, kw_ref, s_ref, done)
        for h, o in enumerate(os_):
            o = o.astype(BF16).astype(F32)
            o = o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + C.EPS)
            cols = pl.ds(h * C.DV, C.DV)
            zg = jax.nn.sigmoid(z_ref[:, cols].astype(F32))
            o_ref[:, cols] = (o * nw_ref[...].astype(F32) * zg).astype(o_ref.dtype)

    _state_dma(gi_ref, s_hbm, so_hbm, sbuf, sems, body)


def state_update(
    ssm: jax.Array,
    gi: int | jax.Array,
    xs: jax.Array,
    yv: jax.Array,
    kw: jax.Array,
    e3: jax.Array,
    gate: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """ssm [L, Bl, HV, DV, DK] f32, layer gi updated in place (aliased). gate: (z [Bl,
    VERIFY, VAL_DIM], layer-stacked norm [L, 1, DV]) for the gated output y [Bl,
    VERIFY, VAL_DIM] bf16; None: raw verify outputs o [Bl, HV, VERIFY, DV] f32.
    Returns (ssm, y or o)."""
    _, bl, hv, dv, dk = ssm.shape
    if hv % NC:
        raise ValueError(f"state_update: {hv} heads in {NC} DMA chunks")
    st = pl.BlockSpec(memory_space=pl.ANY)

    def blk(a: jax.Array) -> pl.BlockSpec:
        return pl.BlockSpec((None,) + a.shape[1:], lambda b, m: (b, 0, 0, 0))

    in_specs = [pl.BlockSpec(memory_space=pltpu.SMEM), blk(xs), blk(yv), blk(kw), st]
    if gate is None:
        extra = ()
        o_spec = pl.BlockSpec((None, hv, VERIFY, dv), lambda b, m: (b, 0, 0, 0))
        o_shape = jax.ShapeDtypeStruct((bl, hv, VERIFY, dv), F32)
    else:
        extra = gate
        y_spec = pl.BlockSpec((None, VERIFY, hv * dv), lambda b, m: (b, 0, 0))
        in_specs += [y_spec, pl.BlockSpec((None, 1, dv), lambda b, m: (m[0], 0, 0))]
        o_spec = y_spec
        o_shape = jax.ShapeDtypeStruct((bl, VERIFY, hv * dv), BF16)
    o, ssm = pl.pallas_call(
        _state_kernel if gate is None else _state_gated_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(bl,),
            in_specs=in_specs,
            out_specs=[o_spec, st],
            scratch_shapes=[
                pltpu.VMEM((_SLOTS, hv, dv, dk), F32),
                pltpu.SemaphoreType.DMA((2, _SLOTS, NC)),
            ],
        ),
        out_shape=[o_shape, jax.ShapeDtypeStruct(ssm.shape, ssm.dtype)],
        input_output_aliases={5: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 2**20
        ),
        name="gdn_decode_state",
    )(jnp.asarray(gi, jnp.int32).reshape(1), e3, xs, yv, kw, ssm, *extra)
    return ssm, o


def _stream_kernel(gi_ref, x_ref, *refs, chunks, nbuf: int, nt: tuple[bool, ...]):
    """Weight column chunks stream HBM -> a VMEM ring (nbuf - 1 DMAs in flight) while
    the MXU consumes earlier ones; small lane-dense weights load whole up front. Four
    chunks in flight reach about 3.2 TB/s; two stayed near 2.6."""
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
    nbuf: int = 5,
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


def _rows_kernel(gi_ref, x_ref, *refs, chunks, nbuf: int, offs: tuple[int, ...]):
    """Contiguous row blocks [tk, N] of each weight stream through a VMEM ring; partial
    products accumulate in f32."""
    nw = len(offs)
    w_hbm, outs, buf, acc, sems = (
        refs[:nw],
        refs[nw : 2 * nw],
        refs[2 * nw],
        refs[2 * nw + 1],
        refs[-1],
    )
    li = gi_ref[0]
    tk = buf.shape[1]

    def copy(c: int) -> pltpu.AsyncCopyDescriptor:
        i, r0, n = chunks[c]
        return pltpu.make_async_copy(
            w_hbm[i].at[li, pl.ds(r0, tk), :],
            buf.at[c % nbuf, :, pl.ds(0, n)],
            sems.at[c % nbuf],
        )

    for c in range(min(nbuf - 1, len(chunks))):
        copy(c).start()
    for c, (i, r0, n) in enumerate(chunks):
        copy(c).wait()
        if c + nbuf - 1 < len(chunks):
            copy(c + nbuf - 1).start()
        cols = pl.ds(offs[i], n)
        y = jnp.dot(
            x_ref[:, pl.ds(r0, tk)],
            buf[c % nbuf, :, pl.ds(0, n)],
            preferred_element_type=F32,
        )
        last = r0 + tk == x_ref.shape[1]
        part = y if r0 == 0 else acc[:, cols] + y
        if last:
            outs[i][...] = part.astype(outs[i].dtype)
        else:
            acc[:, cols] = part


def stream_mm_rows(
    x: jax.Array,
    ws: tuple[jax.Array, ...],
    gi: int | jax.Array,
    out_dtype=BF16,
    tk: int = 256,
    nbuf: int = 8,
) -> tuple[jax.Array, ...]:
    """stream_mm over contiguous row blocks of [L, K, N] weights: faster than column
    chunks for a tall K (the GDN output projection)."""
    t, k = x.shape
    if k % tk or any(w.shape[1] != k for w in ws):
        raise ValueError(f"stream_mm_rows: x {x.shape}, w {[w.shape for w in ws]}")
    ns = [w.shape[2] for w in ws]
    offs = tuple(sum(ns[:i]) for i in range(len(ns)))
    chunks = tuple((i, r0, n) for i, n in enumerate(ns) for r0 in range(0, k, tk))
    kern = functools.partial(_rows_kernel, chunks=chunks, nbuf=nbuf, offs=offs)
    return tuple(
        pl.pallas_call(
            kern,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=[pl.BlockSpec((t, k), lambda j, m: (0, 0))]
                + [pl.BlockSpec(memory_space=pl.ANY)] * len(ws),
                out_specs=[pl.BlockSpec((t, n), lambda j, m: (0, 0)) for n in ns],
                scratch_shapes=[
                    pltpu.VMEM((nbuf, tk, max(ns)), ws[0].dtype),
                    pltpu.VMEM((t, sum(ns)), F32),
                    pltpu.SemaphoreType.DMA((nbuf,)),
                ],
            ),
            out_shape=[jax.ShapeDtypeStruct((t, n), out_dtype) for n in ns],
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 2**20),
            name="gdn_stream_mm_rows",
        )(jnp.asarray(gi, jnp.int32).reshape(1), x, *ws)
    )


TP_COLLECTIVE_ID = (
    7  # barrier semaphore id (MoE 0, GDN 3, moe_xchg 4, KV push 5, MoE 6)
)


def _tp_kernel(m_ref, x_ref, *refs, seg, nl: int, tn: int, nbuf: int, nd: int):
    """stream_mm_tp: x rows all-gathered by remote DMA while the first chunks of this
    device's weight block load and the nl local weights run on this device's rows;
    each owner's rows pushed back chunk by chunk."""
    nw = max(i for i, _ in seg) + 1
    w_hbm, l_hbm = refs[:nw], refs[nw : nw + nl]
    outs, l_outs = refs[nw + nl : 2 * nw + nl], refs[2 * nw + nl : 2 * (nw + nl)]
    xall, buf, stage, out, sems, xs, ys = refs[2 * (nw + nl) : 2 * (nw + nl) + 7]
    l_bufs, l_sems = refs[2 * (nw + nl) + 7 : -1], refs[-1]
    li, me = m_ref[0], m_ref[1]
    tl, sw = x_ref.shape[0], stage.shape[2]
    nc = sw // tn

    def copy(c: int, d: int) -> pltpu.AsyncCopyDescriptor:
        i, c0 = seg[d]
        return pltpu.make_async_copy(
            w_hbm[i].at[li, :, pl.ds(c0 + c * tn, tn)],
            buf.at[c % nbuf],
            sems.at[c % nbuf],
        )

    def start(c: int) -> None:
        for d in range(nd):
            pl.when(me == d)(lambda d=d: copy(c, d).start())

    def push(src, dst, sem, d) -> pltpu.AsyncCopyDescriptor:
        return pltpu.make_async_remote_copy(
            src,
            dst,
            sem.at[0],
            sem.at[1],
            device_id=(d,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    l_cp = [
        pltpu.make_async_copy(w.at[li], b, l_sems.at[n])
        for n, (w, b) in enumerate(zip(l_hbm, l_bufs))
    ]
    for cp in l_cp:
        cp.start()
    xall[me] = x_ref[...]
    barrier = pltpu.get_barrier_semaphore()  # peers push only into a live kernel
    for d in range(nd):
        pl.semaphore_signal(
            barrier,
            inc=1,
            device_id=(jnp.int32(d),),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier, nd)
    peers = [(me + k) % nd for k in range(1, nd)]
    xc = [push(x_ref, xall.at[me], xs, d) for d in peers]
    for cp in xc:
        cp.start()
    for c in range(min(nbuf - 1, nc)):
        start(c)
    for cp, b, o in zip(l_cp, l_bufs, l_outs):
        cp.wait()
        y = jax.lax.dot_general(x_ref[...], b[...], _NT, preferred_element_type=F32)
        o[...] = y.astype(o.dtype)
    for cp in xc:
        cp.wait_recv()
    x = xall[...].reshape(nd * tl, x_ref.shape[1])
    yc = []
    for c in range(nc):
        copy(c, 0).wait()
        if c + nbuf - 1 < nc:
            start(c + nbuf - 1)
        y = jnp.dot(x, buf[c % nbuf], preferred_element_type=F32)
        cols = pl.ds(c * tn, tn)
        stage[:, :, cols] = y.reshape(nd, tl, tn).astype(stage.dtype)
        out[me, :, cols] = stage[me, :, cols]
        for d in peers:
            cp = push(stage.at[d, :, cols], out.at[me, :, cols], ys, d)
            cp.start()
            yc.append(cp)
    for cp in yc:
        cp.wait_recv()
    for d, (i, c0) in enumerate(seg):
        outs[i][:, pl.ds(c0, sw)] = out[d]
    for cp in xc + yc:
        cp.wait_send()


def stream_mm_tp(
    x: jax.Array,
    ws: tuple[jax.Array, ...],
    gi: int | jax.Array,
    me: jax.Array,
    nd: int,
    out_dtype=BF16,
    tn: int = 512,
    nbuf: int = 5,
    loc: tuple[jax.Array, ...] = (),
) -> tuple[jax.Array, ...]:
    """stream_mm for small decode batches: the [L, K, N] weights' columns, concatenated,
    in nd contiguous blocks; device me (of the nd on the mesh axis) streams block me for
    every device's rows x [Tl, K] (remote DMA both ways), so each device reads 1 / nd of
    the replicated weights. loc: small lane-dense [L, N, K] weights read whole for this
    device's rows while x is exchanged. Returns this device's rows [Tl, N] per weight,
    then per loc weight."""
    tl, k = x.shape
    ns = [w.shape[2] for w in ws]
    sw = sum(ns) // nd
    if (
        any(w.shape[1] != k or n % sw for w, n in zip(ws, ns))
        or sw % tn
        or any(w.shape[2] != k for w in loc)
    ):
        raise ValueError(f"stream_mm_tp: x {x.shape}, w {[w.shape for w in ws]} / {nd}")
    seg = tuple((i, c0) for i, n in enumerate(ns) for c0 in range(0, n, sw))
    m = jnp.stack([jnp.asarray(gi, jnp.int32), jnp.asarray(me, jnp.int32)])
    return tuple(
        pl.pallas_call(
            functools.partial(
                _tp_kernel, seg=seg, nl=len(loc), tn=tn, nbuf=nbuf, nd=nd
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=[pl.BlockSpec((tl, k), lambda j, m: (0, 0))]
                + [pl.BlockSpec(memory_space=pl.ANY)] * (len(ws) + len(loc)),
                out_specs=[
                    pl.BlockSpec((tl, n), lambda j, m: (0, 0))
                    for n in ns + [w.shape[1] for w in loc]
                ],
                scratch_shapes=[
                    pltpu.VMEM((nd, tl, k), x.dtype),
                    pltpu.VMEM((nbuf, k, tn), ws[0].dtype),
                    pltpu.VMEM((nd, tl, sw), out_dtype),
                    pltpu.VMEM((nd, tl, sw), out_dtype),
                    pltpu.SemaphoreType.DMA((nbuf,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                ]
                + [pltpu.VMEM(w.shape[1:], w.dtype) for w in loc]
                + [pltpu.SemaphoreType.DMA((max(len(loc), 1),))],
            ),
            out_shape=[
                jax.ShapeDtypeStruct((tl, n), out_dtype)
                for n in ns + [w.shape[1] for w in loc]
            ],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=48 * 2**20,
                collective_id=TP_COLLECTIVE_ID,
            ),
            name="stream_mm_tp",
        )(m, x, *ws, *loc)
    )


TP_MAX_ROWS = (
    8  # decode rows per device (B <= 16) whose in-projection runs stream_mm_tp
)


def in_proj(
    a_in: jax.Array, w: dict[str, jax.Array], gi: int | jax.Array, dev: jax.Array
) -> tuple[jax.Array, ...]:
    """q, k, v, z, b, a projections of GDN layer gi for this device's rows a_in [Tl, H].
    Up to TP_MAX_ROWS rows the weight read, not the rows, dominates: each device then
    streams 1 / NDEV of wq / wk / wv / wz (stream_mm_tp; dev: this device's index)."""
    big = tuple(w[n] for n in ("wq", "wk", "wv", "wz"))
    ba = (w["wb_t"], w["wa_t"])
    if a_in.shape[0] > TP_MAX_ROWS:
        return stream_mm(a_in, big + ba, gi)
    return stream_mm_tp(a_in, big, gi, dev, C.NDEV, loc=ba)
