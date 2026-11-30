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
"""Decode MoE (inside the shard_map): tokens are sequence-parallel, experts EP (E / NDEV
primary experts per device; decode never reads the diagonal copies).

Each device routes its own tokens, quantizes them to fp8 per row and all-gathers them
with their picks and row scales in one transfer. A sort of the picks by local expert gives every local expert its tokens in token
order. One kernel per layer streams this device's expert weights through a VMEM ring
(NSLOT - 1 experts in flight); each step gathers its expert's rows from the
VMEM-resident tokens, runs the expert and adds the weighted rows
into a per-token f32 accumulator. The partial sums are reduce-scattered to the owners in
bf16.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38.baseline_kernels.moe.kernel import (
    expert_ffn_fp8,
    rowquant_fp8,
    wire_row_and_scale,
)
from vllm_torchtpu.kernels.qwen38.config import BF16, F32, FP8
from vllm_torchtpu.kernels.qwen38.layout import AX
from vllm_torchtpu.kernels.qwen38.numerics import bf16
from vllm_torchtpu.kernels.qwen38.stacked_mm import wmm, wmv

NSLOT = (
    3  # weight ring slots: the blockspec double buffer does not overlap DMA with MXU
)
TM = 16  # rows per expert tile (32 measured slower at B=128 too)
PACK = 4  # fp8 token rows per int32 payload row
PICK_BITS = 13  # sort key = local expert << PICK_BITS | flat pick index
_VMEM_LIMIT = 60 * 2**20


def _expert_kernel(
    meta_ref,
    key_ref,
    tw_ref,
    xs_ref,
    x_hbm,
    w13_hbm,
    w13s_hbm,
    w2_hbm,
    w2s_hbm,
    o_ref,
    acc_ref,
    xb,
    x32,
    w13_v,
    w13s_v,
    w2_v,
    w2s_v,
    sems,
    xt_scr,
    y_scr,
    *,
    e_loc: int,
    topk: int,
    tm: int,
) -> None:
    """Grid step e: local expert e. meta: [layer, counts (e_loc), offsets (e_loc)]; key:
    picks sorted by local expert (low PICK_BITS: flat pick index); tw: router weights,
    flat [T * topk]; xs: row scales [T]; x_hbm: the gathered route payloads, fp8 tokens
    packed PACK rows per int32 row in lanes [0, H)."""
    e = pl.program_id(0)
    layer = meta_ref[0]
    mask = (1 << PICK_BITS) - 1

    def copies(i: jax.Array | int) -> list:
        s = i % NSLOT
        return [
            pltpu.make_async_copy(src.at[layer, i], dst.at[s], sems.at[k, s])
            for k, (src, dst) in enumerate(
                ((w13_hbm, w13_v), (w13s_hbm, w13s_v), (w2_hbm, w2_v), (w2s_hbm, w2s_v))
            )
        ]

    @pl.when(e == 0)
    def _():
        xc = pltpu.make_async_copy(x_hbm.at[:, pl.ds(0, C.H)], xb, sems.at[4, 0])
        xc.start()
        for i in range(min(NSLOT - 1, e_loc)):
            for c in copies(i):
                c.start()
        acc_ref[...] = jnp.zeros(acc_ref.shape, F32)
        xc.wait()

        def widen(r, c):
            xq = pltpu.bitcast(xb[pl.ds(r * 8, 8)], FP8)
            x32[pl.ds(r * 32, 32)] = xq.astype(F32)
            return c

        jax.lax.fori_loop(0, xb.shape[0] // 8, widen, 0)

    @pl.when(e + NSLOT - 1 < e_loc)
    def _():
        for c in copies(e + NSLOT - 1):
            c.start()

    for c in copies(e):
        c.wait()
    s = e % NSLOT
    n = meta_ref[1 + e]
    off = meta_ref[1 + e_loc + e]
    rid = jax.lax.broadcasted_iota(jnp.int32, (tm, 1), 0)

    def tile(i, carry):
        wcol = jnp.zeros((tm, 1), F32)
        scol = jnp.zeros((tm, 1), F32)
        for r in range(tm):  # pad rows repeat the last live row; they are never added
            p = key_ref[off + jnp.minimum(i * tm + r, n - 1)] & mask
            xt_scr[pl.ds(r, 1)] = x32[pl.ds(p // topk, 1)]
            wcol = jnp.where(rid == r, tw_ref[p], wcol)
            scol = jnp.where(rid == r, xs_ref[p // topk], scol)
        xq = xt_scr[...].astype(FP8)  # fp8 values: exact through f32
        acc2, mid_scale = expert_ffn_fp8(xq, scol, w13_v[s], lambda: w2_v[s], w13s_v[s])
        yq, ys = wire_row_and_scale(acc2, mid_scale, w2s=w2s_v[s])
        y_scr[...] = yq.astype(F32) * (ys * wcol)

        def add(r, c):
            t = (key_ref[off + i * tm + r] & mask) // topk
            acc_ref[pl.ds(t, 1)] = acc_ref[pl.ds(t, 1)] + y_scr[pl.ds(r, 1)]
            return c

        jax.lax.fori_loop(0, jnp.minimum(n - i * tm, tm), add, 0)
        return carry

    # Straight-line first tile: inside a loop the expert does not overlap the DMA.
    @pl.when(n > 0)
    def _():
        tile(0, 0)

    @pl.when(n > tm)
    def _():
        jax.lax.fori_loop(1, (n + tm - 1) // tm, tile, 0)

    @pl.when(e == e_loc - 1)
    def _():
        def narrow(r, c):
            o_ref[pl.ds(r * 16, 16)] = acc_ref[pl.ds(r * 16, 16)].astype(BF16)
            return c

        jax.lax.fori_loop(0, acc_ref.shape[0] // 16, narrow, 0)


def expert_pass(
    meta: jax.Array,
    key: jax.Array,
    tw: jax.Array,
    xs: jax.Array,
    x: jax.Array,
    w: dict[str, jax.Array],
    e_loc: int,
) -> jax.Array:
    """Weighted outputs of this device's experts per token, bf16 [T, H] (local partial
    sums, accumulated in f32). meta int32 [layer, counts, offsets]; key int32 [T * topk] sorted picks; tw
    f32 [T, topk] router weights; xs f32 [T] row scales of x; x int32 [T / PACK, H + 128]
    the gathered route payloads; w: layer-stacked moe weights (scales as [L, slots, 1, N])."""
    t, topk = tw.shape
    if x.shape != (t // PACK, C.H + 128):
        raise ValueError(f"payload {x.shape} does not match {t} tokens")
    if t * topk > 1 << PICK_BITS:
        raise ValueError(f"{t} tokens x {topk} picks do not fit {PICK_BITS} key bits")
    anyb = pl.BlockSpec(memory_space=pl.ANY)

    def ring(a: jax.Array) -> pltpu.VMEM:
        return pltpu.VMEM((NSLOT,) + a.shape[2:], a.dtype)

    return pl.pallas_call(
        functools.partial(_expert_kernel, e_loc=e_loc, topk=topk, tm=TM),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(e_loc,),
            in_specs=[anyb] * 5,
            out_specs=pl.BlockSpec((t, C.H), lambda e, *_: (0, 0)),
            scratch_shapes=[
                pltpu.VMEM((t, C.H), F32),
                pltpu.VMEM((t // PACK, C.H), jnp.int32),
                pltpu.VMEM((t, C.H), F32),
                ring(w["w13"]),
                ring(w["w13_s"]),
                ring(w["w2"]),
                ring(w["w2_s"]),
                pltpu.SemaphoreType.DMA((5, NSLOT)),
                pltpu.VMEM((TM, C.H), F32),
                pltpu.VMEM((TM, C.H), F32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((t, C.H), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT,
            disable_bounds_checks=True,
        ),
        name="moe_decode_experts",
    )(meta, key, tw.reshape(-1), xs, x, w["w13"], w["w13_s"], w["w2"], w["w2_s"])


def _route_kernel(x_ref, p_ref, o_ref, s_scr, *, k: int) -> None:
    """p_ref: router probabilities, rows of tokens PACK * i + q at q * rows + i. One row
    per PACK tokens: x's fp8 bytes (the expert kernel's rowquant), then words
    [indices | top-k value bits | row scale bits] of tokens PACK * i + q in lanes q * k + j,
    (PACK + q) * k + j and 2 * PACK * k + q. Top-k as lax.top_k: descending, ties to the
    lower index."""
    h = x_ref.shape[1]
    rows = o_ref.shape[0]
    xq, xs = rowquant_fp8(x_ref[...])
    s_scr[...] = jnp.broadcast_to(xs, s_scr.shape)  # strided loads need 128 lanes
    o_ref[:, :h] = pltpu.bitcast(xq, jnp.int32)
    o_ref[:, h:] = jnp.zeros((rows, o_ref.shape[1] - h), jnp.int32)
    for q in range(PACK):
        p = p_ref[pl.ds(q * rows, rows), :]
        lane = jax.lax.broadcasted_iota(jnp.int32, p.shape, 1)
        for j in range(k):
            m = jnp.max(p, axis=-1, keepdims=True)
            i = jnp.min(jnp.where(p == m, lane, p.shape[1]), axis=-1, keepdims=True)
            c = h + q * k + j
            o_ref[:, c : c + 1] = i
            c += PACK * k
            o_ref[:, c : c + 1] = pltpu.bitcast(m, jnp.int32)
            p = jnp.where(lane == i, -1.0, p)  # probabilities are >= 0
        c = h + 2 * PACK * k + q
        s = s_scr[pl.ds(q, rows, stride=PACK), :]
        o_ref[:, c : c + 1] = pltpu.bitcast(s[:, :1], jnp.int32)


def route_payload(x: jax.Array, p: jax.Array, k: int) -> jax.Array:
    """int32 [T / PACK, H + 128]: bf16 tokens x [T, H] quantized to fp8 and their
    lax.top_k(p, k) picks over f32 router probabilities p, one all-gather payload."""
    t, h = x.shape
    if x.dtype != BF16 or p.dtype != F32:
        raise ValueError(f"route_payload takes bf16 x, f32 p; got {x.dtype}, {p.dtype}")
    if t % 32 or 2 * PACK * k + PACK > 128:
        raise ValueError(f"{t} tokens x top-{k} do not fit the payload layout")
    p = p.reshape(t // PACK, PACK, -1).swapaxes(0, 1).reshape(t, -1)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_route_kernel, k=k),
        in_specs=[vmem, vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((t // PACK, h + 128), jnp.int32),
        scratch_shapes=[pltpu.VMEM((t, 128), F32)],
        name="moe_decode_route",
    )(x, p)


def unpack_words(pay: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
    """Gathered payload -> top-k values f32 [T, k], row scales f32 [T]."""
    w = pay[:, C.H :]
    t = w.shape[0] * PACK
    tv = jax.lax.bitcast_convert_type(w[:, PACK * k : 2 * PACK * k], F32).reshape(t, k)
    xs = jax.lax.bitcast_convert_type(w[:, 2 * PACK * k : 2 * PACK * k + PACK], F32)
    return tv, xs.reshape(t)


def _bitonic(x: jax.Array) -> jax.Array:
    """Ascending sort of int32 x [R, 128] in row-major order; R a power of 2."""
    rows, lanes = x.shape
    r = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    c = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    i = r * lanes + c
    k = 2
    while k <= x.size:
        j = k // 2
        while j >= 1:
            if j < lanes:
                hi = (c & j) != 0
                other = jnp.where(hi, pltpu.roll(x, j, 1), pltpu.roll(x, lanes - j, 1))
            else:
                hi = (r & (j // lanes)) != 0
                up = pltpu.roll(x, rows - j // lanes, 0)
                other = jnp.where(hi, pltpu.roll(x, j // lanes, 0), up)
            keep_min = jnp.logical_not(hi) == ((i & k) == 0)
            x = jnp.where(keep_min, jnp.minimum(x, other), jnp.maximum(x, other))
            j //= 2
        k *= 2
    return x


def _plan_kernel(s_ref, w_ref, key_ref, meta_ref, *, k: int, e_loc: int) -> None:
    """s: [layer, device]; w: gathered payload words. key: picks sorted by local expert
    (others after), low PICK_BITS the flat pick index; meta [layer, counts, offsets]."""
    w = w_ref[...]
    r = jax.lax.broadcasted_iota(jnp.int32, w.shape, 0)
    c = jax.lax.broadcasted_iota(jnp.int32, w.shape, 1)
    le = w - s_ref[1] * e_loc
    pick = c < PACK * k
    le = jnp.where(pick & (le >= 0) & (le < e_loc), le, e_loc)
    flat = r * (PACK * k) + c  # token PACK * r + c // k, pick c % k
    key_ref[...] = _bitonic(
        jnp.where(pick, (le << PICK_BITS) | flat, jnp.iinfo(jnp.int32).max)
    )
    lane = jax.lax.broadcasted_iota(jnp.int32, meta_ref.shape, 1)
    meta = jnp.where(lane == 0, s_ref[0], 0)
    off = jnp.int32(0)
    for e in range(e_loc):
        n = jnp.sum((le == e).astype(jnp.int32))
        meta = jnp.where(lane == 1 + e, n, meta)
        meta = jnp.where(lane == 1 + e_loc + e, off, meta)
        off = off + n
    meta_ref[...] = meta


def expert_plan(
    pay: jax.Array, li: int | jax.Array, d: jax.Array, e_loc: int, k: int
) -> tuple[jax.Array, jax.Array]:
    """Expert kernel inputs from the gathered payloads: meta int32 [layer, counts (e_loc),
    offsets (e_loc), pad] and the picks sorted by local expert, int32 [T * k]."""
    rows = pay.shape[0]
    if rows & (rows - 1) or (rows * PACK * k) >> PICK_BITS or 1 + 2 * e_loc > 256:
        raise ValueError(f"{rows} payload rows x top-{k} do not fit the expert plan")
    s = jnp.stack([jnp.asarray(li, jnp.int32), d])
    key, meta = pl.pallas_call(
        functools.partial(_plan_kernel, k=k, e_loc=e_loc),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[pl.BlockSpec((rows, 128), lambda i, s: (0, C.H // 128))],
            out_specs=[
                pl.BlockSpec((rows, 128), lambda i, s: (0, 0)),
                pl.BlockSpec((1, 256), lambda i, s: (0, 0)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((rows, 128), jnp.int32),
            jax.ShapeDtypeStruct((1, 256), jnp.int32),
        ],
        name="moe_decode_plan",
    )(s, pay)
    return meta.reshape(-1), key.reshape(-1)[: rows * PACK * k]


def moe_decode(
    m_in: jax.Array, w: dict[str, jax.Array], li: int | jax.Array
) -> jax.Array:
    """m_in [Tl, H] bf16 this device's tokens; w layer-stacked (sgate as [L, 1, H],
    expert scales as [L, slots, 1, N]). Returns bf16 [Tl, H]: routed + shared."""
    nd = jax.lax.axis_size(AX)
    e_loc = w["router"].shape[-1] // nd
    r = wmm(m_in, w["router"], li, BF16).astype(F32)
    pay = route_payload(m_in, jax.nn.softmax(r, -1), C.TOPK)
    pay = jax.lax.all_gather(pay, AX, tiled=True)
    d = jax.lax.axis_index(AX).astype(jnp.int32)
    meta, key = expert_plan(pay, li, d, e_loc, C.TOPK)
    tw, xs = unpack_words(pay, C.TOPK)
    tw = tw / jnp.sum(tw, -1, keepdims=True)  # on [T, TOPK], as the reference rounds it
    part = expert_pass(meta, key, tw, xs, pay, w, e_loc)
    # bf16 wire: the summed rows are fp8 wire rows already (3 mantissa bits)
    routed = jax.lax.psum_scatter(part, AX, scatter_dimension=0, tiled=True)
    sgu = wmm(m_in, w["sw13"], li, F32)
    sh = bf16(jax.nn.silu(sgu[:, : C.SHARED_FF]) * sgu[:, C.SHARED_FF :])
    gate = jax.nn.sigmoid(wmv(m_in, w["sgate"], li))[:, None]
    return bf16(routed.astype(F32) + wmm(sh, w["sw2"], li, F32) * gate)
