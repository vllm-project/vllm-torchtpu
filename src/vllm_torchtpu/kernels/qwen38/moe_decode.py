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
with their picks and row scales in one payload. A bitonic sort of the picks by local
expert gives every local expert its tokens. One kernel per layer streams the weights of
this device's picked experts (unpicked ones are never read) through a VMEM ring
(NSLOT - 1 experts in flight); each step gathers its expert's rows from the
VMEM-resident tokens, runs the expert and adds the weighted rows into a per-token f32
accumulator. A token's partial sum goes to its owner by remote DMA as soon as its last
local pick is added; the owner sums the partials in device order.
"""

from __future__ import annotations

import functools
from typing import Any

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
from vllm_torchtpu.kernels.qwen38.gdn_decode import stream_mm
from vllm_torchtpu.kernels.qwen38.layout import AX
from vllm_torchtpu.kernels.qwen38.numerics import bf16

NSLOT = (
    3  # weight ring slots: the blockspec double buffer does not overlap DMA with MXU
)
TM = 16  # rows per expert tile (32 measured slower at B=128 too)
PACK = 4  # fp8 token rows per int32 payload row
FUSE_MAX_ROWS = 32  # per-device MoE rows up to which the kernel routes and gathers
TOK_PAD = 8  # per-device token granularity of the payload and plan layouts
PICK_BITS = 14  # sort key = local expert << PICK_BITS | LAST | flat pick index
LAST = 1 << (PICK_BITS - 1)  # the token's last local pick: its partial sum is complete
RW = C.H // 128  # sublanes of an f32 token row in the [T * RW, 128] accumulator
META = 128  # meta: counts, offsets in lanes [0, 2 * e_loc); layer, recv rows, device
LIVE = META + 3  # number of picked local experts
LIST = META + 4  # the picked local experts, ascending
COLLECTIVE_ID = 6  # barrier semaphore id (MoE kernels 0, GDN 3, moe_xchg 4, KV push 5)
_VMEM_LIMIT = 60 * 2**20


def _expert_kernel(
    li_ref,
    d_ref,
    *refs,
    e_loc: int,
    topk: int,
    tm: int,
    nd: int,
    tl: int,
    n_tok: int,
    fused: bool,
) -> None:
    """Grid step j: the j-th picked local expert (later steps idle until the last one).
    li, d: [1] layer, device. fused: r holds this device's router logits (m holds its
    rows); step 0 routes them (_route_kernel) into loc, sends
    every device its words (gathered in wv, then the SMEM wd) and then its fp8 tokens
    (gathered in xb), plans on the words and starts the first expert weights before
    the tokens arrive. Else x_hbm holds the all-gathered route payloads (fp8 tokens in
    lanes [0, H), words in [H, H + 128)). The plan (_plan_kernel) fills the SMEM meta
    (counts, offsets, then at META: layer, rows to receive, device, LIVE, LIST) and key
    (picks sorted by local expert, low bits the flat pick index).

    A token's f32 partial sum (RW rows of acc_ref) goes to its owner's recv_ref slot of
    this device once its last local pick is added; the last step sums the owner's slots
    in device order."""
    it = iter(refs)
    # Any: the fused / unfused refs are None on the other path, never read there.
    r_ref: Any = next(it) if fused else None
    x_hbm: Any = None if fused else next(it)
    w13_hbm, w13s_hbm, w2_hbm, w2s_hbm, m_ref, y_ref, sg_hbm, o_ref = (
        next(it) for _ in range(8)
    )
    (acc_ref, recv_ref, xb, x32, w13_v, w13s_v, w2_v, w2s_v, sems, psems, nsend) = (
        next(it) for _ in range(11)
    )
    (xt_scr, y_scr, wd, sg_v, wv, key_v, meta_v, key_s, meta_s, plan_sems) = (
        next(it) for _ in range(10)
    )
    fused_refs: tuple[Any, ...] = (
        tuple(next(it) for _ in range(5)) if fused else (None,) * 5
    )
    loc, s_scr, gsems, xpad, ppad = fused_refs
    j = pl.program_id(0)
    layer = li_ref[0]
    me = d_ref[0]
    mask = LAST - 1

    def meta_ref(i: jax.Array | int) -> jax.Array:
        return meta_s[0, i]

    def key_ref(i: jax.Array) -> jax.Array:
        return key_s[i >> 7, i & 127]

    def copies(i: jax.Array | int) -> list:
        s = i % NSLOT
        ex = meta_ref(LIST + i)
        ws = pl.ds(ex, 1)  # scales [L, slots, N]: one row into a [1, N] slot
        return [
            pltpu.make_async_copy(src.at[layer, e], dst.at[s], sems.at[k, s])
            for k, (src, e, dst) in enumerate(
                (
                    (w13_hbm, ex, w13_v),
                    (w13s_hbm, ws, w13s_v),
                    (w2_hbm, ex, w2_v),
                    (w2s_hbm, ws, w2s_v),
                )
            )
        ]

    def push(t: jax.Array, o: jax.Array) -> pltpu.AsyncCopyDescriptor:
        return pltpu.make_async_remote_copy(
            acc_ref.at[pl.ds(t * RW, RW)],
            recv_ref.at[pl.ds((me * tl + t - o * tl) * RW, RW)],
            psems.at[0],
            psems.at[1],
            device_id=(o,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    if fused:
        rl = tl // PACK  # payload rows per device

        def gather(src: Any, dst: Any, k: int, d: int) -> Any:
            return pltpu.make_async_remote_copy(
                src,
                dst.at[pl.ds(me * rl, rl)],
                gsems.at[k, 0],
                gsems.at[k, 1],
                device_id=(jnp.int32(d),),
                device_id_type=pl.DeviceIdType.MESH,
            )

        @pl.when(j == 0)
        def _():
            pltpu.make_async_copy(sg_hbm.at[layer], sg_v, sems.at[4, 2]).start()
            # this device's rows and logits, padded to tl rows (no picks: -inf)
            xpad[...] = jnp.zeros(xpad.shape, xpad.dtype)
            xpad[pl.ds(0, n_tok)] = m_ref[...]
            ppad[...] = jnp.full(ppad.shape, -jnp.inf, F32)
            ne = r_ref.shape[1]
            for c in range(ppad.shape[0]):  # 128-lane slabs: strided loads need them
                w = min(128, ne - c * 128)
                ppad[c, pl.ds(0, n_tok), pl.ds(0, w)] = r_ref[:, c * 128 : c * 128 + w]
            _route_kernel(xpad, ppad, loc, s_scr, k=topk, n_tok=n_tok)
            nsend[0] = 0

            def zero(r, c):
                acc_ref[pl.ds(r * 64, 64)] = jnp.zeros((64, 128), F32)
                return c

            jax.lax.fori_loop(0, acc_ref.shape[0] // 64, zero, 0)

            def zero_recv(r, c):
                recv_ref[pl.ds(r * 64, 64)] = jnp.zeros((64, 128), F32)
                return c

            jax.lax.fori_loop(0, recv_ref.shape[0] // 64, zero_recv, 0)
            # peers write into this kernel's buffers (gathers, zeroed partial-sum slots)
            barrier = pltpu.get_barrier_semaphore()
            for i in range(nd):
                pl.semaphore_signal(
                    barrier,
                    inc=1,
                    device_id=(jnp.int32(i),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(barrier, nd)
            # all-gather in two waves: words (the plan needs them), then the tokens
            parts = ((loc.at[:, pl.ds(C.H, 128)], wv), (loc.at[:, pl.ds(0, C.H)], xb))
            own = [
                pltpu.make_async_copy(
                    src, dst.at[pl.ds(me * rl, rl)], gsems.at[2 + k, 0]
                )
                for k, (src, dst) in enumerate(parts)
            ]
            for k, (src, dst) in enumerate(parts):
                own[k].start()
                for d in range(nd):

                    @pl.when(me != d)
                    def _(
                        src: Any = src, dst: Any = dst, k: int = k, d: int = d
                    ) -> None:
                        gather(src, dst, k, d).start()

            def gathered(k: int) -> None:
                own[k].wait()
                src, dst = parts[k]
                for _ in range(nd - 1):
                    gather(src, dst, k, 0).wait_recv()

            gathered(0)
            wc = pltpu.make_async_copy(wv, wd, plan_sems.at[0])
            wc.start()
            _plan_kernel(li_ref, d_ref, wv, key_v, meta_v, k=topk, e_loc=e_loc, tl=tl)
            to_smem = [
                pltpu.make_async_copy(key_v, key_s, plan_sems.at[1]),
                pltpu.make_async_copy(meta_v, meta_s, plan_sems.at[2]),
            ]
            for c in to_smem:
                c.start()
            for c in to_smem:
                c.wait()
            live = meta_ref(LIVE)
            for i in range(min(NSLOT - 1, e_loc)):

                @pl.when(i < live)
                def _(i: int = i) -> None:
                    for c in copies(i):
                        c.start()

            gathered(1)
            wc.wait()
            for k, (src, dst) in enumerate(parts):
                for _ in range(nd - 1):
                    gather(src, dst, k, 0).wait_send()

            def widen(r, c):
                xq = pltpu.bitcast(xb[pl.ds(r * 8, 8)], FP8)
                x32[pl.ds(r * 32, 32)] = xq.astype(F32)
                return c

            jax.lax.fori_loop(0, xb.shape[0] // 8, widen, 0)

    else:

        @pl.when(j == 0)
        def _():
            xc = pltpu.make_async_copy(x_hbm.at[:, pl.ds(0, C.H)], xb, sems.at[4, 0])
            xc.start()
            wc = pltpu.make_async_copy(x_hbm.at[:, pl.ds(C.H, 128)], wd, sems.at[4, 1])
            wc.start()
            pltpu.make_async_copy(sg_hbm.at[layer], sg_v, sems.at[4, 2]).start()
            vc = pltpu.make_async_copy(
                x_hbm.at[:, pl.ds(C.H, 128)], wv, plan_sems.at[0]
            )
            vc.start()
            vc.wait()
            _plan_kernel(li_ref, d_ref, wv, key_v, meta_v, k=topk, e_loc=e_loc, tl=tl)
            to_smem = [
                pltpu.make_async_copy(key_v, key_s, plan_sems.at[1]),
                pltpu.make_async_copy(meta_v, meta_s, plan_sems.at[2]),
            ]
            for c in to_smem:
                c.start()
            for c in to_smem:
                c.wait()
            live = meta_ref(LIVE)
            for i in range(min(NSLOT - 1, e_loc)):

                @pl.when(i < live)
                def _(i: int = i) -> None:
                    for c in copies(i):
                        c.start()

            nsend[0] = 0

            def zero(r, c):
                acc_ref[pl.ds(r * 64, 64)] = jnp.zeros((64, 128), F32)
                return c

            jax.lax.fori_loop(0, acc_ref.shape[0] // 64, zero, 0)

            def zero_recv(r, c):
                recv_ref[pl.ds(r * 64, 64)] = jnp.zeros((64, 128), F32)
                return c

            jax.lax.fori_loop(0, recv_ref.shape[0] // 64, zero_recv, 0)
            barrier = pltpu.get_barrier_semaphore()  # peers push only into zeroed slots
            for i in range(nd):
                pl.semaphore_signal(
                    barrier,
                    inc=1,
                    device_id=(jnp.int32(i),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(barrier, nd)
            xc.wait()
            wc.wait()

            def widen(r, c):
                xq = pltpu.bitcast(xb[pl.ds(r * 8, 8)], FP8)
                x32[pl.ds(r * 32, 32)] = xq.astype(F32)
                return c

            jax.lax.fori_loop(0, xb.shape[0] // 8, widen, 0)

    live = meta_ref(LIVE)

    @pl.when(j + NSLOT - 1 < live)
    def _():
        for c in copies(j + NSLOT - 1):
            c.start()

    e = meta_ref(LIST + j)
    s = j % NSLOT
    n = meta_ref(e)
    off = meta_ref(e_loc + e)
    rid = jax.lax.broadcasted_iota(jnp.int32, (tm, 1), 0)

    def tile(i, carry):
        wcol = jnp.zeros((tm, 1), F32)
        scol = jnp.zeros((tm, 1), F32)
        for r in range(tm):  # pad rows repeat the last live row; they are never added
            p = key_ref(off + jnp.minimum(i * tm + r, n - 1)) & mask
            xt_scr[pl.ds(r, 1)] = x32[pl.ds(p // topk, 1)]
            row, lane = p // (PACK * topk), p % (PACK * topk)  # the pick's word
            tw = wd[row, PACK * topk + lane]
            xs = wd[row, 2 * PACK * topk + lane // topk]
            wcol = jnp.where(rid == r, jax.lax.bitcast_convert_type(tw, F32), wcol)
            scol = jnp.where(rid == r, jax.lax.bitcast_convert_type(xs, F32), scol)
        xq = xt_scr[...].astype(FP8)  # fp8 values: exact through f32
        acc2, mid_scale = expert_ffn_fp8(xq, scol, w13_v[s], lambda: w2_v[s], w13s_v[s])
        yq, ys = wire_row_and_scale(acc2, mid_scale, w2s=w2s_v[s])
        y = yq.astype(F32) * (ys * wcol)
        for m in range(RW):  # row r -> y_scr rows r * RW .. r * RW + RW - 1
            y_scr[pl.ds(m, tm, stride=RW)] = y[:, m * 128 : (m + 1) * 128]

        def add(r, c):
            kv = key_ref(off + i * tm + r)
            t = (kv & mask) // topk
            acc_ref[pl.ds(t * RW, RW)] = (
                acc_ref[pl.ds(t * RW, RW)] + y_scr[pl.ds(r * RW, RW)]
            )
            o = t // tl

            @pl.when(((kv & LAST) != 0) & (o != me))
            def _():
                push(t, o).start()
                nsend[0] = nsend[0] + 1

            return c

        jax.lax.fori_loop(0, jnp.minimum(n - i * tm, tm), add, 0)
        return carry

    @pl.when(j < live)
    def _():
        for c in copies(j):
            c.wait()
        tile(0, 0)  # straight-line: inside a loop the expert does not overlap the DMA

        @pl.when(n > tm)
        def _():
            jax.lax.fori_loop(1, (n + tm - 1) // tm, tile, 0)

    @pl.when(j == e_loc - 1)
    def _():
        blk = tl * RW

        def own(r, c):  # blk = TOK_PAD * RW * n: whole 32-row chunks
            rows = pl.ds(pl.multiple_of(me * blk + r * 32, 32), 32)
            recv_ref[rows] = acc_ref[rows]
            return c

        jax.lax.fori_loop(0, blk // 32, own, 0)
        done = push(jnp.int32(0), me)

        def wait_send(i, c):
            done.wait_send()
            return c

        jax.lax.fori_loop(0, nsend[0], wait_send, 0)

        def wait_recv(i, c):
            done.wait_recv()
            return c

        jax.lax.fori_loop(0, meta_ref(META + 1), wait_recv, 0)

        def combine(r, c):
            rows = pl.ds(pl.multiple_of(r * 32, 32), 32)
            sm = recv_ref[rows]
            for d in range(1, nd):
                sm = sm + recv_ref[pl.ds(pl.multiple_of(d * blk + r * 32, 32), 32)]
            recv_ref[rows] = sm
            return c

        jax.lax.fori_loop(0, blk // 32, combine, 0)
        # + the shared expert y [Tl, H] times sigmoid(m_in . sgate[layer])
        pltpu.make_async_copy(sg_hbm.at[layer], sg_v, sems.at[4, 2]).wait()
        g = m_ref[...].astype(F32) * sg_v[...].astype(F32)
        gate = jax.nn.sigmoid(jnp.sum(g, axis=-1, keepdims=True))
        n = o_ref.shape[0]
        for m in range(RW):
            sl = slice(m * 128, (m + 1) * 128)
            rows = recv_ref[pl.ds(m, n, stride=RW)].astype(BF16).astype(F32)
            o_ref[:, sl] = (rows + y_ref[:, sl] * gate).astype(BF16)


def expert_pass(
    route: jax.Array,
    fused: bool,
    li: int | jax.Array,
    dev: jax.Array,
    w: dict[str, jax.Array],
    e_loc: int,
    nd: int,
    topk: int,
    m_in: jax.Array,
    y: jax.Array,
) -> jax.Array:
    """MoE output of this device's tokens m_in bf16 [Tl, H]: every device's experts
    weighted and summed (f32), plus the shared expert's y f32 [Tl, H] gated by
    sigmoid(m_in . sgate). route: fused, m_in's f32 router logits [Tl, E] (rows all
    -inf: padding tokens; the kernel routes and gathers), else the all-gathered
    route_payload int32 [T / PACK, H + 128]; li: the layer; dev int32 []: this
    device's index; w: layer-stacked moe weights (scales [L, slots, N], sgate [L, 1,
    H])."""
    if fused:
        t = padded_tokens(route.shape[0]) * nd
        if route.shape[0] != m_in.shape[0] or route.dtype != F32:
            raise ValueError(f"expert_pass: logits {route.shape} for rows {m_in.shape}")
    else:
        t = route.shape[0] * PACK
    if t % (8 * nd) or 2 * PACK * topk + PACK > 128:
        raise ValueError(f"expert_pass: {t} tokens, top-{topk} on {nd} devices")
    if t * topk > LAST:
        raise ValueError(f"{t} tokens x {topk} picks do not fit {PICK_BITS} key bits")
    anyb = pl.BlockSpec(memory_space=pl.ANY)

    def ring(a: jax.Array) -> pltpu.VMEM:
        return pltpu.VMEM((NSLOT,) + a.shape[2:], a.dtype)

    def scale_ring(a: jax.Array) -> pltpu.VMEM:
        return pltpu.VMEM((NSLOT, 1) + a.shape[2:], a.dtype)

    prow = t // PACK
    if prow * topk * PACK > LAST or 3 * PACK * topk > 128 or 2 * e_loc > META:
        raise ValueError(f"{prow} payload rows x top-{topk} do not fit the expert plan")
    if LIST + e_loc > 2 * META or (t // nd) % 8:
        raise ValueError(f"{e_loc} local experts / {t // nd} rows do not fit the plan")
    _, fold = _fold3_rows(prow)

    def full(a: jax.Array) -> pl.BlockSpec:
        return pl.BlockSpec(a.shape, lambda e, *_: (0, 0))

    rows = full(m_in)
    if m_in.shape[0] > t // nd or y.shape != m_in.shape:
        raise ValueError(f"expert_pass: rows {m_in.shape} / {y.shape} for {t // nd}")

    return pl.pallas_call(
        functools.partial(
            _expert_kernel,
            e_loc=e_loc,
            topk=topk,
            tm=TM,
            nd=nd,
            tl=t // nd,
            n_tok=m_in.shape[0],
            fused=fused,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(e_loc,),
            in_specs=[full(route) if fused else anyb] + [anyb] * 4 + [rows, rows, anyb],
            out_specs=rows,
            scratch_shapes=[
                pltpu.VMEM((t * RW, 128), F32),
                pltpu.VMEM((t * RW, 128), F32),
                pltpu.VMEM((t // PACK, C.H), jnp.int32),
                pltpu.VMEM((t, C.H), F32),
                ring(w["w13"]),
                scale_ring(w["w13_s"]),
                ring(w["w2"]),
                scale_ring(w["w2_s"]),
                pltpu.SemaphoreType.DMA((5, NSLOT)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.VMEM((TM, C.H), F32),
                pltpu.VMEM((TM * RW, 128), F32),
                pltpu.SMEM((t // PACK, 128), jnp.int32),
                pltpu.VMEM((1, C.H), w["sgate"].dtype),
                pltpu.VMEM((prow, 128), jnp.int32),
                pltpu.VMEM((fold, 128), jnp.int32),
                pltpu.VMEM((1, 2 * META), jnp.int32),
                pltpu.SMEM((fold, 128), jnp.int32),
                pltpu.SMEM((1, 2 * META), jnp.int32),
                pltpu.SemaphoreType.DMA((3,)),
            ]
            + (
                [
                    pltpu.VMEM((t // nd // PACK, C.H + 128), jnp.int32),
                    pltpu.VMEM((t // nd, 128), F32),
                    pltpu.SemaphoreType.DMA((4, 2)),
                    pltpu.VMEM((t // nd, C.H), BF16),
                    pltpu.VMEM((-(-route.shape[1] // 128), t // nd, 128), F32),
                ]
                if fused
                else []
            ),
        ),
        out_shape=jax.ShapeDtypeStruct(m_in.shape, BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT,
            disable_bounds_checks=True,
            collective_id=COLLECTIVE_ID,
        ),
        name="moe_decode_experts",
    )(
        jnp.asarray(li, jnp.int32).reshape(1),  # [1] operands: no stack op
        dev.reshape(1),
        route,
        w["w13"],
        w["w13_s"],
        w["w2"],
        w["w2_s"],
        m_in,
        y,
        w["sgate"],
    )


def _route_kernel(x_ref, p_ref, o_ref, s_scr, *, k: int, n_tok: int) -> None:
    """p_ref: router logits (softmaxed here) of x's rows as [E / 128, rows, 128]
    lane slabs. One row per PACK tokens:
    x's fp8 bytes (the expert kernel's rowquant), then the words of token PACK * i +
    q: indices in lanes q * k + j, top-k values over their sum (f32 bits) in (PACK +
    q) * k + j, row scale bits in 2 * PACK * k + q. Top-k as lax.top_k: descending,
    ties to the lower index. Pad tokens (n_tok and up, or logits all -inf) pick
    expert E, which no device owns."""
    h = x_ref.shape[1]
    rows = o_ref.shape[0]
    xq, xs = rowquant_fp8(x_ref[...])
    s_scr[...] = jnp.broadcast_to(xs, s_scr.shape)  # strided loads need 128 lanes
    o_ref[:, :h] = pltpu.bitcast(xq, jnp.int32)
    o_ref[:, h:] = jnp.zeros((rows, o_ref.shape[1] - h), jnp.int32)
    for q in range(PACK):
        r = jnp.concatenate(  # logits of tokens PACK * i + q; -inf rows: padding
            [p_ref[c, pl.ds(q, rows, stride=PACK)] for c in range(p_ref.shape[0])], 1
        )
        mx = jnp.max(r, axis=-1, keepdims=True)
        ex = jnp.exp(r - mx)
        p = jnp.where(mx == -jnp.inf, -1.0, ex / jnp.sum(ex, axis=-1, keepdims=True))
        lane = jax.lax.broadcasted_iota(jnp.int32, p.shape, 1)
        pad = PACK * jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0) + q >= n_tok
        vals = []
        for j in range(k):
            m = jnp.max(p, axis=-1, keepdims=True)
            if j == 0:
                pad = pad | (m < 0)
            i = jnp.min(jnp.where(p == m, lane, p.shape[1]), axis=-1, keepdims=True)
            c = h + q * k + j
            o_ref[:, c : c + 1] = jnp.where(pad, p.shape[1], i)
            vals.append(m)
            p = jnp.where(lane == i, -1.0, p)  # probabilities are >= 0
        tot = functools.reduce(jnp.add, vals)
        for j, m in enumerate(vals):
            c = h + (PACK + q) * k + j
            o_ref[:, c : c + 1] = pltpu.bitcast(m / tot, jnp.int32)
        c = h + 2 * PACK * k + q
        s = s_scr[pl.ds(q, rows, stride=PACK), :]
        o_ref[:, c : c + 1] = pltpu.bitcast(s[:, :1], jnp.int32)


def route_payload(x: jax.Array, p: jax.Array, k: int) -> jax.Array:
    """int32 [T / PACK, H + 128], T = x's rows padded to TOK_PAD: bf16 tokens x [n, H]
    quantized to fp8 and their lax.top_k(softmax(p), k) picks over f32 router logits p
    (rows all -inf: padding tokens, no picks), one all-gather payload."""
    n, h = x.shape
    if x.dtype != BF16 or p.dtype != F32:
        raise ValueError(f"route_payload takes bf16 x, f32 p; got {x.dtype}, {p.dtype}")
    if 2 * PACK * k + PACK > 128:
        raise ValueError(f"top-{k} does not fit the payload layout")
    t = padded_tokens(n)
    x = jnp.pad(x, ((0, t - n), (0, 0)))
    p = jnp.pad(p, ((0, t - n), (0, 0)))
    lanes = -(-p.shape[1] // 128) * 128  # 128-lane slabs, as _route_kernel reads
    p = jnp.pad(p, ((0, 0), (0, lanes - p.shape[1])), constant_values=-jnp.inf)
    p = p.reshape(t, -1, 128).swapaxes(0, 1)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_route_kernel, k=k, n_tok=n),
        in_specs=[vmem, vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((t // PACK, h + 128), jnp.int32),
        scratch_shapes=[pltpu.VMEM((t, 128), F32)],
        name="moe_decode_route",
    )(x, p)


def padded_tokens(n: int) -> int:
    """Per-device token rows of the MoE layouts: n rounded up to TOK_PAD and, up to
    FUSE_MAX_ROWS, to TOK_PAD times a power of two: the fused gather's slices at
    me * (rows / PACK) must not straddle an 8-row tile (24 rows: 6 did)."""
    t = -(-n // TOK_PAD) * TOK_PAD
    if t > FUSE_MAX_ROWS:
        return t
    return TOK_PAD * (1 << (t // TOK_PAD - 1).bit_length())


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


def _fold3_rows(rows: int) -> tuple[int, int]:
    """Rows per third (a multiple of 8) and the folded row count (a power of 2)."""
    n = -(-rows // 24) * 8
    return n, max(8, 1 << (n - 1).bit_length())


def _fold3(x: jax.Array, width: int, out_rows: int, fill: int) -> jax.Array:
    """Lanes [0, width) of three row thirds side by side, so the sort runs on 3x fewer
    rows; the rest is fill."""
    rows = x.shape[0]
    n, _ = _fold3_rows(rows)
    x = _pad_rows(x, 3 * n, fill)
    c = jax.lax.broadcasted_iota(jnp.int32, (n, 128), 1)
    y = jnp.where(c < width, x[:n], fill)
    y = jnp.where((c >= width) & (c < 2 * width), pltpu.roll(x[n : 2 * n], width, 1), y)
    y = jnp.where(
        (c >= 2 * width) & (c < 3 * width), pltpu.roll(x[2 * n :], 2 * width, 1), y
    )
    return _pad_rows(y, out_rows, fill)


def _pad_rows(x: jax.Array, rows: int, fill: int) -> jax.Array:
    if rows == x.shape[0]:  # Mosaic rejects zero-row arrays
        return x
    return jnp.concatenate([x, jnp.full((rows - x.shape[0], 128), fill, x.dtype)])


def _plan_kernel(
    li_ref, d_ref, w_ref, key_ref, meta_ref, *, k: int, e_loc: int, tl: int
) -> None:
    """li, d: [1] layer, device; w: gathered payload words. key: picks sorted by local
    expert (others after), low bits the flat pick index, LAST on a token's last local
    pick; meta: counts, offsets, then at META: layer, rows this device receives, device,
    LIVE, LIST."""
    me = d_ref[0]
    w = w_ref[...]
    r = jax.lax.broadcasted_iota(jnp.int32, w.shape, 0)
    c = jax.lax.broadcasted_iota(jnp.int32, w.shape, 1)
    pick = c < PACK * k
    le = w - me * e_loc
    local = pick & (le >= 0) & (le < e_loc)
    le = jnp.where(local, le, e_loc)
    lm = jnp.where(local, le, -1)
    gmax = jnp.zeros_like(w)
    for q in range(PACK):  # per token: its highest local expert
        g = (c >= q * k) & (c < (q + 1) * k)
        gmax = jnp.where(g, jnp.max(jnp.where(g, lm, -1), axis=1, keepdims=True), gmax)
    flat = r * (PACK * k) + c  # token PACK * r + c // k, pick c % k
    last = jnp.where(local & (lm == gmax), LAST, 0)
    big = jnp.iinfo(jnp.int32).max
    keys = jnp.where(pick, (le << PICK_BITS) | last | flat, big)
    key_ref[...] = _bitonic(_fold3(keys, PACK * k, key_ref.shape[0], big))
    # rows to receive: (token of mine, other device it picks first in its picks)
    # (my rows are tl / PACK payload rows, not sublane aligned: mask, don't slice)
    mine = r // (tl // PACK) == me
    dev = w // e_loc
    dup = jnp.zeros(w.shape, jnp.bool_)
    for sh in range(1, k):
        dup = dup | ((pltpu.roll(dev, sh, 1) == dev) & (c % k >= sh))
    first = mine & pick & jnp.logical_not(dup) & (dev != me) & (dev < C.NDEV)
    nrecv = jnp.sum(first.astype(jnp.int32))
    # counts: per-expert sublane sums, then one lane reduction over [e_loc, 128]
    part = jnp.concatenate(
        [
            jnp.sum((le == e).astype(jnp.int32), axis=0, keepdims=True)
            for e in range(e_loc)
        ]
    )
    cnt = jnp.broadcast_to(jnp.sum(part, axis=1, keepdims=True), (e_loc, 128))
    ei = jax.lax.broadcasted_iota(jnp.int32, cnt.shape, 0)
    li = jax.lax.broadcasted_iota(jnp.int32, cnt.shape, 1)
    counts = jnp.sum(jnp.where(ei == li, cnt, 0), axis=0, keepdims=True)
    offs = jnp.sum(jnp.where(ei < li - e_loc, cnt, 0), axis=0, keepdims=True)
    lane = li[:1]
    row0 = jnp.where(lane < e_loc, counts, jnp.where(lane < 2 * e_loc, offs, 0))
    # picked expert e goes to list slot (picked experts below e)
    hit = cnt > 0
    nhit = jnp.where((lane < e_loc) & (counts > 0), 1, 0)
    slot = jnp.sum(jnp.where(li < ei, nhit, 0), axis=1, keepdims=True)
    elist = jnp.sum(
        jnp.where(hit & (slot == li - (LIST - META)), ei, 0), axis=0, keepdims=True
    )
    live = jnp.sum(nhit, axis=1, keepdims=True)
    row1 = jnp.where(lane == 0, li_ref[0], jnp.where(lane == 1, nrecv, me))
    row1 = jnp.where(lane < 3, row1, jnp.where(lane == LIVE - META, live, elist))
    meta = jnp.concatenate([row0, row1], axis=1)
    meta_ref[...] = meta


def moe_decode(
    m_in: jax.Array,
    w: dict[str, jax.Array],
    li: int | jax.Array,
    dev: jax.Array,
    live: jax.Array,
) -> jax.Array:
    """m_in [Tl, H] bf16 this device's tokens; w layer-stacked (sgate as [L, 1, H],
    expert scales [L, slots, N]); dev int32 [] this device's index along AX;
    live bool [Tl]: padding tokens (False) pick no expert, their routed part is 0.
    Returns bf16 [Tl, H]: routed + shared."""
    nd = jax.lax.axis_size(AX)
    e_loc = w["router"].shape[-1] // nd
    # router and shared gate-up in one weight stream (an N=1 sgate does not lower there)
    r, sgu = stream_mm(m_in, (w["router"], w["sw13"]), li, F32)
    r = r.astype(BF16).astype(F32)
    r = jnp.where(live[:, None], r, -jnp.inf)
    fused = padded_tokens(m_in.shape[0]) <= FUSE_MAX_ROWS
    if fused:
        route = r
    else:  # many rows: the SparseCore all-gather beats in-kernel remote DMA
        route = jax.lax.all_gather(route_payload(m_in, r, C.TOPK), AX, tiled=True)
    sh = bf16(jax.nn.silu(sgu[:, : C.SHARED_FF]) * sgu[:, C.SHARED_FF :])
    (y,) = stream_mm(sh, (w["sw2"],), li, F32)
    return expert_pass(route, fused, li, dev, w, e_loc, nd, C.TOPK, m_in, y)
