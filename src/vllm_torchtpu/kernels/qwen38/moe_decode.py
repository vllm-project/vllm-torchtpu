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

Each device routes its own tokens and all-gathers them with their picks in one transfer.
A stable sort of the picks by local expert gives every local expert its tokens in token
order. One kernel per layer streams this device's expert weights through a VMEM ring
(NSLOT - 1 experts in flight); each step gathers its expert's rows from the
VMEM-resident tokens, quantizes them per row, runs the expert and adds the weighted rows
into a per-token f32 accumulator. The partial sums are reduce-scattered to the owners.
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
from vllm_torchtpu.kernels.qwen38.config import BF16, F32
from vllm_torchtpu.kernels.qwen38.layout import AX
from vllm_torchtpu.kernels.qwen38.numerics import bf16
from vllm_torchtpu.kernels.qwen38.stacked_mm import wmm, wmv

NSLOT = (
    3  # weight ring slots: the blockspec double buffer does not overlap DMA with MXU
)
TM = 16  # rows per expert tile (32 measured slower at B=128 too)
PICK_BITS = 13  # sort key = local expert << PICK_BITS | flat pick index
_VMEM_LIMIT = 60 * 2**20


def _expert_kernel(
    meta_ref,
    key_ref,
    tw_ref,
    x_hbm,
    w13_hbm,
    w13s_hbm,
    w2_hbm,
    w2s_hbm,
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
    flat [T * topk]; x_hbm: the gathered tokens [T, H] bf16."""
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
        xc = pltpu.make_async_copy(x_hbm, xb, sems.at[4, 0])
        xc.start()
        for i in range(min(NSLOT - 1, e_loc)):
            for c in copies(i):
                c.start()
        acc_ref[...] = jnp.zeros(acc_ref.shape, F32)
        xc.wait()

        def widen(r, c):
            x32[pl.ds(r * 16, 16)] = xb[pl.ds(r * 16, 16)].astype(F32)
            return c

        jax.lax.fori_loop(0, xb.shape[0] // 16, widen, 0)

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
        for r in range(tm):  # pad rows repeat the last live row; they are never added
            p = key_ref[off + jnp.minimum(i * tm + r, n - 1)] & mask
            xt_scr[pl.ds(r, 1)] = x32[pl.ds(p // topk, 1)]
            wcol = jnp.where(rid == r, tw_ref[p], wcol)
        xq, xs = rowquant_fp8(xt_scr[...].astype(BF16))
        acc2, mid_scale = expert_ffn_fp8(xq, xs, w13_v[s], lambda: w2_v[s], w13s_v[s])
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


def expert_pass(
    meta: jax.Array,
    key: jax.Array,
    tw: jax.Array,
    x: jax.Array,
    w: dict[str, jax.Array],
    e_loc: int,
) -> jax.Array:
    """Weighted outputs of this device's experts per token, f32 [T, H] (local partial
    sums). meta int32 [layer, counts, offsets]; key int32 [T * topk] sorted picks; tw
    f32 [T, topk] router weights; x [T, H] bf16 gathered tokens; w: layer-stacked moe
    weights (scales as [L, slots, 1, N])."""
    t, topk = tw.shape
    if t * topk > 1 << PICK_BITS:
        raise ValueError(f"{t} tokens x {topk} picks do not fit {PICK_BITS} key bits")
    anyb = pl.BlockSpec(memory_space=pl.ANY)

    def ring(a: jax.Array) -> pltpu.VMEM:
        return pltpu.VMEM((NSLOT,) + a.shape[2:], a.dtype)

    return pl.pallas_call(
        functools.partial(_expert_kernel, e_loc=e_loc, topk=topk, tm=TM),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(e_loc,),
            in_specs=[anyb] * 5,
            out_specs=pl.BlockSpec((t, C.H), lambda e, *_: (0, 0)),
            scratch_shapes=[
                pltpu.VMEM((t, C.H), BF16),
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
        out_shape=jax.ShapeDtypeStruct((t, C.H), F32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT,
            disable_bounds_checks=True,
        ),
        name="moe_decode_experts",
    )(meta, key, tw.reshape(-1), x, w["w13"], w["w13_s"], w["w2"], w["w2_s"])


def _topk_kernel(p_ref, o_ref) -> None:
    """Rows' top-k of p (descending, ties to the lower index, as lax.top_k) as words
    [indices | value bits]."""
    k = o_ref.shape[1] // 2
    p = p_ref[...]
    lane = jax.lax.broadcasted_iota(jnp.int32, p.shape, 1)
    for j in range(k):
        m = jnp.max(p, axis=-1, keepdims=True)
        i = jnp.min(jnp.where(p == m, lane, p.shape[1]), axis=-1, keepdims=True)
        o_ref[:, j : j + 1] = i
        o_ref[:, k + j : k + j + 1] = pltpu.bitcast(m, jnp.int32)
        p = jnp.where(lane == i, -1.0, p)  # probabilities are >= 0


def topk_words(p: jax.Array, k: int) -> jax.Array:
    """int32 [T, 2k]: lax.top_k(p, k) indices, then the values' f32 bits."""
    if p.dtype != F32:
        raise ValueError(f"topk_words takes f32 probabilities, got {p.dtype}")
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        _topk_kernel,
        in_specs=[vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((p.shape[0], 2 * k), jnp.int32),
        name="moe_decode_topk",
    )(p)


def moe_decode(
    m_in: jax.Array, w: dict[str, jax.Array], li: int | jax.Array
) -> jax.Array:
    """m_in [Tl, H] bf16 this device's tokens; w layer-stacked (sgate as [L, 1, H],
    expert scales as [L, slots, 1, N]). Returns bf16 [Tl, H]: routed + shared."""
    nd = jax.lax.axis_size(AX)
    e_loc = w["router"].shape[-1] // nd
    x = jax.lax.all_gather(m_in, AX, tiled=True)
    r = wmm(m_in, w["router"], li, BF16).astype(F32)
    words = topk_words(jax.nn.softmax(r, -1), C.TOPK)
    d = jax.lax.axis_index(AX).astype(jnp.int32)
    words = jax.lax.all_gather(words, AX, tiled=True)
    ti, tw = words[:, : C.TOPK], jax.lax.bitcast_convert_type(words[:, C.TOPK :], F32)
    tw = tw / jnp.sum(tw, -1, keepdims=True)  # on [T, TOPK], as the reference rounds it
    le = ti - d * e_loc
    local = jnp.logical_and(le >= 0, le < e_loc)
    flat = jax.lax.iota(jnp.int32, ti.size)
    keys = (jnp.where(local, le, e_loc).reshape(-1) << PICK_BITS) | flat
    key = jax.lax.sort(keys, is_stable=False)  # keys are distinct
    hit = (le[:, :, None] == jnp.arange(e_loc, dtype=jnp.int32)).astype(jnp.int32)
    counts = jnp.sum(hit, (0, 1))
    meta = jnp.concatenate(
        [jnp.asarray(li, jnp.int32)[None], counts, jnp.cumsum(counts) - counts]
    )
    part = expert_pass(meta, key, tw, x, w, e_loc)
    routed = bf16(jax.lax.psum_scatter(part, AX, scatter_dimension=0, tiled=True))
    sgu = wmm(m_in, w["sw13"], li, F32)
    sh = bf16(jax.nn.silu(sgu[:, : C.SHARED_FF]) * sgu[:, C.SHARED_FF :])
    gate = jax.nn.sigmoid(wmv(m_in, w["sgate"], li))[:, None]
    return bf16(routed.astype(F32) + wmm(sh, w["sw2"], li, F32) * gate)
