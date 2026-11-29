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

The owners' tokens are all-gathered (a few hundred bf16 rows) and every device routes
all of them (the router is replicated). One kernel per layer runs this device's experts:
at its first step it lists each local expert's tokens from the picks (scalar code,
SMEM); each step streams one expert's fp8 weights, gathers its rows from the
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

TM = 16  # rows per expert tile
_VMEM_LIMIT = 60 * 2**20


def _expert_kernel(
    meta_ref,
    ti_ref,
    tw_ref,
    x_ref,
    w13_ref,
    w13s_ref,
    w2_ref,
    w2s_ref,
    acc_ref,
    xt_scr,
    y_scr,
    fill_sm,
    tok_sm,
    wt_sm,
    *,
    e_loc: int,
    topk: int,
) -> None:
    """Grid step e: local expert e. meta: [layer, device, counts (e_loc), offsets
    (e_loc)]; ti / tw: every token's picks and router weights, flat [T * topk]; x f32
    [T, H]: every token's bf16 input. Step 0 lists each expert's tokens and weights
    (tok_sm / wt_sm)."""
    e = pl.program_id(0)
    npick = ti_ref.shape[0]
    first = meta_ref[1] * e_loc

    @pl.when(e == 0)
    def _():
        acc_ref[...] = jnp.zeros(acc_ref.shape, F32)
        for i in range(e_loc):
            fill_sm[i] = meta_ref[2 + e_loc + i]

        def fill(p, c):  # branchless: other devices' picks write the spare last slot
            le = ti_ref[p] - first
            ok = jnp.logical_and(le >= 0, le < e_loc)
            lc = jnp.clip(le, 0, e_loc - 1)
            pos = jnp.where(ok, fill_sm[lc], npick)
            tok_sm[pos] = p // topk
            wt_sm[pos] = tw_ref[p]
            fill_sm[lc] = fill_sm[lc] + ok.astype(jnp.int32)
            return c

        jax.lax.fori_loop(0, npick, fill, 0, unroll=8)

    n = meta_ref[2 + e]
    off = meta_ref[2 + e_loc + e]
    rid = jax.lax.broadcasted_iota(jnp.int32, (TM, 1), 0)

    def tile(i, carry):
        wcol = jnp.zeros((TM, 1), F32)
        for r in range(TM):  # pad rows repeat the last live row; they are never added
            j = off + jnp.minimum(i * TM + r, n - 1)
            xt_scr[pl.ds(r, 1)] = x_ref[pl.ds(tok_sm[j], 1)]
            wcol = jnp.where(rid == r, wt_sm[j], wcol)
        xq, xs = rowquant_fp8(xt_scr[...].astype(BF16))
        acc2, mid_scale = expert_ffn_fp8(
            xq, xs, w13_ref[...], lambda: w2_ref[...], w13s_ref[...]
        )
        yq, ys = wire_row_and_scale(acc2, mid_scale, w2s=w2s_ref[...])
        y_scr[...] = yq.astype(F32) * (ys * wcol)

        def add(r, c):
            t = tok_sm[off + i * TM + r]
            acc_ref[pl.ds(t, 1)] = acc_ref[pl.ds(t, 1)] + y_scr[pl.ds(r, 1)]
            return c

        jax.lax.fori_loop(0, jnp.minimum(n - i * TM, TM), add, 0)
        return carry

    jax.lax.fori_loop(0, (n + TM - 1) // TM, tile, 0)


def expert_pass(
    meta: jax.Array,
    ti: jax.Array,
    tw: jax.Array,
    x: jax.Array,
    w: dict[str, jax.Array],
    e_loc: int,
) -> jax.Array:
    """Weighted outputs of this device's experts per token, f32 [T, H] (local partial
    sums). meta int32 [layer, device, counts, offsets]; ti int32 / tw f32 [T, topk]
    every token's picks; x f32 [T, H] (bf16 values); w: layer-stacked moe weights
    (scales as [L, slots, 1, N])."""
    t, topk = ti.shape

    def full(*sh: int) -> pl.BlockSpec:
        return pl.BlockSpec(
            sh, lambda e, *_: (0,) * len(sh), pipeline_mode=pl.Buffered(1)
        )

    def wspec(a: jax.Array) -> pl.BlockSpec:
        return pl.BlockSpec(
            (None, None) + a.shape[2:], lambda e, m, *_: (m[0], e, 0, 0)
        )

    return pl.pallas_call(
        functools.partial(_expert_kernel, e_loc=e_loc, topk=topk),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(e_loc,),
            in_specs=[
                full(t, C.H),
                wspec(w["w13"]),
                wspec(w["w13_s"]),
                wspec(w["w2"]),
                wspec(w["w2_s"]),
            ],
            out_specs=pl.BlockSpec((t, C.H), lambda e, *_: (0, 0)),
            scratch_shapes=[
                pltpu.VMEM((TM, C.H), F32),
                pltpu.VMEM((TM, C.H), F32),
                pltpu.SMEM((e_loc,), jnp.int32),
                pltpu.SMEM((t * topk + 1,), jnp.int32),
                pltpu.SMEM((t * topk + 1,), F32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((t, C.H), F32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT,
            disable_bounds_checks=True,
        ),
        name="moe_decode_experts",
    )(meta, ti.reshape(-1), tw.reshape(-1), x, w["w13"], w["w13_s"], w["w2"], w["w2_s"])


def moe_decode(
    m_in: jax.Array, w: dict[str, jax.Array], li: int | jax.Array
) -> jax.Array:
    """m_in [Tl, H] bf16 this device's tokens; w layer-stacked (sgate as [L, 1, H],
    expert scales as [L, slots, 1, N]). Returns bf16 [Tl, H]: routed + shared."""
    nd = jax.lax.axis_size(AX)
    e_loc = w["router"].shape[-1] // nd
    x = jax.lax.all_gather(m_in, AX, tiled=True)
    r = wmm(x, w["router"], li, BF16).astype(F32)
    tw, ti = jax.lax.top_k(jax.nn.softmax(r, -1), C.TOPK)
    tw = tw / jnp.sum(tw, -1, keepdims=True)
    d = jax.lax.axis_index(AX).astype(jnp.int32)
    le = ti - d * e_loc
    hit = (le[:, :, None] == jnp.arange(e_loc, dtype=jnp.int32)).astype(jnp.int32)
    counts = jnp.sum(hit, (0, 1))
    meta = jnp.concatenate(
        [
            jnp.stack([jnp.asarray(li, jnp.int32), d]),
            counts,
            jnp.cumsum(counts) - counts,
        ]
    )
    part = expert_pass(meta, ti.astype(jnp.int32), tw, x.astype(F32), w, e_loc)
    routed = bf16(jax.lax.psum_scatter(part, AX, scatter_dimension=0, tiled=True))
    sgu = wmm(m_in, w["sw13"], li, F32)
    sh = bf16(jax.nn.silu(sgu[:, : C.SHARED_FF]) * sgu[:, C.SHARED_FF :])
    gate = jax.nn.sigmoid(wmv(m_in, w["sgate"], li))[:, None]
    return bf16(routed.astype(F32) + wmm(sh, w["sw2"], li, F32) * gate)
