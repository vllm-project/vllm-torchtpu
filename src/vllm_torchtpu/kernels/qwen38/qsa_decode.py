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
"""Decode QSA (inside the shard_map): each device its own sequences' VERIFY tokens, all
heads, against their owner-local slot caches.

Selection: the prefill's StreamIndex scoring + SparseCore top-k, one mixed-pass query
block per sequence (its indexer keys streamed once). Attention: a Pallas kernel per
token row that DMAs its selected groups (4 tokens = 4 KB of K0 V0 K1 V1 rows) chunk by
chunk, NBUF in flight, with an online softmax per kv head.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38 import decode_layout as D
from vllm_torchtpu.kernels.qwen38 import layout
from vllm_torchtpu.kernels.qwen38.baseline_kernels.indexer_components import (
    qsa_indexing,
)
from vllm_torchtpu.kernels.qwen38.baseline_kernels.rpa_utils import (
    convert_to_target_bitwidth,
)
from vllm_torchtpu.kernels.qwen38.baseline_kernels.streamindex_topk import (
    streamindex_topk as sit,
)
from vllm_torchtpu.kernels.qwen38.baseline_kernels.streamindex_topk import topk_backend
from vllm_torchtpu.kernels.qwen38.config import BF16, F32, FP8
from vllm_torchtpu.kernels.qwen38.decode_layout import VERIFY, Geom
from vllm_torchtpu.kernels.qwen38.layout import SP_PAGE
from vllm_torchtpu.kernels.qwen38.numerics import bf16, gemma_rms, rope, to_fp8
from vllm_torchtpu.kernels.qwen38.stacked_mm import wmm

GCH = 32  # selected groups per KV chunk (128 tokens)
NCH = 18  # chunks per row: 512 selected + the open group, padded to a multiple of NBUF
NBUF = 6  # KV chunk buffers
_SC = (
    topk_backend.SparseCoreTopK()
)  # floors, bounded copy and prefilter need prefill-shaped calls


def open_group_key(
    k_raw: jax.Array,
    kr: jax.Array,
    ctx: jax.Array,
    n_acc: jax.Array,
    norm_w: jax.Array,
) -> jax.Array:
    """Compressed key of group ctx // 4 (it completes inside this step): k_raw [Bl,
    VERIFY, DIDX] this step's raw keys, kr [Bl, KR_HIST + VERIFY, DIDX] the raw-key
    history. Returns [Bl, DIDX]."""
    span = jnp.concatenate([D.committed(kr, n_acc, D.KR_HIST), k_raw], 1)
    g0 = ctx // C.COMPRESS
    first = C.COMPRESS * g0 - ctx + D.KR_HIST
    members = span[:, : C.COMPRESS]
    for f in range(1, D.KR_HIST + 1):
        members = jnp.where(
            (first == f)[:, None, None], span[:, f : f + C.COMPRESS], members
        )
    pooled = bf16(jnp.mean(members.astype(F32), 1))
    return bf16(rope(bf16(gemma_rms(pooled, norm_w)), C.COMPRESS * g0))


def select(
    qi: jax.Array, kc: jax.Array, geom: Geom, li: int | jax.Array, ctx: jax.Array
) -> jax.Array:
    """Top-512 group ids [Bl * VERIFY, 512] (-1 unfilled, any order) of every verify
    token over its sequence's indexer keys (flat_pages kc, this step's open-group key
    already written)."""
    bl = ctx.shape[0]
    rows = qi.shape[0]
    slot = jnp.arange(bl, dtype=jnp.int32)
    pages = (
        geom.kc_base(li, slot)[:, None] + jnp.arange(geom.kpps, dtype=jnp.int32)[None]
    ).reshape(-1)
    return sit.streamindex_topk(
        qi,
        jnp.ones((rows, C.NIDX), F32),
        kc,
        ctx + VERIFY,
        pages,
        VERIFY * jnp.arange(bl + 1, dtype=jnp.int32),
        jnp.array([0, 0, bl], jnp.int32),
        k=C.TOPK_BLOCKS,
        compression_ratio=C.COMPRESS,
        num_kv_pages_per_block=(8, 32, 32),
        num_queries_per_block=(1, 8, 8),
        decode_req_batch_size=8,
        components=qsa_indexing(C.COMPRESS - 1, relu_sum=True),
        topk_backend=_SC,
        decode_passes=False,
        skip_empty_seqs=True,
        rowlen_onehot=True,
        hoist_step_metadata=True,
    )


def chunk_lists(
    sel: jax.Array, pos: jax.Array, base: jax.Array, n_rows: int
) -> tuple[jax.Array, jax.Array]:
    """Per token row: the first cache row (flat over pages, base the row's slot page) of
    each group [rows, NCH * GCH] (selected, then the open group, padding at group 0;
    n_rows: cache rows) and the additive key mask [rows, NCH, GCH * COMPRESS] (0 for a
    live token, -inf otherwise)."""
    rows = sel.shape[0]
    vis = (pos + 1) // C.COMPRESS
    pad = NCH * GCH - C.TOPK_BLOCKS - 1
    groups = jnp.concatenate(
        [sel, vis[:, None], jnp.full((rows, pad), -1, jnp.int32)], 1
    )
    tok = groups[:, :, None] * C.COMPRESS + jnp.arange(C.COMPRESS, dtype=jnp.int32)
    live = (groups[:, :, None] >= 0) & (tok <= pos[:, None, None])
    bias = jnp.where(live, 0.0, -jnp.inf).astype(F32)
    first = base[:, None] * SP_PAGE + jnp.maximum(groups, 0) * C.COMPRESS
    first = jnp.clip(first, 0, n_rows - C.COMPRESS)  # in bounds even when poisoned
    return first, bias.reshape(rows, NCH, GCH * C.COMPRESS)


def _attn_kernel(g_ref, q_ref, gate_ref, bias_ref, kv_hbm, o_ref, *scratch) -> None:
    """Row r of the grid: NBUF chunks in flight (one in flight held it at ~160 GB/s of
    4 KB DMAs); the next row's first chunks start during this row's last."""
    bufs, sems = scratch[:NBUF], scratch[NBUF]
    r = pl.program_id(0)
    rows = pl.num_programs(0)
    ng = NCH * GCH
    rep = C.NQ // C.NKV

    def start(c, slot: int, row) -> None:
        for i in range(GCH):
            src = kv_hbm.at[pl.ds(g_ref[row * ng + c * GCH + i], C.COMPRESS)]
            dst = bufs[slot].at[pl.ds(i * C.COMPRESS, C.COMPRESS)]
            pltpu.make_async_copy(src, dst, sems.at[slot]).start()

    def wait(slot: int) -> None:  # the chunk's GCH copies by one wait of their total
        pltpu.make_async_copy(
            kv_hbm.at[pl.ds(0, GCH * C.COMPRESS)], bufs[slot], sems.at[slot]
        ).wait()

    @pl.when(r == 0)  # later rows' first chunks were started by the row before
    def _():
        for c in range(NBUF - 1):
            start(c, c, r)

    q = q_ref[...]
    qs = [q[j * rep : (j + 1) * rep] for j in range(C.NKV)]
    scale = C.HD**-0.5
    nt = (((1,), (1,)), ((), ()))

    def chunk(c, slot: int, carry):
        nc = c + NBUF - 1  # NCH % NBUF == 0: slots line up across rows
        nrow = r + nc // NCH

        @pl.when(nrow < rows)
        def _():
            start(nc % NCH, (slot + NBUF - 1) % NBUF, nrow)

        wait(slot)
        # one u32 word holds an element's K0 V0 K1 V1 bytes
        words = bufs[slot].bitcast(jnp.uint32).reshape(GCH * C.COMPRESS, C.HD)[...]
        pairs = convert_to_target_bitwidth(words, target_bitwidth=8, kv_dtype=FP8)
        bias = bias_ref[pl.ds(c, 1)]
        out = []
        for j in range(C.NKV):
            m, lsum, acc = carry[j]
            k, v = pairs[j]
            s = jax.lax.dot_general(
                qs[j], k.astype(BF16), nt, preferred_element_type=F32
            )
            s = s * scale + bias
            m_new = jnp.maximum(m, jnp.max(s, -1, keepdims=True))
            a = jnp.exp(m - m_new)
            p = jnp.exp(s - m_new)
            ph = p.astype(BF16)  # hi / lo bf16 halves of p: P.V near f32 in two passes
            vb = v.astype(BF16)
            pv = jnp.dot(ph, vb, preferred_element_type=F32) + jnp.dot(
                (p - ph.astype(F32)).astype(BF16), vb, preferred_element_type=F32
            )
            out.append((m_new, a * lsum + jnp.sum(p, -1, keepdims=True), a * acc + pv))
        return tuple(out)

    def group(gi, carry):
        for j in range(NBUF):
            carry = chunk(gi * NBUF + j, j, carry)
        return carry

    init = tuple(
        (
            jnp.full((rep, 1), -1e30, F32),
            jnp.zeros((rep, 1), F32),
            jnp.zeros((rep, C.HD), F32),
        )
        for _ in range(C.NKV)
    )
    res = jax.lax.fori_loop(0, NCH // NBUF, group, init)
    o = jnp.concatenate([acc / s for _, s, acc in res], 0).astype(BF16)
    gate = jax.nn.sigmoid(gate_ref[...].astype(F32))
    o_ref[...] = (o.astype(F32) * gate).astype(BF16)


def sparse_attention(
    q8: jax.Array,
    gate: jax.Array,
    first: jax.Array,
    bias: jax.Array,
    kv: jax.Array,
) -> jax.Array:
    """q8 (fp8-rounded) / gate bf16 [rows, NQ, HD]; first / bias from chunk_lists; kv
    flat_pages [pages, SP_PAGE, 1, 4, HD]. Returns bf16(bf16(o) * sigmoid(gate))."""
    rows = q8.shape[0]
    if NCH % NBUF or first.shape[1] != NCH * GCH:
        raise ValueError(
            f"sparse_attention: {first.shape[1]} groups per row, {NCH} chunks"
        )
    kv_rows = kv.reshape((-1,) + kv.shape[2:])  # leading merge: a bitcast

    def row(*sh: int) -> pl.BlockSpec:
        return pl.BlockSpec((None,) + sh, lambda r, g: (r,) + (0,) * len(sh))

    buf = pltpu.VMEM((GCH * C.COMPRESS,) + kv.shape[2:], kv.dtype)
    return pl.pallas_call(
        _attn_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(rows,),
            in_specs=[
                row(C.NQ, C.HD),
                row(C.NQ, C.HD),
                row(NCH, GCH * C.COMPRESS),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=row(C.NQ, C.HD),
            scratch_shapes=[buf] * NBUF + [pltpu.SemaphoreType.DMA((NBUF,))],
        ),
        out_shape=jax.ShapeDtypeStruct((rows, C.NQ, C.HD), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), disable_bounds_checks=True
        ),
        name="qsa_decode_attention",
    )(first.reshape(-1), q8, gate, bias, kv_rows)


def qsa_decode(
    a_in: jax.Array,
    wq: dict[str, jax.Array],
    li: int | jax.Array,
    kv: jax.Array,
    kc: jax.Array,
    geom: Geom,
    kr: jax.Array,
    ctx: jax.Array,
    n_acc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """a_in [Bl * VERIFY, H]; wq layer-stacked QSA weights, li the QSA layer; kv / kc
    flat_pages caches (written in place). Returns (out [T, H], kv, kc, new kr [Bl, 7,
    DIDX])."""
    bl = ctx.shape[0]
    rows = a_in.shape[0]
    pos = (ctx[:, None] + jnp.arange(VERIFY, dtype=jnp.int32)).reshape(-1)
    slot = jnp.repeat(jnp.arange(bl, dtype=jnp.int32), VERIFY)
    w = {k: wq[k][li] for k in ("q_norm", "k_norm", "iq_norm", "ik_norm")}
    q_all = wmm(a_in, wq["wq"], li, F32).reshape(rows, C.NQ, 2, C.HD)
    q8 = to_fp8(rope(bf16(gemma_rms(bf16(q_all[:, :, 0]), w["q_norm"])), pos))
    q8 = q8.astype(BF16)
    gate = bf16(q_all[:, :, 1])
    k = wmm(a_in, wq["wk"], li, F32).reshape(rows, C.NKV, C.HD)
    k = rope(bf16(gemma_rms(bf16(k), w["k_norm"])), pos)
    v = wmm(a_in, wq["wv"], li, BF16).reshape(rows, C.NKV, C.HD)
    idx = wmm(a_in, wq["widx"], li, F32)
    qi_raw = bf16(idx[:, : C.NIDX * C.DIDX].reshape(rows, C.NIDX, C.DIDX))
    qi = bf16(rope(bf16(gemma_rms(qi_raw, w["iq_norm"])), pos))
    k_raw = bf16(idx[:, C.NIDX * C.DIDX :]).reshape(bl, VERIFY, C.DIDX)
    page, prow = geom.kv_page(li, slot, pos)
    kv = kv.at[page, prow].set(layout.kv_rows_sp(to_fp8(k), to_fp8(v)))
    kc_new = open_group_key(k_raw, kr, ctx, n_acc, w["ik_norm"])
    g0 = ctx // C.COMPRESS
    kpage = geom.kc_base(li, jnp.arange(bl, dtype=jnp.int32)) + g0 // C.KC_PAGE
    kc = kc.at[kpage, (g0 % C.KC_PAGE) // 2, g0 % 2].set(kc_new)
    new_kr = jnp.concatenate([D.committed(kr, n_acc, D.KR_HIST), k_raw], 1)
    sel = select(qi, kc, geom, li, ctx)
    base = geom.kv_page(li, slot, jnp.zeros_like(pos))[0]
    first, bias = chunk_lists(
        jnp.where(sel >= 0, sel, -1), pos, base, kv.shape[0] * SP_PAGE
    )
    o = sparse_attention(q8, gate, first, bias, kv)
    out = wmm(o.reshape(rows, C.NQ * C.HD), wq["wo"], li, BF16)
    return out, kv, kc, new_kr
