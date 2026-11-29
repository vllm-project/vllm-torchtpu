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

Selection: a scoring kernel streams each sequence's indexer keys once (its VERIFY
tokens' queries resident), then the SparseCore top-k. Attention: a Pallas kernel per
token row that DMAs its selected groups (4 tokens = 4 KB of K0 V0 K1 V1 rows) chunk by
chunk, NBUF in flight, with an online softmax per kv head.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38 import decode_layout as D
from vllm_torchtpu.kernels.qwen38 import layout
from vllm_torchtpu.kernels.qwen38.baseline_kernels.rpa_utils import (
    convert_to_target_bitwidth,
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
KB = 2048  # indexer keys per sequence per scoring block
KSLOTS = 3  # scoring key buffers (KSLOTS - 1 blocks in flight)
SUB = 512  # keys per scoring matmul
_SC = topk_backend.SparseCoreTopK()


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


def _score_kernel(
    base_ref,
    ctx_ref,
    nb_ref,
    tot_ref,
    q_ref,
    kc_hbm,
    out_hbm,
    kbuf,
    obuf,
    ksem,
    osem,
    *,
    kpps: int,
) -> None:
    """One flat loop over (sequence pair p, KB-key block j < nb[p]): rows 8 p .. 8 p + 7
    (both sequences' VERIFY tokens) get sum_h relu(q_h . k) per key, -inf past the row's
    visible groups; columns past a pair's last block stay unwritten (past every row
    length). Keys stream KSLOTS - 1 steps ahead across pair boundaries."""
    pb = KB // C.KC_PAGE
    nk = kpps * C.KC_PAGE
    tot = tot_ref[0]
    nt = (((1,), (1,)), ((), ()))

    def succ(p, j):  # past the last pair: harmless, never fetched
        end = j + 1 >= nb_ref[jnp.minimum(p, nb_ref.shape[0] - 1)]
        return jnp.where(end, p + 1, p), jnp.where(end, 0, j + 1)

    def col0(j):  # the last block overlaps its neighbour instead of running past nk
        return jnp.minimum(j * KB, nk - KB)

    def kcopy(p, j, slot, s: int):
        return pltpu.make_async_copy(
            kc_hbm.at[pl.ds(base_ref[2 * p + s] + col0(j) // C.KC_PAGE, pb)],
            kbuf.at[slot, s],
            ksem.at[slot, s],
        )

    def ocopy(p, j, slot):
        return pltpu.make_async_copy(
            obuf.at[slot],
            out_hbm.at[pl.ds(8 * p, 8), pl.ds(col0(j) // 128, KB // 128)],
            osem.at[slot],
        )

    ahead = [(0, 0)]
    for f in range(1, KSLOTS - 1):
        ahead.append(succ(*ahead[-1]))
    for f, (p, j) in enumerate(ahead):

        @pl.when(f < tot)
        def _(*, f=f, p=p, j=j):
            for s in range(2):
                kcopy(p, j, f, s).start()

    tok = jax.lax.broadcasted_iota(jnp.int32, (VERIFY, SUB), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (VERIFY, SUB), 1)

    def step(f, carry):
        p, j, pf, jf = carry  # this step's block, and the one KSLOTS - 2 steps on
        pf, jf = succ(pf, jf)
        slot = f % KSLOTS
        oslot = f % 2

        @pl.when(f + KSLOTS - 1 < tot)
        def _():
            for s in range(2):
                kcopy(pf, jf, (f + KSLOTS - 1) % KSLOTS, s).start()

        for s in range(2):
            kcopy(p, j, slot, s).wait()

        @pl.when(f >= 2)
        def _():
            ocopy(0, 0, oslot).wait()

        q = q_ref[pl.ds(2 * p, 2)]  # [2, NIDX * VERIFY, DIDX] rows h * VERIFY + t
        for s in range(2):
            words = kbuf.at[slot, s].bitcast(jnp.uint32).reshape(KB // 2, C.DIDX)
            vis = (ctx_ref[2 * p + s] + tok + 1) // C.COMPRESS
            for b in range(KB // SUB):  # sub-blocks: each tail overlaps the next QK
                w = words[pl.ds(b * SUB // 2, SUB // 2)]
                keys = pltpu.bitcast(w, BF16)  # row 2 w + h: half h of word w
                r = jnp.maximum(
                    jax.lax.dot_general(q[s], keys, nt, preferred_element_type=F32),
                    0.0,
                )
                acc = r[0:VERIFY]
                for h in range(1, C.NIDX):
                    acc = acc + r[h * VERIFY : (h + 1) * VERIFY]
                acc = jnp.where(col0(j) + b * SUB + lane < vis, acc, -jnp.inf)
                acc = pltpu.bitcast(acc, jnp.int32).reshape(VERIFY, SUB // 128, 128)
                rows, cols = (
                    pl.ds(VERIFY * s, VERIFY),
                    pl.ds(b * SUB // 128, SUB // 128),
                )
                obuf[oslot, rows, cols] = acc
        ocopy(p, j, oslot).start()
        pn, jn = succ(p, j)
        return pn, jn, pf, jf

    jax.lax.fori_loop(0, tot, step, (0, 0) + ahead[-1])

    @pl.when(tot >= 2)
    def _():
        ocopy(0, 0, tot % 2).wait()

    ocopy(0, 0, (tot - 1) % 2).wait()


def index_scores(
    qi: jax.Array, kc: jax.Array, base: jax.Array, ctx: jax.Array, kpps: int
) -> jax.Array:
    """Indexer scores [Bl * VERIFY, n] i32 (f32 bits; n: kpps * KC_PAGE rounded up to
    1024, so the rows are one row-major buffer) of qi [Bl * VERIFY, NIDX, DIDX] bf16
    over flat_pages kc (base [Bl] each sequence's first page, kpps pages per sequence;
    ctx [Bl]). Row t of a sequence holds scores below its visible groups (ctx + t + 1)
    // COMPRESS."""
    bl = ctx.shape[0]
    nk = kpps * C.KC_PAGE
    n = -(-nk // 1024) * 1024
    if bl % 2 or nk < KB or nk % 128:
        raise ValueError(f"index_scores: {bl} sequences, {nk} keys per sequence")
    q = qi.reshape(bl, VERIFY, C.NIDX, C.DIDX).transpose(0, 2, 1, 3)
    q = q.reshape(bl, C.NIDX * VERIFY, C.DIDX)
    last = jnp.max(ctx.reshape(-1, 2), 1) + VERIFY  # tokens of the pair's longest row
    nb = (last // C.COMPRESS + KB - 1) // KB
    tot = jnp.sum(nb, keepdims=True)
    scores = pl.pallas_call(
        functools.partial(_score_kernel, kpps=kpps),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(1,),
            in_specs=[
                pl.BlockSpec(q.shape, lambda i, *_: (0, 0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((KSLOTS, 2, KB // C.KC_PAGE) + kc.shape[1:], kc.dtype),
                pltpu.VMEM((2, 8, KB // 128, 128), jnp.int32),
                pltpu.SemaphoreType.DMA((KSLOTS, 2)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=pltpu.HBM((bl * VERIFY, n // 128, 128), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name="qsa_decode_index_scores",
    )(base, ctx, nb, tot, q, kc)
    return scores.reshape(bl * VERIFY, n)


def select(
    qi: jax.Array, kc: jax.Array, geom: Geom, li: int | jax.Array, ctx: jax.Array
) -> jax.Array:
    """Top-512 group ids [Bl * VERIFY, 512] (-1 unfilled, any order) of every verify
    token over its sequence's indexer keys (flat_pages kc, this step's open-group key
    already written)."""
    bl = ctx.shape[0]
    base = geom.kc_base(li, jnp.arange(bl, dtype=jnp.int32))
    scores = index_scores(qi, kc, base, ctx, geom.kpps)
    pos = (ctx[:, None] + jnp.arange(VERIFY, dtype=jnp.int32)).reshape(-1)
    out = _SC.select(
        scores,
        C.TOPK_BLOCKS,
        row_lengths=(pos + 1) // C.COMPRESS,
        scheduling_group_id=None,
        return_scores=False,
    )
    assert isinstance(out, jax.Array)
    return out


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
