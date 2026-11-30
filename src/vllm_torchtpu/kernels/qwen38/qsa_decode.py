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
tokens' queries resident), then the SparseCore top-k. Attention: a Pallas kernel, RB
token rows per step, that DMAs each row's selected groups (4 tokens = 4 KB of K0 V0 K1
V1 rows) chunk by chunk, every chunk in flight, with an online softmax per query head.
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
from vllm_torchtpu.kernels.qwen38.baseline_kernels.streamindex_topk import topk_backend
from vllm_torchtpu.kernels.qwen38.config import BF16, F32, FP8
from vllm_torchtpu.kernels.qwen38.decode_layout import VERIFY, Geom
from vllm_torchtpu.kernels.qwen38.gdn_decode import stream_mm, stream_mm_rows
from vllm_torchtpu.kernels.qwen38.layout import SP_PAGE
from vllm_torchtpu.kernels.qwen38.numerics import bf16, gemma_rms, rope, to_fp8

GCH = 32  # selected groups per KV chunk (128 tokens)
NCH = (
    C.TOPK_BLOCKS // GCH
)  # full chunks per row; the open group follows in a mini chunk
MINI = 8  # group slots of the mini chunk (one used)
RB = 2  # token rows per attention grid step
NG = C.TOPK_BLOCKS + 1  # groups per row: the selected ones, then the open group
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
    rows = ctx.shape[0] * VERIFY
    nk = kpps * C.KC_PAGE
    n = -(-nk // 1024) * 1024
    if nk < KB or nk % 128:
        raise ValueError(f"index_scores: {nk} keys per sequence")
    if ctx.shape[0] % 2:  # the kernel scores sequence pairs: repeat the last sequence
        qi = jnp.concatenate([qi, qi[-VERIFY:]])
        base, ctx = (jnp.concatenate([x, x[-1:]]) for x in (base, ctx))
    bl = ctx.shape[0]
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
    return scores.reshape(bl * VERIFY, n)[:rows]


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
    """Per token row of sel [rows, 512] (valid ids first, then -1, as select returns):
    the first cache row (flat over pages, base the row's slot page; n_rows: cache rows)
    of each group [rows, NG] (selected, then the open group; unfilled slots at distinct
    groups) and the live counts [rows, 2] (selected groups, open-group tokens)."""
    vis = (pos + 1) // C.COMPRESS
    spread = jnp.arange(sel.shape[1], dtype=jnp.int32)  # masked: distinct addresses
    groups = jnp.concatenate([jnp.where(sel >= 0, sel, spread), vis[:, None]], 1)
    first = base[:, None] * SP_PAGE + groups * C.COMPRESS
    first = jnp.clip(first, 0, n_rows - C.COMPRESS)  # in bounds even when poisoned
    counts = jnp.stack(
        [jnp.sum(sel >= 0, 1, dtype=jnp.int32), pos + 1 - C.COMPRESS * vis], 1
    )
    return first, counts


def _attn_kernel(g_ref, n_ref, q_ref, gate_ref, kv_hbm, o_ref, *scratch) -> None:
    """RB token rows per grid step against their NG groups each. The rows' units run
    interleaved: independent chains fill each other's MXU / EUP latency and the DMA
    starts' scalar work. Every chunk has its own buffer, so a chunk's DMAs for the next
    step start right after this step used it (the last step refetches itself and
    drains).

    A buffer's bytes are 512 B rows (token t, lane half h) in order; strided loads of
    its u32 words pick each half's rows without a relayout. Each u32 word holds the
    four fp8 slots (K0 V0 K1 V1) of one token at one dim; split() regroups the bytes so
    the K and V operands are separate fp8 tiles and each MXU push carries only K or V.
    """
    nb = NCH + 1
    bufs = [scratch[j * nb : (j + 1) * nb] for j in range(RB)]  # own allocations
    sems = scratch[RB * nb]
    step = pl.program_id(0)
    steps = pl.num_programs(0)
    rep = C.NQ // C.NKV
    half = C.HD // 2
    nxt = jnp.minimum(step + 1, steps - 1)

    def tokens(c: int) -> int:
        return (GCH if c < NCH else MINI) * C.COMPRESS

    def copies(st, j: int, c: int) -> list:
        n = GCH if c < NCH else 1
        base = (st * RB + j) * NG + c * GCH
        return [
            pltpu.make_async_copy(
                kv_hbm.at[pl.ds(g_ref[base + i], C.COMPRESS)],
                bufs[j][c].at[pl.ds(i * C.COMPRESS, C.COMPRESS)],
                sems.at[j, c],
            )
            for i in range(n)
        ]

    def wait(j: int, c: int) -> None:  # the chunk's copies by one wait of their total
        n = (GCH if c < NCH else 1) * C.COMPRESS
        pltpu.make_async_copy(
            kv_hbm.at[pl.ds(0, n)], bufs[j][c].at[pl.ds(0, n)], sems.at[j, c]
        ).wait()

    @pl.when(step == 0)
    def _():
        for j in range(RB):
            mini = bufs[j][NCH]
            mini[...] = jnp.zeros(mini.shape, mini.dtype)  # unused slots stay finite
            for c in range(nb):
                for cp in copies(step, j, c):
                    cp.start()

    nt = (((1,), (1,)), ((), ()))

    def split(ref, t: int) -> tuple[jax.Array, jax.Array]:
        """K and V of the buffer as fp8 [2 t, HD] each: tokens i's and i + t / 2's bytes
        of one slot pair share a word, so row 4 i + 2 kh + e is head kh of token i + e t
        / 2 in both."""
        w = ref.bitcast(jnp.uint32).reshape(2 * t, half)
        w = jnp.concatenate([w[pl.ds(h, t, 2)] for h in range(2)], 1)
        lo, hi = w[: t // 2], w[t // 2 :]
        m = jnp.uint32(0x00FF00FF)
        k = (lo & m) | ((hi & m) << 8)
        v = ((lo >> 8) & m) | (hi & ~m)
        return pltpu.bitcast(k, FP8), pltpu.bitcast(v, FP8)

    def masks(t: int) -> tuple[jax.Array, jax.Array, jax.Array]:
        shape = (C.NQ, 2 * t)
        head = jax.lax.broadcasted_iota(jnp.int32, shape, 0) // rep
        col = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
        sub = col % C.KV_SLOTS
        tok = col // C.KV_SLOTS + (sub % 2) * (t // 2)
        return sub // 2 == head, tok, tok // C.COMPRESS

    full_mask, mini_mask = masks(tokens(0)), masks(tokens(NCH))
    qs = [q_ref[j].astype(BF16) * C.HD**-0.5 for j in range(RB)]  # exact: a power of 2

    def scores(j: int, c: int) -> jax.Array:
        k, _ = split(bufs[j][c], tokens(c))
        s = jax.lax.dot_general(qs[j], k, nt, preferred_element_type=F32)
        row = step * RB + j
        if c < NCH:  # selected groups are live up to their count
            is_k, _, grp = full_mask
            live = grp < n_ref[2 * row] - c * GCH
        else:  # the open group's first n_ref[2 row + 1] tokens
            is_k, tok, _ = mini_mask
            live = tok < n_ref[2 * row + 1]
        return jnp.where(is_k & live, s, -jnp.inf)

    def softmax(s: jax.Array, carry):
        m, lsum, acc = carry
        m_new = jnp.maximum(m, jnp.max(s, -1, keepdims=True))
        a = jnp.exp(m - m_new)
        p = jnp.exp(s - m_new)
        ph = p.astype(BF16)  # hi / lo bf16 halves: P.V near f32 in one matmul
        lhs = jnp.concatenate([ph, (p - ph.astype(F32)).astype(BF16)], 0)
        return lhs, (m_new, a * lsum + jnp.sum(p, -1, keepdims=True), a * acc)

    def pv(j: int, c: int, lhs: jax.Array, carry):
        _, v = split(bufs[j][c], tokens(c))
        o = jnp.dot(lhs, v, preferred_element_type=F32)
        m, lsum, acc = carry
        return m, lsum, acc + o[: C.NQ] + o[C.NQ :]

    carry = [
        (
            jnp.full((C.NQ, 1), -1e30, F32),
            jnp.zeros((C.NQ, 1), F32),
            jnp.zeros((C.NQ, C.HD), F32),
        )
    ] * RB
    s_next: list = []
    for j in range(RB):
        wait(j, 0)
        s_next.append(scores(j, 0))
    for c in range(nb):
        # Chunk c + 1's QK overlaps chunk c's softmax and P.V. Chunk c - 1's buffers
        # are refilled after the wait barriers, their DMA starts spread in program
        # order between the loads so their issue overlaps the vector work.
        s_cur, s_next = s_next, []
        last = c + 1 == nb
        refill = [cp for j in range(RB) for cp in copies(nxt, j, c - 1)] if c else []
        part = -(-len(refill) // 4)
        if not last:
            for j in range(RB):
                wait(j, c + 1)
        for cp in refill[:part]:
            cp.start()
        if not last:
            s_next = [scores(j, c + 1) for j in range(RB)]
        for cp in refill[part : 2 * part]:
            cp.start()
        lhs = []
        for j in range(RB):
            x, carry[j] = softmax(s_cur[j], carry[j])
            lhs.append(x)
        for cp in refill[2 * part : 3 * part]:
            cp.start()
        for j in range(RB):
            carry[j] = pv(j, c, lhs[j], carry[j])
        for cp in refill[3 * part :]:
            cp.start()
    for j in range(RB):
        for cp in copies(nxt, j, NCH):
            cp.start()

    @pl.when(step == steps - 1)
    def _():
        for j in range(RB):
            for c in range(nb):
                wait(j, c)

    for j in range(RB):
        _, lsum, acc = carry[j]
        o = (acc / lsum).astype(BF16)
        gate = jax.nn.sigmoid(gate_ref[j].astype(F32))
        o_ref[j] = (o.astype(F32) * gate).astype(BF16)


def sparse_attention(
    q8: jax.Array,
    gate: jax.Array,
    first: jax.Array,
    counts: jax.Array,
    kv: jax.Array,
) -> jax.Array:
    """q8 (fp8 values) / gate bf16 [rows, NQ, HD]; first / counts from chunk_lists; kv
    flat_pages [pages, SP_PAGE, 1, KV_SLOTS, HD]. Returns bf16(bf16(o) *
    sigmoid(gate))."""
    rows = q8.shape[0]
    if first.shape[1:] != (NG,) or counts.shape[1:] != (2,):
        raise ValueError(f"sparse_attention: lists {first.shape} / {counts.shape}")
    # e4m3 into the kernel: excess precision let XLA drop a fused to_fp8(q).astype(BF16)
    # round trip (unrounded q, ~2 % off per layer, fusion-dependent)
    q8 = q8.astype(FP8)
    if kv.shape[2:] != (1, C.KV_SLOTS, C.HD):
        raise ValueError(f"sparse_attention: kv {kv.shape}")
    if rows % RB:  # whole steps: repeat the last row
        pad = RB - rows % RB
        q8, gate, first, counts = (
            jnp.concatenate([x, jnp.repeat(x[-1:], pad, 0)])
            for x in (q8, gate, first, counts)
        )
    kv_rows = kv.reshape((-1,) + kv.shape[2:])  # leading merge: a bitcast
    blk = pl.BlockSpec((RB, C.NQ, C.HD), lambda i, *_: (i, 0, 0))
    chunk = pltpu.VMEM((GCH * C.COMPRESS,) + kv.shape[2:], kv.dtype)
    mini = pltpu.VMEM((MINI * C.COMPRESS,) + kv.shape[2:], kv.dtype)
    return pl.pallas_call(
        _attn_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(q8.shape[0] // RB,),
            in_specs=[blk, blk, pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=blk,
            scratch_shapes=([chunk] * NCH + [mini]) * RB
            + [pltpu.SemaphoreType.DMA((RB, NCH + 1))],
        ),
        out_shape=jax.ShapeDtypeStruct(q8.shape, BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            vmem_limit_bytes=48 * 2**20,
        ),
        name="qsa_decode_attention",
    )(first.reshape(-1), counts.reshape(-1), q8, gate, kv_rows)[:rows]


def _kv_write_kernel(dst, rows, kv_in, kv, sem):
    del kv_in  # aliased to kv
    copies = [
        pltpu.make_async_copy(rows.at[i], kv.at[dst[2 * i], dst[2 * i + 1]], sem)
        for i in range(rows.shape[0])
    ]
    for cp in copies:
        cp.start()
    for cp in copies:
        cp.wait()


def kv_write(
    kv: jax.Array, rows: jax.Array, page: jax.Array, row: jax.Array
) -> jax.Array:
    """kv [P, SP_PAGE, ...] with rows [n, ...] written at (page, row) [n], one DMA each,
    in place. Pages are clamped into the cache like the scatter this replaces."""
    dst = jnp.stack([jnp.clip(page, 0, kv.shape[0] - 1), row], 1).reshape(-1)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        _kv_write_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[hbm, hbm],
            out_specs=hbm,
            scratch_shapes=[pltpu.SemaphoreType.DMA],
        ),
        out_shape=jax.ShapeDtypeStruct(kv.shape, kv.dtype),
        input_output_aliases={2: 0},
        name="qsa_decode_kv_write",
    )(dst, rows, kv)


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
    return qsa_decode_sel(a_in, wq, li, kv, kc, geom, kr, ctx, n_acc)[:4]


def qsa_decode_sel(
    a_in: jax.Array,
    wq: dict[str, jax.Array],
    li: int | jax.Array,
    kv: jax.Array,
    kc: jax.Array,
    geom: Geom,
    kr: jax.Array,
    ctx: jax.Array,
    n_acc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """qsa_decode plus the selection [T, 512] (-1 unfilled)."""
    bl = ctx.shape[0]
    rows = a_in.shape[0]
    pos = (ctx[:, None] + jnp.arange(VERIFY, dtype=jnp.int32)).reshape(-1)
    slot = jnp.repeat(jnp.arange(bl, dtype=jnp.int32), VERIFY)
    w = {k: wq[k][li] for k in ("q_norm", "k_norm", "iq_norm", "ik_norm")}
    # The indexer projection alone first: q / k / v then run under the SparseCore top-k.
    (idx,) = stream_mm(a_in, (wq["widx"],), li, F32)
    q_all, k, v = stream_mm(a_in, (wq["wq"], wq["wk"], wq["wv"]), li, F32)
    q_all = q_all.reshape(rows, C.NQ, 2, C.HD)
    q8 = to_fp8(rope(bf16(gemma_rms(bf16(q_all[:, :, 0]), w["q_norm"])), pos))
    q8 = q8.astype(BF16)
    gate = bf16(q_all[:, :, 1])
    k = rope(bf16(gemma_rms(bf16(k.reshape(rows, C.NKV, C.HD)), w["k_norm"])), pos)
    v = bf16(v).reshape(rows, C.NKV, C.HD)
    qi_raw = bf16(idx[:, : C.NIDX * C.DIDX].reshape(rows, C.NIDX, C.DIDX))
    qi = bf16(rope(bf16(gemma_rms(qi_raw, w["iq_norm"])), pos))
    k_raw = bf16(idx[:, C.NIDX * C.DIDX :]).reshape(bl, VERIFY, C.DIDX)
    page, prow = geom.kv_page(li, slot, pos)
    kv = kv_write(kv, layout.kv_rows_sp(to_fp8(k), to_fp8(v)), page, prow)
    kc_new = open_group_key(k_raw, kr, ctx, n_acc, w["ik_norm"])
    g0 = ctx // C.COMPRESS
    kpage = geom.kc_base(li, jnp.arange(bl, dtype=jnp.int32)) + g0 // C.KC_PAGE
    kc = kc.at[kpage, (g0 % C.KC_PAGE) // 2, g0 % 2].set(kc_new)
    new_kr = jnp.concatenate([D.committed(kr, n_acc, D.KR_HIST), k_raw], 1)
    sel = select(qi, kc, geom, li, ctx)
    base = geom.kv_page(li, slot, jnp.zeros_like(pos))[0]
    first, counts = chunk_lists(
        jnp.where(sel >= 0, sel, -1), pos, base, kv.shape[0] * SP_PAGE
    )
    o = sparse_attention(q8, gate, first, counts, kv)
    (out,) = stream_mm_rows(o.reshape(rows, C.NQ * C.HD), (wq["wo"],), li)
    return out, kv, kc, new_kr, sel
