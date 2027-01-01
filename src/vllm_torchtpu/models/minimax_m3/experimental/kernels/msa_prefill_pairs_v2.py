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
# msa_prefill_pairs_v2: copied from r5 (d66d93b7fb31)
# src/vllm_torchtpu/models/minimax_m3/kernels/msa_prefill_pairs.py (r5
# c8a376ec9b, ae4a21ebac, f6377d1a52, 6f8a542748, 1b2580bec1), with this
# tree's calls split past 8192 rows (9e7df69938).
"""Page-major MSA prefill attention over a 4-bit cache, with log-sum-exps.

`msa_attention_lse` runs each query tile over the union of its tokens'
selected pages, so every row of the tile pays for every page of the union:
on served c48 DCP 2 selections a 2,048-token call computes 2.7-7.3x as many
(token, page) score blocks as there are selected pairs. Here a chunk's
(page, token) pairs are sorted by page and cut into blocks of `PAIR_BLOCK`
tokens of one page; a block's query rows are scored against its page,
exponentiated and multiplied by the page's values, and its ``p @ v`` and
``p`` (the softmax sum's per-slot parts, summed over slots once at the end)
are added into per-token accumulators. Blocks run in turns of straight-line
steps, so one block's matmuls overlap another's vector work, with their pages
copied _AHEAD turns ahead. The plan (XLA) decodes each pair into its token's row,
so the kernel loads one word per pair, and sorts the local pairs (a token's
own page, seen in part) after all others: only their blocks mask slots.

The sums over pages need no rescale only with the max-free softmax
(``p = exp2(s)`` against 0), so this path requires it; its queries stay
bf16, so it takes `msa_attention_lse.MAX_FREE_BF16_QUERIES`. A page's slots
must number the head dim (p's per-slot sums share the D-lane accumulator rows,
and K^T is a [D, D] tile). Outputs match
`msa_attention_lse.msa_sparse_attention_lse` (head-major ``out [H, T, D]``,
``lse [H, T]``; a token that sees no slot gets a zero output and
``lse = -inf``) to tolerance: the sums run in another order, and the
values multiply a bf16-rounded ``p * v scale`` while the softmax sum adds
the f32 p.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention,
    msa_attention_lse,
    msa_fp4,
    msa_prefill_pairs,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    page_table as page_table_lib,
)

# Tokens of a page scored together: 16 tokens x 16 query heads fill the
# MXU's 256 rows.
PAIR_BLOCK = 16
# Tokens per grid step: the step's queries (as copied, and in f32 rows strided
# like the accumulators), accumulators (f32) and outputs stay in VMEM, ~34 MiB
# at 16 query heads.
CHUNK_TOKENS = 1024
# Most query rows of one kernel call. A larger call runs as calls of this many
# rows (plus a padded tail): the served P engine hung (all ranks stuck in the
# step, no XLA sync-flag wait pending) in 16384-row head-parallel calls of
# this kernel at --max-num-batched-tokens=16384, never in calls of up to 8192
# rows. Grid steps are independent, so the split gives the same bits.
MAX_CALL_TOKENS = 8192
# (Padded) blocks per page segment from which a chunk copies each page once (a
# loop step per page) rather than each block's page (a turn's straight-line
# copies): served selections ran page by page 2-5% faster at 3.2-4 blocks a
# segment, block by block 1.5-4% faster at 1.3-1.8.
_PAGE_COPY_MIN_BLOCKS = 2
# Blocks per turn (`_kernel.turn`). Copied by block, each block copies its own
# page; a turn waits for its blocks' copies and starts those _AHEAD turns on
# at its start, so no copy or wait splits its steps (a wait between steps
# serializes them).
# A turn fills and drains its MXU pipeline once: at 16 query heads, 24 blocks
# a turn ran 5-8% under 12 and 32 another 3% under 24; with the leaner
# per-row work below, 48 ran 0.3-2.6% under 32. With one padded tail a chunk
# (`_kernel.pad`), 72 ran 1.0% under 48 on TP1 PP8 prefill calls (4 KV heads
# x 8192 tokens; 64: 0.7-0.8%, 80: 0.5-0.8%).
_TURN = 72
# Turns ahead that a block's page copy starts: at 32-block turns one turn
# left the copies' latency exposed (two turns ahead: -12% a call; three: no
# better); at 72-block turns one turn ahead ran 0.5% under two.
_AHEAD = 1
# Page slots. Copied by page, segment g of a chunk goes to slot g % _RING, once
# for all its blocks (a turn's pages, and the _AHEAD turns' in flight, are at
# most one per block); copied by block, block j takes slot j % ((_AHEAD + 1) *
# _TURN).
_RING = 1 << ((_AHEAD + 1) * _TURN).bit_length()
# bf16 page slots of msa_prefill_pairs_unpack_hoist (copied by page): segment
# g's K^T and V, unpacked once when its copy is waited for, in slot g %
# _UNPACKED. A turn reads the segments (last_page(k - 1), last_page(k)], at
# most _TURN + 1 of them, and unpacks the _TURN or fewer new ones: the turn
# before's last stays.
_UNPACKED = 1 << _TURN.bit_length()
# Page segments a step of a turn's copy and wait loops (a power of two):
# four ran 0.6-0.9% under two on TP1 PP8 prefill calls (4 KV heads x 8192
# tokens, 290-500 segments a chunk).
_PAGE_UNROLL = 4
# Block words a page writes without a loop (`_kernel.list_pages`).
_LIST_UNROLL = 4
# Words per copy of the pair lists into SMEM.
_COPY_WORDS = 1024
# A pair's index in its chunk's list (a block word: first pair | page << it).
_PAIR_BITS = 15
# Query heads per kernel call are padded to a multiple of this: a token's
# rows (t * H + h) must start on an f32 sublane tile.
_HEAD_ALIGN = 8
# A token's first row >> this indexes its visible slots (`_limit_rows`).
_ROW_SHIFT = _HEAD_ALIGN.bit_length() - 1
_NONE = jnp.iinfo(jnp.int32).max
_LOG2_E = math.log2(math.e)
_VMEM_LIMIT_BYTES = 48 * 1024 * 1024


def threshold() -> float:
    """msa_prefill_pairs, as `msa_prefill_pairs.threshold`."""
    return msa_prefill_pairs.threshold()


def _tok_bits(chunk: int) -> int:
    return max(1, (chunk - 1).bit_length())


def _plan(
    keys: jax.Array,
    local_page: jax.Array,
    local_limit: jax.Array,
    key_bound: int,
    heads: int,
    pick_major: bool = False,
):
    """Each chunk's (page, token) pairs sorted by page, the local pairs (the
    ones some token sees only in part) after all others: ``keys [N, C, K]``
    (page keys, ``-1`` none; `pick_major`: ``[N, K, C]``, the same pairs in
    another order, which a one-operand sort cannot observe),
    ``local_page`` / ``local_limit [N, C]`` ->
    ``info [N, C * K + _COPY_WORDS]`` (each sorted pair's ``token * heads``;
    past the pairs, the dummy token ``C``), ``starts [N, C * K + _COPY_WORDS]``
    (each page segment's first pair, a page's local pairs a segment of their
    own; the chunk's pair count from its segment count on), ``page_keys``
    (each segment's page key), ``meta [N, 3]`` (pairs, segments, local
    segments) and the visible slots by row (`_limit_rows`). One unsigned sort
    operand: nothing is gathered (an XLA gather of the limits by token cost
    ~0.8 ms a call)."""
    if pick_major:
        n, k, c = keys.shape
        tok = jnp.arange(c, dtype=jnp.int32)[None, None, :]
        local = keys == local_page[:, None, :]
    else:
        n, c, k = keys.shape
        tok = jnp.arange(c, dtype=jnp.int32)[None, :, None]
        local = keys == local_page[..., None]
    bits = _tok_bits(c)
    key_bits = max(1, (key_bound - 1).bit_length())
    if key_bits + bits + 1 > 31:
        raise ValueError(f"{key_bound} page keys x {c} tokens do not fit a 31-bit pair")
    width = c * k
    # Local pairs (a token's own page, seen in part) after every other pair:
    # their blocks are the only ones that mask slots.
    packed = (local.astype(jnp.int32) << (key_bits + bits)) | (keys << bits) | tok
    # One operand (about half the time of two): the kernel looks a local
    # pair's visible slots up by its token.
    none = jnp.uint32(jnp.iinfo(jnp.uint32).max)
    pairs = jax.lax.sort(
        jnp.where(keys >= 0, packed.astype(jnp.uint32), none).reshape(n, width),
        dimension=1,
        is_stable=False,
    )
    valid = pairs != none
    pairs = pairs.astype(jnp.int32)
    segment = pairs >> bits  # local << key_bits | page key
    key = segment & ((1 << key_bits) - 1)
    info = jnp.where(valid, (pairs & ((1 << bits) - 1)) * heads, c * heads)
    new = valid & jnp.concatenate(
        [jnp.ones((n, 1), bool), segment[:, 1:] != segment[:, :-1]], axis=1
    )
    index = jnp.arange(width, dtype=jnp.int32)[None]
    starts, page_keys = _page_starts(new, index, key, key_bound)
    num_pairs = jnp.sum(valid, axis=1, dtype=jnp.int32)
    num_pages = jnp.sum(new, axis=1, dtype=jnp.int32)
    local_pages = jnp.sum(new & (segment >> key_bits == 1), axis=1, dtype=jnp.int32)
    starts = jnp.where(index < num_pages[:, None], starts, num_pairs[:, None])
    tail = ((0, 0), (0, _COPY_WORDS))
    return (
        jnp.pad(info, tail, constant_values=c * heads),
        jnp.concatenate(
            [starts, jnp.broadcast_to(num_pairs[:, None], (n, _COPY_WORDS))], axis=1
        ),
        jnp.pad(page_keys, tail),
        jnp.stack([num_pairs, num_pages, local_pages], axis=1),
        _limit_rows(local_limit, heads),
    )


def _limit_rows(local_limit, heads: int):
    """``local_limit [N, C]`` -> each token's visible slots at word ``row >>
    _ROW_SHIFT`` of a token's first row (``t * heads``, heads a multiple of
    _HEAD_ALIGN), whole copies of _COPY_WORDS; the dummy token's (row ``C *
    heads``) are 0."""
    n, c = local_limit.shape
    words = jnp.repeat(local_limit, heads // _HEAD_ALIGN, axis=1)
    width = pl.cdiv((c + 1) * heads // _HEAD_ALIGN, _COPY_WORDS) * _COPY_WORDS
    return jnp.pad(words, ((0, 0), (0, width - words.shape[1])))


def _page_starts(new, index, key, key_bound: int):
    """Each page's first pair (``index`` where ``new``) and its key, in pair
    order at the front of the row (past the pages: unspecified). A one-operand
    sort takes about half the time of a two-operand one, so when both fit 32
    bits they sort as one unsigned word ``index << key bits | key``. A page
    whose word is all ones (the word that marks no page) has the largest
    index, so it still sorts after every other page and decodes to itself."""
    key_bits = max(1, (key_bound - 1).bit_length())
    if _tok_bits(index.shape[-1]) + key_bits > 32:
        return jax.lax.sort(
            (jnp.where(new, index, _NONE), key),
            dimension=1,
            is_stable=False,
            num_keys=1,
        )
    none = jnp.uint32(jnp.iinfo(jnp.uint32).max)
    word = (index.astype(jnp.uint32) << key_bits) | key.astype(jnp.uint32)
    word = jax.lax.sort(jnp.where(new, word, none), dimension=1, is_stable=False)
    page_keys = word & ((1 << key_bits) - 1)
    return (word >> key_bits).astype(jnp.int32), page_keys.astype(jnp.int32)


def _dot(a, b, b_contract: int, interpret: bool, precision=None):
    """``a [M, K]`` times ``b`` (``[K, N]``, or ``[N, K]`` with `b_contract` 1)
    in f32. The CPU interpreter has no bf16 x bf16 -> f32 dot: it multiplies
    the same values in f32."""
    if interpret:
        a, b = a.astype(jnp.float32), b.astype(jnp.float32)
    return jax.lax.dot_general(
        a,
        b,
        (((1,), (b_contract,)), ((), ())),
        precision=precision,
        preferred_element_type=jnp.float32,
    )


def _kernel(
    # Scalar prefetch
    table_ref,  # page key -> physical page
    meta_ref,  # [N * 3] pairs, page segments, local segments of each chunk
    # In (HBM)
    q_hbm,  # [H, N * C, D] head-major queries ([N * C, H, D] token-major)
    info_hbm,  # [N, C * K + _COPY_WORDS] (`_plan`)
    starts_hbm,  # [N, C * K + _COPY_WORDS]
    page_keys_hbm,  # [N, C * K + _COPY_WORDS]
    limit_hbm,  # [N, C'] each token's visible slots of its own page (`_limit_rows`)
    kv_hbm,  # [pages, S / 8, 4, G * 2D] 4-bit cache
    scale_hbm,  # [pages, R, S] scales
    # Out
    out_hbm,  # [H, N * C, D] (HBM); fused_epilogue: [N * C, H * D] rows
    lse_ref,  # [H, C] block
    # Scratch
    q_vmem,  # [(C + 1) * H, D] f32: token t's queries' bits at rows t * H + [0, H / 2)
    # (indexed like the accumulators; token C: zeros)
    q_heads,  # [H, C, D] the chunk's queries as copied ([C, H, D] token-major)
    out_ref,  # [(C + 1) * H, D]: row t * H + h: p @ v of token t, head h
    sum_ref,  # [(C + 1) * H, D]: its p summed by slot
    out_vmem,  # [H, C, D] (fused_epilogue: [C, H * D])
    kv_ring,
    scale_ring,
    info_smem,
    starts_smem,
    page_keys_smem,  # page keys; physical pages once listed (`list_pages`)
    limit_smem,
    blocks_smem,  # a block's first pair | its physical page << _PAIR_BITS
    kt_vmem,  # [_TURN, D, S] a turn's K^T (S == D: page slots number the head dim)
    # (unpack_hoist: [_UNPACKED, D, S], also the page segments' K^T by slot)
    *rest,  # (unpack_hoist: v_vmem [_UNPACKED, S, D] their V), ring_sems, copy_sems
    sm_scale: float,
    head: int,
    k_row: int,
    v_row: int,
    q_head_major: bool,
    interpret: bool,
    unpack_hoist: bool = False,
    chunks_per_head: int = 0,
    chunk0: int = 0,
    fused_epilogue: bool = False,
    mask_mode: str = "off",
):
    if unpack_hoist:
        v_vmem, ring_sems, copy_sems = rest
    else:
        ring_sems, copy_sems = rest
    program = pl.program_id(0)
    num_heads, chunk, head_dim = q_heads.shape
    if not q_head_major:
        chunk, num_heads = num_heads, chunk
    # A call over several KV heads (`_attention_lse_pairs_heads`): program p
    # runs KV head `head` + p // chunks_per_head on token chunk chunk0 + p %
    # chunks_per_head with plan row p, reading its query heads from the whole
    # q and writing them into the whole out. Else one KV head, program p on
    # chunk p.
    heads_at = slice(None)
    plan_id = chunk_id = program
    if chunks_per_head:
        local_head = program // chunks_per_head
        chunk_id = chunk0 + program % chunks_per_head
        head = head + local_head
        heads_at = pl.ds(pl.multiple_of(head * num_heads, num_heads), num_heads)
        # A KV head's K and V scale rows are 2 h and 2 h + 1.
        k_row = k_row + 2 * local_head
        v_row = v_row + 2 * local_head
    q_dtype = out_vmem.dtype
    data_rows = msa_fp4.data_rows(kv_ring.shape[2])
    page_size = data_rows * msa_fp4.TOKENS_PER_WORD
    num_pairs = meta_ref[3 * plan_id]
    num_pages = meta_ref[3 * plan_id + 1]
    full_pages = num_pages - meta_ref[3 * plan_id + 2]

    tokens_at = pl.ds(chunk_id * chunk, chunk)
    if q_head_major:  # head by head; `transpose_queries` makes them token-major
        q_copies = [
            pltpu.make_async_copy(
                q_hbm.at[heads_at, tokens_at], q_heads, copy_sems.at[0]
            )
        ]
    else:
        q_copies = [
            pltpu.make_async_copy(
                q_hbm.at[tokens_at]
                if chunks_per_head == 0
                else q_hbm.at[tokens_at, heads_at],
                q_heads,
                copy_sems.at[0],
            )
        ]
    for copy in q_copies:
        copy.start()

    def list_copy(src, dst, i, sem):
        return pltpu.make_async_copy(
            src.at[plan_id, pl.ds(i * _COPY_WORDS, _COPY_WORDS)],
            dst.at[pl.ds(i * _COPY_WORDS, _COPY_WORDS)],
            copy_sems.at[sem],
        )

    # The page lists (the list walk's) on semaphore 1, then the pairs' rows
    # and limits (the turns') on 3: the walk waits only for its own.
    copies = {1: [], 3: []}
    for src, dst, words, sem in (
        (starts_hbm, starts_smem, num_pages + 1, 1),
        (page_keys_hbm, page_keys_smem, num_pages, 1),
        (info_hbm, info_smem, num_pairs + PAIR_BLOCK, 3),  # a block reads 16 words
        (limit_hbm, limit_smem, (chunk + 1) * num_heads // _HEAD_ALIGN, 3),
    ):
        count = (words + _COPY_WORDS - 1) // _COPY_WORDS

        def start(i, carry, src=src, dst=dst, sem=sem):
            list_copy(src, dst, i, sem).start()
            return carry

        jax.lax.fori_loop(0, count, start, 0)
        copies[sem].append(count)

    out_ref[...] = jnp.zeros_like(out_ref)
    sum_ref[...] = jnp.zeros_like(sum_ref)

    def wait_lists(sem):
        def wait(i, carry):
            list_copy(info_hbm, info_smem, 0, sem).wait()  # the source only sizes it
            return carry

        jax.lax.fori_loop(0, sum(copies[sem]), wait, 0)

    wait_lists(1)

    row_width = kv_ring.shape[-1]

    ring_mask = kv_ring.shape[0] - 1

    def page_copies(slot, phys):
        return (
            pltpu.make_async_copy(
                kv_hbm.at[
                    pl.ds(phys, 1),
                    :,
                    :,
                    pl.ds(
                        head * row_width
                        if chunks_per_head == 0
                        else pl.multiple_of(head * row_width, row_width),
                        row_width,
                    ),
                ],
                kv_ring.at[slot],
                ring_sems.at[0, slot],
            ),
            pltpu.make_async_copy(
                scale_hbm.at[pl.ds(phys, 1)], scale_ring.at[slot], ring_sems.at[1, slot]
            ),
        )

    # The blocks: up to PAIR_BLOCK pairs of one page each; a block word is its
    # first pair | its page segment << _PAIR_BITS.
    def list_pages(lo, hi, count):
        """The blocks of pages [lo, hi) from word `count` on, two pages a step
        (their loads overlap); -> the count after them. Each page's key in
        page_keys_smem becomes its physical page (`phys_of`)."""

        def two(i, count):
            pages = []
            for u in range(2):
                page = lo + 2 * i + u
                real = page < hi
                first, end = starts_smem[page], starts_smem[page + 1]
                # A page past hi writes the last word, past every segment's.
                phys = page_table_lib.load(
                    table_ref, jnp.where(real, page_keys_smem[page], 0)
                )
                sink = page_keys_smem.shape[0] - 1
                page_keys_smem[jnp.where(real, page, sink)] = phys
                blocks = jax.lax.shift_right_logical(end - first + PAIR_BLOCK - 1, 4)
                pages.append((first | page << _PAIR_BITS, jnp.where(real, blocks, 0)))
            for word, blocks in pages:
                # Most pages have few blocks: write _LIST_UNROLL words
                # unconditionally (the next page's, the local list's or the
                # padding words, all written later, overwrite those past its
                # blocks; the last padding is more than _LIST_UNROLL words).
                # A page past hi writes no block.
                for j in range(_LIST_UNROLL):
                    blocks_smem[count + j] = word + j * PAIR_BLOCK

                def one(j, carry, word=word, count=count):
                    blocks_smem[count + j] = word + j * PAIR_BLOCK
                    return carry

                jax.lax.fori_loop(_LIST_UNROLL, blocks, one, 0)
                count = count + blocks
            return count

        return jax.lax.fori_loop(0, (hi - lo + 1) // 2, two, count)

    # One list: the blocks that see whole pages, then the local ones (their
    # pairs sort last), padded (no pairs) to a whole number of turns and those
    # whose pages the last turn copies. Turns from the one holding the first
    # local block on mask their local blocks (`values`' whole). Padding blocks
    # name the page before them, so they copy nothing (none before: segment
    # -1, a slot they read junk from and store nothing).
    def pad(lo, hi, pair, page):
        def one(j, carry):
            blocks_smem[j] = pair | page << _PAIR_BITS
            return carry

        jax.lax.fori_loop(lo, hi, one, 0)

    full_count = list_pages(0, full_pages, 0)
    full_turns = full_count // _TURN
    local_count = list_pages(full_pages, num_pages, full_count)
    turns = (local_count + _TURN - 1) // _TURN
    pad(local_count, (turns + _AHEAD) * _TURN + 1, num_pairs, num_pages - 1)

    def last_page(k):
        """Turn k's last page segment (-1 before the first turn)."""
        j = jnp.maximum(k * _TURN + _TURN - 1, 0)
        return jnp.where(
            k < 0, -1, jax.lax.shift_right_arithmetic(blocks_smem[j], _PAIR_BITS)
        )

    def phys_of(g):
        """Page segment g's physical page (segment -1, which only padding
        blocks name: segment 0's; pages are copied only when the chunk has
        segments)."""
        return page_keys_smem[jnp.maximum(g, 0)]

    def each_segment(lo, hi, fn):
        """fn(g) for page segments g in (lo, hi], _PAGE_UNROLL a loop step
        (their lookups overlap)."""

        def step(i, carry):
            for u in range(_PAGE_UNROLL):
                fn(lo + 1 + _PAGE_UNROLL * i + u)
            return carry

        span = jnp.maximum(hi - lo, 0)
        steps = jax.lax.shift_right_logical(span, _PAGE_UNROLL.bit_length() - 1)
        jax.lax.fori_loop(0, steps, step, 0)
        rest = lo + 1 + steps * _PAGE_UNROLL
        for u in range(_PAGE_UNROLL - 1):
            pl.when(rest + u <= hi)(functools.partial(fn, rest + u))

    def start_copy(j, slot):
        """Block j's page into ring slot `slot` (per-block copies)."""
        g = jax.lax.shift_right_arithmetic(blocks_smem[j], _PAIR_BITS)
        for c in page_copies(slot, phys_of(g)):
            c.start()

    def start_pages(lo, hi):
        """Page segments (lo, hi] into their ring slots."""

        def copy(g):
            for c in page_copies(g & ring_mask, phys_of(g)):
                c.start()

        each_segment(lo, hi, copy)

    def wait_page(g):
        """Page segment g's copy; with unpack_hoist, its K^T and V into its
        bf16 slots (the same values each of its blocks would unpack)."""
        slot = g & ring_mask
        wait_copy(slot)
        if unpack_hoist:
            unpacked = g & (_UNPACKED - 1)
            kt_vmem[unpacked] = jnp.transpose(half(slot, 0))
            v_vmem[unpacked] = half(slot, 1)

    def wait_pages(lo, hi):
        each_segment(lo, hi, wait_page)

    for copy in q_copies:
        copy.wait()
    wait_lists(3)

    half_heads = num_heads // 2

    def transpose_queries(i, carry):
        tile = pl.ds(pl.multiple_of(i * 16, 16), 16)
        if q_head_major:
            q = pltpu.einshape("htd->thd", q_heads[:, tile])
        else:
            q = q_heads[tile]
        # f32 rows: a token's (bf16 [H, D]) is H / 2 rows at its pair word's
        # row, which addresses the accumulators too (no shift).
        q = pltpu.bitcast(q.reshape(16 * num_heads, head_dim), jnp.float32)
        first = pl.multiple_of(i * 16 * num_heads, 16 * num_heads)
        for u in range(16):
            q_vmem[pl.ds(first + u * num_heads, half_heads)] = q[
                u * half_heads : (u + 1) * half_heads
            ]
        return carry

    jax.lax.fori_loop(0, chunk // 16, transpose_queries, 0)
    q_vmem[pl.ds(chunk * num_heads, half_heads)] = jnp.zeros(
        (half_heads, head_dim), jnp.float32
    )
    slot_lane = jax.lax.broadcasted_iota(jnp.int32, (num_heads, page_size), 1)
    neg_inf_bits = -(1 << 23)  # int32 0xff800000: f32 -inf
    scale = sm_scale * _LOG2_E

    def block(j):
        """Block j's first pair and pair count: blocks cut the pairs in order."""
        mask = (1 << _PAIR_BITS) - 1
        base = blocks_smem[j] & mask
        return base, (blocks_smem[j + 1] & mask) - base

    def half(slot, lanes):
        """K (lanes 0) or V (lanes 1) of the page in ring slot `slot`, bf16."""
        # A page row's K and V words are adjacent (1, 128) word tiles: row
        # 2r + lanes of this view is word row r's K (0) or V (1) half, so a
        # stride-2 load takes one half without sublane shuffles.
        rows = kv_ring.at[slot].bitcast(jnp.uint32).reshape(2 * data_rows, head_dim)
        words = rows[pl.ds(lanes, data_rows, stride=2), :]
        return pltpu.bitcast(words, jnp.int4).astype(jnp.bfloat16)

    def scales(slot):
        if chunks_per_head:
            sk = scale_ring[slot, 0, pl.ds(k_row, 1), :]
            sv = scale_ring[slot, 0, pl.ds(v_row, 1), :]
        else:
            sk = scale_ring[slot, 0, k_row : k_row + 1, :]
            sv = scale_ring[slot, 0, v_row : v_row + 1, :]
        return jnp.where(jnp.isfinite(sk), sk, 0.0), jnp.where(
            jnp.isfinite(sv), sv, 0.0
        )

    def wait_copy(slot):
        for copy in page_copies(slot, 0):  # the source only sizes the wait
            copy.wait()

    def scores(j, r, slot=None, unpacked=False):
        """Block j's tokens' first rows, raw scores, pair count and page slot
        (by default its page segment's; `unpacked`: K^T from the segment's
        bf16 slot, `wait_page`)."""
        base, size = block(j)
        if slot is None:
            slot = jax.lax.shift_right_logical(blocks_smem[j], _PAIR_BITS) & ring_mask
        # Rows past the block's pairs take the words after them (the next
        # page's pairs, or the dummy token's past the list) and store nothing
        # (`add`): no per-row compare and select.
        tokens = [
            pl.multiple_of(info_smem[base + b], num_heads) for b in range(PAIR_BLOCK)
        ]
        q = jnp.concatenate(
            [pltpu.bitcast(q_vmem[pl.ds(t, half_heads)], q_dtype) for t in tokens],
            axis=0,
        )
        # Row b * H + h: token b, head h. K^T goes through VMEM, transposed on
        # the XLU: the dot reading K as transposed MXU weights ran 2-5% slower.
        if unpacked:
            return (
                _dot(q, kt_vmem[slot & (_UNPACKED - 1)], 0, interpret),
                tokens,
                size,
                slot,
            )
        kt_vmem[r] = jnp.transpose(half(slot, 0))
        return _dot(q, kt_vmem[r], 0, interpret), tokens, size, slot

    def values(raw, tokens, size, slot, masked, unpacked=False, whole=False):
        """A block's softmax numerators p (local blocks: masked to the slots
        each token sees) and p @ v. msa_pairs_mask picks how the mask is
        applied; every mode gives the same bits (exp2(-inf) == 0). `whole`: a
        masked turn's block that sees whole pages (no slot past a limit)."""
        sk, sv = scales(slot)
        s = raw * (sk * scale)  # K scales per slot: a lane
        if masked:
            lanes = slot_lane - jnp.where(whole, page_size, 0)
            limits = [
                limit_smem[jax.lax.shift_right_logical(tokens[b], _ROW_SHIFT)]
                for b in range(PAIR_BLOCK)
            ]
            rows = [
                slice(b * num_heads, (b + 1) * num_heads) for b in range(PAIR_BLOCK)
            ]
        if masked and mask_mode == "off":
            s = jnp.concatenate(
                [
                    jnp.where(lanes < limits[b], s[rows[b]], -jnp.inf)
                    for b in range(PAIR_BLOCK)
                ],
                axis=0,
            )
        elif masked and mask_mode == "vsel":
            # One [16 H, S] limit tile (each row its token's limit) and one
            # select over the whole block.
            bound = jnp.concatenate(
                [jnp.full((num_heads, page_size), lim, jnp.int32) for lim in limits],
                axis=0,
            )
            slots = jnp.concatenate([lanes] * PAIR_BLOCK, axis=0)
            s = jnp.where(slots < bound, s, -jnp.inf)
        elif masked and mask_mode == "min":
            # No vector masks: a token's [1, S] bound is +inf on the slots it
            # sees and -inf past them (sign bit from integer clamps), and s
            # takes the min with it.
            slot_row = lanes[:1]
            bounds = [
                jax.lax.bitcast_convert_type(
                    jax.lax.shift_left(jnp.clip(lim - slot_row, 0, 1), 31)
                    ^ neg_inf_bits,
                    jnp.float32,
                )
                for lim in limits
            ]
            s = jnp.concatenate(
                [jnp.minimum(s[rows[b]], bounds[b]) for b in range(PAIR_BLOCK)],
                axis=0,
            )
        p = jnp.exp2(s)
        if masked and mask_mode == "p":
            # Masked after exp2: s needs no limits, and each token's slice
            # is selected right before its sum and p @ v use it.
            p = jnp.concatenate(
                [
                    jnp.where(lanes < limits[b], p[rows[b]], 0.0)
                    for b in range(PAIR_BLOCK)
                ],
                axis=0,
            )
        # p's per-slot parts of the softmax sum (summed over slots once, in
        # `finish`) go to their own accumulator before p @ v is popped, so the
        # block keeps fewer rows live (2-3% a call).
        add(sum_ref, p, tokens, size)
        v = v_vmem[slot & (_UNPACKED - 1)] if unpacked else half(slot, 1)
        return _dot((p * sv).astype(jnp.bfloat16), v, 0, interpret)

    def add(ref, out, tokens, size):
        """A block's first `size` rows into their tokens' accumulator rows of
        `ref`. Every load before any store: a page's tokens are distinct, and
        the rows past them (which may repeat a token) store nothing."""
        rows_at = [pl.ds(t, num_heads) for t in tokens]
        old = [ref[r, :] for r in rows_at]
        sizes = jnp.full((num_heads, head_dim), size, jnp.int32)
        for b, (r, acc) in enumerate(zip(rows_at, old)):
            new = acc + out[b * num_heads : (b + 1) * num_heads]
            pltpu.store(ref.at[r, :], new, mask=sizes > b)

    # A turn: _TURN blocks, each scored, exponentiated, multiplied and added
    # in one step (the steps schedule as one region, so one block's matmuls
    # overlap another's vector work). A page is copied once, _AHEAD turns
    # before its first block's; a turn waits for its new pages and starts the
    # copies _AHEAD turns on in loops ahead of its steps, so no copy or wait
    # splits them.
    def turn(k, last, masked):
        """`last`: last_page(k - 1), ..., last_page(k + _AHEAD - 1)."""
        first = k * _TURN
        ahead = jax.lax.shift_right_arithmetic(
            blocks_smem[first + (_AHEAD + 1) * _TURN - 1], _PAIR_BITS
        )
        wait_pages(last[0], last[1])
        start_pages(last[-1], ahead)
        for r in range(_TURN):
            raw, tokens, size, slot = scores(first + r, r, unpacked=unpack_hoist)
            whole = masked and first + r < full_count
            p_v = values(raw, tokens, size, slot, masked, unpack_hoist, whole)
            add(out_ref, p_v, tokens, size)
        return last[1:] + (ahead,)

    # Per-block copies, for chunks whose pages have few blocks each (a page's
    # copy loop step costs more than a block's share of a turn's copies): block
    # j's page goes to slot j % (_AHEAD + 1) * _TURN, copied _AHEAD turns before.
    def block_turn(k, carry, masked):
        first = k * _TURN
        base = k % (_AHEAD + 1) * _TURN
        ahead = (k + _AHEAD) % (_AHEAD + 1) * _TURN
        for r in range(_TURN):
            wait_copy(base + r)
        for r in range(_TURN):
            start_copy(first + _AHEAD * _TURN + r, ahead + r)
        for r in range(_TURN):
            raw, tokens, size, slot = scores(first + r, r, base + r)
            whole = masked and first + r < full_count
            p_v = values(raw, tokens, size, slot, masked, whole=whole)
            add(out_ref, p_v, tokens, size)
        return carry

    def by_pages():
        start_pages(-1, last_page(_AHEAD - 1))
        last = tuple(last_page(k) for k in range(-1, _AHEAD))
        last = jax.lax.fori_loop(
            0, full_turns, functools.partial(turn, masked=False), last
        )
        jax.lax.fori_loop(full_turns, turns, functools.partial(turn, masked=True), last)

    def by_blocks():
        for j in range(_AHEAD * _TURN):
            start_copy(j, j)
        whole = functools.partial(block_turn, masked=False)
        jax.lax.fori_loop(0, full_turns, whole, 0)
        local = functools.partial(block_turn, masked=True)
        jax.lax.fori_loop(full_turns, turns, local, 0)
        for t in range(_AHEAD):  # the copies started for the turns after the last
            for r in range(_TURN):
                wait_copy((turns + t) % (_AHEAD + 1) * _TURN + r)

    by_page = turns * _TURN >= _PAGE_COPY_MIN_BLOCKS * num_pages
    pl.when(by_page)(by_pages)
    pl.when(jnp.logical_not(by_page))(by_blocks)

    tiny = float(jnp.finfo(jnp.float32).tiny)
    token_of_row = jax.lax.broadcasted_iota(jnp.int32, (16, num_heads, head_dim), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (16, num_heads, head_dim), 2)

    if fused_epilogue:
        # Sylvester H[i, j] = (-1)^popcount(i & j), symmetric (H^T = H):
        # `msa_fp4.hadamard`'s entries, built once per program (no input).
        bits = jax.lax.broadcasted_iota(
            jnp.int32, (head_dim, head_dim), 0
        ) & jax.lax.broadcasted_iota(jnp.int32, (head_dim, head_dim), 1)
        shift = 1
        while shift < head_dim:
            bits = bits ^ jax.lax.shift_right_logical(bits, shift)
            shift *= 2
        hadamard_t = jnp.where((bits & 1) == 1, -1.0, 1.0).astype(jnp.bfloat16)

    def epilogue(out, total, t0):
        """msa_pairs_fused_epilogue: `msa_local_heads.attend_local_heads`'
        XLA glue on 16 tokens' normalized bf16 rows ``out [16 * H, D]`` (row
        t * H + h): rows with no slot seen (softmax sum 0, i.e. lse -inf, or
        NaN) zeroed, then ``out @ H^T / D`` (`msa_fp4.unrotate_output`: the
        bf16 products in one f32 MXU pass, the power-of-two scale, bf16), into
        the token-major rows ``[t, h * D + d]``."""
        out = jnp.where(total > 0.0, out, jnp.zeros_like(out))
        y = _dot(out, hadamard_t, 0, interpret) * (1.0 / head_dim)
        y = pltpu.einshape(
            "thd->htd", y.astype(out_vmem.dtype).reshape(16, num_heads, head_dim)
        )
        for h in range(num_heads):
            out_vmem[pl.ds(t0, 16), pl.ds(h * head_dim, head_dim)] = y[h]

    def finish(tile, carry):
        """128 tokens, 16 at a time: a group's rows are contiguous (t * H + h)."""
        lse = jnp.zeros((num_heads, head_dim), jnp.float32)
        for g in range(8):
            t0 = pl.multiple_of(tile * 128 + g * 16, 16)
            rows = pl.ds(pl.multiple_of(t0 * num_heads, 16 * num_heads), 16 * num_heads)
            total = jnp.broadcast_to(
                jnp.sum(sum_ref[rows, :], axis=1, keepdims=True),
                (16 * num_heads, head_dim),
            )
            out = out_ref[rows, :] * (1.0 / jnp.maximum(total, tiny))
            if fused_epilogue:
                epilogue(out.astype(out_vmem.dtype), total, t0)
            else:
                out_vmem[:, pl.ds(t0, 16), :] = pltpu.einshape(
                    "thd->htd",
                    out.astype(out_vmem.dtype).reshape(16, num_heads, head_dim),
                )
            # Token g * 16 + t's sum goes to lane g * 16 + t of its head's row:
            # a sum over the tokens' row tiles, no relayout.
            lse = lse + jnp.sum(
                jnp.where(
                    token_of_row + g * 16 == lane,
                    total.reshape(16, num_heads, head_dim),
                    0.0,
                ),
                axis=0,
            )
        lse_ref[:, pl.ds(pl.multiple_of(tile * 128, 128), 128)] = jnp.log(lse)
        return carry

    if fused_epilogue:
        lanes_at = (
            slice(None)
            if chunks_per_head == 0
            else pl.ds(
                pl.multiple_of(head * num_heads * head_dim, num_heads * head_dim),
                num_heads * head_dim,
            )
        )
        out_dst = out_hbm.at[pl.ds(chunk_id * chunk, chunk), lanes_at]
    else:
        out_dst = out_hbm.at[heads_at, pl.ds(chunk_id * chunk, chunk), :]
    out_copy = pltpu.make_async_copy(out_vmem, out_dst, copy_sems.at[2])
    # The previous chunk's output copy ran under this chunk's blocks.
    pl.when(program > 0)(out_copy.wait)
    jax.lax.fori_loop(0, chunk // 128, finish, 0)
    out_copy.start()
    pl.when(program == pl.num_programs(0) - 1)(out_copy.wait)


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "head",
        "k_scale_row",
        "v_scale_row",
        "q_head_major",
        "interpret",
        "unpack_hoist",
    ),
)
def _attention_lse_pairs(
    q: jax.Array,
    kv_cache: jax.Array,
    selected: jax.Array,
    local_page: jax.Array,
    local_limit: jax.Array,
    page_table: jax.Array,
    *,
    sm_scale: float,
    scale_cache: jax.Array,
    head: int = 0,
    k_scale_row: int = 0,
    v_scale_row: int = 1,
    q_head_major: bool = False,
    interpret: bool = False,
    unpack_hoist: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """`msa_sparse_attention_lse_pairs` with its levers given."""
    if not msa_attention_lse.MAX_FREE_BF16_QUERIES:
        raise ValueError(
            "page-major MSA prefill attention needs the max-free softmax "
            f"({msa_attention_lse.MAX_FREE_ENV}=1 and a score bound it accepts)"
        )
    if q.dtype.itemsize != 2:  # a token's queries are H / 2 f32 rows of bits
        raise ValueError(f"page-major MSA prefill attention: {q.dtype} queries")
    scale_cache, row0 = msa_fp4.split_scales(scale_cache)
    msa_attention.check_cache(kv_cache, scale_cache)
    num_heads, num_tokens, head_dim = (
        q.shape if q_head_major else q.shape[1::-1] + q.shape[2:]
    )
    if num_heads % _HEAD_ALIGN:  # zero query heads, dropped from the outputs
        extra = -num_heads % _HEAD_ALIGN
        out, lse = _attention_lse_pairs(
            jnp.pad(
                q,
                ((0, extra), (0, 0), (0, 0))
                if q_head_major
                else ((0, 0), (0, extra), (0, 0)),
            ),
            kv_cache,
            selected,
            local_page,
            local_limit,
            page_table,
            sm_scale=sm_scale,
            scale_cache=msa_fp4.with_row0(scale_cache, row0),
            head=head,
            k_scale_row=k_scale_row,
            v_scale_row=v_scale_row,
            q_head_major=q_head_major,
            interpret=interpret,
            unpack_hoist=unpack_hoist,
        )
        return out[:num_heads], lse[:num_heads]
    topk = selected.shape[1]
    # CHUNK_TOKENS at 16 query heads; fewer tokens per step with more heads.
    chunk = max(128, CHUNK_TOKENS * 16 // num_heads // 128 * 128)
    if num_tokens > MAX_CALL_TOKENS and MAX_CALL_TOKENS % chunk == 0:
        return _split_call(
            q,
            kv_cache,
            selected,
            local_page,
            local_limit,
            page_table,
            chunk=chunk,
            sm_scale=sm_scale,
            scale_cache=msa_fp4.with_row0(scale_cache, row0),
            head=head,
            k_scale_row=k_scale_row,
            v_scale_row=v_scale_row,
            q_head_major=q_head_major,
            interpret=interpret,
            unpack_hoist=unpack_hoist,
        )
    chunk = min(chunk, pl.cdiv(num_tokens, 128) * 128)
    num_chunks = pl.cdiv(num_tokens, chunk)
    pad = num_chunks * chunk - num_tokens
    q = jnp.pad(
        q, ((0, 0), (0, pad), (0, 0)) if q_head_major else ((0, pad), (0, 0), (0, 0))
    )
    selected = jnp.pad(selected, ((0, pad), (0, 0)), constant_values=-1)
    local_page = jnp.pad(local_page, (0, pad), constant_values=-1)
    local_limit = jnp.pad(local_limit, (0, pad))
    info, starts, page_keys, meta, limits = _plan(
        selected.reshape(num_chunks, chunk, topk),
        local_page.reshape(num_chunks, chunk),
        local_limit.astype(jnp.int32).reshape(num_chunks, chunk),
        page_table_lib.num_keys(page_table),
        num_heads,
    )
    plan = (info, starts, page_keys, meta, limits)
    out, lse = _pairs_call(
        q,
        kv_cache,
        scale_cache,
        row0,
        plan,
        page_table,
        num_heads=num_heads,
        chunk=chunk,
        grid=num_chunks,
        out_tokens=num_chunks * chunk,
        out_heads=num_heads,
        topk=topk,
        sm_scale=sm_scale,
        head=head,
        k_scale_row=k_scale_row,
        v_scale_row=v_scale_row,
        q_head_major=q_head_major,
        interpret=interpret,
        unpack_hoist=unpack_hoist,
    )
    return out[:, :num_tokens], lse[:, :num_tokens]


def _pairs_call(
    q,
    kv_cache,
    scale_cache,
    row0,
    plan,
    page_table,
    *,
    num_heads: int,
    chunk: int,
    grid: int,
    out_tokens: int,
    out_heads: int,
    topk: int,
    sm_scale: float,
    head: int,
    k_scale_row: int,
    v_scale_row: int,
    q_head_major: bool,
    interpret: bool,
    unpack_hoist: bool,
    chunks_per_head: int = 0,
    chunk0: int = 0,
    prev=None,
    fused_epilogue: bool = False,
):
    """The kernel's pallas_call over `grid` plan rows (`_plan` outputs
    `plan`), ``num_heads`` query heads a program: ``(out [out_heads,
    out_tokens, D], lse [out_heads, out_tokens])``. With `chunks_per_head`
    (`_attention_lse_pairs_heads`), programs run KV heads ``head + p //
    chunks_per_head`` on chunks ``chunk0 + p % chunks_per_head`` and `prev`
    (an earlier call's ``(out, lse)``) is updated in place. `fused_epilogue`
    (with `chunks_per_head`): out is the masked, unrotated token-major rows
    ``[out_tokens, out_heads * D]`` (`_kernel.epilogue`)."""
    info, starts, page_keys, meta, limits = plan
    head_dim = q.shape[-1]
    mask_mode = model_plan.value("msa_pairs_mask")  # read at trace time
    _, rows_per_page, packing, _ = kv_cache.shape
    row_width = 2 * head_dim
    if msa_fp4.page_tokens(kv_cache) != head_dim:
        # p (a lane per slot) sums into D-lane rows; K^T is a [D, D] tile.
        raise ValueError(
            f"{msa_fp4.page_tokens(kv_cache)} page slots: want one per lane of "
            f"head dim {head_dim}"
        )
    # Physical pages are read only through `page_table_lib.load` (DMA row
    # ids); the block words hold segment numbers. Only a packed (pt16) table
    # caps the cache at 2^16 pages; an int32 table takes any int32 page.
    if page_table_lib.is_packed(page_table) and kv_cache.shape[0] > (
        page_table_lib.MAX_PAGES
    ):
        raise ValueError(
            f"{kv_cache.shape[0]} cache pages: a packed table wants at most 2^16"
        )
    if chunk * topk >= 1 << _PAIR_BITS or chunk * topk % _COPY_WORDS:
        raise ValueError(
            f"{chunk} tokens x top-{topk} pairs: want fewer than 2^{_PAIR_BITS}, "
            f"in whole {_COPY_WORDS}-word copies"
        )
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    if chunks_per_head:
        lse_spec = pl.BlockSpec(
            (num_heads, chunk),
            lambda c, *_: (
                head + c // chunks_per_head, chunk0 + c % chunks_per_head
            ),
        )
    else:
        lse_spec = pl.BlockSpec((num_heads, chunk), lambda c, *_: (0, c))
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(grid,),
        in_specs=[any_spec] * (7 if prev is None else 9),
        out_specs=[any_spec, lse_spec],
        scratch_shapes=[
            pltpu.VMEM(((chunk + 1) * num_heads, head_dim), jnp.float32),
            pltpu.VMEM(
                (num_heads, chunk, head_dim)
                if q_head_major
                else (chunk, num_heads, head_dim),
                q.dtype,
            ),
            pltpu.VMEM(((chunk + 1) * num_heads, head_dim), jnp.float32),
            pltpu.VMEM(((chunk + 1) * num_heads, head_dim), jnp.float32),
            pltpu.VMEM(
                (chunk, num_heads * head_dim)
                if fused_epilogue
                else (num_heads, chunk, head_dim),
                q.dtype,
            ),
            pltpu.VMEM((_RING, 1, rows_per_page, packing, row_width), kv_cache.dtype),
            pltpu.VMEM((_RING, 1) + scale_cache.shape[1:], jnp.float32),
            pltpu.SMEM((chunk * topk + _COPY_WORDS,), jnp.int32),
            pltpu.SMEM((chunk * topk + _COPY_WORDS,), jnp.int32),
            pltpu.SMEM((chunk * topk + _COPY_WORDS,), jnp.int32),
            pltpu.SMEM(
                (
                    pl.cdiv((chunk + 1) * num_heads // _HEAD_ALIGN, _COPY_WORDS)
                    * _COPY_WORDS,
                ),
                jnp.int32,
            ),
            # Blocks: at most one per PAIR_BLOCK pairs plus one per segment,
            # the tail padding and the words a page writes past its own.
            pltpu.SMEM(
                (
                    chunk * topk
                    + chunk * topk // PAIR_BLOCK
                    + (_AHEAD + 2) * _TURN
                    + _LIST_UNROLL,
                ),
                jnp.int32,
            ),
            # unpack_hoist: the page segments' K^T (by_blocks: a turn's, in
            # the first _TURN) and V by bf16 slot.
            *(
                [pltpu.VMEM((_UNPACKED, head_dim, head_dim), jnp.bfloat16)] * 2
                if unpack_hoist
                else [pltpu.VMEM((_TURN, head_dim, head_dim), jnp.bfloat16)]
            ),
            pltpu.SemaphoreType.DMA((2, _RING)),
            pltpu.SemaphoreType.DMA((4,)),
        ],
    )
    kernel = _kernel if prev is None else _kernel_in_place
    out, lse = pl.pallas_call(
        functools.partial(
            kernel,
            sm_scale=sm_scale,
            head=head,
            k_row=k_scale_row + row0,
            v_row=v_scale_row + row0,
            q_head_major=q_head_major,
            interpret=interpret,
            unpack_hoist=unpack_hoist,
            **(
                dict(chunks_per_head=chunks_per_head, chunk0=chunk0)
                if chunks_per_head
                else {}
            ),
            **(dict(fused_epilogue=True) if fused_epilogue else {}),
            **(dict(mask_mode=mask_mode) if mask_mode != "off" else {}),
        ),
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct(
                (out_tokens, out_heads * head_dim)
                if fused_epilogue
                else (out_heads, out_tokens, head_dim),
                q.dtype,
            ),
            jax.ShapeDtypeStruct((out_heads, out_tokens), jnp.float32),
        ],
        input_output_aliases={} if prev is None else {9: 0, 10: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name="minimax_m3_msa_prefill_pairs",
    )(
        page_table,
        meta.reshape(-1),
        q,
        info,
        starts,
        page_keys,
        limits,
        kv_cache,
        scale_cache,
        *(() if prev is None else prev),
    )
    return out, lse


def _kernel_in_place(table_ref, meta_ref, q_hbm, info_hbm, starts_hbm, page_keys_hbm,
                     limit_hbm, kv_hbm, scale_hbm, prev_out, prev_lse, *rest, **kw):
    """`_kernel` of a call whose outputs alias the earlier call's
    (`prev_out`, `prev_lse`, unread)."""
    del prev_out, prev_lse
    _kernel(table_ref, meta_ref, q_hbm, info_hbm, starts_hbm, page_keys_hbm,
            limit_hbm, kv_hbm, scale_hbm, *rest, **kw)  # fmt: skip


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "heads_per_call",
        "q_head_major",
        "interpret",
        "unpack_hoist",
        "fused_epilogue",
    ),
)
def msa_sparse_attention_lse_pairs_heads(
    q: jax.Array,
    kv_cache: jax.Array,
    selected: jax.Array,
    local_page: jax.Array,
    local_limit: jax.Array,
    page_table: jax.Array,
    *,
    sm_scale: float,
    scale_cache: jax.Array,
    heads_per_call: int = 1,
    q_head_major: bool = False,
    interpret: bool = False,
    unpack_hoist: bool = False,
    fused_epilogue: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """`msa_sparse_attention_lse_pairs` of every KV head of a rank's cache
    rows (`msa_local_heads`, a TP 1 stage), head-major results in place:
    ``q [T, G * Hg, D]`` (``[G * Hg, T, D]`` with `q_head_major`; KV head
    ``h`` owns query heads ``[h * Hg, (h + 1) * Hg)``, cache columns and
    scale rows ``2 h``, ``2 h + 1``), ``selected [T, G, K]`` -> ``(out [G *
    Hg, T, D], lse [G * Hg, T] f32)``.

    The kernel reads each KV head's queries from the whole q and writes its
    rows of one out (no per-head q slices or concatenate), in calls of
    `heads_per_call` KV heads (msa_local_heads_pairs_merge: all of them,
    with one sort for every head's plan), each split at MAX_CALL_TOKENS
    rows as `_split_call` splits. A program runs the chunk, plan and kernel
    body of the per-head call: the same bits.

    `fused_epilogue` (msa_pairs_fused_epilogue, 4-bit caches with rotated
    queries): out is ``[T, G * Hg * D]`` token-major rows, the rows with lse
    -inf zeroed and unrotated (``out @ H^T / D``) in the kernel's finish:
    `msa_local_heads.attend_local_heads`' glue (mask, transpose,
    `msa_fp4.unrotate_output`) on the same bf16 values, no XLA pass after."""
    if not msa_attention_lse.MAX_FREE_BF16_QUERIES:
        raise ValueError(
            "page-major MSA prefill attention needs the max-free softmax "
            f"({msa_attention_lse.MAX_FREE_ENV}=1 and a score bound it accepts)"
        )
    if q.dtype.itemsize != 2:
        raise ValueError(f"page-major MSA prefill attention: {q.dtype} queries")
    scale_cache, row0 = msa_fp4.split_scales(scale_cache)
    msa_attention.check_cache(kv_cache, scale_cache)
    if q_head_major:
        all_heads, num_tokens, head_dim = q.shape
    else:
        num_tokens, all_heads, head_dim = q.shape
    num_kv, topk = selected.shape[1:]
    num_heads = all_heads // num_kv
    if (
        num_heads * num_kv != all_heads
        or num_heads % _HEAD_ALIGN
        or num_kv % heads_per_call
    ):
        raise ValueError(
            f"{all_heads} query heads over {num_kv} KV heads in calls of "
            f"{heads_per_call}"
        )
    # `_attention_lse_pairs`' chunk and splits.
    chunk = max(128, CHUNK_TOKENS * 16 // num_heads // 128 * 128)
    split = num_tokens > MAX_CALL_TOKENS and MAX_CALL_TOKENS % chunk == 0
    if not split:
        chunk = min(chunk, pl.cdiv(num_tokens, 128) * 128)
    num_chunks = pl.cdiv(num_tokens, chunk)
    pad = num_chunks * chunk - num_tokens
    q = jnp.pad(
        q, ((0, 0), (0, pad), (0, 0)) if q_head_major else ((0, pad), (0, 0), (0, 0))
    )
    selected = jnp.pad(selected, ((0, pad), (0, 0), (0, 0)), constant_values=-1)
    local_page = jnp.pad(local_page, (0, pad), constant_values=-1)
    local_limit = jnp.pad(local_limit, (0, pad)).astype(jnp.int32)
    per_split = MAX_CALL_TOKENS // chunk if split else num_chunks
    key_bound = page_table_lib.num_keys(page_table)
    prev = None
    for c0 in range(0, num_chunks, per_split):
        n = min(per_split, num_chunks - c0)
        rows = slice(c0 * chunk, (c0 + n) * chunk)
        for h0 in range(0, num_kv, heads_per_call):
            # Plan rows head-major: KV head h0 + i's chunk j at row i * n + j,
            # its pairs pick-major: tokens on lanes, so the head-major
            # transpose is one XLA pass from the token-major selection.
            keys = selected[rows, h0 : h0 + heads_per_call].reshape(
                n, chunk, heads_per_call, topk
            )
            plan = _plan(
                keys.transpose(2, 0, 3, 1).reshape(heads_per_call * n, topk, chunk),
                jnp.tile(local_page[rows].reshape(n, chunk), (heads_per_call, 1)),
                jnp.tile(local_limit[rows].reshape(n, chunk), (heads_per_call, 1)),
                key_bound,
                num_heads,
                pick_major=True,
            )
            prev = _pairs_call(
                q,
                kv_cache,
                scale_cache,
                row0,
                plan,
                page_table,
                num_heads=num_heads,
                chunk=chunk,
                grid=heads_per_call * n,
                out_tokens=num_chunks * chunk,
                out_heads=all_heads,
                topk=topk,
                sm_scale=sm_scale,
                head=h0,
                k_scale_row=2 * h0,
                v_scale_row=2 * h0 + 1,
                q_head_major=q_head_major,
                interpret=interpret,
                unpack_hoist=unpack_hoist,
                chunks_per_head=n,
                chunk0=c0,
                prev=prev,
                fused_epilogue=fused_epilogue,
            )
    out, lse = prev
    if pad:
        out = out[:num_tokens] if fused_epilogue else out[:, :num_tokens]
        lse = lse[:, :num_tokens]
    return out, lse



def msa_sparse_attention_lse_pairs(
    q: jax.Array,
    kv_cache: jax.Array,
    selected: jax.Array,
    local_page: jax.Array,
    local_limit: jax.Array,
    page_table: jax.Array,
    *,
    sm_scale: float,
    scale_cache: jax.Array,
    head: int = 0,
    k_scale_row: int = 0,
    v_scale_row: int = 1,
    q_head_major: bool = False,
    interpret: bool = False,
    unpack_hoist: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """`msa_attention_lse.msa_sparse_attention_lse` of a 4-bit cache with
    head-major results, page-major: ``q [T, H, D]`` (``[H, T, D]`` with
    `q_head_major`) attending cache-row KV head `head`, ``selected [T, K]``
    page keys (``-1`` padded), ``local_page`` / ``local_limit [T]`` ->
    ``(out [H, T, D], lse [H, T] f32)``. Needs the max-free softmax
    (`msa_attention_lse.MAX_FREE_BF16_QUERIES`).

    `unpack_hoist` (default: knob msa_prefill_pairs_unpack_hoist): chunks
    that copy each page once unpack its K^T and V to bf16 once, not per
    block. The same bits."""
    if unpack_hoist is None:
        unpack_hoist = bool(model_plan.value("msa_prefill_pairs_unpack_hoist"))
    return _attention_lse_pairs(
        q,
        kv_cache,
        selected,
        local_page,
        local_limit,
        page_table,
        sm_scale=sm_scale,
        scale_cache=scale_cache,
        head=head,
        k_scale_row=k_scale_row,
        v_scale_row=v_scale_row,
        q_head_major=q_head_major,
        interpret=interpret,
        unpack_hoist=unpack_hoist,
    )


def _split_call(
    q, kv_cache, selected, local_page, local_limit, page_table, *, chunk, **kw
):
    """`msa_sparse_attention_lse_pairs` of more than MAX_CALL_TOKENS rows as
    calls of MAX_CALL_TOKENS rows. The tail call is padded to whole `chunk`
    rows (no pages selected, as the kernel pads), so every call keeps the
    single call's grid steps and the outputs are the same bits."""
    tok_axis = 1 if kw["q_head_major"] else 0
    num_tokens = q.shape[tok_axis]
    outs, lses = [], []
    for start in range(0, num_tokens, MAX_CALL_TOKENS):
        n = min(MAX_CALL_TOKENS, num_tokens - start)
        pad = -n % chunk

        def rows(x, axis=0, fill=0, n=n, pad=pad, start=start):
            x = jax.lax.slice_in_dim(x, start, start + n, axis=axis)
            if pad:
                widths = [(0, 0)] * x.ndim
                widths[axis] = (0, pad)
                x = jnp.pad(x, widths, constant_values=fill)
            return x

        out, lse = msa_sparse_attention_lse_pairs(
            rows(q, tok_axis),
            kv_cache,
            rows(selected, fill=-1),
            rows(local_page, fill=-1),
            rows(local_limit),
            page_table,
            **kw,
        )
        outs.append(out[:, :n])
        lses.append(lse[:, :n])
    return jnp.concatenate(outs, axis=1), jnp.concatenate(lses, axis=1)
