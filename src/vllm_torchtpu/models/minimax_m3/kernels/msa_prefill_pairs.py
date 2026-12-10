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
copied two turns ahead. The plan (XLA) decodes each pair into its token's row,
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

from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention,
    msa_attention_lse,
    msa_fp4,
)
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

# Tokens of a page scored together: 16 tokens x 16 query heads fill the
# MXU's 256 rows.
PAIR_BLOCK = 16
# Tokens per grid step: the step's queries (as copied, and in f32 rows strided
# like the accumulators), accumulators (f32) and outputs stay in VMEM, ~34 MiB
# at 16 query heads.
CHUNK_TOKENS = 1024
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
# per-row work below, 48 ran 0.3-2.6% under 32 (64: no better than 48).
_TURN = 48
# Turns ahead that a block's page copy starts: one turn left the copies'
# latency exposed (two turns ahead: -12% a call; three: no better).
_AHEAD = 2
# Page slots. Copied by page, segment g of a chunk goes to slot g % _RING, once
# for all its blocks (a turn's pages, and the _AHEAD turns' in flight, are at
# most one per block); copied by block, block j takes slot j % ((_AHEAD + 1) *
# _TURN).
_RING = 1 << ((_AHEAD + 1) * _TURN).bit_length()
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
    """TPU_MINIMAX_M3_MSA_PREFILL_PAIRS when the page-major kernel can run,
    else 0 (read when the calling program is traced): it needs the max-free
    softmax at bf16 queries, which a model whose score bound is too large
    refuses (`msa_attention_lse.configure_max_free`); the tiles then run, and
    say so."""
    from vllm_torchtpu import envs

    value = envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS
    if value and not msa_attention_lse.MAX_FREE_BF16_QUERIES:
        msa_attention_lse._proof(
            "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS",
            "page-major MSA prefill attention off: the max-free softmax is off",
        )
        return 0.0
    return value


def _tok_bits(chunk: int) -> int:
    return max(1, (chunk - 1).bit_length())


def _plan(
    keys: jax.Array,
    local_page: jax.Array,
    local_limit: jax.Array,
    key_bound: int,
    heads: int,
):
    """Each chunk's (page, token) pairs sorted by page, the local pairs (the
    ones some token sees only in part) after all others: ``keys [N, C, K]``
    (page keys, ``-1`` none), ``local_page`` / ``local_limit [N, C]`` ->
    ``info [N, C * K + _COPY_WORDS]`` (each sorted pair's ``token * heads``;
    past the pairs, the dummy token ``C``), ``starts [N, C * K + _COPY_WORDS]``
    (each page segment's first pair, a page's local pairs a segment of their
    own; the chunk's pair count from its segment count on), ``page_keys``
    (each segment's page key), ``meta [N, 3]`` (pairs, segments, local
    segments) and the visible slots by row (`_limit_rows`). One unsigned sort
    operand: nothing is gathered (an XLA gather of the limits by token cost
    ~0.8 ms a call)."""
    n, c, k = keys.shape
    bits = _tok_bits(c)
    key_bits = max(1, (key_bound - 1).bit_length())
    if key_bits + bits + 1 > 31:
        raise ValueError(f"{key_bound} page keys x {c} tokens do not fit a 31-bit pair")
    width = c * k
    tok = jnp.arange(c, dtype=jnp.int32)[None, :, None]
    local = keys == local_page[..., None]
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
    sort takes about half the time of a two-operand one, so when both fit 31
    bits they sort as one unsigned word ``index << key bits | key`` (never the
    all-ones word that marks no page)."""
    key_bits = max(1, (key_bound - 1).bit_length())
    if _tok_bits(index.shape[-1]) + key_bits > 31:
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
    out_hbm,  # [H, N * C, D] (HBM)
    lse_ref,  # [H, C] block
    # Scratch
    q_vmem,  # [(C + 1) * H, D] f32: token t's queries' bits at rows t * H + [0, H / 2)
    # (indexed like the accumulators; token C: zeros)
    q_heads,  # [H, C, D] the chunk's queries as copied ([C, H, D] token-major)
    out_ref,  # [(C + 1) * H, D]: row t * H + h: p @ v of token t, head h
    sum_ref,  # [(C + 1) * H, D]: its p summed by slot
    out_vmem,  # [H, C, D]
    kv_ring,
    scale_ring,
    info_smem,
    starts_smem,
    page_keys_smem,
    limit_smem,
    blocks_smem,  # a block's first pair | its physical page << _PAIR_BITS
    kt_vmem,  # [_TURN, D, S] a turn's K^T (S == D: page slots number the head dim)
    ring_sems,
    copy_sems,
    *,
    sm_scale: float,
    head: int,
    k_row: int,
    v_row: int,
    q_head_major: bool,
    interpret: bool,
):
    chunk_id = pl.program_id(0)
    num_heads, chunk, head_dim = out_vmem.shape
    q_dtype = out_vmem.dtype
    data_rows = msa_fp4.data_rows(kv_ring.shape[2])
    page_size = data_rows * msa_fp4.TOKENS_PER_WORD
    num_pairs = meta_ref[3 * chunk_id]
    num_pages = meta_ref[3 * chunk_id + 1]
    full_pages = num_pages - meta_ref[3 * chunk_id + 2]

    tokens_at = pl.ds(chunk_id * chunk, chunk)
    if q_head_major:  # head by head; `transpose_queries` makes them token-major
        q_copies = [
            pltpu.make_async_copy(q_hbm.at[:, tokens_at], q_heads, copy_sems.at[0])
        ]
    else:
        q_copies = [
            pltpu.make_async_copy(q_hbm.at[tokens_at], q_heads, copy_sems.at[0])
        ]
    for copy in q_copies:
        copy.start()

    def list_copy(src, dst, i):
        return pltpu.make_async_copy(
            src.at[chunk_id, pl.ds(i * _COPY_WORDS, _COPY_WORDS)],
            dst.at[pl.ds(i * _COPY_WORDS, _COPY_WORDS)],
            copy_sems.at[1],
        )

    copies = []
    for src, dst, words in (
        (info_hbm, info_smem, num_pairs + PAIR_BLOCK),  # a block reads 16 words
        (starts_hbm, starts_smem, num_pages + 1),
        (page_keys_hbm, page_keys_smem, num_pages),
        (limit_hbm, limit_smem, (chunk + 1) * num_heads // _HEAD_ALIGN),
    ):
        count = (words + _COPY_WORDS - 1) // _COPY_WORDS

        def start(i, carry, src=src, dst=dst):
            list_copy(src, dst, i).start()
            return carry

        jax.lax.fori_loop(0, count, start, 0)
        copies.append(count)

    out_ref[...] = jnp.zeros_like(out_ref)
    sum_ref[...] = jnp.zeros_like(sum_ref)

    def wait_list(i, carry):
        list_copy(info_hbm, info_smem, 0).wait()  # the source only sizes it
        return carry

    jax.lax.fori_loop(0, sum(copies), wait_list, 0)

    row_width = kv_ring.shape[-1]

    ring_mask = kv_ring.shape[0] - 1

    def page_copies(slot, phys):
        return (
            pltpu.make_async_copy(
                kv_hbm.at[pl.ds(phys, 1), :, :, pl.ds(head * row_width, row_width)],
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
        (their loads overlap); -> the count after them."""

        def two(i, count):
            pages = []
            for u in range(2):
                page = lo + 2 * i + u
                real = page < hi
                first, end = starts_smem[page], starts_smem[page + 1]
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

    # One list: the blocks that see whole pages, padded (no pairs) to a whole
    # number of turns, then the local ones (their pairs sort last), padded to
    # a whole number of turns and those whose pages the last turn copies.
    # Padding blocks (no pairs) name the page before them, so they copy nothing
    # (none before: segment -1, a slot they read junk from and store nothing).
    def pad(lo, hi, pair, page):
        def one(j, carry):
            blocks_smem[j] = pair | page << _PAIR_BITS
            return carry

        jax.lax.fori_loop(lo, hi, one, 0)

    full_count = list_pages(0, full_pages, 0)
    full_turns = (full_count + _TURN - 1) // _TURN
    pad(full_count, full_turns * _TURN, starts_smem[full_pages], full_pages - 1)
    local_count = list_pages(full_pages, num_pages, full_turns * _TURN)
    turns = (local_count + _TURN - 1) // _TURN
    pad(local_count, (turns + _AHEAD) * _TURN + 1, num_pairs, num_pages - 1)

    def last_page(k):
        """Turn k's last page segment (-1 before the first turn)."""
        j = jnp.maximum(k * _TURN + _TURN - 1, 0)
        return jnp.where(
            k < 0, -1, jax.lax.shift_right_arithmetic(blocks_smem[j], _PAIR_BITS)
        )

    def phys_of(g):
        """Page segment g's physical page (clamped to the chunk's segments)."""
        key = page_keys_smem[jnp.clip(g, 0, jnp.maximum(num_pages - 1, 0))]
        return page_table_lib.load(table_ref, jnp.where(num_pages > 0, key, 0))

    def start_copy(j, slot):
        """Block j's page into ring slot `slot` (per-block copies)."""
        g = jax.lax.shift_right_arithmetic(blocks_smem[j], _PAIR_BITS)
        for c in page_copies(slot, phys_of(g)):
            c.start()

    def start_pages(lo, hi):
        """Page segments (lo, hi] into their ring slots; each step looks the
        next page up while it copies its own."""

        def copy(g):
            for c in page_copies(g & ring_mask, phys_of(g)):
                c.start()

        def two(i, carry):  # two pages a step: their lookups overlap
            g = lo + 1 + 2 * i
            copy(g)
            copy(g + 1)
            return carry

        jax.lax.fori_loop(0, (hi - lo) // 2, two, 0)
        pl.when((hi - lo) % 2 == 1)(lambda: copy(hi))

    def wait_pages(lo, hi):
        def two(i, carry):
            g = lo + 1 + 2 * i
            wait_copy(g & ring_mask)
            wait_copy((g + 1) & ring_mask)
            return carry

        jax.lax.fori_loop(0, (hi - lo) // 2, two, 0)
        pl.when((hi - lo) % 2 == 1)(lambda: wait_copy(hi & ring_mask))

    for copy in q_copies:
        copy.wait()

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
        sk = scale_ring[slot, 0, k_row : k_row + 1, :]
        sv = scale_ring[slot, 0, v_row : v_row + 1, :]
        return jnp.where(jnp.isfinite(sk), sk, 0.0), jnp.where(
            jnp.isfinite(sv), sv, 0.0
        )

    def wait_copy(slot):
        for copy in page_copies(slot, 0):  # the source only sizes the wait
            copy.wait()

    def scores(j, r, slot=None):
        """Block j's tokens' first rows, raw scores, pair count and page slot
        (by default its page segment's)."""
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
        kt_vmem[r] = jnp.transpose(half(slot, 0))
        return _dot(q, kt_vmem[r], 0, interpret), tokens, size, slot

    def values(raw, tokens, size, slot, masked):
        """A block's softmax numerators p (local blocks: masked to the slots
        each token sees) and p @ v."""
        sk, sv = scales(slot)
        s = raw * (sk * scale)  # K scales per slot: a lane
        if masked:
            s = jnp.concatenate(
                [
                    jnp.where(
                        slot_lane
                        < limit_smem[
                            jax.lax.shift_right_logical(tokens[b], _ROW_SHIFT)
                        ],
                        s[b * num_heads : (b + 1) * num_heads],
                        -jnp.inf,
                    )
                    for b in range(PAIR_BLOCK)
                ],
                axis=0,
            )
        p = jnp.exp2(s)
        # p's per-slot parts of the softmax sum (summed over slots once, in
        # `finish`) go to their own accumulator before p @ v is popped, so the
        # block keeps fewer rows live (2-3% a call).
        add(sum_ref, p, tokens, size)
        return _dot((p * sv).astype(jnp.bfloat16), half(slot, 1), 0, interpret)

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
    def turn(k, carry, masked):
        first = k * _TURN
        wait_pages(last_page(k - 1), last_page(k))
        start_pages(last_page(k + _AHEAD - 1), last_page(k + _AHEAD))
        for r in range(_TURN):
            raw, tokens, size, slot = scores(first + r, r)
            add(out_ref, values(raw, tokens, size, slot, masked), tokens, size)
        return carry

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
            add(out_ref, values(raw, tokens, size, slot, masked), tokens, size)
        return carry

    def by_pages():
        start_pages(-1, last_page(_AHEAD - 1))
        jax.lax.fori_loop(0, full_turns, functools.partial(turn, masked=False), 0)
        jax.lax.fori_loop(full_turns, turns, functools.partial(turn, masked=True), 0)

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
            out_vmem[:, pl.ds(t0, 16), :] = pltpu.einshape(
                "thd->htd", out.astype(out_vmem.dtype).reshape(16, num_heads, head_dim)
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

    out_copy = pltpu.make_async_copy(
        out_vmem, out_hbm.at[:, pl.ds(chunk_id * chunk, chunk), :], copy_sems.at[2]
    )
    # The previous chunk's output copy ran under this chunk's blocks.
    pl.when(chunk_id > 0)(out_copy.wait)
    jax.lax.fori_loop(0, chunk // 128, finish, 0)
    out_copy.start()
    pl.when(chunk_id == pl.num_programs(0) - 1)(out_copy.wait)


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "head",
        "k_scale_row",
        "v_scale_row",
        "q_head_major",
        "interpret",
    ),
)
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
) -> tuple[jax.Array, jax.Array]:
    """`msa_attention_lse.msa_sparse_attention_lse` of a 4-bit cache with
    head-major results, page-major: ``q [T, H, D]`` (``[H, T, D]`` with
    `q_head_major`) attending cache-row KV head `head`, ``selected [T, K]``
    page keys (``-1`` padded), ``local_page`` / ``local_limit [T]`` ->
    ``(out [H, T, D], lse [H, T] f32)``. Needs the max-free softmax
    (`msa_attention_lse.MAX_FREE_BF16_QUERIES`)."""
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
        out, lse = msa_sparse_attention_lse_pairs(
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
        )
        return out[:num_heads], lse[:num_heads]
    topk = selected.shape[1]
    # CHUNK_TOKENS at 16 query heads; fewer tokens per step with more heads.
    chunk = max(128, CHUNK_TOKENS * 16 // num_heads // 128 * 128)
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
    _, rows_per_page, packing, _ = kv_cache.shape
    row_width = 2 * head_dim
    if msa_fp4.page_tokens(kv_cache) != head_dim:
        # p (a lane per slot) sums into D-lane rows; K^T is a [D, D] tile.
        raise ValueError(
            f"{msa_fp4.page_tokens(kv_cache)} page slots: want one per lane of "
            f"head dim {head_dim}"
        )
    if kv_cache.shape[0] > page_table_lib.MAX_PAGES:
        raise ValueError(f"{kv_cache.shape[0]} cache pages: want at most 2^16")
    if chunk * topk >= 1 << _PAIR_BITS or chunk * topk % _COPY_WORDS:
        raise ValueError(
            f"{chunk} tokens x top-{topk} pairs: want fewer than 2^{_PAIR_BITS}, "
            f"in whole {_COPY_WORDS}-word copies"
        )
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(num_chunks,),
        in_specs=[any_spec] * 7,
        out_specs=[
            any_spec,
            pl.BlockSpec((num_heads, chunk), lambda c, *_: (0, c)),
        ],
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
            pltpu.VMEM((num_heads, chunk, head_dim), q.dtype),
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
            # the two lists' padding and the words a page writes past its own.
            pltpu.SMEM(
                (
                    chunk * topk
                    + chunk * topk // PAIR_BLOCK
                    + (_AHEAD + 2) * _TURN
                    + _LIST_UNROLL,
                ),
                jnp.int32,
            ),
            pltpu.VMEM((_TURN, head_dim, head_dim), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2, _RING)),
            pltpu.SemaphoreType.DMA((3,)),
        ],
    )
    out, lse = pl.pallas_call(
        functools.partial(
            _kernel,
            sm_scale=sm_scale,
            head=head,
            k_row=k_scale_row + row0,
            v_row=v_scale_row + row0,
            q_head_major=q_head_major,
            interpret=interpret,
        ),
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct((num_heads, num_chunks * chunk, head_dim), q.dtype),
            jax.ShapeDtypeStruct((num_heads, num_chunks * chunk), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
            # The turn loop is bound by its scalar slots; spreading the critical
            # nodes over the schedule ran the call 0.6-1.4% faster (same outputs).
            flags={"XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True},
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
    )
    return out[:, :num_tokens], lse[:, :num_tokens]
