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
"""Page-major MSA prefill attention over a 4-bit cache, with log-sum-exps
(the unified tree's kernel, kept beside `msa_prefill_pairs`' port of the
1P1D prefill campaign's kernel: `msa_prefill_pairs.msa_sparse_attention_lse_pairs`
runs this one unless TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_PM2 is on, so
TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_TURN / _CHUNK keep selecting its variants).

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
must number the head dim (p is summed in the lanes beside p @ v). Outputs match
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

from vllm_torchtpu.kernels import stacked as stacked_ops
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention,
    msa_attention_lse,
    msa_fp4,
)
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

# Tokens of a page scored together: 16 tokens x 16 query heads fill the
# MXU's 256 rows.
PAIR_BLOCK = 16
# Tokens per grid step: the step's queries (bf16), accumulators (f32) and
# outputs stay in VMEM, ~24 MiB at 16 query heads.
CHUNK_TOKENS = 1024
# Blocks per turn (`_kernel.turn`). Each block copies its own page; a turn
# waits for its blocks' copies and starts those _AHEAD turns on at its start,
# so no copy or wait splits its steps (a wait between steps serializes them).
# TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_TURN picks another count (`_turn_variant`).
_TURN = 12
# Turns ahead that a block's page copy starts: one turn left the copies'
# latency exposed (two turns ahead: -12% a call; three: no better).
_AHEAD = 2
# Page slots: this turn's and the _AHEAD turns' in flight. Block j takes slot
# j % _RING, so a turn's slots are its base slot plus static offsets.
_RING = (_AHEAD + 1) * _TURN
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
# Wide steps (TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK): the queries and outputs
# stream through VMEM in tiles of this many tokens, so a step's VMEM is its
# queries (bf16) and accumulators (f32) only, ~42 MiB at 2,048 tokens of 16
# query heads.
_STREAM_TILE = 128
_WIDE_VMEM_LIMIT_BYTES = 60 * 1024 * 1024
# TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_TURN parts besides a turn's block count.
_TURN_PARTS = ("xlukt", "sumacc")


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


def _wide_chunk(num_heads: int, num_tokens: int, topk: int, num_pages: int) -> int:
    """Tokens per wide grid step (TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK at 16
    query heads, read when the calling program is traced), or 0 for the
    default steps: a call no longer than one default step, or whose pairs or
    pages do not fit a block word at the wider step, keeps them."""
    from vllm_torchtpu import envs

    tokens = envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK
    default = max(128, CHUNK_TOKENS * 16 // num_heads // 128 * 128)
    if not tokens:
        return 0
    chunk = max(128, tokens * 16 // num_heads // _STREAM_TILE * _STREAM_TILE)
    chunk = min(chunk, pl.cdiv(num_tokens, _STREAM_TILE) * _STREAM_TILE)
    bits = _pair_bits(chunk * topk)
    if chunk <= default or num_pages > 1 << (31 - bits) or chunk * topk % _COPY_WORDS:
        return 0
    msa_attention_lse._proof(
        "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK",
        f"page-major MSA prefill in {chunk}-token steps at {num_heads} query heads",
    )
    return chunk


def _turn_variant() -> tuple[int, bool, bool]:
    """TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_TURN (read when the calling program is
    traced) -> ``(blocks per turn, xlu_kt, sum_acc)``; "" is ``(_TURN, False,
    False)``, the default kernel. The value joins parts with ``+``: a block
    count (default _TURN), ``xlukt`` (a block's K^T transposed on the XLU into
    VMEM, so QK^T pushes plain MXU weights) and ``sumacc`` (the softmax sum's
    per-slot parts in their own accumulator, added before p @ v is popped)."""
    from vllm_torchtpu import envs

    value = envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_TURN
    turn, parts = _TURN, set()
    for part in filter(None, (p.strip() for p in value.split("+"))):
        if part.isdigit() and int(part) > 0:
            turn = int(part)
        elif part in _TURN_PARTS:
            parts.add(part)
        else:
            raise ValueError(
                f"TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_TURN={value!r}: want a block "
                f"count and/or {'/'.join(_TURN_PARTS)} joined by '+'"
            )
    variant = (turn, "xlukt" in parts, "sumacc" in parts)
    if variant != (_TURN, False, False):
        msa_attention_lse._proof(
            "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_TURN",
            f"page-major MSA prefill: {turn}-block turns, "
            f"xlukt={variant[1]}, sumacc={variant[2]}",
        )
    return variant


def _pair_bits(words: int) -> int:
    """Bits of a block word's first pair: _PAIR_BITS, more for longer lists."""
    return max(_PAIR_BITS, words.bit_length())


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
    q_vmem,  # [(C + 1) * H, D] the chunk's queries, row t * H + h (token C: zeros)
    q_heads,  # [H, C, D] the chunk's queries as copied ([C, H, D] token-major)
    acc_ref,  # [2, (C + 1) * H, D]: row t * H + h: p @ v of token t, head h,
    # and its p summed by slot
    out_vmem,  # [H, C, D]
    kv_ring,
    scale_ring,
    info_smem,
    starts_smem,
    page_keys_smem,
    limit_smem,
    blocks_smem,  # a block's first pair | its physical page << _PAIR_BITS
    ring_sems,
    copy_sems,
    tile_sems,  # [2, 2] DMA: streamed query tiles, output tiles (wide steps)
    # With sum_acc: sum_ref [(C + 1) * H, D], the p summed by slot (acc_ref is
    # then [(C + 1) * H, D], p @ v only). With xlu_kt: kt_vmem [turn, D, S], a
    # turn's K^T (S == D).
    *extra,
    sm_scale: float,
    head: int,
    k_row: int,
    v_row: int,
    q_head_major: bool,
    interpret: bool,
    pair_bits: int = _PAIR_BITS,
    stream: bool = False,
    turn_blocks: int = _TURN,
    xlu_kt: bool = False,
    sum_acc: bool = False,
    split_q=None,
):
    """With `split_q` ``(rank_ref, q_peer_hbm)`` (`_split_kernel`), `q_hbm`
    holds this rank's ``Hl`` heads and `q_peer_hbm` the other rank's of a
    DCP 2 pair: they copy into heads ``[rank * Hl, (rank + 1) * Hl)`` and
    ``[(1 - rank) * Hl, (2 - rank) * Hl)`` of `q_heads`, the bytes of the
    pair's heads in rank order (head-major, default steps only)."""
    extra = list(extra)
    sum_ref = extra.pop(0) if sum_acc else None
    kt_vmem = extra.pop(0) if xlu_kt else None
    chunk_id = pl.program_id(0)
    num_heads, chunk = lse_ref.shape
    head_dim = q_vmem.shape[-1]
    page_size = msa_fp4.data_rows(kv_ring.shape[2]) * msa_fp4.TOKENS_PER_WORD
    num_pairs = meta_ref[3 * chunk_id]
    num_pages = meta_ref[3 * chunk_id + 1]
    full_pages = num_pages - meta_ref[3 * chunk_id + 2]

    tokens_at = pl.ds(chunk_id * chunk, chunk)

    def q_tile(i):
        """Streamed query tile i (_STREAM_TILE tokens) into buffer i % 2."""
        at = pl.ds(chunk_id * chunk + i * _STREAM_TILE, _STREAM_TILE)
        return pltpu.make_async_copy(
            q_hbm.at[:, at] if q_head_major else q_hbm.at[at],
            q_heads.at[i % 2],
            tile_sems.at[0, i % 2],
        )

    if split_q is not None:
        rank_ref, q_peer_hbm = split_q
        rank = rank_ref[0]
        own_heads = q_hbm.shape[0]
        q_copies = [
            pltpu.make_async_copy(
                q_hbm.at[:, tokens_at],
                q_heads.at[pl.ds(rank * own_heads, own_heads)],
                copy_sems.at[0],
            ),
            pltpu.make_async_copy(
                q_peer_hbm.at[:, tokens_at],
                q_heads.at[pl.ds((1 - rank) * own_heads, own_heads)],
                tile_sems.at[0, 0],
            ),
        ]
    elif stream:
        q_copies = [q_tile(0)]
    elif q_head_major:  # head by head; `transpose_queries` makes them token-major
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

    acc_ref[...] = jnp.zeros_like(acc_ref)
    if sum_acc:
        sum_ref[...] = jnp.zeros_like(sum_ref)

    def wait_list(i, carry):
        list_copy(info_hbm, info_smem, 0).wait()  # the source only sizes it
        return carry

    jax.lax.fori_loop(0, sum(copies), wait_list, 0)

    row_width = kv_ring.shape[-1]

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

    # The blocks: up to PAIR_BLOCK pairs of one page each.
    def list_pages(lo, hi, count):
        """The blocks of pages [lo, hi) from word `count` on, two pages a step
        (their loads overlap); -> the count after them."""

        def two(i, count):
            pages = []
            for u in range(2):
                page = lo + 2 * i + u
                real = page < hi
                first, end = starts_smem[page], starts_smem[page + 1]
                phys = page_table_lib.load(
                    table_ref, jnp.where(real, page_keys_smem[page], 0)
                )
                blocks = jax.lax.shift_right_logical(end - first + PAIR_BLOCK - 1, 4)
                pages.append((first | phys << pair_bits, jnp.where(real, blocks, 0)))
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
    pad_phys = page_table_lib.load(table_ref, 0)

    def pad(lo, hi, pair):
        def one(j, carry):
            blocks_smem[j] = pair | pad_phys << pair_bits
            return carry

        jax.lax.fori_loop(lo, hi, one, 0)

    full_count = list_pages(0, full_pages, 0)
    full_turns = (full_count + turn_blocks - 1) // turn_blocks
    pad(full_count, full_turns * turn_blocks, starts_smem[full_pages])
    local_count = list_pages(full_pages, num_pages, full_turns * turn_blocks)
    turns = (local_count + turn_blocks - 1) // turn_blocks
    pad(local_count, (turns + _AHEAD) * turn_blocks + 1, num_pairs)

    def start_copy(j, slot):
        """Block j's page into ring slot `slot` (padding blocks: page 0)."""
        for copy in page_copies(slot, blocks_smem[j] >> pair_bits):
            copy.start()

    def transpose_queries(i, carry):
        tile = pl.ds(pl.multiple_of(i * 16, 16), 16)
        rows = pl.ds(pl.multiple_of(i * 16 * num_heads, 16 * num_heads), 16 * num_heads)
        if q_head_major:
            q = pltpu.einshape("htd->thd", q_heads[:, tile])
        else:
            q = q_heads[tile]
        q_vmem[rows] = q.reshape(16 * num_heads, head_dim)
        return carry

    def stream_queries(i, carry):
        """Query tile i (copied while tile i - 1 was transposed), token-major."""
        buf = i % 2
        q_tile(i).wait()

        @pl.when(i + 1 < chunk // _STREAM_TILE)
        def _():
            q_tile(i + 1).start()

        for g in range(_STREAM_TILE // 16):
            t0 = pl.multiple_of(i * _STREAM_TILE + g * 16, 16)
            rows = pl.ds(pl.multiple_of(t0 * num_heads, 16 * num_heads), 16 * num_heads)
            if q_head_major:
                q = pltpu.einshape("htd->thd", q_heads[buf, :, pl.ds(g * 16, 16)])
            else:
                q = q_heads[buf, pl.ds(g * 16, 16)]
            q_vmem[rows] = q.reshape(16 * num_heads, head_dim)
        return carry

    if stream:
        jax.lax.fori_loop(0, chunk // _STREAM_TILE, stream_queries, 0)
    else:
        for copy in q_copies:
            copy.wait()
        jax.lax.fori_loop(0, chunk // 16, transpose_queries, 0)
    dummy_rows = pl.ds(chunk * num_heads, num_heads)
    q_vmem[dummy_rows] = jnp.zeros((num_heads, head_dim), q_vmem.dtype)
    slot_lane = jax.lax.broadcasted_iota(jnp.int32, (num_heads, page_size), 1)
    scale = sm_scale * _LOG2_E

    def block(j):
        """Block j's first pair and pair count: blocks cut the pairs in order."""
        mask = (1 << pair_bits) - 1
        base = blocks_smem[j] & mask
        return base, (blocks_smem[j + 1] & mask) - base

    def half(slot, lanes):
        """K (lanes 0) or V (lanes 1) of the page in ring slot `slot`, bf16."""
        words = kv_ring.at[slot].bitcast(jnp.uint32)[0, :, 0, :]
        return pltpu.bitcast(
            words[:, lanes * head_dim : (lanes + 1) * head_dim], jnp.int4
        ).astype(jnp.bfloat16)

    def scales(slot):
        sk = scale_ring[slot, 0, k_row : k_row + 1, :]
        sv = scale_ring[slot, 0, v_row : v_row + 1, :]
        return jnp.where(jnp.isfinite(sk), sk, 0.0), jnp.where(
            jnp.isfinite(sv), sv, 0.0
        )

    def wait_copy(slot):
        for copy in page_copies(slot, 0):  # the source only sizes the wait
            copy.wait()

    def scores(j, slot, r):
        """Block j's tokens' first rows (past its pairs: the dummy token's) and
        raw scores (block r of its turn)."""
        base, size = block(j)
        tokens = [
            pl.multiple_of(
                jnp.where(b < size, info_smem[base + b], chunk * num_heads), num_heads
            )
            for b in range(PAIR_BLOCK)
        ]
        q = jnp.concatenate(
            [q_vmem[pl.ds(t, num_heads)] for t in tokens],
            axis=0,
        )
        # Row b * H + h: token b, head h.
        if xlu_kt:
            # K^T through VMEM, transposed on the XLU: the dot then pushes
            # plain MXU weights instead of reading K as transposed weights.
            kt_vmem[r] = jnp.transpose(half(slot, 0))
            return _dot(q, kt_vmem[r], 0, interpret), tokens
        return _dot(q, half(slot, 0), 1, interpret), tokens

    def values(raw, tokens, slot, masked):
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
        if sum_acc:
            # p's per-slot parts of the softmax sum (summed over slots once, in
            # `finish`) go to their own accumulator before p @ v is popped, so
            # the block keeps fewer rows live.
            add_rows(sum_ref, p, tokens)
            return _dot((p * sv).astype(jnp.bfloat16), half(slot, 1), 0, interpret)
        # Lanes 0 .. D - 1: the V-scaled p @ v; the rest: p itself, the softmax
        # sum's per-slot parts (summed over slots once, in `finish`).
        o = _dot((p * sv).astype(jnp.bfloat16), half(slot, 1), 0, interpret)
        return jnp.concatenate([o, p], axis=1)

    def add_rows(ref, out, tokens):
        """A block's rows into its tokens' accumulator rows of `ref` (sum_acc)."""
        rows_at = [pl.ds(t, num_heads) for t in tokens]
        old = [ref[r, :] for r in rows_at]  # every load before any store (`add`)
        for b, (r, acc) in enumerate(zip(rows_at, old)):
            ref[r, :] = acc + out[b * num_heads : (b + 1) * num_heads]

    def add(out, tokens):
        """A block's rows into its tokens' accumulators."""
        if sum_acc:
            add_rows(acc_ref, out, tokens)
            return
        rows_at = [pl.ds(t, num_heads) for t in tokens]
        # Every load before any store: a page's tokens are distinct, and only
        # padding pairs share a row (the dummy token's: it gathers junk, p = 1
        # in whole-page blocks, and is never read).
        old = [(acc_ref.at[0][r, :], acc_ref.at[1][r, :]) for r in rows_at]
        for b, (r, (o_acc, o_sum)) in enumerate(zip(rows_at, old)):
            rows_b = out[b * num_heads : (b + 1) * num_heads]
            acc_ref.at[0][r, :] = o_acc + rows_b[:, :head_dim]
            acc_ref.at[1][r, :] = o_sum + rows_b[:, head_dim:]

    # A turn: _TURN blocks, each scored, exponentiated, multiplied and added
    # in one step (the steps schedule as one region, so one block's matmuls
    # overlap another's vector work). Block j's page goes to slot j % _RING,
    # copied _AHEAD turns before; a turn waits for its pages and starts the
    # copies _AHEAD turns on, so no copy or wait splits its steps.
    def turn(k, carry, masked):
        first = k * turn_blocks
        base = k % (_AHEAD + 1) * turn_blocks
        ahead = (k + _AHEAD) % (_AHEAD + 1) * turn_blocks
        for r in range(turn_blocks):
            wait_copy(base + r)
        for r in range(turn_blocks):
            start_copy(first + _AHEAD * turn_blocks + r, ahead + r)
        for r in range(turn_blocks):
            raw, tokens = scores(first + r, base + r, r)
            add(values(raw, tokens, base + r, masked), tokens)
        return carry

    for j in range(_AHEAD * turn_blocks):
        start_copy(j, j)
    jax.lax.fori_loop(0, full_turns, functools.partial(turn, masked=False), 0)
    jax.lax.fori_loop(full_turns, turns, functools.partial(turn, masked=True), 0)
    for t in range(_AHEAD):  # the copies started for the turns after the last
        for r in range(turn_blocks):
            wait_copy((turns + t) % (_AHEAD + 1) * turn_blocks + r)

    tiny = float(jnp.finfo(jnp.float32).tiny)
    token_of_row = jax.lax.broadcasted_iota(jnp.int32, (16, num_heads, head_dim), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (16, num_heads, head_dim), 2)

    def out_tile(tile):
        """Streamed output tile `tile` from buffer tile % 2 (wide steps)."""
        return pltpu.make_async_copy(
            out_vmem.at[tile % 2],
            out_hbm.at[:, pl.ds(chunk_id * chunk + tile * _STREAM_TILE, _STREAM_TILE)],
            tile_sems.at[1, tile % 2],
        )

    def finish(tile, carry):
        """128 tokens, 16 at a time: a group's rows are contiguous (t * H + h)."""
        if stream:  # the buffer's previous tile has gone out

            @pl.when(tile >= 2)
            def _():
                out_tile(tile - 2).wait()

        lse = jnp.zeros((num_heads, head_dim), jnp.float32)
        for g in range(8):
            t0 = pl.multiple_of(tile * 128 + g * 16, 16)
            rows = pl.ds(pl.multiple_of(t0 * num_heads, 16 * num_heads), 16 * num_heads)
            total = jnp.broadcast_to(
                jnp.sum(
                    sum_ref[rows, :] if sum_acc else acc_ref.at[1][rows, :],
                    axis=1,
                    keepdims=True,
                ),
                (16 * num_heads, head_dim),
            )
            out = (acc_ref[rows, :] if sum_acc else acc_ref.at[0][rows, :]) * (
                1.0 / jnp.maximum(total, tiny)
            )
            out = pltpu.einshape(
                "thd->htd", out.astype(out_vmem.dtype).reshape(16, num_heads, head_dim)
            )
            if stream:
                out_vmem[tile % 2, :, pl.ds(g * 16, 16), :] = out
            else:
                out_vmem[:, pl.ds(t0, 16), :] = out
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
        if stream:
            out_tile(tile).start()
        return carry

    if stream:
        tiles = chunk // _STREAM_TILE
        jax.lax.fori_loop(0, tiles, finish, 0)
        for tile in range(max(0, tiles - 2), tiles):
            out_tile(tile).wait()
        return

    out_copy = pltpu.make_async_copy(
        out_vmem, out_hbm.at[:, pl.ds(chunk_id * chunk, chunk), :], copy_sems.at[2]
    )
    # The previous chunk's output copy ran under this chunk's blocks.
    pl.when(chunk_id > 0)(out_copy.wait)
    jax.lax.fori_loop(0, chunk // 128, finish, 0)
    out_copy.start()
    pl.when(chunk_id == pl.num_programs(0) - 1)(out_copy.wait)


def _split_kernel(table_ref, meta_ref, rank_ref, q_hbm, q_peer_hbm, *refs, **kw):
    """`_kernel` over a DCP 2 pair's queries as two arrays (`split_q`)."""
    return _kernel(
        table_ref, meta_ref, q_hbm, *refs, split_q=(rank_ref, q_peer_hbm), **kw
    )


def _join_heads(q, q_peer, rank, q_head_major: bool):
    """A DCP 2 pair's query heads in rank order from this rank's `q` and the
    other's `q_peer` (as `msa_dcp._gather_heads` builds them)."""
    axis = 0 if q_head_major else 1
    both = jnp.concatenate([q, q_peer, q], axis=axis)
    return jax.lax.dynamic_slice_in_dim(
        both, jnp.asarray(rank, jnp.int32) * q.shape[axis], 2 * q.shape[axis], axis
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "head",
        "k_scale_row",
        "v_scale_row",
        "q_head_major",
        "interpret",
        "scale_share",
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
    q_peer: jax.Array | None = None,
    rank: jax.Array | None = None,
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """`msa_attention_lse.msa_sparse_attention_lse` of a 4-bit cache with
    head-major results, page-major: ``q [T, H, D]`` (``[H, T, D]`` with
    `q_head_major`) attending cache-row KV head `head`, ``selected [T, K]``
    page keys (``-1`` padded), ``local_page`` / ``local_limit [T]`` ->
    ``(out [H, T, D], lse [H, T] f32)``. Needs the max-free softmax
    (`msa_attention_lse.MAX_FREE_BF16_QUERIES`).

    With `q_peer` (TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_SPLIT_Q), `q` holds this
    rank's query heads of a DCP 2 pair, `q_peer` the other rank's and `rank`
    (int32 scalar) this rank: the heads are those of `_join_heads` (the pair's
    in rank order), copied into the kernel's query buffer from the two arrays
    (head-major, default steps), else joined first. Same bits.

    With `layer`, kv_cache and the scale pages are ``[L, ...]`` layer stacks
    read at `layer` in place (`kernels.stacked`)."""
    if not msa_attention_lse.MAX_FREE_BF16_QUERIES:
        raise ValueError(
            "page-major MSA prefill attention needs the max-free softmax "
            f"({msa_attention_lse.MAX_FREE_ENV}=1 and a score bound it accepts)"
        )
    scale_cache, row0 = msa_fp4.split_scales(scale_cache)
    if layer is not None:
        stacked_ops.check_dtype(jnp.float32, scale_cache)
    kv_view = kv_cache if layer is None else stacked_ops.layer_view(kv_cache)
    scale_view = scale_cache if layer is None else stacked_ops.layer_view(scale_cache)
    msa_attention.check_cache(kv_view, scale_view)
    if q_peer is not None:
        if rank is None:
            raise ValueError("q_peer needs this rank's index")
        heads, tokens = (
            (2 * q.shape[0], q.shape[1]) if q_head_major else (2 * q.shape[1], q.shape[0])
        )
        if (
            not q_head_major
            or heads % _HEAD_ALIGN
            or _wide_chunk(heads, tokens, selected.shape[1], kv_view.shape[0])
        ):
            q, q_peer = _join_heads(q, q_peer, rank, q_head_major), None
    num_heads, num_tokens, head_dim = (
        q.shape if q_head_major else q.shape[1::-1] + q.shape[2:]
    )
    if q_peer is not None:
        num_heads *= 2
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
            layer=layer,
            scale_share=scale_share,
        )
        return out[:num_heads], lse[:num_heads]
    topk = selected.shape[1]
    turn_blocks, xlu_kt, sum_acc = _turn_variant()
    ring = (_AHEAD + 1) * turn_blocks
    wide = _wide_chunk(num_heads, num_tokens, topk, kv_view.shape[0])
    # CHUNK_TOKENS at 16 query heads; fewer tokens per step with more heads.
    chunk = wide or max(128, CHUNK_TOKENS * 16 // num_heads // 128 * 128)
    chunk = min(chunk, pl.cdiv(num_tokens, 128) * 128)
    pair_bits = _pair_bits(chunk * topk) if wide else _PAIR_BITS
    num_chunks = pl.cdiv(num_tokens, chunk)
    pad = num_chunks * chunk - num_tokens
    q = jnp.pad(
        q, ((0, 0), (0, pad), (0, 0)) if q_head_major else ((0, pad), (0, 0), (0, 0))
    )
    if q_peer is not None:
        q_peer = jnp.pad(q_peer, ((0, 0), (0, pad), (0, 0)))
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
    _, rows_per_page, packing, _ = kv_view.shape
    row_width = 2 * head_dim
    if msa_fp4.page_tokens(kv_view) != head_dim:
        # p (a lane per slot) is summed in the accumulator beside p @ v.
        raise ValueError(
            f"{msa_fp4.page_tokens(kv_view)} page slots: want one per lane of "
            f"head dim {head_dim}"
        )
    if kv_view.shape[0] > page_table_lib.MAX_PAGES:
        raise ValueError(f"{kv_view.shape[0]} cache pages: want at most 2^16")
    if chunk * topk >= 1 << pair_bits or chunk * topk % _COPY_WORDS:
        raise ValueError(
            f"{chunk} tokens x top-{topk} pairs: want fewer than 2^{pair_bits}, "
            f"in whole {_COPY_WORDS}-word copies"
        )
    # Wide steps stream their queries and outputs in tiles (two buffers each).
    q_tokens = _STREAM_TILE if wide else chunk
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    split = q_peer is not None
    prefetch = (page_table, meta.reshape(-1))
    if split:
        prefetch += (jnp.asarray(rank, jnp.int32).reshape(1),)
    num_prefetch = len(prefetch)
    if layer is not None:
        prefetch += (stacked_ops.layer_index(layer),)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=len(prefetch),
        grid=(num_chunks,),
        in_specs=[any_spec] * (8 if split else 7),
        out_specs=[
            any_spec,
            pl.BlockSpec((num_heads, chunk), lambda c, *_: (0, c)),
        ],
        scratch_shapes=[
            pltpu.VMEM(((chunk + 1) * num_heads, head_dim), q.dtype),
            pltpu.VMEM(
                ((2,) if wide else ())
                + (
                    (num_heads, q_tokens, head_dim)
                    if q_head_major
                    else (q_tokens, num_heads, head_dim)
                ),
                q.dtype,
            ),
            pltpu.VMEM(
                (() if sum_acc else (2,)) + ((chunk + 1) * num_heads, head_dim),
                jnp.float32,
            ),
            pltpu.VMEM(
                ((2,) if wide else ()) + (num_heads, q_tokens, head_dim), q.dtype
            ),
            pltpu.VMEM((ring, 1, rows_per_page, packing, row_width), kv_cache.dtype),
            pltpu.VMEM((ring, 1) + scale_view.shape[1:], jnp.float32),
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
                    + (_AHEAD + 2) * turn_blocks
                    + _LIST_UNROLL,
                ),
                jnp.int32,
            ),
            pltpu.SemaphoreType.DMA((2, ring)),
            pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((2, 2)),
        ]
        + (
            [pltpu.VMEM(((chunk + 1) * num_heads, head_dim), jnp.float32)]
            if sum_acc
            else []
        )
        + (
            [pltpu.VMEM((turn_blocks, head_dim, head_dim), jnp.bfloat16)]
            if xlu_kt
            else []
        ),
    )
    kernel = functools.partial(
        _split_kernel if split else _kernel,
        sm_scale=sm_scale,
        head=head,
        k_row=k_scale_row + row0,
        v_row=v_scale_row + row0,
        q_head_major=q_head_major,
        interpret=interpret,
        pair_bits=pair_bits,
        stream=bool(wide),
        turn_blocks=turn_blocks,
        xlu_kt=xlu_kt,
        sum_acc=sum_acc,
    )
    if layer is not None:
        # inputs after the scalar prefetch: q, [q_peer,] info, starts,
        # page_keys, limits, kv, scales (scale stack row = layer // scale_share)
        kernel = stacked_ops.layer_kernel(
            kernel,
            num_prefetch,
            (6, (7, scale_share)) if split else (5, (6, scale_share)),
        )
    out, lse = pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct((num_heads, num_chunks * chunk, head_dim), q.dtype),
            jax.ShapeDtypeStruct((num_heads, num_chunks * chunk), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_WIDE_VMEM_LIMIT_BYTES if wide else _VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name="minimax_m3_msa_prefill_pairs",
    )(
        *prefetch,
        q,
        *((q_peer,) if split else ()),
        info,
        starts,
        page_keys,
        limits,
        kv_cache,
        scale_cache,
    )
    return out[:, :num_tokens], lse[:, :num_tokens]
