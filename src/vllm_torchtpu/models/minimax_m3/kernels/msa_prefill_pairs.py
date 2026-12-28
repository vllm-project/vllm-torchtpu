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
copied a turn ahead. The plan decodes each pair into its token's row and
lays the words out block-major (a block's rows past its pairs name a dummy
token), so the kernel loads one word per row and stores every row unmasked;
it sorts the local pairs (a token's own page, seen in part) after all others:
only their blocks mask slots.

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
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention,
    msa_attention_lse,
    msa_fp4,
    sp_quant_rows,
)
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

# Tokens of a page scored together: 16 tokens x 16 query heads fill the
# MXU's 256 rows.
PAIR_BLOCK = 16
# Tokens per grid step at 16 query heads: the step's queries, accumulators (f32)
# and outputs stay in VMEM. A chunk sorts and blocks its own pairs, so a page
# its tokens share costs a segment (and a part-filled block) in every chunk
# that sees it. Token-major queries whose heads fill whole bf16 sublane tiles
# are copied as they are and their rows then take the outputs (`_kernel`
# `direct`), ~47 MiB at 2048 tokens; other queries go through a staging copy
# and strided rows, in half as many tokens.
CHUNK_TOKENS = 2048
# (Padded) blocks per page segment from which a chunk copies each page once (a
# loop step per run, `_RUN`) rather than each block's page (a turn's
# straight-line copies), through a page table: served selections ran page by
# page 2-5% faster at 3.2-4 blocks a segment, block by block 1.5-4% faster at
# 1.3-1.8. With an identity table pages are always copied by page.
_PAGE_COPY_MIN_BLOCKS = 2
# Blocks per turn (`_kernel.turn`). Copied by block, each block copies its own
# page; a turn waits for its blocks' copies and starts those _AHEAD turns on
# at its start, so no copy or wait splits its steps (a wait between steps
# serializes them).
# A turn fills and drains its MXU pipeline once: at 16 query heads, 24 blocks
# a turn ran 5-8% under 12 and 32 another 3% under 24; with the leaner
# per-row work below, 48 ran 0.3-2.6% under 32; with the page copies in runs,
# 96 (one turn ahead) ran 3% under 48 (128: no better than 96).
_TURN = 96
# Local (masked) blocks a step (`_kernel.local_step`), a divisor of _TURN. A
# chunk of page-aligned tokens has 4 local blocks per 64 of its tokens, 32 at
# 512 tokens a core, so 32-block steps run no padding blocks there; a step
# costs ~2% more per block than half a turn (48): 0.2-1.9% faster a call at
# 512, 1024, 2048 and 2x2048 tokens a core, 0.1-0.3% slower at 1536 and 2x1536.
_LOCAL_STEP = 32
assert _TURN % _LOCAL_STEP == 0, (_TURN, _LOCAL_STEP)
# Page segments copied together (copied by page): segments [g, g + _RUN) of
# a run start g (a multiple of _RUN) go to ring slots [g, g + _RUN) % _RING in
# one copy when their pages are consecutive in the cache (the head-parallel
# rounds' buffer pages of a request's blocks are, and every context page is
# a segment of a long chunk), else page by page; one wait takes them all.
# Runs of 16 ran 0-2% faster than runs of 8 (32: no better than 16).
_RUN = 16
# Turns ahead that a block's page copy starts: at 48 blocks a turn, one turn
# left the copies' latency exposed (two turns ahead: -12% a call; three: no
# better); at 96, two turns ahead ran 1.5% over one.
_AHEAD = 1
# Page slots. Copied by page, segment g of a chunk goes to slot g % _RING, once
# for all its blocks (a turn's pages, and the _AHEAD turns' in flight, are at
# most one per block, and a run's at most _RUN - 1 more); copied by block,
# block j takes slot j % ((_AHEAD + 1) * _TURN).
_RING = 1 << ((_AHEAD + 1) * _TURN + _RUN - 1).bit_length()
# Words per copy of the pair lists into SMEM.
_COPY_WORDS = 1024
# A pair's index in its chunk's list (a block word: first pair | page segment
# << it). A chunk holds at most 2^(_PAIR_BITS - 1) pairs, so its segments are
# fewer and the int32 word stays non-negative.
_PAIR_BITS = 16
# Query heads per kernel call are padded to a multiple of this: a token's
# rows (t * H + h) must start on an f32 sublane tile.
_HEAD_ALIGN = 8
# A token's first row >> this indexes its visible slots (`_limit_rows`).
_ROW_SHIFT = _HEAD_ALIGN.bit_length() - 1
_NONE = jnp.iinfo(jnp.int32).max
_LOG2_E = math.log2(math.e)
_VMEM_LIMIT_BYTES = 52 * 1024 * 1024
# Tiles after which `_kernel`'s finish waits a finished tile's output copies.
_OUT_LAG = 2
# Sent outputs as token rows (`_kernel`'s `rows`): tokens per run of the row
# split (one bf16 sublane tile, so a run lands as whole tiles), and the
# finish's staging slots (a slot is rewritten once its copies are waited).
ROWS_RUN = 16
_ROWS_SLOTS = _OUT_LAG + 1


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


def always(threshold: float) -> bool:
    """Whether `threshold` (on) sends every call page-major: a 16-token tile
    holds at least the pages any one of its tokens selects, so
    `msa_attention_lse.union_inflation` is never under 1, and a dispatch on it
    under a threshold below 1 is decided before it runs (a call whose sampled
    tiles select nothing, which the kernel takes as well, is the only one it
    would keep on the tiles)."""
    return 0 < threshold < 1


def _tok_bits(chunk: int) -> int:
    return max(1, (chunk - 1).bit_length())


# Pairs a plan tile holds: a chunk's pairs sort as [128, 128] tiles (`_plan_sort`).
_TILE = 128
_TILE_PAIRS = _TILE * _TILE
_SIGN = jnp.iinfo(jnp.int32).min
# A pair word (< 2^30, `_plan`) plus this is the bit pattern of a normal
# positive f32, which orders as the word: `_plan_sort` sorts them with f32
# min and max (an op each; an int32 one is a compare and a select). No pair:
# this one, above all of them.
_SORT_OFFSET = 1 << 23
_SORT_NONE = 0x7F000000
# Marks a segment start's distance to its rank (`_plan_move`): above any distance.
_MOVES = 1 << 16
# Words of `_plan`'s meta a chunk: pairs, page segments, local segments, full
# blocks and the end of the local blocks (padded to a whole turn).
_META = 5
# Words of the block-major token list a turn reads (`_kernel`'s list windows).
_TURN_WORDS = _TURN * PAIR_BLOCK
# Block-major list words the plan writes a step (`_plan_expand`): one tile.
_PAD_TILE = _TILE_PAIRS
# A token word fits these bits of an expanding list word (`_plan_expand`).
_WORD_BITS = 15
# A plan's token list larger than this is written to HBM, tile by tile through
# _STAGE VMEM slots as the plan builds it: prefill_pairs copies it a window at
# a time from either memory, and XLA moved larger VMEM lists to HBM after the
# plan anyway (served 2 x 2048 tokens: 4.6 MB, a 2.2 us copy; 1.2 us at 1.7 MB;
# a 1.2 MB list stayed).
_HBM_LIST_BYTES = 3 << 19
_STAGE = 4


def _list_in_hbm(words: int) -> bool:
    """Whether a plan's token list of `words` words goes to HBM."""
    return words * 4 > _HBM_LIST_BYTES


def _padded_words(chunk: int, topk: int, key_bound: int) -> int:
    """Words of a chunk's block-major token list (`_plan`): its most turns
    (a block per PAIR_BLOCK pairs and per segment, segments at most the
    pairs and the local and other keys, a turn of padding between the full
    and the local blocks) and the _AHEAD turns' windows past them, in whole
    `_PAD_TILE` tiles."""
    pairs = chunk * topk
    blocks = pairs // PAIR_BLOCK + min(pairs, 2 * key_bound)
    turns = pl.cdiv(blocks, _TURN) + 1
    return pl.cdiv((turns + _AHEAD) * _TURN_WORDS, _PAD_TILE) * _PAD_TILE


def _plan(
    keys: jax.Array,
    local_page: jax.Array,
    key_bound: int,
    heads: int,
    interpret: bool = False,
):
    """Each chunk's (page, token) pairs sorted by page, the local pairs (the
    ones some token sees only in part) after all others: ``keys [N, C, K]``
    (page keys, ``-1`` none), ``local_page [N, C]`` -> ``tokens [N *
    _padded_words]`` (the sorted pairs' ``token * heads``, block-major:
    block j of the block list at words ``[PAIR_BLOCK j, PAIR_BLOCK (j +
    1))``, the words past its pairs the dummy token ``C``; written up to the
    chunk's last turn; in HBM when large, `_list_in_hbm`), ``page_keys [N *
    (C * K + _COPY_WORDS)]`` (each page segment's page key, a page's local
    pairs a segment of their own),
    ``blocks`` (the kernel's block list, `_plan_blocks`) of the same shape,
    chunk after chunk, and ``meta [N * _META]``. One kernel (`_plan_kernel`)."""
    n, c, k = keys.shape
    bits = _tok_bits(c)
    key_bits = max(1, (key_bound - 1).bit_length())
    if key_bits + bits + 1 > 30:
        raise ValueError(f"{key_bound} page keys x {c} tokens do not fit a 30-bit pair")
    width = c * k
    if width % _COPY_WORDS:
        raise ValueError(f"{c} tokens x top-{k}: want whole {_COPY_WORDS}-word copies")
    # Whole (8, 128) tiles of keys; padded tokens and slots select nothing.
    c_pad, k_pad = -c % _TILE, -k % 8
    keys = jnp.pad(keys, ((0, 0), (0, c_pad), (0, k_pad)), constant_values=-1)
    local_page = jnp.pad(local_page, ((0, 0), (0, c_pad)), constant_values=-1)
    tiles = 1 << max(
        0, (pl.cdiv(keys.shape[1] * keys.shape[2], _TILE_PAIRS) - 1).bit_length()
    )
    if c * heads >= 1 << _WORD_BITS:
        raise ValueError(
            f"{c} tokens x {heads} rows: token words past {_WORD_BITS} bits"
        )
    out_rows = (width + _COPY_WORDS) // _TILE
    out = jax.ShapeDtypeStruct((n, out_rows, _TILE), jnp.int32)
    padded_words = _padded_words(c, k, key_bound)
    tokens_shape = (n * padded_words // _TILE, _TILE)
    if to_hbm := _list_in_hbm(n * padded_words):
        tokens_out = pltpu.HBM(tokens_shape, jnp.int32)
        tokens_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    else:
        tokens_out = jax.ShapeDtypeStruct(tokens_shape, jnp.int32)
        tokens_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    flat_rows = tiles * _TILE + _WINDOW_ROWS
    tokens, page_keys, blocks, meta = pl.pallas_call(
        functools.partial(
            _plan_kernel,
            chunk=c,
            width=width,
            key_bits=key_bits,
            heads=heads,
            tiles=tiles,
            padded_words=padded_words,
            to_hbm=to_hbm,
        ),
        in_specs=[vmem, vmem],
        out_specs=[tokens_spec, vmem, vmem, pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_shape=[
            tokens_out,
            out,
            out,
            jax.ShapeDtypeStruct((_META * n,), jnp.int32),
        ],
        scratch_shapes=[
            pltpu.VMEM((n, tiles, _TILE, _TILE), jnp.float32),
            pltpu.VMEM((3, n, tiles, _TILE, _TILE), jnp.int32),
            pltpu.VMEM((_long_rows(tiles), _TILE), jnp.int32),
            pltpu.VMEM((_long_rows(tiles), _TILE), jnp.int32),
            pltpu.VMEM((_STAGE if to_hbm else 1, _TILE, _TILE), jnp.int32),
            pltpu.SemaphoreType.DMA((_STAGE,)),
            pltpu.SMEM((1,), jnp.int32),
            pltpu.VMEM((flat_rows, _TILE), jnp.int32),
            pltpu.VMEM((flat_rows, _TILE), jnp.int32),
        ],
        interpret=interpret,
        name="minimax_m3_msa_prefill_plan",
    )(keys, local_page[:, None])
    # [N, rows, 128] in (8, 128) tiles is the flat order: the reshapes are free.
    return tokens.reshape(-1), page_keys.reshape(-1), blocks.reshape(-1), meta


def _plan_kernel(
    keys_ref,  # [N, C, K] page keys (-1 none), K a multiple of 8, C of 128
    local_ref,  # [N, 1, C] each token's own page
    tokens_ref,  # [N * padded_words / 128, 128] (`_plan`)
    page_keys_ref,  # [N, C * K / 128 + 8, 128]
    blocks_ref,
    meta_ref,  # [N * _META]
    scratch,  # [N, G, 128, 128]
    chunk_ref,  # [3, N, G, 128, 128]
    long_key_ref,  # [_long_rows(G), 128] (`_plan_moves_long`)
    long_dist_ref,
    stage_ref,  # [_STAGE, 128, 128] token tiles on their way to HBM (to_hbm)
    stage_sems,
    count_ref,  # [1] SMEM: token tiles started (to_hbm)
    *expand_scratch,  # `_plan_expand`'s
    chunk: int,
    width: int,
    key_bits: int,
    heads: int,
    tiles: int,
    padded_words: int,
    to_hbm: bool,
):
    """The plan of every chunk at once. The pairs are words ``(local << key
    bits | key) << token bits | token`` in [128, 128] tiles; flat index ``i``
    of a tile's word is ``lane * 128 + row`` (layout A) or, transposed, ``row
    * 128 + lane`` (layout B, the outputs' order), so that every compare and
    every move is between sublanes or between vregs, never across lanes."""
    n, c, k = keys_ref.shape
    count_ref[0] = 0

    def copy(slot, row=0):
        return pltpu.make_async_copy(
            stage_ref.at[slot], tokens_ref.at[pl.ds(row, _TILE)], stage_sems.at[slot]
        )

    def emit(row, w):
        # Token tile `row` of the list to its rows.
        if not to_hbm:
            tokens_ref[pl.ds(row, _TILE)] = w
            return
        # Through a ring of _STAGE slots, each slot's copy waited before the
        # slot takes the next tile.
        i = count_ref[0]
        slot = i % _STAGE
        pl.when(i >= _STAGE)(lambda: copy(slot).wait())
        stage_ref[slot] = w
        copy(slot, row).start()
        count_ref[0] = i + 1

    bits = _tok_bits(chunk)
    lanes = jax.lax.broadcasted_iota(jnp.int32, (8, _TILE), 1)
    # Each 128 tokens' keys transposed here (slots on sublanes, tokens on
    # lanes): an XLA transpose of the token-major keys took 6 us a call.
    keys_t = [
        jnp.stack([keys_ref[i, _TILE * t : _TILE * (t + 1), :].T for i in range(n)])
        for t in range(c // _TILE)
    ]
    words = []
    for g in range(k // 8):
        for t in range(c // _TILE):
            key = keys_t[t][:, 8 * g : 8 * g + 8]
            local = key == local_ref[:, :, _TILE * t : _TILE * (t + 1)]
            word = (local.astype(jnp.int32) << key_bits | key) << bits | (
                _TILE * t + lanes
            )
            words.append(jnp.where(key >= 0, word + _SORT_OFFSET, _SORT_NONE))
    fill = tiles * _TILE // 8 - len(words)
    words += [jnp.full((n, 8, _TILE), _SORT_NONE, jnp.int32)] * fill
    x = jnp.concatenate(words, axis=1).reshape(n, tiles, _TILE, _TILE)
    x = jax.lax.bitcast_convert_type(x, jnp.float32)
    x = jax.lax.bitcast_convert_type(_plan_sort(x, scratch), jnp.int32)
    # word ^ sign sorts signed as word does unsigned; none sorts last.
    x = jnp.where(x == _SORT_NONE, _NONE, (x - _SORT_OFFSET) ^ _SIGN)

    shape = (1, 1, _TILE, _TILE)
    rows = jax.lax.broadcasted_iota(jnp.int32, shape, 2)
    cols = jax.lax.broadcasted_iota(jnp.int32, shape, 3)
    tile = jax.lax.broadcasted_iota(jnp.int32, (1, tiles, 1, 1), 1)
    valid = x != _NONE
    pair = x ^ _SIGN
    segment = jax.lax.shift_right_logical(pair, bits)
    # The previous pair in A: row r - 1; row 0: the last row of the lane
    # before; a tile's first pair: the last of the tile before.
    up = pltpu.roll(segment, 1, 2)
    prev = jnp.where(rows == 0, pltpu.roll(up, 1, 3), up)
    if tiles > 1:
        prev = jnp.where(
            (rows == 0) & (cols == 0),
            jnp.concatenate([prev[:, -1:], prev[:, :-1]], 1),
            prev,
        )
    first = (tile == 0) & (rows == 0) & (cols == 0)
    new = valid & (first | (segment != prev))
    local_new = new & (jax.lax.shift_right_logical(segment, key_bits) == 1)
    shift = _plan_rank_shifts(new)
    page_key = segment & ((1 << key_bits) - 1)
    # Each segment start moves toward its rank, its distance bit by bit from
    # the lowest (no two collide), along A's rows, then B's, then tiles.
    # Values a roll brings round past the chunk's end come from its first
    # d words, which never move d.
    for b in range(min(7, (width - 1).bit_length())):
        up_by = functools.partial(_plan_flat_up, d=1 << b)
        shift, page_key = _plan_move(shift, page_key, 1 << b, up_by)
    shift, page_key, pair, valid, starts = (
        _plan_transpose(v)
        for v in (shift, page_key, pair, valid.astype(jnp.int32), new.astype(jnp.int32))
    )
    for b in range(7, (width - 1).bit_length()):
        if b < 14:
            up_by = functools.partial(_plan_rows_up, m=1 << (b - 7))
        else:
            up_by = functools.partial(_plan_tiles_up, m=1 << (b - 14))
        shift, page_key = _plan_move(shift, page_key, 1 << b, up_by)

    flat_rows = tiles * _TILE
    index = (tile * _TILE + rows) * _TILE + cols  # layout B
    info = jnp.where(valid != 0, (pair & ((1 << bits) - 1)) * heads, chunk * heads)
    out_rows = width // _TILE
    tail = (page_keys_ref.shape[1] - out_rows, _TILE)
    for i in range(n):  # counts first: the loop below reads them from SMEM
        meta_ref[_META * i] = jnp.sum(valid[i])
        meta_ref[_META * i + 1] = jnp.sum(new[i].astype(jnp.int32))
        meta_ref[_META * i + 2] = jnp.sum(local_new[i].astype(jnp.int32))
    # Each chunk's lists in a loop over the chunks, its inputs from VMEM: one
    # copy of their code whatever the chunk count. A token word (< 2^_WORD_BITS)
    # carries its segment start and local bits above it.
    chunk_ref[0] = shift & (_MOVES - 1)
    chunk_ref[1] = page_key
    local = jax.lax.shift_right_logical(pair, bits + key_bits) & valid
    chunk_ref[2] = info | (starts & valid) << _WORD_BITS | local << (_WORD_BITS + 1)

    def one(i, carry):
        num_pairs = meta_ref[_META * i]
        num_pages = meta_ref[_META * i + 1]
        num_local = meta_ref[_META * i + 2]
        page = index[0] < num_pages
        seg_first = jnp.where(page, index[0] + chunk_ref[0, i], num_pairs)
        block_list = functools.partial(
            _plan_block_list,
            blocks_ref.at[i],
            meta_ref,
            _META * i + 3,
            num_pairs=num_pairs,
            num_pages=num_pages,
            full_pages=num_pages - num_local,
        )
        # A list that fits _LIST_ROWS rows (its blocks, at most one a segment
        # more than the pairs fill, and its padding) is built on those rows
        # alone: the kernel reads no word past it. Served lists hold 1.7K-3.4K
        # words a chunk, against room for the 2 x 16K pairs on 3 tiles.
        bound = num_pairs // PAIR_BLOCK + num_pages + (_AHEAD + 2) * _TURN + 1
        small = bound <= _LIST_ROWS * _TILE
        word = chunk_ref[2, i]
        tokens = word & ((1 << _WORD_BITS) - 1)
        lists = _plan_expand_lists(
            tokens,
            jax.lax.shift_right_logical(word, _WORD_BITS) & 1,
            index[0],
            dummy=chunk * heads,
        )
        # The block list on those rows whatever its length, in one region
        # with the token lists' segment scan above, so that their serial move
        # chains interleave; a longer list then overwrites it.
        block_list(seg_first[:1, :_LIST_ROWS])
        pl.when(jnp.logical_not(small))(
            functools.partial(
                block_list, seg_first, long_refs=(long_key_ref, long_dist_ref)
            )
        )
        keys_out = jnp.where(page, chunk_ref[1, i], (1 << key_bits) - 1)
        page_keys_ref[i, :out_rows] = keys_out.reshape(flat_rows, _TILE)[:out_rows]
        page_keys_ref[i, out_rows:] = jnp.zeros(tail, jnp.int32)
        _plan_expand(
            emit,
            meta_ref,
            blocks_ref.at[i],
            *expand_scratch,
            chunk_index=i,
            tokens=tokens,
            local=jax.lax.shift_right_logical(word, _WORD_BITS + 1),
            lists=lists,
            dummy=chunk * heads,
            padded_words=padded_words,
        )
        return carry

    jax.lax.fori_loop(0, n, one, 0)
    if to_hbm:
        for slot in range(_STAGE):  # the copies still in flight
            pl.when(slot < count_ref[0])(lambda slot=slot: copy(slot).wait())


def _plan_expand_lists(tokens, starts, index, *, dummy):
    """Each pair of a chunk's sorted ``tokens`` (`_plan_expand`): whether it
    is one, its offset in its block and its block (each segment's pairs from
    a new block)."""
    valid = tokens != dummy
    first = jnp.where(starts != 0, index, -1)
    for b in range((tokens.size - 1).bit_length()):  # each pair's segment start
        first = jnp.maximum(first, _plan_b_down(first, 1 << b, -1))
    offset = (index - first) & (PAIR_BLOCK - 1)
    opens = (valid & (offset == 0)).astype(jnp.int32)
    return valid, offset, _plan_b_exclusive_sums(opens) + opens - 1


# Rows past a chunk's pairs in `_plan_expand`'s flat lists: a window of a tile
# from any pair reads a row past it.
_WINDOW_ROWS = _TILE + 8


def _plan_expand(
    emit,  # emit(row, tile): a token tile to its rows of the list (`_plan_kernel`)
    meta_ref,
    blocks_ref,  # [rows, 128] the chunk's block list (`_plan_blocks`)
    at_ref,  # [G * 128 + _WINDOW_ROWS, 128] flat
    word_ref,  # the same
    *,
    chunk_index,
    tokens,  # [G, 128, 128] layout B: each sorted pair's token word, then dummies
    local,  # 1 at the local segments' pairs
    lists,  # `_plan_expand_lists` of the tokens
    dummy,
    padded_words,
):
    """The chunk's block-major token list (`_plan`) into ``tokens_ref``, up
    to its last turn. Pair i goes to word ``PAIR_BLOCK * block + i % ...``
    of its block (the block list's order: a segment's pairs from its first
    block, the local blocks from the padded end of the full ones). Its
    distance up never falls along the pairs, so tile by tile (from the first
    pair the tile takes) each pair moves its distance bit by bit from the
    highest, no two colliding (the reverse of a compaction), and the words
    no pair reaches keep the dummy token. Tiles are independent: two run a
    loop step, so that their serial move chains interleave."""
    flat_rows = tokens.size // _TILE
    valid, offset, block = lists
    full_blocks = meta_ref[_META * chunk_index + 3]
    end = meta_ref[_META * chunk_index + 4]
    local_gap = (full_blocks + _TURN - 1) // _TURN * _TURN - full_blocks
    none = jnp.iinfo(jnp.int32).max
    at = jnp.where(valid, PAIR_BLOCK * (block + local * local_gap) + offset, none)
    at_ref[:flat_rows] = at.reshape(flat_rows, _TILE)
    at_ref[flat_rows:] = jnp.full((_WINDOW_ROWS, _TILE), none, jnp.int32)
    word_ref[:flat_rows] = tokens.reshape(flat_rows, _TILE)
    word_ref[flat_rows:] = jnp.full((_WINDOW_ROWS, _TILE), dummy, jnp.int32)

    shape = (_TILE, _TILE)
    lanes = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    flat = jax.lax.broadcasted_iota(jnp.int32, shape, 0) * _TILE + lanes
    row0 = chunk_index * padded_words // _TILE

    def words(t):
        """Tile t's words: each pair moved to its place, its token word."""
        base = t * _PAD_TILE
        # The tile's first pair: its first block's (a padding block names the
        # pair after the blocks before it), so every pair before it lands
        # below the tile.
        first_row = pl.multiple_of(t * (_PAD_TILE // PAIR_BLOCK // _TILE), 8)
        lo = blocks_ref[pl.ds(first_row, 8), :][0, 0] & ((1 << _PAIR_BITS) - 1)
        row, lane = lo // _TILE, lo % _TILE

        def window(ref):  # flat words [lo, lo + _PAD_TILE) of ref
            shift = (_TILE - lane) % _TILE
            here = pltpu.roll(ref[pl.ds(row, _TILE), :], shift, 1)
            nxt = pltpu.roll(ref[pl.ds(row + 1, _TILE), :], shift, 1)
            return jnp.where(lanes < _TILE - lane, here, nxt)

        to = window(at_ref)
        # No word: the sign bit alone, which no distance bit tests.
        empty = jnp.iinfo(jnp.int32).min
        word = jnp.where(
            to < base + _PAD_TILE,
            (to - base - flat) << _WORD_BITS | window(word_ref),
            empty,
        )
        for b in reversed(range((_PAD_TILE - 1).bit_length())):
            bit = 1 << (_WORD_BITS + b)
            down = _plan_b_down(word[None], 1 << b, empty)[0]
            word = jnp.where(
                down & bit != 0, down, jnp.where(word & bit == 0, word, empty)
            )
        return jnp.where(word >= 0, word & ((1 << _WORD_BITS) - 1), dummy)

    def two(u, carry):
        tiles = (2 * u, 2 * u + 1)
        # Past the last tile (odd steps) the second recomputes the last, so
        # that every read stays in its lists; its result is not stored.
        out = [words(jnp.minimum(t, steps - 1)) for t in tiles]
        for k, (t, w) in enumerate(zip(tiles, out)):

            def store(t=t, w=w):
                row = pl.multiple_of(row0 + t * (_PAD_TILE // _TILE), _TILE)
                emit(row, w)

            if k == 0:
                store()
            else:  # past the last tile: no store (the chunk's list may end there)
                pl.when(t < steps)(store)
        return carry

    steps = pl.cdiv((end + _TURN - 1) // _TURN * _TURN_WORDS, _PAD_TILE)
    jax.lax.fori_loop(0, (steps + 1) // 2, two, 0)


# Rows of a block list built on its own rows when they hold it (`_plan_kernel`).
_LIST_ROWS = 64


def _plan_block_list(
    blocks_ref, meta_ref, at, first, *, num_pairs, num_pages, full_pages, long_refs=None
):
    """`_plan_blocks` of ``first`` (a chunk's tiles with `long_refs`, else the
    rows that hold its list) into ``blocks_ref [rows, 128]``, its full blocks
    and end to ``meta_ref[at]`` and ``meta_ref[at + 1]``."""
    words, full_blocks, end = _plan_blocks(
        first, num_pairs, num_pages, full_pages, long_refs
    )
    meta_ref[at] = full_blocks
    meta_ref[at + 1] = end
    rows = min(words.shape[0] * words.shape[1], blocks_ref.shape[0])
    blocks_ref[:rows] = words.reshape(-1, _TILE)[:rows]


def _plan_blocks(first, num_pairs, num_pages, full_pages, long_refs=None):
    """The kernel's block list from each page segment's first pair ``first
    [G, 128, 128]`` (layout B, ``num_pairs`` past the segments): a block
    word (its first pair | its segment << _PAIR_BITS) for each PAIR_BLOCK
    pairs of a segment, the full segments' blocks, padding to a whole number
    of turns, the local ones', padding to _AHEAD turns past the last and its
    next word. Padding words name the segment before them (pair: the next
    list's first, or ``num_pairs``). -> (words [G (+ 1), 128, 128], full
    blocks, padded end of the local blocks). Each segment's first block word
    moves to its place (the blocks before it), then fills the places up to
    the next one's (a running maximum). With `long_refs` (`_plan_moves_long`'s
    buffers) ``first`` is a chunk's tiles, given a tile of room for the
    padding past every pair."""
    if long_refs is not None:
        first = jnp.concatenate(
            [first, jnp.full((1,) + first.shape[1:], num_pairs, jnp.int32)], axis=0
        )
    shape = first.shape
    tiles, list_rows = shape[:2]
    index = (
        jax.lax.broadcasted_iota(jnp.int32, shape, 0) * list_rows
        + jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    ) * _TILE + jax.lax.broadcasted_iota(jnp.int32, shape, 2)
    real = index < num_pages
    blocks = jnp.where(
        real,
        jax.lax.shift_right_logical(
            _plan_b_up1(first, num_pairs) - first + PAIR_BLOCK - 1, 4
        ),
        0,
    )
    before = _plan_b_exclusive_sums(blocks)
    full = index < full_pages
    full_blocks = jnp.sum(jnp.where(full, blocks, 0))
    local_start = (full_blocks + _TURN - 1) // _TURN * _TURN
    end = local_start + jnp.sum(jnp.where(full, 0, blocks))
    place = before + jnp.where(full, 0, local_start - full_blocks)
    # A segment's first word less PAIR_BLOCK per place: grows with the segment
    # (a segment spans fewer than 2^_PAIR_BITS / PAIR_BLOCK places), so the
    # running maximum is the last segment's at or before each place.
    none = jnp.iinfo(jnp.int32).min
    key = jnp.where(real, (first | index << _PAIR_BITS) - PAIR_BLOCK * place, none)
    dist = jnp.where(real, place - index, 0)
    if long_refs is not None:
        key = _plan_moves_long(key, dist, *long_refs)
    else:
        size = tiles * list_rows * _TILE
        for b in reversed(range((size - 1).bit_length())):
            d = 1 << b
            k_in = _plan_b_down(key, d, none)
            d_in = _plan_b_down(dist, d, 0)
            come = (d_in & d) != 0
            stay = (dist & d) == 0
            key = jnp.where(come, k_in, jnp.where(stay, key, none))
            dist = jnp.where(come, d_in, jnp.where(stay, dist, 0))
        for b in range((size - 1).bit_length()):
            key = jnp.maximum(key, _plan_b_down(key, 1 << b, none))
    words = key + PAIR_BLOCK * index
    pad_full = (
        jnp.sum(jnp.where(index == full_pages, first, 0))
        | (full_pages - 1) << _PAIR_BITS
    )
    pad_local = num_pairs | (num_pages - 1) << _PAIR_BITS
    in_local = (index >= local_start) & (index < end)
    words = jnp.where(
        index < full_blocks,
        words,
        jnp.where(index < local_start, pad_full, jnp.where(in_local, words, pad_local)),
    )
    return words, full_blocks, end


def _long_rows(tiles: int) -> int:
    """Rows of `_plan_moves_long`'s buffers for a chunk of `tiles` tiles: its
    list (the tiles and the room tile) after fill rows for the farthest move
    (half the list, rounded up to a power of two) and the row before it."""
    rows = (tiles + 1) * _TILE
    farthest = 1 << ((rows * _TILE - 1).bit_length() - 1)
    return farthest // _TILE + 8 + rows


def _plan_moves_long(key, dist, key_ref, dist_ref):
    """`_plan_blocks`' moves and running maximum of ``key [G, 128, 128]``
    (G: a chunk's tiles and the room tile) as loops over the distance bits,
    through ``key_ref`` / ``dist_ref`` (`_long_rows`: fill rows, then the
    words). Lists this long are rare: their code stays small rather than
    fast."""
    rows = key.shape[0] * key.shape[1]
    bits = (rows * _TILE - 1).bit_length()
    pad = key_ref.shape[0] - rows
    none = jnp.iinfo(jnp.int32).min
    words = slice(pad, pad + rows)
    key_ref[:pad] = jnp.full((pad, _TILE), none, jnp.int32)
    dist_ref[:pad] = jnp.zeros((pad, _TILE), jnp.int32)
    key_ref[words] = key.reshape(rows, _TILE)
    dist_ref[words] = dist.reshape(rows, _TILE)
    lanes = jax.lax.broadcasted_iota(jnp.int32, (rows, _TILE), 1)

    def down(ref, d):  # the words at flat index i - d
        m, lane = jax.lax.shift_right_logical(d, 7), d & (_TILE - 1)
        here = pltpu.roll(ref[pl.ds(pad - m, rows)], lane, 1)
        before = pltpu.roll(ref[pl.ds(pad - 1 - m, rows)], lane, 1)
        return jnp.where(lanes < lane, before, here)

    def move(i, carry):
        d = jax.lax.shift_left(1, bits - 1 - i)
        k_in, d_in = down(key_ref, d), down(dist_ref, d)
        key, dist = key_ref[words], dist_ref[words]
        come = (d_in & d) != 0
        stay = (dist & d) == 0
        key_ref[words] = jnp.where(come, k_in, jnp.where(stay, key, none))
        dist_ref[words] = jnp.where(come, d_in, jnp.where(stay, dist, 0))
        return carry

    def scan(i, carry):
        d = jax.lax.shift_left(1, i)
        key_ref[words] = jnp.maximum(key_ref[words], down(key_ref, d))
        return carry

    jax.lax.fori_loop(0, bits, move, 0)
    jax.lax.fori_loop(0, bits, scan, 0)
    return key_ref[words].reshape(key.shape)


def _plan_b_rows_down(x, m, fill):
    """x [G, 128, 128] at layout B's flat index i - 128 m (m < 128): row r -
    m, before row 0 the previous tile's (`fill` before the first)."""
    y = pltpu.roll(x, m, 1)
    prev = _plan_b_tiles_down(y, fill)
    rows = jax.lax.broadcasted_iota(jnp.int32, (1,) + x.shape[1:], 1)
    return jnp.where(rows < m, prev, y)


def _plan_b_tiles_down(x, fill):
    """The previous tile's x (`fill` before the first)."""
    head = jnp.full((1,) + x.shape[1:], fill, x.dtype)
    return jnp.concatenate([head, x[:-1]], 0) if x.shape[0] > 1 else head


def _plan_b_down(x, d, fill):
    """x [G, 128, 128] at layout B's flat index i - d (`fill` before 0)."""
    tile_words = x.shape[1] * _TILE
    if d >= tile_words:
        m = d // tile_words
        return jnp.concatenate([jnp.full((m,) + x.shape[1:], fill, x.dtype), x[:-m]], 0)
    if d >= _TILE:
        return _plan_b_rows_down(x, d // _TILE, fill)
    y = pltpu.roll(x, d, 2)
    lanes = jax.lax.broadcasted_iota(jnp.int32, (1,) + x.shape[1:], 2)
    return jnp.where(lanes < d, _plan_b_rows_down(y, 1, fill), y)


def _plan_b_up1(x, fill):
    """x [G, 128, 128] at layout B's flat index i + 1 (`fill` past the end)."""
    y = pltpu.roll(x, _TILE - 1, 2)
    up = pltpu.roll(y, x.shape[1] - 1, 1)
    nxt = jnp.full(x.shape, fill, x.dtype)
    if x.shape[0] > 1:
        nxt = jnp.concatenate([up[1:], nxt[:1]], 0)
    rows = jax.lax.broadcasted_iota(jnp.int32, (1,) + x.shape[1:], 1)
    up = jnp.where(rows == x.shape[1] - 1, nxt, up)
    lanes = jax.lax.broadcasted_iota(jnp.int32, (1,) + x.shape[1:], 2)
    return jnp.where(lanes == _TILE - 1, up, y)


def _plan_b_exclusive_sums(x):
    """Sums of ``x [G, 128, 128]`` (layout B, segment block counts: at most
    256, a 4096-token chunk's page) over the flat indices before each, on the
    MXU: values to 256 are exact in bf16, so a row's sums (to 2^15) go over
    the rows in two bytes."""
    r = jax.lax.broadcasted_iota(jnp.int32, (_TILE, _TILE), 0)
    c = jax.lax.broadcasted_iota(jnp.int32, (_TILE, _TILE), 1)
    upto = (r <= c).astype(jnp.bfloat16)  # lanes l' <= l
    n_rows = x.shape[1]
    r = jax.lax.broadcasted_iota(jnp.int32, (n_rows, n_rows), 0)
    c = jax.lax.broadcasted_iota(jnp.int32, (n_rows, n_rows), 1)
    rows_before = (c < r).astype(jnp.bfloat16)  # rows r' < r
    out = []
    before = jnp.zeros((), jnp.int32)
    for g in range(x.shape[0]):
        in_row = jax.lax.dot(
            x[g].astype(jnp.bfloat16), upto, preferred_element_type=jnp.float32
        ).astype(jnp.int32)
        total = jnp.broadcast_to(in_row[:, _TILE - 1 :], (n_rows, _TILE))
        rows = [
            jax.lax.dot(
                rows_before,
                part.astype(jnp.bfloat16),
                preferred_element_type=jnp.float32,
            ).astype(jnp.int32)
            for part in (jax.lax.shift_right_logical(total, 8), total & 255)
        ]
        out.append(in_row - x[g] + (rows[0] << 8) + rows[1] + before)
        before = before + jnp.sum(x[g])
    return jnp.stack(out)


def _plan_move(shift, value, d, up_by):
    """One bit `d` of the moves: a start (`shift` holds its distance |
    _MOVES; 0: no start) whose distance has it moves from flat index i + d
    (``up_by``) to i."""
    s_in, v_in = up_by(shift), up_by(value)
    come = (s_in & d) != 0
    shift = jnp.where(come, s_in, jnp.where((shift & d) != 0, 0, shift))
    return shift, jnp.where(come, v_in, value)


def _plan_next_tile(x):
    """The next tile's ``x [N, G, ...]`` (the first's after the last)."""
    return jnp.concatenate([x[:, 1:], x[:, :1]], 1) if x.shape[1] > 1 else x


def _plan_flat_up(x, d):
    """x at A's flat index i + d (d < 128): row r + d; past the last row the
    next lane's, past the last lane the next tile's (only the last rows'
    vregs move across lanes)."""
    y = pltpu.roll(x, _TILE - d, 2)
    rows = max(d, 8)
    tail = y[:, :, _TILE - rows :]
    shape = (1, 1, rows, _TILE)
    cols = jax.lax.broadcasted_iota(jnp.int32, shape, 3)
    across = pltpu.roll(tail, _TILE - 1, 3)
    across = jnp.where(cols == _TILE - 1, _plan_next_tile(across), across)
    wraps = jax.lax.broadcasted_iota(jnp.int32, shape, 2) >= rows - d
    return jnp.concatenate(
        [y[:, :, : _TILE - rows], jnp.where(wraps, across, tail)], axis=2
    )


def _plan_tiles_up(x, m):
    """x at flat index i + 128^2 m: tile g + m."""
    return jnp.concatenate([x[:, m:], x[:, :m]], 1)


def _plan_rows_up(x, m):
    """x at B's flat index i + 128 m (m < 128): row r + m, past the last row
    the next tile's."""
    y = pltpu.roll(x, _TILE - m, 2)
    if x.shape[1] == 1:
        return y
    rows = jax.lax.broadcasted_iota(jnp.int32, (1, 1, _TILE, _TILE), 2)
    return jnp.where(rows >= _TILE - m, _plan_next_tile(y), y)


def _plan_rank_shifts(new):
    """``new [N, G, 128, 128]`` (layout A) -> each segment start's flat index
    minus its rank, | _MOVES (0 elsewhere): inclusive counts down each lane and over
    the lanes and tiles before, on the MXU (0/1 and counts to 128 are exact
    in bf16, the sums in f32)."""
    n, tiles = new.shape[:2]
    r = jax.lax.broadcasted_iota(jnp.int32, (_TILE, _TILE), 0)
    c = jax.lax.broadcasted_iota(jnp.int32, (_TILE, _TILE), 1)
    down = (c <= r).astype(jnp.bfloat16)
    lanes_before = (r < c).astype(jnp.bfloat16)
    index = c * _TILE + r
    out = []
    for i in range(n):
        before = jnp.zeros((), jnp.int32)
        for g in range(tiles):
            in_lane = jax.lax.dot(
                down, new[i, g].astype(jnp.bfloat16), preferred_element_type=jnp.float32
            )
            totals = jnp.broadcast_to(in_lane[_TILE - 1 :], (8, _TILE))
            lane_offset = jax.lax.dot(
                totals.astype(jnp.bfloat16),
                lanes_before,
                preferred_element_type=jnp.float32,
            )[:1]
            count = (in_lane + lane_offset).astype(jnp.int32) + before
            out.append(
                jnp.where(new[i, g], (index + g * _TILE_PAIRS - count + 1) | _MOVES, 0)
            )
            before = before + jnp.sum(new[i, g].astype(jnp.int32))
    return jnp.stack(out).reshape(new.shape)


def _plan_transpose(x):
    """Each [128, 128] tile of ``x [N, G, 128, 128]`` transposed."""
    n, tiles = x.shape[:2]
    return jnp.stack([x[i, g].T for i in range(n) for g in range(tiles)]).reshape(
        x.shape
    )


def _plan_exchange(x, m):
    """Compare-exchange of rows r and r ^ m of every tile of ``x [N, G, 128,
    128]``, the smaller value to the lower row."""
    n, tiles = x.shape[:2]
    if m >= 8:  # rows of other vregs
        split = x.reshape(n, tiles, _TILE // (2 * m), 2, m, _TILE)
        lo, hi = split[:, :, :, 0], split[:, :, :, 1]
        out = jnp.stack([jnp.minimum(lo, hi), jnp.maximum(lo, hi)], axis=3)
        return out.reshape(x.shape)
    v = x.reshape(n, tiles, _TILE // 8, 8, _TILE)
    upper = (jax.lax.broadcasted_iota(jnp.int32, (8, _TILE), 0) & m) != 0
    up = pltpu.roll(v, 8 - m, 3)  # row r + m's
    lo, hi = jnp.minimum(v, up), jnp.maximum(v, up)  # pair (r, r + m) at r
    return jnp.where(upper, pltpu.roll(hi, m, 3), lo).reshape(x.shape)


def _plan_index(rows, cols, tile):
    """The flat sort index of each element of layout A' (`_plan_sort`)."""
    return (
        jax.lax.shift_right_logical(rows, 3)
        | (rows & 7) << 4
        | jax.lax.shift_right_logical(cols, 3) << 7
        | (cols & 7) << 11
        | tile * _TILE_PAIRS
    )


def _plan_sort(x, scratch):
    """Bitonic sort of every chunk of ``x [N, G, 128, 128]`` (finite f32), in
    layout A. It sorts in A', whose flat index (`_plan_index`) keeps the
    bits a bitonic sort compares most often on vregs, not sublanes: bits 0-3
    on A's rows' vreg, 4-6 on their sublane, 7-10 on B's rows' vreg, 11-13
    on their sublane, then the tile. A run that sorts descending is held
    negated, so that every exchange is ascending."""
    n, tiles = x.shape[:2]
    size = tiles * _TILE_PAIRS
    rows = jax.lax.broadcasted_iota(jnp.int32, (1, 1, _TILE, _TILE), 2)
    cols = jax.lax.broadcasted_iota(jnp.int32, (1, 1, _TILE, _TILE), 3)
    tile = jax.lax.broadcasted_iota(jnp.int32, (1, tiles, 1, 1), 1)
    index = _plan_index(rows, cols, tile)

    def descending(k):
        """Where merge k's runs descend (no run before the first merge)."""
        if k == 1 or k >= size:
            return jnp.zeros(index.shape, bool)
        return (index & k) != 0

    def row_distance(bit):
        """A stage's row distance in its layout: vreg rows, then sublanes."""
        return 8 << bit if bit < 4 else 1 << (bit - 4)

    k = 2
    while k <= size:
        x = jnp.where(descending(k // 2) != descending(k), -x, x)
        bit = (k // 2).bit_length() - 1
        while bit >= 14:  # between tiles
            m = 1 << (bit - 14)
            split = x.reshape(n, tiles // (2 * m), 2, m, _TILE, _TILE)
            lo, hi = split[:, :, 0], split[:, :, 1]
            x = jnp.stack([jnp.minimum(lo, hi), jnp.maximum(lo, hi)], 2)
            x = x.reshape(n, tiles, _TILE, _TILE)
            bit -= 1
        if bit >= 7:  # A's lanes: B's rows
            x = _plan_transpose(x)
            while bit >= 7:
                x = _plan_exchange(x, row_distance(bit - 7))
                bit -= 1
            x = _plan_transpose(x)
        while bit >= 0:
            x = _plan_exchange(x, row_distance(bit))
            bit -= 1
        k *= 2
    # A' -> A: rows, then (in B) A's lanes, each from (vreg, sublane) order.
    x = _plan_transpose(_plan_rows_in_order(x, scratch))
    return _plan_transpose(_plan_rows_in_order(x, scratch))


def _plan_rows_in_order(x, scratch):
    """Row ``v + 16 s`` of each tile from row ``8 v + s`` (through VMEM:
    sublane-strided loads)."""
    scratch[...] = x
    return jnp.concatenate(
        [scratch[:, :, pl.ds(s, _TILE // 8, stride=8), :] for s in range(8)], axis=2
    )


def _limit_rows(local_limit, heads: int):
    """``local_limit [T]`` -> each token's visible slots at word ``row >>
    _ROW_SHIFT`` of its first row (``t * heads``, heads a multiple of
    _HEAD_ALIGN), ``[T * heads / _HEAD_ALIGN]``: the tokens' own values at 8
    heads (a token's limit word is copied as is)."""
    return jnp.repeat(local_limit, heads // _HEAD_ALIGN)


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
    meta_ref,  # [N * _META] (`_plan`)
    # With `send` a third scalar prefetch ref comes first in `refs`: rank_ref
    # [1], this rank's index on the send axis. Then:
    # In (HBM)
    # q_hbm [H, N * C, D] head-major queries ([N * C, H, D] token-major)
    # tokens_hbm [N * _padded_words] block-major token words (`_plan`)
    # page_keys_hbm [N * (C * K + _COPY_WORDS)]
    # blocks_hbm [N * (C * K + _COPY_WORDS)] block words (`_plan_blocks`)
    # limit_hbm [N * C * H / 8] visible slots of its own page by row (`_limit_rows`)
    # kv_hbm [pages, S / 8, 4, G * 2D] 4-bit cache
    # scale_hbm [pages, R, S] scales
    # Out
    # out_hbm [H, N * C, D] (HBM; with `send`, [replicas, H / replicas, N * C, D];
    #   with `rows`, [N * C / 16, replicas, 16, H / replicas * D])
    # amax_ref [replicas * N * C / 1024, 1024] block (with `rows` only)
    # lse_ref [H, C] block
    # Scratch (`msa_sparse_attention_lse_pairs`'s scratch_shapes)
    *refs,
    sm_scale: float,
    head: int,
    k_row: int,
    v_row: int,
    q_head_major: bool,
    direct: bool,
    kv_heads: int,
    num_chunks: int,
    identity_table: bool,
    interpret: bool,
    send: tuple | None = None,
    rows: bool = False,
):
    """A pair word (`_plan`) is its token t times the rows a token's queries
    take in q_vmem (f32 bits of q, H / 2 rows), which also address its
    accumulator rows: with `direct` (token-major q, ``[N * C * H, D]`` here),
    the queries are copied as they are, word w = t * H / 2, and each
    accumulator keeps heads [0, H / 2) at rows w + [0, H / 2) and the others
    at rows w + (C + 1) * H / 2 + [0, H / 2); else they go through a staging
    copy into f32 rows at w = t * H (half of those rows unused), and the
    accumulators keep row w + h for head h.

    `send` ``(axis, dcp, replicas)`` (direct, one KV head): the query heads
    are `replicas` groups of H / replicas, group k owned by replica k of this
    rank's replica group (ranks ``[me - me % replicas, ...)`` of `axis`); a
    finished output tile's group k goes to replica k's ``out_hbm[me %
    replicas]``, by remote DMA for the other replicas: the outputs land as
    `msa_dcp_heads._attend_row_split`'s all-to-all would land them. Every
    rank of `axis` must make the call (as every rank joins that
    all-to-all): its entry barrier counts all of them.

    `rows` (with `send`): each finished tile is unrotated (``x @ H / D`` per
    head, `msa_fp4.unrotate_split_rows`' arithmetic) and lands as token-major
    rows of its owner's heads, the row split's runs of `ROWS_RUN` tokens in
    token order: local run j of replica r is token run ``j * replicas + r``.
    Each token's max |row| over its owner's heads goes to the owner too, which
    puts them in token order (``amax_ref``, `sp_quant_rows.amax_shape`) at
    the last grid step. Needs 2 replicas."""
    if send is None:
        rank_ref = None
    else:
        rank_ref, *refs = refs
    amax_ref = None
    if rows:
        *ins, out_hbm, amax_ref, lse_ref = refs[:10]
        refs = [*ins, out_hbm, lse_ref, *refs[10:]]
    (
        q_hbm,
        tokens_hbm,
        page_keys_hbm,
        blocks_hbm,
        limit_hbm,
        kv_hbm,
        scale_hbm,
        out_hbm,
        lse_ref,
        *scratch,
    ) = refs
    if rows:
        # amax_part [replicas, N * C / 128, 8, 128]: this replica's tiles'
        # token amax of replica k's heads at [k], lane g * 16 + (t % 2) * 8 +
        # t // 2 for token g * 16 + t of the tile (the one-hot relayout's
        # order); amax_in the same of every replica's tiles of this one's
        # heads, at [replica].
        *scratch, h_vmem, stage, amax_tmp, amax_part, amax_in, amax_sems, amax_recv = (
            scratch
        )
    if send is not None:
        *scratch, send_sems, recv_sem = scratch
    if direct:
        # q_vmem [(C + 16) * H / 2, D] f32: token t's queries' bits at rows w
        # + [0, H / 2) (token C: zeros), until `finish` writes the outputs [H,
        # C, D] over them.
        q_vmem, out_ref, sum_ref, *rest = scratch
        q_heads = None
        out_vmem = q_vmem.bitcast(q_hbm.dtype).reshape(
            lse_ref.shape[0], -1, q_vmem.shape[1]
        )
    else:
        # q_heads [H, C, D]: the queries as copied ([C, H, D] token-major).
        q_vmem, q_heads, out_ref, sum_ref, out_vmem, *rest = scratch
    # out_ref [(C + 1) * H, D]: p @ v of each token and head; sum_ref the same
    # rows of its p summed by slot. blocks_smem: a block's first pair | its
    # page segment << _PAIR_BITS. tokens_smem: the token words of _AHEAD + 1
    # turns, turn k's at window k % (_AHEAD + 1). kt_vmem [_TURN, D, S]: a
    # turn's K^T (S == D: page slots number the head dim).
    (
        kv_ring,
        scale_ring,
        tokens_smem,
        page_keys_smem,
        limit_smem,
        blocks_smem,
        kt_vmem,
        ring_sems,
        copy_sems,
        out_sems,
        window_sems,
    ) = rest
    # Grid step chunk_id runs list chunk_id: KV head g's token chunk c (lists
    # head after head; `kv_heads` 1: the chunk itself).
    chunk_id = pl.program_id(0)

    def split(p):
        return (p // num_chunks, p % num_chunks) if kv_heads > 1 else (0, p)

    kv_head, token_chunk = split(chunk_id)
    num_heads, chunk = lse_ref.shape
    head_dim = out_vmem.shape[2]
    q_dtype = out_vmem.dtype
    half_heads = num_heads // 2
    # A token's word multiplier (its rows per accumulator part), and where
    # its second part starts.
    word_heads, second = (
        (half_heads, (chunk + 1) * half_heads) if direct else (num_heads, None)
    )
    data_rows = msa_fp4.data_rows(kv_ring.shape[2])
    page_size = data_rows * msa_fp4.TOKENS_PER_WORD
    num_pages = meta_ref[_META * chunk_id + 1]
    full_turns = (meta_ref[_META * chunk_id + 3] + _TURN - 1) // _TURN
    turns = (meta_ref[_META * chunk_id + 4] + _TURN - 1) // _TURN

    has_next = chunk_id + 1 < pl.num_programs(0)
    # With `direct`, finish tile i's outputs [H, 128, D] take its tokens' query
    # rows (1024-row piece i: out_tiles[i * H + h] is head h), so the next
    # chunk's query piece i can be copied in once tile i's outputs are out.
    if direct:
        out_tiles = q_vmem.bitcast(q_hbm.dtype).reshape(-1, 128, q_vmem.shape[1])

    if send is not None:
        send_axis, dcp, replicas = send
        me = rank_ref[0]
        mine = me % replicas
        group_heads = num_heads // replicas

        @pl.when(chunk_id == 0)
        def _():
            # Every rank of the axis (the barrier semaphore is shared with the
            # other exchange kernels of its collective, which signal every
            # rank); waited before the first remote copy (`finish`).
            barrier = pltpu.get_barrier_semaphore()
            for d in range(dcp):
                pl.semaphore_signal(
                    barrier,
                    inc=1,
                    device_id={send_axis: jnp.int32(d)},
                    device_id_type=pl.DeviceIdType.MESH,
                )

    def out_tokens(t0):
        return pl.ds(token_chunk * chunk + t0, 128)

    def sent_tile(t0, k):
        """(source, destination) of tokens [t0, t0 + 128)'s outputs of replica
        k's heads (`send`)."""
        tile = t0 // 128
        if rows:
            # Local run j of the tile is token run (j0 + j) * replicas + mine.
            runs = 128 // ROWS_RUN
            j0 = pl.multiple_of((token_chunk * chunk + t0) // ROWS_RUN, runs)
            return stage.at[tile % _ROWS_SLOTS, k], out_hbm.at[pl.ds(j0, runs), mine]
        return (
            out_tiles.at[pl.ds(tile * num_heads + k * group_heads, group_heads)],
            out_hbm.at[mine, :, out_tokens(t0)],
        )

    def remote_copy(t0, k):
        """Tokens [t0, t0 + 128)'s outputs of replica (me + k) % replicas's
        heads, to that replica (`send`)."""
        tile = t0 // 128
        peer = (mine + k) % replicas
        return pltpu.make_async_remote_copy(
            *sent_tile(t0, peer),
            send_sems.at[tile],
            recv_sem,
            device_id={send_axis: me - mine + peer},
            device_id_type=pl.DeviceIdType.MESH,
        )

    def out_copy(t0):
        """The chunk's output tokens [t0, t0 + 128) (`finish`) to HBM (with
        `send`, this replica's heads; `remote_copy` the others')."""
        if send is not None:
            return pltpu.make_async_copy(*sent_tile(t0, mine), out_sems.at[t0 // 128])
        if direct:
            tile = t0 // 128
            return pltpu.make_async_copy(
                out_tiles.at[pl.ds(tile * num_heads, num_heads)],
                out_hbm.at[out_heads, pl.ds(token_chunk * chunk + t0, 128)],
                out_sems.at[tile],
            )
        return pltpu.make_async_copy(
            out_vmem.at[:, pl.ds(t0, 128)],
            out_hbm.at[:, pl.ds(chunk_id * chunk + t0, 128)],
            copy_sems.at[2],
        )

    out_heads = pl.ds(kv_head * num_heads, num_heads) if kv_heads > 1 else slice(None)

    def q_copy(p, t0, n):
        """List p's queries of tokens [t0, t0 + n) of its chunk (direct)."""
        g, c = split(p)
        q_rows = q_hbm.bitcast(jnp.float32)
        dst = q_vmem.at[pl.ds(t0 * half_heads, n * half_heads)]
        if kv_heads == 1:
            src = q_rows.at[pl.ds((c * chunk + t0) * half_heads, n * half_heads)]
        else:  # KV head g's query heads of each token: a strided copy
            src = q_rows.reshape(-1, kv_heads, half_heads, head_dim).at[
                pl.ds(c * chunk + t0, n), g
            ]
            dst = dst.reshape(n, half_heads, head_dim)
        return pltpu.make_async_copy(src, dst, copy_sems.at[0])

    def q_piece(c, i):
        """Query piece i (tokens [128 i, 128 i + 128)) of list c."""
        return q_copy(c, 128 * i, 128)

    def wait_outputs():
        """The previous (or this) chunk's output copies."""

        def one(i, carry):
            out_copy(0).wait()  # the source only sizes it
            return carry

        jax.lax.fori_loop(0, chunk // 128, one, 0)

    tokens_at = pl.ds(chunk_id * chunk, chunk)
    if direct:  # later chunks' pieces start in the previous chunk's `finish`
        q_copies = [q_copy(chunk_id, 0, chunk)]
    elif q_head_major:  # head by head; `transpose_queries` makes them token-major
        q_copies = [
            pltpu.make_async_copy(q_hbm.at[:, tokens_at], q_heads, copy_sems.at[0])
        ]
    else:
        q_copies = [
            pltpu.make_async_copy(q_hbm.at[tokens_at], q_heads, copy_sems.at[0])
        ]

    def start_q():
        for copy in q_copies:
            copy.start()

    if direct:
        pl.when(chunk_id == 0)(start_q)
    else:
        start_q()

    def list_copy(src, dst, i, c=chunk_id):
        if len(src.shape) == 1:  # the plan's lists, chunk after chunk
            at = pl.ds(c * dst.shape[0] + i * _COPY_WORDS, _COPY_WORDS)
        else:
            at = (c, pl.ds(i * _COPY_WORDS, _COPY_WORDS))
        return pltpu.make_async_copy(
            src.at[at], dst.at[pl.ds(i * _COPY_WORDS, _COPY_WORDS)], copy_sems.at[1]
        )

    def list_counts(c):
        """Chunk c's lists and their copy counts."""
        pages = meta_ref[_META * c + 1]
        c_turns = (meta_ref[_META * c + 4] + _TURN - 1) // _TURN
        out = []
        for src, dst, words in (
            (page_keys_hbm, page_keys_smem, pages),
            # the last turn's page copies _AHEAD turns on (and a word past them)
            (blocks_hbm, blocks_smem, (c_turns + _AHEAD) * _TURN + 1),
        ):
            out.append((src, dst, (words + _COPY_WORDS - 1) // _COPY_WORDS))
        return out

    limit_words = chunk * word_heads // _HEAD_ALIGN

    def limit_copy(c):
        """Chunk c's visible slots by row; the dummy token's word past them
        stays 0."""
        return pltpu.make_async_copy(
            limit_hbm.at[pl.ds(split(c)[1] * limit_words, limit_words)],
            limit_smem.at[pl.ds(0, limit_words)],
            copy_sems.at[3],
        )

    windows = _AHEAD + 1
    padded_words = tokens_hbm.shape[0] // pl.num_programs(0)

    def window_copy(k, c=chunk_id):
        """Turn k's token words of chunk c into window k % windows."""
        slot = k % windows
        return pltpu.make_async_copy(
            tokens_hbm.at[pl.ds(c * padded_words + k * _TURN_WORDS, _TURN_WORDS)],
            tokens_smem.at[pl.ds(slot * _TURN_WORDS, _TURN_WORDS)],
            window_sems.at[slot],
        )

    def start_lists(c):
        limit_copy(c).start()
        for k in range(_AHEAD):
            window_copy(k, c).start()
        for src, dst, count in list_counts(c):

            def start(i, carry, src=src, dst=dst):
                list_copy(src, dst, i, c).start()
                return carry

            jax.lax.fori_loop(0, count, start, 0)

    def zero_accumulators():
        # A loop: as one store per vreg the zeros were ~4K bundles (a sixth of
        # the kernel's code) for the same stores.
        rows = 256
        zeros = jnp.zeros((rows, head_dim), jnp.float32)

        def zero(i, carry):
            at = pl.ds(pl.multiple_of(i * rows, rows), rows)
            out_ref[at] = zeros
            sum_ref[at] = zeros
            return carry

        jax.lax.fori_loop(0, out_ref.shape[0] // rows, zero, 0)
        if tail := out_ref.shape[0] % rows:
            out_ref[pl.ds(out_ref.shape[0] - tail, tail)] = zeros[:tail]
            sum_ref[pl.ds(sum_ref.shape[0] - tail, tail)] = zeros[:tail]

    if direct:  # later chunks': in the previous chunk's `finish`
        pl.when(chunk_id == 0)(lambda: start_lists(chunk_id))
        pl.when(chunk_id == 0)(zero_accumulators)
    else:
        start_lists(chunk_id)
        zero_accumulators()

    def wait_list(i, carry):
        list_copy(page_keys_hbm, page_keys_smem, 0).wait()  # the source only sizes it
        return carry

    jax.lax.fori_loop(0, sum(n for *_, n in list_counts(chunk_id)), wait_list, 0)
    limit_copy(chunk_id).wait()
    limit_smem[limit_words] = 0

    row_width = kv_ring.shape[-1]

    ring_mask = kv_ring.shape[0] - 1

    def page_copies(slot, phys, sem=None, pages=1):
        """`pages` pages from `phys` into ring slots from `slot`, on semaphore
        `sem` (default: the slot's)."""
        sem = slot if sem is None else sem
        return (
            pltpu.make_async_copy(
                kv_hbm.at[
                    pl.ds(phys, pages),
                    :,
                    :,
                    pl.ds((head + kv_head) * row_width, row_width),
                ],
                kv_ring.at[pl.ds(slot, pages), 0],
                ring_sems.at[0, sem],
            ),
            pltpu.make_async_copy(
                scale_hbm.at[pl.ds(phys, pages)],
                scale_ring.at[pl.ds(slot, pages), 0],
                ring_sems.at[1, sem],
            ),
        )

    # The blocks (`_plan_blocks`): up to PAIR_BLOCK pairs of one page each; a
    # block word is its first pair | its page segment << _PAIR_BITS.
    def last_page(k):
        """Turn k's last page segment (-1 before the first turn)."""
        j = jnp.maximum(k * _TURN + _TURN - 1, 0)
        return jnp.where(
            k < 0, -1, jax.lax.shift_right_arithmetic(blocks_smem[j], _PAIR_BITS)
        )

    def phys_of(g):
        """Page segment g's physical page (clamped to the chunk's segments)."""
        key = page_keys_smem[jnp.clip(g, 0, jnp.maximum(num_pages - 1, 0))]
        key = jnp.where(num_pages > 0, key, 0)
        return key if identity_table else page_table_lib.load(table_ref, key)

    def start_copy(j, slot, sem):
        """Block j's page into ring slot `slot` (per-block copies): a turn's
        copies count their bytes on the semaphore of the turn's first slot,
        so one wait (`wait_turn`) takes them all."""
        g = jax.lax.shift_right_arithmetic(blocks_smem[j], _PAIR_BITS)
        for c in page_copies(slot, phys_of(g), sem):
            c.start()

    def wait_turn(base):
        """The _TURN per-block copies into slots [base, base + _TURN)."""
        for c in page_copies(base, 0, base, _TURN):  # the source only sizes it
            c.wait()

    def runs(lo, hi):
        """The runs (`_RUN`) that start in page segments (lo, hi]: every
        segment of (lo, hi] is in one of them or in an earlier one."""
        return lo // _RUN + 1, hi // _RUN + 1

    def start_pages(lo, hi):
        """The runs that start in page segments (lo, hi] into their ring
        slots: a run of consecutive pages in one copy, else page by page (a
        run past the last segment repeats its page), all on the run's first
        slot's semaphore."""

        def run(r, carry):
            g = r * _RUN
            slot = g & ring_mask
            whole = g + _RUN <= num_pages
            if identity_table:
                # The keys are sorted and distinct on either side of the local
                # segments' start: a run's are consecutive iff its last less
                # its first is _RUN - 1.
                local_start = num_pages - meta_ref[_META * chunk_id + 2]
                phys = [phys_of(g)] + [None] * (_RUN - 2) + [phys_of(g + _RUN - 1)]
                whole = whole & ((g + _RUN <= local_start) | (g >= local_start))
                whole = whole & (phys[-1] - phys[0] == _RUN - 1)
            else:
                phys = [phys_of(g + i) for i in range(_RUN)]
                for i in range(1, _RUN):
                    whole = whole & (phys[i] == phys[0] + i)

            def at_once():
                for c in page_copies(slot, phys[0], slot, _RUN):
                    c.start()

            def by_page():
                for i in range(_RUN):
                    page = phys_of(g + i) if phys[i] is None else phys[i]
                    for c in page_copies(slot + i, page, slot):
                        c.start()

            pl.when(whole)(at_once)
            pl.when(jnp.logical_not(whole))(by_page)
            return carry

        jax.lax.fori_loop(*runs(lo, hi), run, 0)

    def wait_pages(lo, hi):
        def run(r, carry):
            slot = (r * _RUN) & ring_mask
            for c in page_copies(slot, 0, slot, _RUN):  # the source only sizes it
                c.wait()
            return carry

        jax.lax.fori_loop(*runs(lo, hi), run, 0)

    if identity_table:  # the first turns' pages copy under the queries'
        start_pages(-1, last_page(_AHEAD - 1))
    for copy in q_copies:
        copy.wait()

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

    if not direct:
        jax.lax.fori_loop(0, chunk // 16, transpose_queries, 0)
    q_vmem[pl.ds(chunk * word_heads, half_heads)] = jnp.zeros(
        (half_heads, head_dim), jnp.float32
    )
    slot_lane = jax.lax.broadcasted_iota(jnp.int32, (num_heads, page_size), 1)
    scale = sm_scale * _LOG2_E

    def half(slot, lanes):
        """K (lanes 0) or V (lanes 1) of the page in ring slot `slot`, bf16."""
        # A page row's K and V words are adjacent (1, 128) word tiles: row
        # 2r + lanes of this view is word row r's K (0) or V (1) half, so a
        # stride-2 load takes one half without sublane shuffles.
        rows = kv_ring.at[slot].bitcast(jnp.uint32).reshape(2 * data_rows, head_dim)
        words = rows[pl.ds(lanes, data_rows, stride=2), :]
        return pltpu.bitcast(words, jnp.int4).astype(jnp.bfloat16)

    def scales(slot):
        sk = scale_ring[slot, 0, pl.ds(k_row + 2 * kv_head, 1), :]
        sv = scale_ring[slot, 0, pl.ds(v_row + 2 * kv_head, 1), :]
        return jnp.where(jnp.isfinite(sk), sk, 0.0), jnp.where(
            jnp.isfinite(sv), sv, 0.0
        )

    def scores(j, r, window, slot=None, consecutive=False):
        """Block j (turn block r, its words from `window`)'s tokens' first
        rows, raw scores and page slot (by default its page segment's).
        `consecutive`: the block's tokens are its first's and the 15 after it
        (`consecutive_blocks`), addressed from its first word alone."""
        if slot is None:
            slot = jax.lax.shift_right_logical(blocks_smem[j], _PAIR_BITS) & ring_mask
        # Rows past the block's pairs are the dummy token's (zero queries, no
        # visible slot, its own accumulator rows): no per-row mask anywhere.
        at = window + r * PAIR_BLOCK
        if consecutive:
            first = tokens_smem[at]
            tokens = [
                pl.multiple_of(first + b * word_heads, word_heads)
                for b in range(PAIR_BLOCK)
            ]
        else:
            tokens = [
                pl.multiple_of(tokens_smem[at + b], word_heads)
                for b in range(PAIR_BLOCK)
            ]
        q = jnp.concatenate(
            [pltpu.bitcast(q_vmem[pl.ds(t, half_heads)], q_dtype) for t in tokens],
            axis=0,
        )
        # Row b * H + h: token b, head h. K^T goes through VMEM, transposed on
        # the XLU: the dot reading K as transposed MXU weights ran 2-5% slower.
        kt_vmem[r] = jnp.transpose(half(slot, 0))
        return _dot(q, kt_vmem[r], 0, interpret), tokens, slot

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
        # p's per-slot parts of the softmax sum (summed over slots once, in
        # `finish`) go to their own accumulator before p @ v is popped, so the
        # block keeps fewer rows live (2-3% a call).
        add(sum_ref, p, tokens)
        return _dot((p * sv).astype(jnp.bfloat16), half(slot, 1), 0, interpret)

    def add(ref, out, tokens):
        """A block's rows into their tokens' accumulator rows of `ref`. Every
        load before any store: a page's tokens are distinct, and the rows past
        them are the dummy token's (whose rows nothing reads)."""
        parts = [(0, 0)] if second is None else [(0, 0), (second, half_heads)]
        rows_at = [
            (pl.ds(t + at, word_heads), b * num_heads + h)
            for b, t in enumerate(tokens)
            for at, h in parts
        ]
        old = [ref[r, :] for r, _ in rows_at]
        for (r, row), acc in zip(rows_at, old):
            ref[r, :] = acc + out[row : row + word_heads]

    # A turn: _TURN blocks, each scored, exponentiated, multiplied and added
    # in one step (the steps schedule as one region, so one block's matmuls
    # overlap another's vector work). A page is copied once, _AHEAD turns
    # before its first block's; a turn waits for its new pages and starts the
    # copies _AHEAD turns on in loops ahead of its steps, so no copy or wait
    # splits them.
    def next_window(k):
        """Wait turn k's token words, start turn k + _AHEAD's; -> its window."""
        window_copy(k).wait()
        window_copy(k + _AHEAD).start()
        return k % windows * _TURN_WORDS

    def turn(k, carry, masked):
        first = k * _TURN
        window = next_window(k)
        wait_pages(last_page(k - 1), last_page(k))
        start_pages(last_page(k + _AHEAD - 1), last_page(k + _AHEAD))
        for r in range(_TURN):
            raw, tokens, slot = scores(first + r, r, window)
            add(out_ref, values(raw, tokens, slot, masked), tokens)
        return carry

    # Per-block copies, for chunks whose pages have few blocks each (a page's
    # copy loop step costs more than a block's share of a turn's copies): block
    # j's page goes to slot j % (_AHEAD + 1) * _TURN, copied _AHEAD turns before.
    def block_turn(k, carry, masked):
        first = k * _TURN
        base = k % (_AHEAD + 1) * _TURN
        ahead = (k + _AHEAD) % (_AHEAD + 1) * _TURN
        window = next_window(k)
        wait_turn(base)
        for r in range(_TURN):
            start_copy(first + _AHEAD * _TURN + r, ahead + r, ahead)
        for r in range(_TURN):
            raw, tokens, slot = scores(first + r, r, window, base + r)
            add(out_ref, values(raw, tokens, slot, masked), tokens)
        return carry

    step_blocks = _LOCAL_STEP
    steps_per_turn = _TURN // step_blocks

    def local_step(h, carry):
        # Step h is part h % steps_per_turn of turn h // steps_per_turn, whose
        # first part waits and starts the turn's copies and token words (a
        # whole masked turn ran 2% slower than half turns).
        k, part = h // steps_per_turn, h % steps_per_turn

        @pl.when(part == 0)
        def _():
            next_window(k)
            wait_pages(last_page(k - 1), last_page(k))
            start_pages(last_page(k + _AHEAD - 1), last_page(k + _AHEAD))

        window = k % windows * _TURN_WORDS + part * (step_blocks * PAIR_BLOCK)

        def blocks(consecutive):
            for r in range(step_blocks):
                raw, tokens, slot = scores(
                    h * step_blocks + r, r, window, consecutive=consecutive
                )
                add(out_ref, values(raw, tokens, slot, True), tokens)

        # One address a block instead of one a token (the scalar slots bind
        # the blocks) when every block of the step holds consecutive tokens,
        # as a token's own page holds the tokens at its positions.
        consecutive = consecutive_blocks(window)
        pl.when(consecutive)(lambda: blocks(True))
        pl.when(jnp.logical_not(consecutive))(lambda: blocks(False))
        return carry

    def consecutive_blocks(window):
        """Whether each of a local step's blocks holds 16 consecutive tokens,
        its last row maybe the dummy token (the token after the chunk's
        last): a block's words ascend (its pairs' distinct tokens, then the
        dummy's), so its first and last words 15 apart with its last two
        distinct (at most one dummy row) leave no room for a gap."""

        def one(r):
            at = window + r * PAIR_BLOCK
            first = tokens_smem[at]
            last = tokens_smem[at + PAIR_BLOCK - 1]
            spread = last - first == (PAIR_BLOCK - 1) * word_heads
            return spread & (tokens_smem[at + PAIR_BLOCK - 2] != last)

        # Straight-line (a loop over the blocks ran ~0.2 us a step).
        return functools.reduce(jnp.logical_and, [one(r) for r in range(step_blocks)])

    def by_pages():
        if not identity_table:  # else started before the queries' wait
            start_pages(-1, last_page(_AHEAD - 1))
        jax.lax.fori_loop(0, full_turns, functools.partial(turn, masked=False), 0)
        steps = (meta_ref[_META * chunk_id + 4] + step_blocks - 1) // step_blocks
        jax.lax.fori_loop(steps_per_turn * full_turns, steps, local_step, 0)

    def by_blocks():
        for j in range(_AHEAD * _TURN):
            start_copy(j, j, j // _TURN * _TURN)
        whole = functools.partial(block_turn, masked=False)
        jax.lax.fori_loop(0, full_turns, whole, 0)
        local = functools.partial(block_turn, masked=True)
        jax.lax.fori_loop(full_turns, turns, local, 0)
        for t in range(_AHEAD):  # the copies started for the turns after the last
            wait_turn((turns + t) % (_AHEAD + 1) * _TURN)

    if identity_table:
        # A run of keys is a run of pages, told from two keys: copied by
        # page, sparse selections too (1.2-1.4 blocks a segment) ran 2-3%
        # faster than block by block.
        by_pages()
    else:
        by_page = turns * _TURN >= _PAGE_COPY_MIN_BLOCKS * num_pages
        pl.when(by_page)(by_pages)
        pl.when(jnp.logical_not(by_page))(by_blocks)
    for k in range(_AHEAD):  # the windows started for the turns after the last
        window_copy(turns + k).wait()

    tiny = float(jnp.finfo(jnp.float32).tiny)
    token_of_row = jax.lax.broadcasted_iota(jnp.int32, (16, num_heads, head_dim), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (16, num_heads, head_dim), 2)

    def group(ref, t0):
        """Tokens [t0, t0 + 16)'s accumulator rows, row t * H + h."""
        at = pl.multiple_of(t0 * word_heads, 16 * word_heads)
        if second is None:
            return ref[pl.ds(at, 16 * num_heads), :]
        lo, hi = (ref[pl.ds(at + a, 16 * half_heads), :] for a in (0, second))
        shape = (16, half_heads, head_dim)
        both = jnp.concatenate([lo.reshape(shape), hi.reshape(shape)], axis=1)
        return both.reshape(16 * num_heads, head_dim)

    o = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    r = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    to_heads = (r == (2 * (o % 8) + (o // 8) % 2) * 8 + o // 16).astype(out_vmem.dtype)
    # out_words[h, j]: the bf16 output rows 2j (low half) and 2j + 1 of head h.
    if direct:  # [tiles * H, 64, D]: tile i's head h at row i * H + h
        out_words = q_vmem.reshape(-1, 64, head_dim)
    else:
        out_words = out_vmem.bitcast(jnp.float32)
    if rows:
        # [slots, replicas, 8, 8, H / replicas * D]: a tile's 16-token group g
        # of replica k's heads at [slot, k, g], token-major words.
        stage_words = stage.bitcast(jnp.float32)

        @pl.when(chunk_id == 0)
        def _():
            # `msa_fp4.hadamard`: H[i, j] = (-1)^popcount(i & j) (Sylvester).
            i = jax.lax.broadcasted_iota(jnp.int32, h_vmem.shape, 0)
            x = i & jax.lax.broadcasted_iota(jnp.int32, h_vmem.shape, 1)
            for shift in (16, 8, 4, 2, 1):  # x's parity, in its low bit
                x = x ^ jax.lax.shift_right_logical(x, shift)
            h_vmem[...] = (1 - 2 * (x & 1)).astype(h_vmem.dtype)

    def zero_group(t0):
        """Tokens [t0, t0 + 16)'s accumulator rows, for the next chunk."""
        at = pl.multiple_of(t0 * word_heads, 16 * word_heads)
        zeros = jnp.zeros((16 * half_heads, head_dim), jnp.float32)
        for ref in (out_ref, sum_ref):
            for a in (0, second):
                ref[pl.ds(at + a, 16 * half_heads), :] = zeros

    lag = _OUT_LAG  # (direct)

    def next_piece(i, next_chunk):
        """Wait tile i's output copy; then the next chunk's query piece i."""
        out_copy(pl.multiple_of(i * 128, 128)).wait()
        if send is not None:
            for k in range(1, replicas):
                remote_copy(pl.multiple_of(i * 128, 128), k).wait_send()
        if next_chunk:
            q_piece(chunk_id + 1, i).start()

    def finish(tile, carry, next_chunk=False):
        """128 tokens, 16 at a time."""
        lse = jnp.zeros((num_heads, head_dim), jnp.float32)
        for g in range(8):
            t0 = pl.multiple_of(tile * 128 + g * 16, 16)
            total = jnp.broadcast_to(
                jnp.sum(group(sum_ref, t0), axis=1, keepdims=True),
                (16 * num_heads, head_dim),
            )
            out = group(out_ref, t0) * (1.0 / jnp.maximum(total, tiny))
            if next_chunk:
                zero_group(t0)
            out = out.astype(out_vmem.dtype)
            if rows:  # `msa_fp4.unrotate_split_rows`' arithmetic, row by row
                out = _dot(out, h_vmem[...], 0, interpret) * (1.0 / head_dim)
                out = out.astype(out_vmem.dtype)
            out = out.reshape(16, num_heads // 8, 8, head_dim)
            for part in range(num_heads // 8):
                # Rows t * 8 + h -> h * 16 + (t % 2) * 8 + t // 2 of 8 heads on
                # the MXU: a one-hot product of bf16 values is exact, so each
                # f32 result holds its bf16 output in its high half; a head's
                # even tokens (low halves) and odd tokens pack into its output
                # rows' words. (A non-finite output would spread over its
                # group's lanes; the max-free bound keeps them finite.)
                moved = _dot(
                    to_heads, out[:, part].reshape(128, head_dim), 0, interpret
                )
                bits = pltpu.bitcast(moved, jnp.uint32).reshape(8, 2, 8, head_dim)
                words = (bits[:, 1] & jnp.uint32(0xFFFF0000)) | (
                    jax.lax.shift_right_logical(bits[:, 0], jnp.uint32(16))
                )
                if rows:
                    k, first = divmod(part * 8, group_heads)
                    words = pltpu.bitcast(words, jnp.float32)
                    for h in range(8):
                        cols = pl.ds((first + h) * head_dim, head_dim)
                        stage_words[tile % _ROWS_SLOTS, k, g, :, cols] = words[h]
                    # |row| max over the part's heads: row (t % 2) * 8 + t // 2.
                    top = jnp.max(jnp.abs(moved).reshape(8, 16, head_dim), axis=0)
                    at = pl.ds(g * 16, 16)
                    if first:
                        top = jnp.maximum(top, amax_tmp[k, at, :])
                    amax_tmp[k, at, :] = top
                elif direct:
                    out_words[
                        pl.ds(tile * num_heads + part * 8, 8), pl.ds(g * 8, 8), :
                    ] = pltpu.bitcast(words, jnp.float32)
                else:
                    out_words[
                        pl.ds(part * 8, 8), pl.ds(pl.multiple_of(t0 // 2, 8), 8), :
                    ] = pltpu.bitcast(words, jnp.float32)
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
        if rows:
            for k in range(replicas):
                top = jnp.max(jnp.transpose(amax_tmp[k]), axis=0, keepdims=True)
                at = token_chunk * (chunk // 128) + tile
                amax_part[k, at] = jnp.broadcast_to(top, amax_part.shape[2:])
        out_copy(pl.multiple_of(tile * 128, 128)).start()
        if send is not None:
            for k in range(1, replicas):
                remote_copy(pl.multiple_of(tile * 128, 128), k).start()
        if direct:
            pl.when(tile >= lag)(lambda: next_piece(tile - lag, next_chunk))
        return carry

    if direct:
        tiles = chunk // 128

        def amax_copy(k):
            """Every tile's token amax of replica (me + k) % replicas's heads,
            to that replica (`rows`)."""
            peer = (mine + k) % replicas
            src, dst = amax_part.at[peer], amax_in.at[mine]
            if k == 0:
                return pltpu.make_async_copy(src, dst, amax_sems.at[0])
            return pltpu.make_async_remote_copy(
                src,
                dst,
                amax_sems.at[1],
                amax_recv,
                device_id={send_axis: me - mine + peer},
                device_id_type=pl.DeviceIdType.MESH,
            )

        def amax_in_order():
            """amax_in as each token's, in token order: 1024 tokens a row,
            256 (one tile of each replica) at a time; the one-hot product of
            bf16 values (a max of bf16 outputs is one) is exact."""
            rows_out = amax_ref.shape[0]
            ci = jax.lax.broadcasted_iota(jnp.int32, (256, 256), 0)
            co = jax.lax.broadcasted_iota(jnp.int32, (256, 256), 1)
            lane = ci % 128
            g, t = lane // 16, 2 * (lane % 8) + (lane // 8) % 2
            # Local run 8 u + g of replica r is token run 16 u + 2 g + r.
            to_tokens = (co == 32 * g + 16 * (ci // 128) + t).astype(jnp.bfloat16)
            for c in range(4):
                parts = [
                    amax_in[r, pl.ds(c, rows_out, stride=4), 0, :]
                    for r in range(replicas)
                ]
                x = jnp.concatenate(parts, axis=1).astype(jnp.bfloat16)
                amax_ref[:, pl.ds(256 * c, 256)] = _dot(x, to_tokens, 0, interpret)

        def finish_all(next_chunk):
            if next_chunk:  # the turns are done with the lists
                start_lists(chunk_id + 1)
            jax.lax.fori_loop(
                0, tiles, functools.partial(finish, next_chunk=next_chunk), 0
            )
            if rows and not next_chunk:
                for k in range(replicas):
                    amax_copy(k).start()
            for i in range(max(0, tiles - lag), tiles):
                next_piece(i, next_chunk)

        if send is not None:
            # Every rank has entered the call: the replicas' outputs are live.
            pl.when(chunk_id == 0)(
                lambda: pl.semaphore_wait(pltpu.get_barrier_semaphore(), dcp)
            )
        pl.when(has_next)(lambda: finish_all(True))
        pl.when(jnp.logical_not(has_next))(lambda: finish_all(False))
        if send is not None:

            @pl.when(jnp.logical_not(has_next))
            def _():
                if rows:  # under the replica's last copies of this one's rows
                    amax_copy(0).wait()
                    amax_copy(1).wait_send()
                    amax_copy(1).wait_recv()
                    amax_in_order()

                def wait(_, carry):  # every tile's copy is the same size
                    remote_copy(0, 1).wait_recv()
                    return carry

                incoming = pl.num_programs(0) * tiles * (replicas - 1)
                jax.lax.fori_loop(0, incoming, wait, 0)
    else:  # the previous chunk's output copies ran under its blocks
        pl.when(chunk_id > 0)(wait_outputs)
        jax.lax.fori_loop(0, chunk // 128, finish, 0)
        pl.when(chunk_id == pl.num_programs(0) - 1)(wait_outputs)


def _layout(q_shape, topk: int, num_keys: int, q_head_major: bool):
    """``(num_heads, num_tokens, direct, word_heads, num_chunks, chunk)`` of
    queries ``q_shape``, their heads padded to _HEAD_ALIGN (`_kernel`)."""
    num_heads, num_tokens = q_shape[:2] if q_head_major else q_shape[1::-1]
    num_heads += -num_heads % _HEAD_ALIGN
    # A token's rows (t * H + h) of bf16 queries fill whole sublane tiles.
    direct = not q_head_major and num_heads % 16 == 0
    # A pair's word is its token times this (`_kernel`).
    word_heads = num_heads // 2 if direct else num_heads
    # CHUNK_TOKENS at 16 query heads; fewer tokens per step with more heads,
    # more pairs a token (the block word) or more page keys (the plan's pair
    # word, `_plan`).
    most = CHUNK_TOKENS * 16 // num_heads // (1 if direct else 2)
    key_bits = max(1, (num_keys - 1).bit_length())
    most = min(most, (1 << (_PAIR_BITS - 1)) // topk, 1 << (29 - key_bits))
    # Chunks of a multiple of 128 tokens and of whole pair-list copies (a
    # chunk's token words, chunk * word_heads, must fit `_WORD_BITS`: `_plan`).
    step = 128 * _COPY_WORDS // math.gcd(128 * topk, _COPY_WORDS)
    num_chunks = pl.cdiv(num_tokens, max(step, most // step * step))
    chunk = pl.cdiv(pl.cdiv(num_tokens, num_chunks), step) * step
    return num_heads, num_tokens, direct, word_heads, num_chunks, chunk


def rows_take(q_shape, topk: int, num_keys: int) -> bool:
    """Whether `msa_sparse_attention_lse_pairs` takes `rows` for token-major
    queries of one KV head ``q_shape``: whole chunks of a multiple of 512
    tokens (the last grid step orders the row amax 1024 tokens a row, two
    replicas' 512)."""
    _, num_tokens, direct, _, chunks, chunk = _layout(q_shape, topk, num_keys, False)
    return direct and chunks * chunk == num_tokens and num_tokens % 512 == 0


def _kv_heads(selected) -> int:
    """KV heads of ``selected`` (``[T, K]``: 1; ``[T, G, K]``: G)."""
    return selected.shape[1] if selected.ndim == 3 else 1


def _head_shape(q_shape, kv_heads: int):
    """Token-major ``q_shape`` of one of `kv_heads` KV heads' query heads."""
    return (q_shape[0], q_shape[1] // kv_heads) + tuple(q_shape[2:])


@functools.partial(jax.jit, static_argnames=("q_head_major", "interpret"))
def plan_pairs(
    q: jax.Array,
    selected: jax.Array,
    local_page: jax.Array,
    local_limit: jax.Array,
    page_table: jax.Array,
    *,
    q_head_major: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """The plan `msa_sparse_attention_lse_pairs` of these arguments runs
    (`_plan` and `_limit_rows`), for its ``plan``: a caller that picks the
    kernel in a conditional plans before it, so only the kernel waits for
    the branch."""
    kv_heads, topk = _kv_heads(selected), selected.shape[-1]
    _, num_tokens, _, word_heads, num_chunks, chunk = _layout(
        _head_shape(q.shape, kv_heads), topk, page_table_lib.num_keys(page_table),
        q_head_major,
    )  # fmt: skip
    pad = num_chunks * chunk - num_tokens
    # [G, T, K]: KV head g's lists are lists [g * chunks, (g + 1) * chunks).
    selected = selected.reshape(num_tokens, kv_heads, topk).transpose(1, 0, 2)
    selected = jnp.pad(selected, ((0, 0), (0, pad), (0, 0)), constant_values=-1)
    local_page = jnp.pad(local_page, (0, pad), constant_values=-1)
    local_limit = jnp.pad(local_limit, (0, pad))
    tokens, page_keys, blocks, meta = _plan(
        selected.reshape(kv_heads * num_chunks, chunk, topk),
        jnp.tile(local_page, kv_heads).reshape(kv_heads * num_chunks, chunk),
        page_table_lib.num_keys(page_table),
        word_heads,
        interpret=interpret,
    )
    limits = _limit_rows(local_limit.astype(jnp.int32), word_heads)
    return tokens, page_keys, blocks, meta, limits


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "head",
        "k_scale_row",
        "v_scale_row",
        "q_head_major",
        "identity_table",
        "interpret",
        "scheduling_group",
        "send",
        "rows",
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
    identity_table: bool = False,
    interpret: bool = False,
    plan: tuple[jax.Array, ...] | None = None,
    scheduling_group: int | None = None,
    send: tuple[str, int, int, int] | None = None,
    rank: jax.Array | None = None,
    rows: bool = False,
) -> tuple[jax.Array, ...]:
    """`msa_attention_lse.msa_sparse_attention_lse` of a 4-bit cache with
    head-major results, page-major: ``q [T, H, D]`` (``[H, T, D]`` with
    `q_head_major`) attending cache-row KV head `head`, ``selected [T, K]``
    page keys (``-1`` padded), ``local_page`` / ``local_limit [T]`` ->
    ``(out [H, T, D], lse [H, T] f32)``. ``selected [T, G, K]`` attends G KV
    heads in one call (token-major ``q [T, G * Hg, D]``, Hg a multiple of 16):
    KV head g reads cache head ``head + g`` and scale rows ``k_scale_row + 2 g``
    / ``v_scale_row + 2 g``, its queries heads ``[g Hg, (g + 1) Hg)``, its
    outputs those rows of ``out [G * Hg, T, D]``, as G calls concatenated
    would. ``plan``: `plan_pairs` of the same arguments (default: planned
    here). ``identity_table``: the caller guarantees that ``page_table`` maps
    every key to itself; the kernel then reads keys as pages and never
    reads the table (another table gives wrong pages). Needs the max-free
    softmax (`msa_attention_lse.MAX_FREE_BF16_QUERIES`). `scheduling_group`:
    an XLA scheduling group id the kernel call joins (this function's own
    call op is inlined without its metadata). `send` ``(axis, dcp, replicas,
    collective_id)``, inside a ``shard_map`` over `axis` (``rank``: this
    rank's index on it, ``int32[1]``): the query heads are `replicas` groups,
    group k owned by replica k of the rank's replica group (consecutive
    ranks), and ``out [replicas, H / replicas, T, D]`` holds at ``[r]`` replica
    r's outputs of this rank's heads, each finished tile copied to its owner
    by the kernel (the all-to-all of `msa_dcp_heads._attend_row_split`; one
    KV head, token-major queries of a multiple of 16 heads). `rows` (with
    `send`, and whole 128-token tiles in whole chunks): returns ``(rows,
    amax, lse)``, ``rows [replicas * T, H / replicas * D]`` this rank's heads'
    unrotated outputs of the replica group's tokens (`_kernel`'s `rows`: the
    row split in runs of `ROWS_RUN` tokens) and ``amax`` f32 their max |row|
    (`sp_quant_rows.amax_shape`)."""
    if not msa_attention_lse.MAX_FREE_BF16_QUERIES:
        raise ValueError(
            "page-major MSA prefill attention needs the max-free softmax "
            f"({msa_attention_lse.MAX_FREE_ENV}=1 and a score bound it accepts)"
        )
    # A token's queries are H / 2 f32 rows of bits, and `_kernel.finish` packs
    # bf16 outputs from f32 bits.
    if q.dtype != jnp.bfloat16:
        raise ValueError(f"page-major MSA prefill attention: {q.dtype} queries")
    scale_cache, row0 = msa_fp4.split_scales(scale_cache)
    msa_attention.check_cache(kv_cache, scale_cache)
    kv_heads = _kv_heads(selected)
    if kv_heads > 1 and (
        q_head_major or q.shape[1] % (16 * kv_heads) or k_scale_row + 1 != v_scale_row
    ):
        raise ValueError(
            f"{kv_heads} KV heads in one call: want token-major queries, 16 query "
            f"heads a KV head (not {q.shape[1]} / {kv_heads}) and scale rows (K, V) "
            "of a KV head adjacent"
        )
    if kv_heads > 1 and (head + kv_heads) * 2 * q.shape[-1] > kv_cache.shape[-1]:
        raise ValueError(
            f"KV heads [{head}, {head + kv_heads}) of a cache {kv_cache.shape[-1]} "
            f"bytes wide ({2 * q.shape[-1]} a head)"
        )
    num_heads, num_tokens, head_dim = (
        q.shape if q_head_major else _head_shape(q.shape, kv_heads)[1::-1] + q.shape[2:]
    )
    if send is not None and interpret:
        # The interpreter does not model remote copies of the bitcast output
        # views the kernel sends from.
        raise ValueError("outputs sent by remote copy need a TPU (not interpret)")
    if send is not None and (
        rank is None
        or kv_heads > 1
        or q_head_major
        or num_heads % 16
        or num_heads % send[2]
    ):
        raise ValueError(
            f"outputs sent to {send[2]} replicas: want token-major queries of one "
            f"KV head, a multiple of 16 and {send[2]} heads (not {num_heads}) and "
            "a rank"
        )
    if rows and (send is None or send[2] != 2 or (num_heads // 2) % 8):
        raise ValueError(
            f"outputs as rows: want outputs sent to 2 replicas, a multiple of 8 "
            f"heads each (not {num_heads} heads, send {send})"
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
            identity_table=identity_table,
            interpret=interpret,
            plan=plan,
            scheduling_group=scheduling_group,
        )
        return out[:num_heads], lse[:num_heads]
    topk = selected.shape[-1]
    tile_rows = 32 // q.dtype.itemsize
    _, _, direct, word_heads, num_chunks, chunk = _layout(
        _head_shape(q.shape, kv_heads) if not q_head_major else q.shape, topk,
        page_table_lib.num_keys(page_table), q_head_major,
    )  # fmt: skip
    lists = kv_heads * num_chunks
    if plan is None:
        plan = plan_pairs(
            q,
            selected,
            local_page,
            local_limit,
            page_table,
            q_head_major=q_head_major,
            interpret=interpret,
        )
    tokens, page_keys, blocks, meta, limits = plan
    padded_words = _padded_words(chunk, topk, page_table_lib.num_keys(page_table))
    if tokens.shape != (lists * padded_words,) or meta.shape != (lists * _META,):
        raise ValueError(
            f"a plan of {tokens.shape} words, {meta.shape} meta: not {lists} "
            f"lists of {chunk} tokens x top-{topk}"
        )
    pad = num_chunks * chunk - num_tokens
    if rows and not rows_take(q.shape, topk, page_table_lib.num_keys(page_table)):
        raise ValueError(
            f"outputs as rows: {num_tokens} tokens in chunks of {chunk}, not whole "
            "chunks of 512-token multiples"
        )
    q = jnp.pad(
        q, ((0, 0), (0, pad), (0, 0)) if q_head_major else ((0, pad), (0, 0), (0, 0))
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
    if chunk * topk > 1 << (_PAIR_BITS - 1) or chunk * topk % _COPY_WORDS:
        raise ValueError(
            f"{chunk} tokens x top-{topk} pairs: want at most 2^{_PAIR_BITS - 1}, "
            f"in whole {_COPY_WORDS}-word copies"
        )
    accumulator = pltpu.VMEM(((chunk + 1) * num_heads, head_dim), jnp.float32)
    if direct:
        q_scratch = [
            pltpu.VMEM(((chunk + tile_rows) * word_heads, head_dim), jnp.float32),
            accumulator,
            accumulator,
        ]
    else:
        q_scratch = [
            pltpu.VMEM(((chunk + 1) * num_heads, head_dim), jnp.float32),
            pltpu.VMEM(
                (num_heads, chunk, head_dim)
                if q_head_major
                else (chunk, num_heads, head_dim),
                q.dtype,
            ),
            accumulator,
            accumulator,
            pltpu.VMEM((num_heads, chunk, head_dim), q.dtype),
        ]
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    lse_spec = pl.BlockSpec(
        (num_heads, chunk), lambda p, *_: (p // num_chunks, p % num_chunks)
    )
    lse_shape = jax.ShapeDtypeStruct(
        (kv_heads * num_heads, num_chunks * chunk), jnp.float32
    )
    rows_scratch = []
    if rows:
        replicas = send[2]
        width = num_heads // replicas * head_dim
        tiles = num_tokens // 128
        amax_shape = sp_quant_rows.amax_shape(replicas * num_tokens)
        out_specs = [
            any_spec,
            pl.BlockSpec(amax_shape, lambda p, *_: (0, 0)),
            lse_spec,
        ]
        out_shape = [
            jax.ShapeDtypeStruct(
                (num_tokens // ROWS_RUN, replicas, ROWS_RUN, width), q.dtype
            ),
            jax.ShapeDtypeStruct(amax_shape, jnp.float32),
            lse_shape,
        ]
        tile_amax = pltpu.VMEM((replicas, tiles, 8, 128), jnp.float32)
        rows_scratch = [
            pltpu.VMEM((head_dim, head_dim), q.dtype),
            pltpu.VMEM((_ROWS_SLOTS, replicas, 8, 16, width), q.dtype),
            pltpu.VMEM((replicas, 128, 128), jnp.float32),
            tile_amax,
            tile_amax,
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA(()),
        ]
    else:
        out_specs = [any_spec, lse_spec]
        out_shape = [
            jax.ShapeDtypeStruct(
                (kv_heads * num_heads, num_chunks * chunk, head_dim)
                if send is None
                else (send[2], num_heads // send[2], num_chunks * chunk, head_dim),
                q.dtype,
            ),
            lse_shape,
        ]
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2 if send is None else 3,
        grid=(lists,),
        in_specs=[any_spec] * 7,
        out_specs=out_specs,
        scratch_shapes=q_scratch
        + [
            pltpu.VMEM((_RING, 1, rows_per_page, packing, row_width), kv_cache.dtype),
            pltpu.VMEM((_RING, 1) + scale_cache.shape[1:], jnp.float32),
            pltpu.SMEM(((_AHEAD + 1) * _TURN_WORDS,), jnp.int32),
            pltpu.SMEM((chunk * topk + _COPY_WORDS,), jnp.int32),
            pltpu.SMEM(((chunk + 1) * word_heads // _HEAD_ALIGN,), jnp.int32),
            # Blocks (`_plan_blocks`): a chunk's list as the plan lays it out
            # (`list_copy` steps chunks by this size).
            pltpu.SMEM((chunk * topk + _COPY_WORDS,), jnp.int32),
            pltpu.VMEM((_TURN, head_dim, head_dim), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2, _RING)),
            pltpu.SemaphoreType.DMA((4,)),
            pltpu.SemaphoreType.DMA((chunk // 128,)),
            pltpu.SemaphoreType.DMA((_AHEAD + 1,)),
        ]
        # The outputs' remote copies (`_kernel`'s `send`): sent and received.
        + (
            [pltpu.SemaphoreType.DMA((chunk // 128,)), pltpu.SemaphoreType.DMA(())]
            if send is not None
            else []
        )
        + rows_scratch,
    )
    outs = pl.pallas_call(
        functools.partial(
            _kernel,
            sm_scale=sm_scale,
            head=head,
            k_row=k_scale_row + row0,
            v_row=v_scale_row + row0,
            q_head_major=q_head_major,
            direct=direct,
            kv_heads=kv_heads,
            num_chunks=num_chunks,
            identity_table=identity_table,
            interpret=interpret,
            send=None if send is None else send[:3],
            rows=rows,
        ),
        grid_spec=grid_spec,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
            # The turn loop is bound by its scalar slots; spreading the critical
            # nodes over the schedule ran the call 0.6-1.4% faster (same outputs),
            # and these hoisting / long-live-range settings (the best of a sweep,
            # 24-40 x 4-16) another 1.3-1.7% at 1024-4096 tokens a core (the
            # turn: 85.3 -> 84.0 bundles a block, same ops; outputs unchanged).
            flags={
                "XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True,
                "XLA_TPU_EXTRA_HOISTING_RANGE_FOR_REGISTER_PRODUCERS": 28,
                "XLA_TPU_THRESHOLD_FOR_LONG_LIVE_RANGE_IN_FLOWDOWN": 8,
            },
            # Sent outputs: every copy is waited (sends and receives) in the
            # last grid step.
            **(
                {}
                if send is None
                else dict(collective_id=send[3], disable_semaphore_checks=True)
            ),
        ),
        interpret=interpret,
        name="minimax_m3_msa_prefill_pairs",
    )(
        page_table,
        meta,
        *([] if send is None else [jnp.reshape(rank, (1,)).astype(jnp.int32)]),
        q.reshape(-1, head_dim) if direct else q,
        # Copied a window at a time from where the plan wrote it.
        pltpu.with_memory_space_constraint(tokens, pltpu.HBM)
        if _list_in_hbm(tokens.size)
        else tokens,
        page_keys,
        blocks,
        limits,
        kv_cache,
        scale_cache,
    )
    if scheduling_group is not None:
        outs = xla_metadata.set_xla_metadata(
            tuple(outs), _scheduling_group_id=scheduling_group
        )
    if rows:
        out, amax, lse = outs
        return out.reshape(-1, out.shape[-1]), amax, lse
    out, lse = outs
    return out[..., :num_tokens, :], lse[:, :num_tokens]
