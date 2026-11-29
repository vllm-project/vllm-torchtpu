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
"""MiniMax Sparse Attention under decode context parallelism (DCP).

The ``dcp`` ranks that hold one replicated KV head split its context by
whole sparse blocks instead of each keeping all of it: with
``--cp-kv-cache-interleave-size`` equal to the block size, vLLM's logical
block ``j`` of a request covers ``dcp`` sparse blocks and rank ``r`` keeps
sparse block ``j * dcp + r`` in its page ``block_tables[j]``. So block ``b``
lives on rank ``b % dcp``, whole, and every block-level step stays local:

1. `msa_write_and_candidates_dcp`: each rank writes the K/V and index keys
   of its blocks' tokens, scores its blocks (the block max is over one
   block's keys, all on this rank) and keeps its local top-k candidates
   ``(score, block)`` under the selection's own order (forced blocks first,
   then score, ties to the lower block). The global top-k is a subset of the
   union of the ranks' local top-k, so exchanging ``dcp * topk`` candidates
   per token (an all-gather of ``[T, 2 * topk]`` f32, block ids as values)
   gives the exact non-DCP selection.
2. `msa_attend_dcp`: each rank merges the candidates into that selection,
   attends every query head of the KV head over the selected blocks it
   holds and returns the partial output with its log-sum-exp; the caller
   merges the ranks' partials (`attend_and_merge` runs both, or
   `ops.msa.merge_head_partials` merges over several KV heads).

A DCP group wider than a KV head's TP replicas (e.g. DCP 8 at TP 8 with 4
KV heads) spans ``G = dcp / replicas`` KV heads: every rank then stores all
``G`` heads' K/V rows (and the one shared index-key head) for its blocks,
and runs both steps per head; the caller all-gathers the new K/V and index
queries of the group's heads along with the query heads.
"""

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_attention,
    msa_attention_lse,
    msa_fp4,
    msa_indexer,
    msa_select,
    msa_write,
)

_NEG_INF = float("-inf")
_LANES = 128
# Decode-sized batches (up to this many rows) pick in row blocks of a vreg's
# lanes, transposed, where that pads less than `msa_select.DEFAULT_BLOCK_ROWS`
# (c48 b36: 288 rows in 3 x 128, not 2 x 256: candidates 12.0 -> 3.4 us per
# layer, twins j-1b4fb146, j-ec9e7ff6; c48 b23's 184 rows in 2 x 128 were
# slower than in one block of 184, 4.6 -> 6.3 us at 136K context).
_DECODE_CANDIDATE_TOKENS = 1024

# Up to this many tokens (`msa_attention.SMALL_BATCH_TOKENS` is the non-DCP
# limit; every decode bucket) an 8-token verify group fills an attention tile
# alone: a 16-token tile holds two requests' disjoint page unions, so its
# groups score twice the rows over the same pages (AOT, 4-bit 16-page step:
# ~1,450 bundles at 8 tokens vs ~2,240 at 16). With the twins' selections
# dispersed as served (int4 index-scale fill), c48 b37 decode attention was
# 223 us per layer in 16-token tiles (j-52ca6e4b). Before that fill, the
# twins' tiles were nearly empty and 8-token ones lost on per-tile cost
# (c48 b39 108.4 -> 116.7 ms per step, j-82660a13 vs j-8a29ceb0).
DCP_SMALL_BATCH_TOKENS = 1024
# Pages per kernel step of those 8-token tiles: a tile's 128 query rows keep
# a 32-page score tile the size of a 16-token tile's 16-page one (AOT: 32
# pages ~3,000 bundles vs 2 x ~1,700 for two 16-page steps), and a tile pays
# a group step's fixed cost (~0.7 us) once per 32 pages, not 16 (c4 b3: -4.6
# us per call, c16 b6: -3.7, twins j-315ea1ce, j-c2aafd46). A step of one
# tile too, now that 8-bit pages enter the MXU as stored: c4 b1 decode
# attention 5.9 -> 5.3 us per call (twins j-e5b22c98, j-52a1417f; while
# pages were unpacked to bf16 it was +2.9 us, j-315ea1ce).
_SMALL_BATCH_PAGES_PER_STEP = 32


# Decode steps of up to this many tokens run `_decode_plan_kernel`: its dense
# per-tile unions cost per tile, and at 16 tiles the XLA path was cheaper
# (standalone bench j-8228a157: 8 tokens 4.0 vs 5.2 us, 48 tokens 4.8 vs 6.6,
# 128 tokens 9.0 vs 7.9).
_PLAN_MAX_TOKENS = 64
# A pair's prefill-sized steps pass the attention their own and the peer's
# query heads as two arrays and swap back the peer's partials by a permute
# (`attend_and_merge`): no concatenated copy of the queries (a fusion of
# ~20 us per layer at 8K tokens in the c4 twin) and no all-to-all.
SPLIT_PAIR_QUERIES = True


def rank_array(rank: int | jax.Array) -> jax.Array:
    """The DCP rank as an ``int32[1]`` array.

    Callers pass it as a traced input (`ops.msa.get_msa_dcp_op` feeds a
    per-rank device buffer), so all ranks lower to one program: a Python
    ``int`` rank is baked into the HLO and gives every rank its own
    executable, compile and cache entry.
    """
    return jnp.asarray(rank, dtype=jnp.int32).reshape(1)


def owner_pages(
    block_tables_2d: jax.Array,
    seq_id: jax.Array,
    pos: jax.Array,
    valid: jax.Array,
    *,
    block_size: int,
    rank: int | jax.Array,
    dcp: int,
) -> jax.Array:
    """This rank's page of each token, dropped for tokens of other ranks."""
    block = pos // block_size
    page = block_tables_2d[seq_id, block // dcp]
    return jnp.where(valid & (block % dcp == rank), page, msa._DROPPED_PAGE)


def local_seq_lens(
    seq_lens: jax.Array, *, block_size: int, rank: int | jax.Array, dcp: int
) -> jax.Array:
    """A length whose page count is the number of blocks this rank holds:
    blocks ``rank, rank + dcp, ...`` below ``ceil(len / block_size)``."""
    blocks = -(-seq_lens // block_size)
    return jnp.maximum(blocks - rank + dcp - 1, 0) // dcp * block_size


def _candidates_kernel(
    rank_ref,
    scores_ref,
    pos_ref,
    score_out_ref,
    block_out_ref,
    *,
    block_size,
    topk,
    init_blocks,
    local_blocks,
    dcp,
    col_bits,
):
    """`msa_select._kernel` over this rank's columns (column ``c`` is block
    ``c * dcp + rank``), also returning the picked scores, over the whole
    width. The rank is read from SMEM so that every rank runs the same
    program."""
    rank = rank_ref[0]
    rows, width = scores_ref.shape
    num_visible = pos_ref[...] // block_size + 1

    s = scores_ref[...]
    cols = jax.lax.broadcasted_iota(jnp.int32, (rows, width), 1)
    blocks = cols * dcp + rank
    visible = blocks < num_visible
    s = jnp.where(visible, s, _NEG_INF)
    s = jnp.where(
        visible & (blocks >= num_visible - local_blocks),
        msa_select._FORCED_LOCAL_SCORE,
        s,
    )
    s = jnp.where(visible & (blocks < init_blocks), msa_select._FORCED_INIT_SCORE, s)
    # The scores the transposed kernel's keys keep, so both order alike.
    s = _key_scores(_score_keys(s, cols, col_bits), col_bits)[0]
    picked_scores, picked_blocks = [], []
    for _ in range(topk):
        best_score = jnp.max(s, axis=1, keepdims=True)
        best = jnp.min(jnp.where(s == best_score, cols, width), axis=1, keepdims=True)
        picked_scores.append(best_score)
        picked_blocks.append(jnp.where(best_score > _NEG_INF, best * dcp + rank, -1))
        s = jnp.where(cols == best, _NEG_INF, s)
    odd = (rank & 1) == 1  # picks in reverse (`local_candidates`)
    for out_ref, picked in (
        (score_out_ref, picked_scores),
        (block_out_ref, picked_blocks),
    ):
        out_ref[...] = jnp.where(
            odd,
            jnp.concatenate(picked[::-1], axis=1),
            jnp.concatenate(picked, axis=1),
        )


# `_candidates_kernel_t` picks on int32 keys that order the selection in one
# comparison: an order-preserving code of the score, shifted right one bit
# (keys span less than 2**31) with its low `_key_bits(num_cols)` bits holding
# the inverted column, so that the larger key is the higher score and, among
# equal kept scores, the lower column. Keys are distinct, so a row's picks
# are its `topk` largest keys, best first. The scores keep 11 mantissa
# bits (they come from fp8 / 4-bit keys and bf16 or e4m3 queries); every
# rank keys with the same bits, so a DCP group's lists merge exactly
# (`merge_pair_candidates`) on the scores the picks return. (The non-DCP
# `msa_select` orders full f32 scores: near-ties may resolve differently.)
_KEY_TOP = 1 << 30

# Column bits of every key up to 2,048 columns (262,144 tokens of 128-token
# blocks on one rank), whatever the scores' padded width, so that the tile
# classes of a step and the token-order path keep the same scores.
_MIN_KEY_BITS = 11


def _key_bits(num_cols: int) -> int:
    return max(_MIN_KEY_BITS, (num_cols - 1).bit_length())


def _score_keys(s: jax.Array, cols: jax.Array, col_bits: int) -> jax.Array:
    """f32 scores ``s`` and their int32 column ids -> distinct int32 keys in
    ``[-2**30, 2**30)`` (see `_KEY_TOP`)."""
    low = (1 << col_bits) - 1
    code = pltpu.bitcast(s, jnp.int32)
    code = jnp.where(code < 0, code ^ 0x7FFFFFFF, code)
    return ((code >> 1) & ~low) | (low - cols)


def _key_scores(keys: jax.Array, col_bits: int) -> tuple[jax.Array, jax.Array]:
    """Keys -> (their kept f32 scores, -inf for -inf scores; columns)."""
    low = (1 << col_bits) - 1
    high = keys & ~low
    neg_inf_code = (-0x00800000 ^ 0x7FFFFFFF) >> 1  # -inf (0xFF800000): code >> 1
    code = high << 1
    bits = jnp.where(code < 0, code ^ 0x7FFFFFFF, code)
    score = jnp.where(
        high <= (neg_inf_code & ~low), _NEG_INF, pltpu.bitcast(bits, jnp.float32)
    )
    return score, low - (keys & low)


# `_candidates_kernel_t` builds keys `_KEY_CHUNK[pretransposed]` columns at a
# time, and merges them `_sort_vregs(topk)` vregs (8 columns each) at a time into a
# running sorted top-k per (sublane, lane): a sorting network on the group,
# then the elementwise maxima of the descending top and the ascending group
# (the top of both, one bitonic sequence) and a bitonic sort: ~26 VALU ops
# per key vreg (a compare-exchange is two compares and two selects), each
# loaded once (AOT: 119 bundles per 16-vreg group), where `topk` serial
# passes of a running max over every key took 3 ops per vreg and pass (48 at
# top-16) and a cross-sublane reduction between passes.
_KEY_CHUNK = {True: 32, False: _LANES}
_SORT_VREGS = 16


def _sort_vregs(topk: int) -> int:
    """Key vregs per merged group: `_SORT_VREGS`, or the power of two that
    holds `topk`."""
    return max(_SORT_VREGS, 1 << (topk - 1).bit_length())


def _sort_pairs(n: int) -> list[tuple[int, int]]:
    """Batcher's odd-even merge sort of `n` (a power of two) elements, as
    compare-exchanges ``(i, j)``, ``i < j``."""
    pairs, p = [], 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        pairs.append((i + j, i + j + k))
            k //= 2
        p *= 2
    return pairs


def _bitonic_pairs(n: int) -> list[tuple[int, int]]:
    """Compare-exchanges that sort a bitonic sequence of `n` (a power of two)."""
    return [
        (i, i + k)
        for k in (n >> s for s in range(1, n.bit_length()))
        for i in range(n)
        if not i & k
    ]


def _sorted_desc(v: list, pairs: list[tuple[int, int]]) -> list:
    """`v` (vregs) through compare-exchanges, the larger to the lower index."""
    v = list(v)
    for i, j in pairs:
        hi = v[i] > v[j]
        v[i], v[j] = jnp.where(hi, v[i], v[j]), jnp.where(hi, v[j], v[i])
    return v


def _candidates_kernel_t(
    rank_ref,
    scores_ref,
    pos_ref,
    score_out_ref,
    block_out_ref,
    key_ref,
    *,
    block_size,
    topk,
    init_blocks,
    local_blocks,
    dcp,
    col_bits,
    real_cols,
    pretransposed=False,
):
    """`_candidates_kernel` with the row block transposed in VMEM: columns
    on sublanes, rows on lanes (``pos_ref [1, rows]``, outputs ``[topk,
    rows]``). Each row's picks come from elementwise sorting networks over
    vregs and sublanes on the VPU (see `_sort_vregs`) instead of reductions
    across lanes on the XLU, which bound the row-major picks (~310 bundles
    per pick of a 256 x 128 block in the LLO), over packed keys
    (`_score_keys`). `pretransposed` scores already come as ``[columns,
    rows]``.

    The block keys and merges only the columns its rows can see (the scores
    span max-model-len, mostly past every row's context): a loop bound read
    from its positions, one body for every width."""
    rank = rank_ref[0]
    num_cols = scores_ref.shape[0 if pretransposed else 1]
    rows = pos_ref.shape[1]
    chunk = _KEY_CHUNK[pretransposed]
    num_visible = pos_ref[...] // block_size + 1  # [1, rows]
    # A rank's blocks below n are among its first ceil(n / dcp) columns.
    needed = (jnp.max(num_visible) + dcp - 1) // dcp
    # Whole groups of columns, and a half group where that pads less.
    sort_vregs = _sort_vregs(topk)
    group_cols = 8 * sort_vregs
    half_cols = group_cols // 2
    halves = jnp.clip((needed + half_cols - 1) // half_cols, 2, num_cols // half_cols)
    groups, half = halves // 2, halves % 2
    chunks = (halves * half_cols + chunk - 1) // chunk

    def build(c, carry):
        start = pl.multiple_of(c * chunk, chunk)
        if pretransposed:
            s = scores_ref[pl.ds(start, chunk), :]
        else:
            s = scores_ref[:, pl.ds(start, chunk)].T
        cols = start + jax.lax.broadcasted_iota(jnp.int32, (chunk, rows), 0)
        blocks = cols * dcp + rank
        visible = (blocks < num_visible) & (cols < real_cols)
        s = jnp.where(visible, s, _NEG_INF)
        s = jnp.where(
            visible & (blocks >= num_visible - local_blocks),
            msa_select._FORCED_LOCAL_SCORE,
            s,
        )
        if init_blocks:
            s = jnp.where(
                visible & (blocks < init_blocks), msa_select._FORCED_INIT_SCORE, s
            )
        key_ref[pl.ds(start, chunk), :] = _score_keys(s, cols, col_bits)
        return carry

    jax.lax.fori_loop(0, chunks, build, 0)
    bitonic_pairs = _bitonic_pairs(sort_vregs)

    def group_sorted(g, lanes, n=sort_vregs):
        """The `n` key vregs from column group `g`, sorted descending."""
        start = pl.multiple_of(g * group_cols, group_cols)
        v = [key_ref[pl.ds(start + 8 * i, 8), lanes] for i in range(n)]
        return _sorted_desc(v, _sort_pairs(n))

    def merged(top, other):
        """The top of descending `top` and ascending `other` (its last
        ``len(other)`` places), descending."""
        n = len(top) - len(other)
        maxima = [jnp.maximum(a, b) for a, b in zip(top[n:], other)]
        return _sorted_desc([*top[:n], *maxima], bitonic_pairs)

    lane_picks = []
    for lane0 in range(0, rows, _LANES):
        lanes = pl.ds(lane0, _LANES)
        top = jax.lax.fori_loop(
            1,
            groups,
            lambda g, top, lanes=lanes: tuple(
                merged(top, group_sorted(g, lanes)[::-1])
            ),
            tuple(group_sorted(0, lanes)),
        )
        top = jax.lax.fori_loop(
            0,
            half,
            lambda _, top, lanes=lanes: tuple(
                merged(top, group_sorted(groups, lanes, sort_vregs // 2)[::-1])
            ),
            top,
        )
        # Each sublane holds its own columns' top; merge across sublanes.
        for shift in (4, 2, 1):
            top = merged(top, [pltpu.roll(t, shift, 0) for t in top[::-1]])
        lane_picks.append(top[:topk])
    picks = [
        jnp.concatenate([lp[k][:1] for lp in lane_picks], axis=1) for k in range(topk)
    ]
    # Odd ranks list their picks in reverse (`local_candidates`).
    keys = jnp.where(
        (rank & 1) == 1, jnp.concatenate(picks[::-1]), jnp.concatenate(picks)
    )
    score, col = _key_scores(keys, col_bits)
    score_out_ref[...] = score
    block_out_ref[...] = jnp.where(score > _NEG_INF, col * dcp + rank, -1)


# Row blocks of a multiple of this many rows (a vreg's lanes) pick
# transposed (`_candidates_kernel_t`, `_merge_kernel_t`); smaller decode
# blocks would fill few lanes of each vreg.
_TRANSPOSED_ROWS = 128


@functools.partial(
    jax.jit,
    static_argnames=(
        "block_size",
        "topk",
        "init_blocks",
        "local_blocks",
        "dcp",
        "block_rows",
        "tile_major",
        "lane_major",
        "interpret",
    ),
)
def local_candidates(
    scores: jax.Array,
    pos: jax.Array,
    *,
    block_size: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    rank: int | jax.Array,
    dcp: int,
    block_rows: int = msa_select.DEFAULT_BLOCK_ROWS,
    live_rows: jax.Array | None = None,
    tile_major: bool = False,
    lane_major: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """This rank's top-k ``(scores [T, topk] f32, blocks [T, topk] i32)``,
    in the selection's order (best first), reversed on ranks of odd index:
    a DCP pair's lists then meet as one bitonic sequence
    (`merge_pair_candidates`), and wider groups' merges take any order.

    With `live_rows` (a traced count), only the row blocks holding rows
    ``[0, live_rows)`` are picked; the other rows' results are unset.

    ``scores [T, 1, P]`` are this rank's block scores (column ``c`` is global
    block ``c * dcp + rank``), ``[P, T]`` transposed, or with `tile_major`
    ``[tiles, P, rows]`` (the large tiles' layout in `msa_indexer`, a row
    block per tile); forced blocks carry `msa_select`'s forced
    scores and missing picks are ``(-inf, -1)``.

    With `lane_major` they come back as ``[topk, R]``, rows on the lanes,
    for ``R >= T`` rows (the padded rows' results are unset).
    """
    pretransposed = tile_major or scores.ndim == 2
    if tile_major:
        num_tiles, num_cols, block_rows = scores.shape
        num_tokens = num_tiles * block_rows
    elif pretransposed:
        num_cols, num_tokens = scores.shape
    else:
        num_tokens, num_heads, num_cols = scores.shape
        if num_heads != 1:
            raise NotImplementedError(
                f"MSA block selection expects one index head per rank, got {num_heads}."
            )
    # A decode batch fills one block of its own (sublane-rounded) size, not
    # `block_rows` rows mostly of padding: the kernel's topk passes scan every
    # row of the block.
    if not tile_major:
        block_rows = min(block_rows, max(8, -(-num_tokens // 8) * 8))
    # 128-row transposed blocks (rows on the lanes) where they pad less, and for
    # a batch of at most 128 rows (decode; 2 x 128 for 184 rows was slower in
    # the c48 twin, `_DECODE_CANDIDATE_TOKENS`): they pick with
    # elementwise maxima, where a row-major block of a few rows chains three
    # cross-lane reductions per pick (7,389 cycles at 8 rows, AOT): 6.5 ->
    # 4.6 us per call at 8-40 rows, bit-identical (bench j-05ee4bfa). Not for
    # a class with `live_rows`: its unpadded scores must hold whole blocks of
    # the size it was planned for (below).
    rows_128 = -(-num_tokens // _TRANSPOSED_ROWS) * _TRANSPOSED_ROWS
    if (
        not tile_major
        and live_rows is None
        and num_tokens <= _DECODE_CANDIDATE_TOKENS
        and (
            num_tokens <= _TRANSPOSED_ROWS
            or rows_128 < -(-num_tokens // block_rows) * block_rows
        )
    ):
        block_rows = _TRANSPOSED_ROWS
    if pretransposed:
        block_rows = -(-block_rows // _TRANSPOSED_ROWS) * _TRANSPOSED_ROWS
    pad = -num_tokens % block_rows
    s = scores if pretransposed else scores[:, 0]
    if pad and (live_rows is None or num_tokens < block_rows):
        s = jnp.pad(s, ((0, 0), (0, pad)) if pretransposed else ((0, pad), (0, 0)))
    # Without `live_rows` every row block runs, so a last block past the
    # scores always reads past them: in the c48 decode twin (384 tokens, DCP 2,
    # 4-bit) that halted every chip at warmup (j-433e936a). A class's grid
    # stops at its live rows, so its scores keep no padded copy (~17 us per
    # layer for the c48 mixed step's small tiles, j-c22c589e); its last block
    # reads past them only when the live rows reach it. Padding rows pick from
    # garbage and are dropped, as the kernels reduce within a row only.
    p = jnp.pad(pos, (0, pad))[:, None]
    # Every rank keys with the bits of the unpadded width (`_MIN_KEY_BITS`).
    col_bits = _key_bits(num_cols)
    transposed = block_rows % _TRANSPOSED_ROWS == 0
    num_blocks = (num_tokens + pad) // block_rows
    scratch = []
    if transposed:
        # Whole column groups (`_candidates_kernel_t`); the kernel masks the
        # padded columns. A width that is not a multiple of the group takes a
        # padded copy (the served widths, max_model_len / block / dcp
        # columns, are whole groups).
        kernel = functools.partial(
            _candidates_kernel_t, real_cols=num_cols, pretransposed=pretransposed
        )
        group_cols = 8 * _sort_vregs(topk)
        if num_cols % group_cols:
            col_pad = -num_cols % group_cols
            widths = [(0, col_pad), (0, 0)] if pretransposed else [(0, 0), (0, col_pad)]
            s = jnp.pad(s, [(0, 0)] * (s.ndim - 2) + widths, constant_values=_NEG_INF)
            num_cols += col_pad
        pos_spec = pl.BlockSpec((1, block_rows), lambda i: (0, i))
        p = p.T
        out_spec = pl.BlockSpec((topk, block_rows), lambda i: (0, i))
        out_dims = (topk, num_tokens + pad)
        scratch = [pltpu.VMEM((num_cols, block_rows), jnp.int32)]
    else:
        kernel = _candidates_kernel
        pos_spec = pl.BlockSpec((block_rows, 1), lambda i: (i, 0))
        out_spec = pl.BlockSpec((block_rows, topk), lambda i: (i, 0))
        out_dims = (num_tokens + pad, topk)
    picked_scores, picked_blocks = pl.pallas_call(
        functools.partial(
            kernel,
            block_size=block_size,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            dcp=dcp,
            col_bits=col_bits,
        ),
        grid=(
            num_blocks
            if live_rows is None
            else jnp.clip(-(-live_rows // block_rows), 1, num_blocks),
        ),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            (
                pl.BlockSpec((None, num_cols, block_rows), lambda i: (i, 0, 0))
                if tile_major
                else pl.BlockSpec((num_cols, block_rows), lambda i: (0, i))
                if pretransposed
                else pl.BlockSpec((block_rows, num_cols), lambda i: (i, 0))
            ),
            pos_spec,
        ],
        out_specs=[out_spec, out_spec],
        out_shape=[
            jax.ShapeDtypeStruct(out_dims, jnp.float32),
            jax.ShapeDtypeStruct(out_dims, jnp.int32),
        ],
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",) if live_rows is None else ("arbitrary",),
            vmem_limit_bytes=msa_select._VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name="minimax_m3_msa_dcp_candidates",
    )(rank_array(rank), s, p)
    if transposed != lane_major:
        picked_scores, picked_blocks = picked_scores.T, picked_blocks.T
    if lane_major:
        return picked_scores, picked_blocks
    return picked_scores[:num_tokens], picked_blocks[:num_tokens]


def pack_candidates(scores: jax.Array, blocks: jax.Array) -> jax.Array:
    """``[T, 2 * topk]`` f32: scores, then the block ids as f32 values, so one
    all-gather moves both.

    The ids travel as values (exact below 2**24; a block id is below
    max_model_len / block_size), not bitcast: a bitcast id is a subnormal
    f32 (and -1 a NaN), which a TPU collective may flush to zero or
    canonicalize, and every id would decode as block 0.
    """
    return jnp.concatenate([scores, blocks.astype(jnp.float32)], axis=-1)


def merge_candidates(candidates: jax.Array, topk: int) -> jax.Array:
    """Global selection ``[T, topk]`` (``-1`` padded) from every rank's
    packed candidates ``[dcp, T, 2 * topk]``, in `msa_select.select_blocks`'s
    order: score descending, ties to the lower block."""
    dcp, num_tokens, _ = candidates.shape
    scores = candidates[..., :topk]
    blocks = candidates[..., topk:].astype(jnp.int32)
    s = scores.transpose(1, 0, 2).reshape(num_tokens, dcp * topk)
    b = blocks.transpose(1, 0, 2).reshape(num_tokens, dcp * topk)
    # The real candidates (score > -inf) are distinct blocks: a rank picks
    # distinct columns and ranks hold disjoint blocks. So each one's place in
    # the order is the number of real candidates ahead of it, and the merge
    # is two dense compare-reduce fusions instead of topk dependent steps.
    # Their [rows, dcp * topk, dcp * topk] operands stay fused into the
    # reductions (dcp * topk <= 128 lanes per row at the served shapes).
    real = s > _NEG_INF
    s_i, b_i = s[:, :, None], b[:, :, None]
    s_j, b_j = s[:, None, :], b[:, None, :]
    ahead = real[:, None, :] & ((s_j > s_i) | ((s_j == s_i) & (b_j < b_i)))
    place = jnp.where(real, jnp.sum(ahead, axis=2, dtype=jnp.int32), topk)
    slot = jnp.arange(topk, dtype=jnp.int32)[None, None, :]
    return jnp.max(jnp.where(place[:, :, None] == slot, b_i, -1), axis=1)


def _merge_kernel(c_ref, o_ref, *, topk: int):
    """`merge_candidates` of a block of tokens, every head, in VMEM: ``topk``
    steps of (best score, lowest block among its ties) over the ``dcp *
    topk`` candidates. ``c_ref [dcp, Bt, G * 2 * topk]``, ``o_ref [Bt, G *
    topk]``."""
    dcp, block_t, width = c_ref.shape
    lane = jax.lax.broadcasted_iota(jnp.int32, (block_t, topk), 1)
    no_block = jnp.iinfo(jnp.int32).max
    for g in range(width // (2 * topk)):
        base = g * 2 * topk
        s = jnp.concatenate(
            [c_ref[r, :, base : base + topk] for r in range(dcp)], axis=1
        )
        b = jnp.concatenate(
            [c_ref[r, :, base + topk : base + 2 * topk] for r in range(dcp)], axis=1
        ).astype(jnp.int32)
        out = jnp.full((block_t, topk), -1, jnp.int32)
        for k in range(topk):
            best_score = jnp.max(s, axis=1, keepdims=True)
            best = jnp.min(
                jnp.where(s == best_score, b, no_block), axis=1, keepdims=True
            )
            out = jnp.where(lane == k, jnp.where(best_score > _NEG_INF, best, -1), out)
            s = jnp.where(b == best, _NEG_INF, s)
        o_ref[:, g * topk : (g + 1) * topk] = out


def _merge_kernel_t(c_ref, o_ref, *, topk: int, slots_major: bool = False):
    """`_merge_kernel` with each rank's block transposed in VMEM: candidate
    slots on sublanes, tokens on lanes, so a head's ``dcp * topk``
    candidates are whole vreg rows of the ranks' blocks (no lane shuffles)
    and each pick reduces across vregs and sublanes on the VPU instead of
    across lanes on the XLU. ``c_ref [dcp, Bt, G * 2 * topk]`` (``[dcp, G *
    2 * topk, Bt]`` with `slots_major`), ``o_ref [Bt, G * topk]``."""
    dcp = c_ref.shape[0]
    width = c_ref.shape[1 if slots_major else 2]
    # [width, Bt] each
    ranks = [c_ref[r] if slots_major else c_ref[r].T for r in range(dcp)]
    no_block = jnp.iinfo(jnp.int32).max
    out = []
    for g in range(width // (2 * topk)):
        base = g * 2 * topk
        s = jnp.concatenate([c[base : base + topk] for c in ranks], axis=0)
        b = jnp.concatenate(
            [c[base + topk : base + 2 * topk] for c in ranks], axis=0
        ).astype(jnp.int32)
        for _ in range(topk):
            best_score = jnp.max(s, axis=0, keepdims=True)  # [1, Bt]
            best = jnp.min(
                jnp.where(s == best_score, b, no_block), axis=0, keepdims=True
            )
            out.append(jnp.where(best_score > _NEG_INF, best, -1))
            s = jnp.where(b == best, _NEG_INF, s)
    o_ref[...] = jnp.concatenate(out, axis=0).T


# Merges of more than this many candidates per token (DCP 8: 128) run
# `_merge_kernel`: `merge_candidates`' [rows, n, n] ranking and the relayouts
# of the [dcp, rows, 2 * topk] candidates into rows cost ~3 ms per layer in the
# c64 mixed step (32768 rows; j-c1444339). Narrower ones keep the dense
# ranking, cheap at n = 32 (`msa_attend_dcp` merges a DCP pair by
# `merge_pair_candidates`).
_KERNEL_MERGE_MIN_CANDIDATES = 64
_MERGE_BLOCK_TOKENS = 256


def merge_head_candidates(
    candidates: jax.Array,
    topk: int,
    interpret: bool = False,
    slots_major: bool = False,
) -> jax.Array:
    """`merge_candidates` per KV head: ``[dcp, T, G * 2 * topk]`` (each
    rank's `pack_candidates` of its ``G`` heads, head-major), or ``[dcp, G *
    2 * topk, T]`` with `slots_major` (tokens on the lanes) -> selection
    ``[T, G, topk]``."""
    if slots_major:
        dcp, width, num_tokens = candidates.shape
    else:
        dcp, num_tokens, width = candidates.shape
    num_heads = width // (2 * topk)
    if slots_major and dcp * topk >= _KERNEL_MERGE_MIN_CANDIDATES:
        block_t = min(_MERGE_BLOCK_TOKENS, -(-num_tokens // _LANES) * _LANES)
        pad = -num_tokens % block_t
        out = pl.pallas_call(
            functools.partial(_merge_kernel_t, topk=topk, slots_major=True),
            grid=((num_tokens + pad) // block_t,),
            in_specs=[pl.BlockSpec((dcp, width, block_t), lambda i: (0, 0, i))],
            out_specs=pl.BlockSpec((block_t, num_heads * topk), lambda i: (i, 0)),
            out_shape=jax.ShapeDtypeStruct(
                (num_tokens + pad, num_heads * topk), jnp.int32
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            interpret=interpret,
            name="minimax_m3_msa_dcp_merge",
        )(jnp.pad(candidates, ((0, 0), (0, 0), (0, pad))))
        return out[:num_tokens].reshape(num_tokens, num_heads, topk)
    if slots_major:
        candidates = candidates.transpose(0, 2, 1)
    if dcp * topk < _KERNEL_MERGE_MIN_CANDIDATES:
        rows = candidates.reshape(dcp, num_tokens * num_heads, 2 * topk)
        return merge_candidates(rows, topk).reshape(num_tokens, num_heads, topk)
    block_t = min(_MERGE_BLOCK_TOKENS, -(-num_tokens // 8) * 8)
    pad = -num_tokens % block_t
    c = jnp.pad(candidates, ((0, 0), (0, pad), (0, 0)))
    kernel = _merge_kernel_t if block_t % _TRANSPOSED_ROWS == 0 else _merge_kernel
    out = pl.pallas_call(
        functools.partial(kernel, topk=topk),
        grid=((num_tokens + pad) // block_t,),
        in_specs=[pl.BlockSpec((dcp, block_t, width), lambda i: (0, i, 0))],
        out_specs=pl.BlockSpec((block_t, num_heads * topk), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens + pad, num_heads * topk), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_merge",
    )(c)
    return out[:num_tokens].reshape(num_tokens, num_heads, topk)


def merge_pair_candidates(candidates: jax.Array, topk: int) -> jax.Array:
    """`merge_head_candidates` of a DCP pair as a set: ``[2, T, G * 2 *
    topk]``, the pair's `pack_candidates` in either order -> ``[T, G,
    topk]`` holding the same blocks, in no particular order (``-1`` for
    missing picks).

    One rank's picks are sorted in the selection's order (score descending,
    ties to the lower block; missing picks ``(-inf, -1)`` last), the other's
    reversed (`local_candidates`), so the top ``topk`` of their union is the
    better of slot ``i`` of each (a bitonic merge's first step): one
    elementwise fusion instead of the dense ranking (~20 us per layer at 8K
    tokens, c4 twin j-2e5da13f). The attention reads a token's selection as
    a set (page unions and membership compares)."""
    picks = []
    for g in range(candidates.shape[2] // (2 * topk)):
        c = candidates[:, :, 2 * topk * g : 2 * topk * (g + 1)]
        s0, s1 = c[0, :, :topk], c[1, :, :topk]
        b0, b1 = c[0, :, topk:].astype(jnp.int32), c[1, :, topk:].astype(jnp.int32)
        first = (s0 > s1) | ((s0 == s1) & (b0 < b1))
        s = jnp.where(first, s0, s1)
        picks.append(jnp.where(s > _NEG_INF, jnp.where(first, b0, b1), -1))
    return jnp.stack(picks, axis=1)


# Tokens per grid step of `fold_rotated_queries`.
_FOLD_BLOCK_TOKENS = 2048


def fold_rotated_queries(
    index_q: jax.Array, pad: int, *, interpret: bool = False
) -> jax.Array:
    """`msa_fp4.rotate_queries` of ``index_q [T, G, D]`` as the indexer's f32
    query rows ``[T * G + pad, D]`` (`msa_indexer.class_plan`'s
    `fold_queries`): row ``t * G + h`` holds head ``h`` of token ``t``, the
    `pad` rows after them zeros. Reads the queries head-major, as the group
    gather leaves them (`ops.msa.gather_group_kv`): as XLA ops the rotation's
    head-major bf16 output took a copy to (token, head) rows, 27 us per layer
    at 8K tokens (c64 mixed twin j-b723c516)."""
    num_tokens, num_heads, head_dim = index_q.shape
    if index_q.dtype != jnp.bfloat16:
        rows = msa_fp4.rotate_queries(index_q).reshape(num_tokens * num_heads, head_dim)
        return jnp.pad(rows.astype(jnp.float32), ((0, pad), (0, 0)))
    block_t = min(_FOLD_BLOCK_TOKENS, -(-num_tokens // 8) * 8)
    in_steps = pl.cdiv(num_tokens, block_t)

    def kernel(x_ref, h_ref, o_ref):
        step = pl.program_id(0)

        def store(masked):
            token = step * block_t + jax.lax.broadcasted_iota(
                jnp.int32, (block_t, head_dim), 0
            )
            for h in range(num_heads):
                y = jnp.dot(x_ref[h], h_ref[...], preferred_element_type=jnp.float32)
                y = (y * (1.0 / head_dim)).astype(jnp.bfloat16).astype(jnp.float32)
                if masked:
                    y = jnp.where(token < num_tokens, y, 0.0)
                o_ref[pl.ds(h, block_t, stride=num_heads), :] = y

        # Only the steps past the last whole block of tokens hold pad rows.
        whole = num_tokens // block_t
        pl.when(step < whole)(lambda: store(False))
        pl.when(step >= whole)(lambda: store(True))

    rows = num_tokens * num_heads + pad
    return pl.pallas_call(
        kernel,
        grid=(pl.cdiv(rows, num_heads * block_t),),
        in_specs=[
            pl.BlockSpec(
                (num_heads, block_t, head_dim),
                lambda i: (0, jnp.minimum(i, in_steps - 1), 0),
            ),
            pl.BlockSpec((head_dim, head_dim), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((num_heads * block_t, head_dim), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, head_dim), jnp.float32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_fold_queries",
    )(
        index_q.transpose(1, 0, 2),
        jnp.asarray(msa_fp4.hadamard(head_dim), jnp.bfloat16),
    )


# Folded rows per step of `_unfold_kernel` (at most): wider steps amortize
# its scalar work (c64 mixed c8k shapes, anvil: 2048 rows 7.9 us per call,
# 1024 rows 8.5).
_UNFOLD_ROWS = 2048
# Below any negative column offset, a multiple of the lanes: offsets shifted
# by it divide by the lanes with no sign fix-up.
_UNFOLD_COLUMN_BIAS = 1 << 24


def _unfold_kernel(req_ref, *refs, topk: int, heads: int, rows: int):
    """`unfold_candidates`: each run of requests with one class, one shift
    and consecutive rows is placed ``rows`` folded rows at a time: the
    lane-aligned columns around the rows' picks, rolled into place, then
    each head's rows (a stride of ``heads`` lanes) gathered onto its
    output rows."""
    *tables, o_ref = refs
    lanes = _LANES
    tokens = rows // heads
    for h in range(heads):
        o_ref[2 * topk * h : 2 * topk * h + topk] = jnp.full(
            (topk, o_ref.shape[1]), _NEG_INF, jnp.float32
        )
        o_ref[2 * topk * h + topk : 2 * topk * (h + 1)] = jnp.full(
            (topk, o_ref.shape[1]), -1.0, jnp.float32
        )
    lane = jax.lax.broadcasted_iota(jnp.int32, (topk, lanes), 1)

    def place(lo, hi, shift, cls, k):
        first = k * rows
        src = first + shift  # the column of the step's first row
        base = (
            jax.lax.div(src + _UNFOLD_COLUMN_BIAS, lanes) * lanes - _UNFOLD_COLUMN_BIAS
        )
        sub = src - base  # in [0, lanes)
        for c in range(len(tables) // 2):

            @pl.when(cls == c)
            def _(c=c):
                for t in range(2):
                    ref = tables[2 * c + t]

                    def column(i, ref=ref):
                        # A column past the table's ends feeds masked lanes only.
                        start = jnp.clip(base + i * lanes, 0, ref.shape[1] - lanes)
                        x = ref[:, pl.ds(pl.multiple_of(start, lanes), lanes)]
                        return pltpu.roll(x, (lanes - sub) & (lanes - 1), 1)

                    rolled = [column(i) for i in range(rows // lanes + 1)]
                    x = [
                        jnp.where(lane < lanes - sub, rolled[i], rolled[i + 1]).astype(
                            jnp.float32
                        )
                        for i in range(rows // lanes)
                    ]
                    for v in range(tokens // lanes):
                        dest = pl.ds(
                            pl.multiple_of(k * tokens + v * lanes, lanes), lanes
                        )
                        for h in range(heads):
                            row = first + (v * lanes + lane) * heads + h
                            live = (row >= lo) & (row < hi)
                            take = (lane * heads + h) & (lanes - 1)
                            parts = [x[v]]
                            if heads > 1:
                                parts = [
                                    jnp.take_along_axis(
                                        x[v * heads + g],
                                        take,
                                        axis=1,
                                        mode="promise_in_bounds",
                                    )
                                    for g in range(heads)
                                ]
                            out = parts[0]
                            for g in range(1, heads):
                                out = jnp.where(
                                    lane >= g * lanes // heads, parts[g], out
                                )
                            r0 = 2 * topk * h + t * topk
                            o_ref[r0 : r0 + topk, dest] = jnp.where(
                                live, out, o_ref[r0 : r0 + topk, dest]
                            )

    def run(lo, hi, shift, cls):
        def step(k, carry):
            place(lo, hi, shift, cls, k)
            return carry

        jax.lax.fori_loop(
            jax.lax.div(lo, rows), jax.lax.div(hi + rows - 1, rows), step, 0
        )

    def request(r, cur):
        lo, hi, shift, cls = cur
        r_lo, r_hi, r_shift, r_cls = (req_ref[i, r] for i in range(4))
        live = r_hi > r_lo
        extend = live & (r_lo == hi) & (r_shift == shift) & (r_cls == cls)

        @pl.when(live & ~extend & (hi > lo))
        def _():
            run(lo, hi, shift, cls)

        new = (jnp.where(extend, lo, r_lo), r_hi, r_shift, r_cls)
        return tuple(jnp.where(live, n, o) for n, o in zip(new, cur))

    lo, hi, shift, cls = jax.lax.fori_loop(
        0, req_ref.shape[1], request, (jnp.int32(0),) * 4
    )

    @pl.when(hi > lo)
    def _():
        run(lo, hi, shift, cls)


def unfold_candidates(
    picks,
    req_class: jax.Array,
    lo: jax.Array,
    hi: jax.Array,
    shift: jax.Array,
    *,
    heads: int,
    num_tokens: int,
    interpret: bool = False,
) -> jax.Array:
    """Packed candidates ``[heads * 2 * topk, T]`` (`pack_candidates` per
    head, head-major rows, tokens on the lanes) from tile classes' picks.

    ``picks`` holds each class's lane-major ``(scores [topk, P], blocks
    [topk, P])`` (`local_candidates`); request ``r``'s folded rows ``[lo[r],
    hi[r])`` (row ``t * heads + h`` is head ``h`` of token ``t``; none if
    ``hi[r] <= lo[r]``) are its class ``req_class[r]``'s columns ``f +
    shift[r]``. Rows of no request get no candidates ``(-inf, -1)``.

    The picks stay lane-dense: as ``[columns, 2 * topk]`` rows for a row
    gather they took a relayout of every padded column (~14 us per layer at
    8K tokens, twin j-b723c516), the gather and two more relayouts. The
    tables and the output stay whole in VMEM (~22 MB at 32K tokens of two
    heads), and ``heads`` must divide a vreg's 128 lanes."""
    topk = picks[0][0].shape[0]
    tables = []
    for s, b in picks:
        # Whole lane columns: a row-major class's picks are only row-aligned.
        pad = -s.shape[1] % _LANES
        if pad:
            s, b = (jnp.pad(x, ((0, 0), (0, pad))) for x in (s, b))
        tables += [s, b]
    tokens = -(-num_tokens // _LANES) * _LANES
    if _LANES % heads:
        raise NotImplementedError(f"{heads} heads do not divide a vreg's lanes")
    step_tokens = max(_UNFOLD_ROWS // heads // _LANES, 1) * _LANES
    while tokens % step_tokens:
        step_tokens -= _LANES
    req = jnp.stack([lo, hi, shift, req_class]).astype(jnp.int32)
    vmem = 4 * (sum(t.size for t in tables) + heads * 2 * topk * tokens)
    out = pl.pallas_call(
        functools.partial(
            _unfold_kernel, topk=topk, heads=heads, rows=heads * step_tokens
        ),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)]
        + [pl.BlockSpec(memory_space=pltpu.VMEM)] * len(tables),
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct((heads * 2 * topk, tokens), jnp.float32),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem + (16 << 20)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_unfold",
    )(req, *tables)
    return out if tokens == num_tokens else out[:, :num_tokens]


def _class_candidates(
    index_q: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    local_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    num_seqs: jax.Array,
    candidates,
    *,
    interpret: bool,
    scale_cache: jax.Array | None,
    scale_row: int | None,
    rotate: bool,
) -> jax.Array:
    """Packed candidates ``[T, G * 2 * topk]`` (`pack_candidates` per head,
    head-major) of a prefill-sized step: each `msa_indexer` tile class picks
    in the layout it scored in, and only the picks go back to token order.
    Gathering the classes' ``[P, columns]`` scores to ``[T, P]`` first (a
    concatenate, column gather and transpose, ~110 us per layer at c48)
    moved 32x the bytes, which the transposing pick kernel then turned back.

    ``index_q [T, G, D]``: ``G > 1`` heads are folded into each request's
    query rows in (token, head) order, as laid out: the block scores are
    blind to the row order within a request, and a (head, token) order took
    a row gather of the queries (~45 us per layer at c64's 8K-token mixed
    steps, twin j-a202588d). `rotate`: ``index_q`` is still to be rotated
    (`fold_rotated_queries`).
    """
    num_tokens, num_heads, head_dim = index_q.shape
    folded = index_q.reshape(num_tokens * num_heads, 1, head_dim)
    folded_cu = num_heads * cu_q_lens
    plan = msa_indexer.class_plan(
        folded,
        index_cache,
        local_lens,
        block_tables,
        folded_cu,
        num_seqs,
        # The decode rows of a prefill step take the decode step's 256-page
        # groups too (mixed c4k/c8k twin: 46 requests' small class 75.7 us
        # per layer at 128-page groups, 59.2 in decode steps; j-8b2aa6c0).
        **msa.block_score_options(
            num_heads, msa.wide_page_groups(index_cache, local_lens, block_tables)
        ),
        scale_cache=scale_cache,
        scale_row=scale_row,
        fold_queries=functools.partial(
            fold_rotated_queries, index_q, interpret=interpret
        )
        if rotate
        else None,
        interpret=interpret,
    )
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    max_num_seqs = q_lens.shape[0]
    picks, shifts = [], []
    for scored, block_q, transposed in (
        (plan.small(), plan.small_block_q, not plan.token_major),
        (plan.large(), plan.large_block_q, True),
    ):
        # A column's query row sits at offset o of its request's folded rows,
        # token o // G of it: position = len - q_len + o // G. Rows of a tile
        # past its request (never read back) stay inside its positions,
        # which bound the candidate scan's width.
        per_tile = functools.partial(msa_indexer.lookup, index=scored.tile_seq)
        row = scored.tile_row0[:, None] + jnp.arange(block_q, dtype=jnp.int32)[None, :]
        offset = row - per_tile(folded_cu[:-1])[:, None]
        q_len = jnp.maximum(per_tile(q_lens), 1)[:, None]
        token = jnp.clip(offset // num_heads, 0, q_len - 1)
        col_pos = (per_tile(seq_lens)[:, None] - q_len + token).reshape(-1)
        # A class's scores are padded to its worst-case tile count (the large
        # class: 66 tiles of 512 at 8K tokens for ~14 real ones); pick in
        # its live tiles only.
        picks.append(
            candidates(
                scored.scores if transposed else scored.scores[:, None, :],
                col_pos,
                live_rows=scored.num_tiles * block_q,
                tile_major=scored.scores.ndim == 3,
                lane_major=True,
            )
        )
        # A request's folded rows are consecutive columns of its tiles
        # (`_class_scores`).
        shifts.append(scored.first_tile * block_q - scored.tile_start)
    live = (jnp.arange(max_num_seqs) < num_seqs) & (q_lens > 0)
    return unfold_candidates(
        picks,
        plan.is_large.astype(jnp.int32),
        folded_cu[:-1],
        jnp.where(live, folded_cu[1:], folded_cu[:-1]),
        jnp.where(plan.is_large, shifts[1], shifts[0]),
        heads=num_heads,
        num_tokens=num_tokens,
        interpret=interpret,
    ).T  # a bitcast where the consumer reads it lane-dense (`msa_dcp_heads`)


def msa_write_and_candidates_dcp(
    k: jax.Array | None,
    v: jax.Array | None,
    index_q: jax.Array,
    index_k: jax.Array,
    kv_cache: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    rank: int | jax.Array,
    dcp: int,
    scale_cache: jax.Array | None = None,
    index_q_rotated: bool = False,
    kv_rows: tuple[jax.Array, jax.Array] | None = None,
    after_write: Callable[..., jax.Array] | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """First half of the DCP forward: write this rank's tokens, score its
    blocks and pick its candidates.

    `after_write(kv_cache, index_cache, scale_cache)` runs on the written
    caches before the scoring and returns the index cache the scoring reads
    (so a caller can order work of its own ahead of the scoring).

    With 4-bit caches (`msa_fp4`, one KV head per rank) pass `scale_cache`;
    it is returned updated after `index_cache`. `index_q` is then rotated
    here (`msa_fp4.rotate_queries`) unless `index_q_rotated`.

    Shapes as `msa.msa_forward`, except that a rank may hold ``G >= 1`` KV
    heads (DCP wider than a KV head's replicas): ``k``/``v``/``index_q
    [T, G, D]``, cache rows ``[K_0 | V_0 | ... | K_G-1 | V_G-1]``, and the
    single index-key head shared by all. ``block_tables`` are vLLM's logical
    DCP blocks of ``dcp * block_size`` tokens. Returns ``(kv_cache,
    index_cache, candidates [T, G * 2 * topk] f32)``: `pack_candidates` per
    head, head-major.

    With 4-bit caches, `kv_rows` may give K/V already quantized (the nibble
    rows and scales of `msa.write_fp4_rows`) in place of ``k`` and ``v``.
    """
    num_tokens, num_heads, _ = index_q.shape
    rank = rank_array(rank)[0]
    block_size = msa.page_size(kv_cache)
    max_num_seqs = seq_lens.shape[0]
    block_tables_2d = block_tables.reshape(max_num_seqs, -1)
    seq_id, pos, valid = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    pages = owner_pages(
        block_tables_2d,
        seq_id,
        pos,
        valid,
        block_size=block_size,
        rank=rank,
        dcp=dcp,
    )
    fp4 = scale_cache is not None
    rotate_index_q = fp4 and not index_q_rotated
    scale_row = msa_fp4.index_scale_row(num_heads) if fp4 else None
    if fp4:
        write, kv = (
            (msa.write_fp4, (k, v))
            if kv_rows is None
            else (msa.write_fp4_rows, kv_rows)
        )
        kv_cache, index_cache, scale_cache = write(
            kv_cache,
            index_cache,
            scale_cache,
            *kv,
            index_k,
            pages,
            pos,
            max_num_seqs=max_num_seqs,
            interpret=interpret,
        )
    else:
        rows = jnp.concatenate([k, v], axis=-1).reshape(num_tokens, -1)
        kv_cache, index_cache = msa.write_caches(
            [msa_write.Rows(kv_cache, rows), msa_write.Rows(index_cache, index_k)],
            pages,
            pos,
            max_num_seqs=max_num_seqs,
            interpret=interpret,
        )
    if after_write is not None:
        index_cache = after_write(kv_cache, index_cache, scale_cache)
    local_lens = local_seq_lens(seq_lens, block_size=block_size, rank=rank, dcp=dcp)
    candidates = functools.partial(
        local_candidates,
        block_size=block_size,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        rank=rank,
        dcp=dcp,
        interpret=interpret,
    )
    if msa_indexer.is_prefill_step(num_heads * num_tokens, max_num_seqs):
        packed = _class_candidates(
            index_q,
            index_cache,
            seq_lens,
            local_lens,
            block_tables,
            cu_q_lens,
            distribution[2],
            candidates,
            interpret=interpret,
            scale_cache=scale_cache,
            scale_row=scale_row,
            rotate=rotate_index_q,
        )
        if fp4:
            return kv_cache, index_cache, scale_cache, packed
        return kv_cache, index_cache, packed
    if rotate_index_q:
        index_q = msa_fp4.rotate_queries(index_q)
    if num_heads == 1:
        scores = msa._block_scores(
            index_q,
            index_cache,
            local_lens,
            block_tables,
            cu_q_lens,
            distribution[2],
            interpret,
            scale_cache,
            scale_row,
        )
    else:
        # All heads in one pass over this rank's index pages: [G, T, P],
        # head-major rows for the selection.
        scores = msa.partial_block_scores(
            index_q,
            index_cache,
            local_lens,
            block_tables,
            cu_q_lens,
            distribution[2],
            shards=1,
            interpret=interpret,
            scale_cache=scale_cache,
            scale_row=scale_row,
        ).reshape(num_heads * num_tokens, 1, -1)
    cand_scores, cand_blocks = candidates(scores, jnp.tile(pos, num_heads))
    packed = pack_candidates(cand_scores, cand_blocks)  # [G * T, 2 * topk]
    packed = packed.reshape(num_heads, num_tokens, -1).transpose(1, 0, 2)
    if fp4:
        return kv_cache, index_cache, scale_cache, packed.reshape(num_tokens, -1)
    return kv_cache, index_cache, packed.reshape(num_tokens, -1)


def msa_attend_dcp(
    q: jax.Array,
    kv_cache: jax.Array,
    candidates: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    *,
    sm_scale: float,
    topk: int,
    rank: int | jax.Array,
    dcp: int,
    scale_cache: jax.Array | None = None,
    q_head_major: bool = False,
    head_order: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array] | list:
    """Second half of the DCP forward: attend over the selected blocks this
    rank holds.

    With a 4-bit `kv_cache` pass its `scale_cache`; `q` must then be rotated
    (`msa_fp4.rotate_queries`) and the partial output is in the rotated
    basis (callers rotate their own queries before the gather and unrotate
    their own merged heads, a 1 / DCP share of the group's each).

    ``q [T, G * Hg, D]`` holds every query head of the group's ``G`` KV heads
    (KV head ``h`` owns query heads ``[h * Hg, (h + 1) * Hg)``), or ``[G * Hg,
    T, D]`` with `q_head_major`; ``candidates [dcp, T, G * 2 * topk]`` every
    rank's candidates. Returns
    the partial head-major, as the kernel writes it, ``(out [G * Hg, T, D],
    lse [G * Hg, T] f32)``: the LSE merge reduce-scatters heads along the
    leading axis (`ops.msa.merge_head_partials`), or `attend_and_merge`
    sends each rank its block (a pair: a permute of the peer's heads).
    ``q`` may be a pair of head-major arrays holding the heads in order.
    With `head_order` (``int32[G]``; 4-bit, several KV heads, decode-sized
    steps) one kernel call per KV head in that order instead, as thunks
    (`msa_attention_lse.msa_sparse_attention_lse_head_calls`).
    """
    num_tokens = jax.tree.leaves(q)[0].shape[1 if q_head_major else 0]
    rank = rank_array(rank)[0]
    block_size = msa.page_size(kv_cache)
    max_num_seqs = seq_lens.shape[0]
    block_tables_2d = block_tables.reshape(max_num_seqs, -1)
    pages_per_seq = block_tables_2d.shape[1]
    seq_id, pos, valid = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    small = num_tokens <= DCP_SMALL_BATCH_TOKENS
    if dcp == 2:
        selected = merge_pair_candidates(candidates, topk)  # [T, G, topk]
        if not small:
            # One fusion: XLA sank the work list's [tiles, union] reshape into
            # its inputs as four relayout copies (~11 us per layer at 8K
            # tokens, c4 twin j-8f751cd8).
            selected = jax.lax.optimization_barrier(selected)
    else:
        selected = merge_head_candidates(candidates, topk, interpret)
    num_heads = selected.shape[1]
    own_block = pos // block_size
    local_key = jnp.where(
        valid & (own_block % dcp == rank),
        seq_id * pages_per_seq + own_block // dcp,
        -1,
    )
    # Page keys (seq * pages_per_seq + logical block) of the selected blocks
    # this rank holds, as `msa.sparse_attention`; [T, G, topk].
    mine = (selected >= 0) & (selected % dcp == rank) & valid[:, None, None]
    keys = jnp.where(mine, seq_id[:, None, None] * pages_per_seq + selected // dcp, -1)
    if small:
        block_q = msa_attention.SMALL_BATCH_BLOCK_Q
        pages_per_step = _SMALL_BATCH_PAGES_PER_STEP
    elif scale_cache is not None:
        block_q = msa_attention.PREFILL_BLOCK_Q_4BIT
        pages_per_step = msa_attention.PREFILL_PAGES_PER_STEP_4BIT
    else:
        block_q = msa_attention.PREFILL_BLOCK_Q
        pages_per_step = msa_attention.PREFILL_PAGES_PER_STEP
    common = dict(
        sm_scale=sm_scale,
        block_q=block_q,
        pages_per_step=pages_per_step,
        q_head_major=q_head_major,
        interpret=interpret,
    )
    args = (local_key, pos % block_size + 1, block_tables.reshape(-1))
    if head_order is not None:
        if scale_cache is None or num_heads == 1 or q_head_major:
            raise ValueError("per-head calls serve token-major 4-bit groups")
        return msa_attention_lse.msa_sparse_attention_lse_head_calls(
            q,
            kv_cache,
            keys,
            *args,
            head_order,
            sm_scale=sm_scale,
            block_q=block_q,
            pages_per_step=pages_per_step,
            scale_cache=scale_cache,
            interpret=interpret,
        )
    if scale_cache is not None:
        if num_heads == 1:
            return msa_attention_lse.msa_sparse_attention_lse(
                q,
                kv_cache,
                keys[:, 0],
                *args,
                head=0,
                head_major=True,
                **common,
                **msa._fp4_attention_kwargs(scale_cache),
            )
        # KV head h's K / V scales are scale-page rows 2h / 2h + 1.
        return msa_attention_lse.msa_sparse_attention_lse_heads(
            q, kv_cache, keys, *args, head_major=True, **common, scale_cache=scale_cache
        )
    if num_heads == 1:
        return msa_attention_lse.msa_sparse_attention_lse(
            q, kv_cache, keys[:, 0], *args, head=0, head_major=True, **common
        )
    # One kernel for all the group's KV heads (the head is a kernel input).
    return msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv_cache, keys, *args, head_major=True, **common
    )


_PARTIALS_BLOCK_TOKENS = 256


def _merge_partials_kernel(lse_ref, parts_ref, *rest, rotated):
    """One token block of `merge_partials`: ``lse_ref [dcp, Bt, Hl]``,
    ``parts_ref [dcp, Hl, Bt, D]``, (``hadamard [D, D]``), ``o_ref [Bt,
    Hl * D]``."""
    o_ref = rest[-1]
    dcp, num_heads, _, head_dim = parts_ref.shape
    lse = lse_ref[...]
    # torch.logsumexp over the ranks; a token no rank attended (every lse
    # -inf) gets NaN weights, which the where below turns into zeros.
    peak = jnp.max(lse, axis=0)
    peak = jnp.where(jnp.isinf(peak), 0.0, peak)
    total = peak + jnp.log(jnp.sum(jnp.exp(lse - peak[None]), axis=0))
    weight = jnp.exp(lse - total[None])
    weight = jnp.where(weight > 0, weight, 0.0)  # NaN (no rank attended) -> 0
    for h in range(num_heads):
        merged = None
        for r in range(dcp):
            w = jnp.broadcast_to(weight[r, :, h : h + 1], parts_ref.shape[2:])
            # A plain product: a rank that attended nothing for a token has
            # a zero partial (`msa_sparse_attention_lse`), never NaN, so no
            # select guards it (a compare and a select per element, ~20% of
            # the kernel's bundles).
            term = parts_ref[r, h].astype(jnp.float32) * w
            merged = term if merged is None else merged + term
        merged = merged.astype(o_ref.dtype)
        if rotated:
            merged = jnp.dot(merged, rest[0][...], preferred_element_type=jnp.float32)
            merged = (merged * (1.0 / head_dim)).astype(o_ref.dtype)
        o_ref[:, h * head_dim : (h + 1) * head_dim] = merged


@functools.partial(jax.jit, static_argnames=("block_tokens", "interpret"))
def merge_partials(
    parts: jax.Array,
    lse: jax.Array,
    hadamard: jax.Array | None = None,
    *,
    block_tokens: int = _PARTIALS_BLOCK_TOKENS,
    interpret: bool = False,
) -> jax.Array:
    """The log-sum-exp merge of every DCP rank's partial attention output of
    this rank's heads, token-major: ``parts [dcp, Hl, T, D]`` (rank ``r``'s
    head-major partial), ``lse [dcp, T, Hl]`` f32 -> ``[T, Hl * D]``.

    Weights and sum in f32, rounded once; a rank's partial of a token it
    attended nothing for must be zero (as `msa_sparse_attention_lse` writes
    it), not NaN. A 4-bit cache's partials (in the rotated basis) are
    unrotated by its bf16 `hadamard` (``x @ H / D``, as
    `ops.msa._rotate_heads`). One pass that writes the layout the output
    projection reads: the reduce-scatter merge weighted the whole ``[dcp *
    Hl, T, D]`` partial and XLA relaid it out for the token-major output
    (~43 + 24 us per layer at 8K tokens, c4 twin j-db4e365d)."""
    dcp, num_heads, num_tokens, head_dim = parts.shape
    block_t = max(1, min(num_tokens, block_tokens))
    rotated = hadamard is not None
    return pl.pallas_call(
        functools.partial(_merge_partials_kernel, rotated=rotated),
        grid=(pl.cdiv(num_tokens, block_t),),
        in_specs=[
            pl.BlockSpec((dcp, block_t, num_heads), lambda i: (0, i, 0)),
            pl.BlockSpec((dcp, num_heads, block_t, head_dim), lambda i: (0, 0, i, 0)),
            *(
                [pl.BlockSpec((head_dim, head_dim), lambda i: (0, 0))]
                if rotated
                else []
            ),
        ],
        out_specs=pl.BlockSpec((block_t, num_heads * head_dim), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), parts.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_merge_partials",
    )(lse.astype(jnp.float32), parts, *([hadamard] if rotated else []))


def _merge_pair_kernel(lse_ref, parts_ref, *rest, rotated):
    """One token block of `merge_pair_partials`: ``lse_ref [2, Hl, Bt]``,
    ``parts_ref [2, Hl, Bt, D]``, (``hadamard [D, D]``), ``o_ref [Bt, Hl *
    D]``."""
    o_ref = rest[-1]
    if isinstance(parts_ref, tuple):  # own partial and the peer's, apart
        (lse0_ref, lse1_ref), (p0_ref, p1_ref) = lse_ref, parts_ref
        num_heads, _, head_dim = p1_ref.shape
        lse0, lse1 = lse0_ref[...], lse1_ref[...]
    else:
        _, num_heads, _, head_dim = parts_ref.shape
        lse0, lse1 = lse_ref[0], lse_ref[1]
        p0_ref, p1_ref = parts_ref.at[0], parts_ref.at[1]
    # `_merge_partials_kernel`'s weight of rank 0, lane-dense.
    peak = jnp.maximum(lse0, lse1)
    peak = jnp.where(jnp.isinf(peak), 0.0, peak)
    total = peak + jnp.log(jnp.exp(lse0 - peak) + jnp.exp(lse1 - peak))
    weight = jnp.exp(lse0 - total)
    weight = jnp.where(weight > 0, weight, 0.0)  # NaN -> 0
    for h in range(num_heads):
        p0 = p0_ref[h].astype(jnp.float32)
        p1 = p1_ref[h].astype(jnp.float32)
        # The head's weights across the lanes as the transpose of their
        # sublane broadcast: AOT 634 bundles per 256 tokens, against 777 for
        # lane broadcasts of a [Bt, Hl] transpose and 1,137 for
        # `merge_partials`' two per head (XLU-bound).
        w = jnp.broadcast_to(weight[h : h + 1], (head_dim, weight.shape[1])).T
        # w * p0 + (1 - w) * p1, one weight per head. A rank that attended
        # nothing has a zero partial, never NaN.
        merged = (p1 + w * (p0 - p1)).astype(o_ref.dtype)
        if rotated:
            merged = jnp.dot(merged, rest[0][...], preferred_element_type=jnp.float32)
            merged = (merged * (1.0 / head_dim)).astype(o_ref.dtype)
        o_ref[:, h * head_dim : (h + 1) * head_dim] = merged


@functools.partial(jax.jit, static_argnames=("block_tokens", "interpret"))
def merge_pair_partials(
    parts: jax.Array,
    lse: jax.Array,
    hadamard: jax.Array | None = None,
    *,
    block_tokens: int = _PARTIALS_BLOCK_TOKENS,
    interpret: bool = False,
) -> jax.Array:
    """`merge_partials` of a DCP pair with head-major LSEs: ``parts [2, Hl,
    T, D]``, ``lse [2, Hl, T]`` f32 (as the partial's ``[2 * Hl, T]``
    reshapes, no transpose) -> ``[T, Hl * D]``.

    The weights as `merge_partials`'; the sum ``p1 + w0 * (p0 - p1)`` rounds
    differently from ``w0 * p0 + w1 * p1``, at bf16 level. `merge_partials`
    took 37-39 us per layer at 8K tokens (twins j-2e5da13f, j-d33c9244), and
    its token-major LSEs a transposing copy."""
    _, num_heads, num_tokens, head_dim = parts.shape
    block_t = max(1, min(num_tokens, block_tokens))
    rotated = hadamard is not None
    return pl.pallas_call(
        functools.partial(_merge_pair_kernel, rotated=rotated),
        grid=(pl.cdiv(num_tokens, block_t),),
        in_specs=[
            pl.BlockSpec((2, num_heads, block_t), lambda i: (0, 0, i)),
            pl.BlockSpec((2, num_heads, block_t, head_dim), lambda i: (0, 0, i, 0)),
            *(
                [pl.BlockSpec((head_dim, head_dim), lambda i: (0, 0))]
                if rotated
                else []
            ),
        ],
        out_specs=pl.BlockSpec((block_t, num_heads * head_dim), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), parts.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_merge_pair_partials",
    )(lse.astype(jnp.float32), parts, *([hadamard] if rotated else []))


def merge_split_partials(
    out: jax.Array,
    peer: jax.Array,
    lse: jax.Array,
    peer_lse: jax.Array,
    hadamard: jax.Array | None = None,
    *,
    block_tokens: int = _PARTIALS_BLOCK_TOKENS,
    interpret: bool = False,
) -> jax.Array:
    """`merge_pair_partials` of this rank's partial ``out [2 Hl, T, D]``
    (its own heads first: their rows are read in place) and the peer's
    partial of those heads ``peer [Hl, T, D]``, with ``lse [2 Hl, T]`` and
    ``peer_lse [Hl, T]`` f32 -> ``[T, Hl * D]``: no stacking copy of the two."""
    num_heads, num_tokens, head_dim = peer.shape
    block_t = max(1, min(num_tokens, block_tokens))
    rotated = hadamard is not None

    def kernel(lse0_ref, lse1_ref, p0_ref, p1_ref, *rest):
        _merge_pair_kernel(
            (lse0_ref, lse1_ref), (p0_ref, p1_ref), *rest, rotated=rotated
        )

    heads = pl.BlockSpec((num_heads, block_t, head_dim), lambda i: (0, i, 0))
    return pl.pallas_call(
        kernel,
        grid=(pl.cdiv(num_tokens, block_t),),
        in_specs=[
            pl.BlockSpec((num_heads, block_t), lambda i: (0, i)),
            pl.BlockSpec((num_heads, block_t), lambda i: (0, i)),
            heads,
            heads,
            *(
                [pl.BlockSpec((head_dim, head_dim), lambda i: (0, 0))]
                if rotated
                else []
            ),
        ],
        out_specs=pl.BlockSpec((block_t, num_heads * head_dim), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), out.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_merge_split_partials",
    )(
        lse.astype(jnp.float32),
        peer_lse.astype(jnp.float32),
        out,
        peer,
        *([hadamard] if rotated else []),
    )


def _gather_heads(q: jax.Array, rank: jax.Array, axis: str, dcp: int) -> jax.Array:
    """The group's head-major query heads ``[dcp * Hl, T, D]`` from this
    rank's ``q [Hl, T, D]``. A pair swaps its halves by one collective
    permute: XLA's all-gather of the 16 MB c4 / c16 queries took 158 us per
    layer in the twin (j-094494a7), a permute plus the concatenation ~51 us
    on the same core pair in a standalone bench (j-a7bf7869; all-gather ~90)."""
    if dcp != 2:
        return jax.lax.all_gather(q, axis, axis=0, tiled=True)
    other = jax.lax.ppermute(q, axis, [(0, 1), (1, 0)])
    # [q, other, q] from row `rank * Hl` is the pair's heads in rank order.
    both = jnp.concatenate([q, other, q])
    return jax.lax.dynamic_slice_in_dim(both, rank * q.shape[0], 2 * q.shape[0])


def _decode_plan_kernel(
    rank_ref,
    own_ref,
    peer_ref,
    seq_lens_ref,
    cu_ref,
    keys_ref,
    local_key_ref,
    local_limit_ref,
    work_ref,
    *,
    topk,
    block_size,
    pages_per_seq,
    block_q,
    work,
):
    """A DCP pair's decode plan, in VMEM, from this rank's and its peer's
    packed candidates ``[T, 2 * topk]``: the merged selection
    (`merge_candidates`' dense ranking), this rank's page keys ``[T, topk]``,
    each token's local page and limit ``[T, 1]`` (`msa.token_positions`) and
    the attention call's work list (`msa_attention_lse.store_work_list`).
    The same values as the XLA path of `msa_attend_dcp` (whose work list may
    run a step's groups in width order, `msa_attention_lse._width_order`;
    here they stay in tile order), which costs a dozen small ops of fixed
    cost each; `msa_attention_lse.planned_attention` runs it in its first
    grid step."""
    dcp = 2
    rank = rank_ref[0]
    num_tokens = own_ref.shape[0]
    iota = functools.partial(jax.lax.broadcasted_iota, jnp.int32)
    # Candidates down the sublanes, tokens across the lanes: candidate j's
    # score and block broadcast over sublanes for the compares.
    halves = []
    for ref in (own_ref, peer_ref):
        c = ref[...].T  # [2 * topk, T]
        halves.append((c[:topk], c[topk : 2 * topk].astype(jnp.int32)))
    places = []
    for s_i, b_i in halves:
        ahead = jnp.zeros(s_i.shape, jnp.int32)
        for s_all, b_all in halves:
            for j in range(topk):
                s_j, b_j = s_all[j : j + 1], b_all[j : j + 1]
                before = (s_j > _NEG_INF) & ((s_j > s_i) | ((s_j == s_i) & (b_j < b_i)))
                ahead += before.astype(jnp.int32)
        places.append(jnp.where(s_i > _NEG_INF, ahead, topk))
    # Candidate i goes to slot place[i] (the real ones' places are distinct):
    # a select per candidate, no reduction.
    slot = iota((topk, num_tokens), 0)
    picked = jnp.full((topk, num_tokens), -1, jnp.int32)
    for (_, b_i), place in zip(halves, places):
        for i in range(topk):
            picked = jnp.where(slot == place[i : i + 1], b_i[i : i + 1], picked)
    # Back to a token per row, slot k at lanes k, k + K, ...: token t's keys
    # then sit at lanes [t * K, (t + 1) * K) of its tile row.
    selected = jnp.concatenate([picked.T] * (_LANES // topk), axis=1)  # [T, 128]

    # Token positions from the requests' query starts and lengths.
    num_seqs = seq_lens_ref.shape[1]
    tok = iota((num_tokens, 1), 0)
    cu = cu_ref[...]  # [1, num_seqs + 1]
    req = iota((1, num_seqs + 1), 1)
    seq_id = jnp.sum(jnp.where((req >= 1) & (cu <= tok), 1, 0), axis=1, keepdims=True)
    seq_id = jnp.minimum(seq_id, num_seqs - 1)

    def lookup(table, index):
        cols = iota((1, table.shape[1]), 1)
        return jnp.sum(jnp.where(cols == index, table, 0), axis=1, keepdims=True)

    start = lookup(cu, seq_id)
    q_len = lookup(cu, seq_id + 1) - start
    valid = tok < cu[:, num_seqs : num_seqs + 1]
    pos = lookup(seq_lens_ref[...], seq_id) - q_len + (tok - start)
    pos = jnp.where(valid, pos, 0)
    own_block = pos // block_size
    base = seq_id * pages_per_seq
    local_key_ref[...] = jnp.where(
        valid & (own_block % dcp == rank), base + own_block // dcp, -1
    )
    local_limit_ref[...] = pos % block_size + 1
    mine = (selected >= 0) & (selected % dcp == rank) & valid
    keys = jnp.where(mine, base + selected // dcp, -1)
    keys_ref[...] = keys[:, :topk]

    # Each tile's keys as one 128-lane row: token t's at lanes [t * K, (t + 1) * K).
    num_tiles = num_tokens // block_q
    rows = -(-num_tiles // 8) * 8
    tile_rows = jnp.full((rows, _LANES), -1, jnp.int32)
    tile_row_id = iota((rows, _LANES), 0)
    token_of_lane = iota((1, _LANES), 1) // topk
    for i in range(num_tiles):
        row = jnp.full((1, _LANES), -1, jnp.int32)
        for t in range(block_q):
            token = keys[i * block_q + t : i * block_q + t + 1, :]
            row = jnp.where(token_of_lane == t, token, row)
        tile_rows = jnp.where(tile_row_id == i, row, tile_rows)
    msa_attention_lse.store_work_list(tile_rows, work_ref, num_tiles=num_tiles, **work)


def use_decode_plan(num_tokens: int, topk: int) -> bool:
    """Whether a DCP pair's decode step of ``num_tokens`` rows attends through
    `_attend_pair_decode` (8-token tiles whose work list the kernel builds)."""
    block_q = msa_attention.SMALL_BATCH_BLOCK_Q
    return (
        num_tokens % block_q == 0
        and num_tokens <= _PLAN_MAX_TOKENS
        and _LANES % topk == 0
        and block_q * topk == _LANES
        and msa_attention_lse.fits_work_row(block_q, topk, _SMALL_BATCH_PAGES_PER_STEP)
    )


def _attend_pair_decode(
    q_all,
    kv_cache,
    own,
    peer,
    seq_lens,
    block_tables,
    cu_q_lens,
    rank,
    *,
    sm_scale,
    topk,
    scale_cache,
    interpret,
):
    """`msa_attend_dcp` of a pair's decode step, its plan
    (`_decode_plan_kernel`) run by the attention kernel itself
    (`msa_attention_lse.planned_attention`)."""
    num_q_heads, num_tokens, _ = q_all.shape
    block_q = msa_attention.SMALL_BATCH_BLOCK_Q
    pages_per_step = _SMALL_BATCH_PAGES_PER_STEP
    # Padding tokens (past the query starts: no keys) fill a grid step's
    # output windows (`msa_attention_lse.token_multiple`).
    pad = -num_tokens % msa_attention_lse.token_multiple(
        num_tokens, block_q, num_q_heads, q_all.dtype, scale_cache is not None, False
    )
    if pad:
        q_all = jnp.pad(q_all, ((0, 0), (0, pad), (0, 0)))
        own, peer = (jnp.pad(x, ((0, pad), (0, 0))) for x in (own, peer))
        out, lse = _attend_pair_decode(
            q_all,
            kv_cache,
            own,
            peer,
            seq_lens,
            block_tables,
            cu_q_lens,
            rank,
            sm_scale=sm_scale,
            topk=topk,
            scale_cache=scale_cache,
            interpret=interpret,
        )
        return out[:, :num_tokens], lse[:, :num_tokens]
    sections, _, tiles_per_step, groups_per_tile = msa_attention_lse.call_work_spec(
        num_tokens, num_q_heads, q_all.dtype, topk, block_q, pages_per_step
    )
    plan = functools.partial(
        _decode_plan_kernel,
        topk=topk,
        block_size=msa.page_size(kv_cache),
        pages_per_seq=block_tables.shape[0] // seq_lens.shape[0],
        block_q=block_q,
        work=dict(
            pages_per_step=pages_per_step,
            groups_per_tile=groups_per_tile,
            tiles_per_step=tiles_per_step,
            sections=sections,
        ),
    )
    i32 = jnp.int32
    return msa_attention_lse.planned_attention(
        q_all,
        kv_cache,
        block_tables.reshape(-1),
        plan,
        rank_array(rank),
        (own, peer, seq_lens.astype(i32)[None], cu_q_lens.astype(i32)[None]),
        topk=topk,
        sm_scale=sm_scale,
        block_q=block_q,
        pages_per_step=pages_per_step,
        interpret=interpret,
        **(
            {}
            if scale_cache is None
            else dict(scale_cache=scale_cache, scale_rows=(0, 1))
        ),
    )


def words_to_u16_planes(x: jax.Array) -> jax.Array:
    """32-bit ``x [..., n]`` as uint16 ``[..., 2n]``: the low halves in lanes
    ``[0, n)``, the high ones in ``[n, 2n)``. A bitcast to ``[..., n, 2]``
    interleaves them, and reading them back took two strided lane slices
    (~0.8 us each for a ``[192, 32]`` row in the c48 decode twin,
    j-1d070da1); planes come back by contiguous slices that fuse."""
    words = jax.lax.bitcast_convert_type(x, jnp.uint32)
    halves = [words & 0xFFFF, words >> 16]
    return jnp.concatenate([h.astype(jnp.uint16) for h in halves], axis=-1)


def u16_planes_to_words(planes: jax.Array, n: int, dtype) -> jax.Array:
    """Inverse of `words_to_u16_planes` for the first ``2n`` lanes of
    ``planes``: ``[..., n]`` of 32-bit `dtype`."""
    lo, hi = (planes[..., i * n : (i + 1) * n].astype(jnp.uint32) for i in (0, 1))
    return jax.lax.bitcast_convert_type(lo | (hi << 16), dtype)


def _swap_with_row(x: jax.Array, extra: jax.Array, axis: str):
    """A DCP pair's ``x [H, T, D]`` (16-bit) and ``extra [T, n]`` (32-bit)
    swapped by one collective permute: the bits of `extra` ride as one more
    uint16 head row (`words_to_u16_planes`; every permute start costs ~1 us
    on the TensorCore at decode, c4 twin j-6bbe97e2). As 16-bit integers:
    float copies may canonicalize NaN or flush subnormal bit patterns."""
    _, num_tokens, head_dim = x.shape
    n = extra.shape[1]
    if x.dtype.itemsize != 2 or extra.dtype.itemsize != 4 or 2 * n > head_dim:
        raise ValueError(
            f"16-bit x and 32-bit extra of at most {head_dim // 2} columns, got "
            f"{x.dtype} {x.shape}, {extra.dtype} {extra.shape}"
        )
    bits = words_to_u16_planes(extra)[None]
    bits = jnp.pad(bits, ((0, 0), (0, 0), (0, head_dim - 2 * n)))
    send = jnp.concatenate([jax.lax.bitcast_convert_type(x, jnp.uint16), bits])
    got = jax.lax.ppermute(send, axis, [(0, 1), (1, 0)])
    return (
        jax.lax.bitcast_convert_type(got[:-1], x.dtype),
        u16_planes_to_words(got[-1], n, extra.dtype),
    )


def attend_and_merge(
    rank: jax.Array,
    q: jax.Array,
    kv_cache: jax.Array,
    candidates: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    scale_cache: jax.Array | None = None,
    hadamard: jax.Array | None = None,
    *,
    axis: str,
    dcp: int,
    sm_scale: float,
    topk: int,
    interpret: bool = False,
) -> jax.Array:
    """The attention half of the DCP forward over one KV head, inside a
    ``shard_map`` over `axis` (the DCP group): this rank's head-major query
    heads ``q [Hl, T, D]`` (rotated for a 4-bit cache, then pass its
    `scale_cache` and `hadamard`) and packed ``candidates [T, 2 * topk]`` ->
    its heads' merged output ``[T, Hl * D]``.

    A prefill-sized step all-gathers the query heads and candidates, runs
    `msa_attend_dcp` over the group's heads, and sends each rank's head block
    of the partial and its LSEs to their owner by all-to-all for
    `merge_partials`. As XLA collectives in one program they move the
    head-major buffers as laid out; torch's all-to-all of them cost ~890 us
    per layer at 8K tokens (c4 twin, j-c60806bf). A pair (`SPLIT_PAIR_QUERIES`)
    swaps the queries by a permute, attends the two halves in place, and
    permutes back the peer's heads' partials (`merge_split_partials`). A
    decode-sized step of a
    pair swaps own and peer halves by permutes instead (`_swap_with_row`),
    and the shortest of them plan inside the attention kernel
    (`_attend_pair_decode`)."""
    num_heads, num_tokens, head_dim = q.shape
    rank = rank_array(rank)[0]
    # Decode-sized operands of a pair move by permutes (latency), and its
    # candidates' bits ride the query permute as one more 16-bit head row.
    small = dcp == 2 and num_tokens <= DCP_SMALL_BATCH_TOKENS and 4 * topk <= head_dim
    # (8-row LSE blocks of the merge; a 0-token step keeps the plain path.)
    pair = (
        dcp == 2
        and not small
        and SPLIT_PAIR_QUERIES
        and num_heads % 8 == 0
        and num_tokens > 0
    )
    if small:
        # Own heads and candidates first, the peer's second: every slice is
        # static (rank-indexed updates and slices of the permute buffers were
        # 13 extra ops per layer, ~0.6-1.3 us each in served layers 4-59,
        # c4 j-9986c92e). The selection is order-free (distinct blocks by
        # score) and the pair's two-term merge commutes, so the result is the
        # rank-ordered one bit for bit.
        # One permute carries the queries and the candidates.
        peer_q, peer_candidates = _swap_with_row(q, candidates, axis)
        q_all = jnp.concatenate([q, peer_q])
    elif pair:
        # Own heads first, the peer's second, as two arrays the attention
        # reads in place (no concatenated copy); the partials of the peer's
        # heads go back to it by one permute (the merge commutes).
        q_all = (q, jax.lax.ppermute(q, axis, [(0, 1), (1, 0)]))
    else:
        q_all = _gather_heads(q, rank, axis, dcp)
    if small and use_decode_plan(num_tokens, topk):
        out, lse = _attend_pair_decode(
            q_all,
            kv_cache,
            candidates,
            peer_candidates,
            seq_lens,
            block_tables,
            cu_q_lens,
            rank,
            sm_scale=sm_scale,
            topk=topk,
            scale_cache=scale_cache,
            interpret=interpret,
        )
    else:
        if dcp == 2 and not small:
            # `merge_pair_candidates` reads the pair in either order: own
            # first, by one permute (XLA's all-gather of the [T, 2 * topk]
            # candidates blocked the TensorCore 15 us per layer at 8K tokens,
            # j-2e5da13f).
            peer_candidates = jax.lax.ppermute(candidates, axis, [(0, 1), (1, 0)])
        cand_all = (
            jnp.stack([candidates, peer_candidates])
            if dcp == 2
            else jax.lax.all_gather(candidates, axis, axis=0)
        )
        out, lse = msa_attend_dcp(
            q_all,
            kv_cache,
            cand_all,
            seq_lens,
            block_tables,
            cu_q_lens,
            sm_scale=sm_scale,
            topk=topk,
            rank=rank,
            dcp=dcp,
            scale_cache=scale_cache,
            q_head_major=True,
            interpret=interpret,
        )
    if small:
        # The peer's partial of this rank's heads (the back half of its own:
        # its heads came first) and their LSEs, in one permute.
        peer_out, peer_lse = _swap_with_row(out[num_heads:], lse[num_heads:].T, axis)
        parts = jnp.stack([out[:num_heads], peer_out])
        lses = jnp.stack([lse[:num_heads].T, peer_lse])
        return merge_partials(parts, lses, hadamard, interpret=interpret)
    if pair:
        swap = functools.partial(
            jax.lax.ppermute, axis_name=axis, perm=[(0, 1), (1, 0)]
        )
        return merge_split_partials(
            out,
            swap(out[num_heads:]),
            lse,
            swap(lse[num_heads:]),
            hadamard,
            interpret=interpret,
        )
    # Block r of each result came from rank r: its partial of this rank's heads.
    parts = out.reshape(dcp, num_heads, num_tokens, head_dim)
    lses = lse.reshape(dcp, num_heads, num_tokens)
    parts = jax.lax.all_to_all(parts, axis, 0, 0, tiled=True)
    lses = jax.lax.all_to_all(lses, axis, 0, 0, tiled=True)
    if dcp == 2:
        return merge_pair_partials(parts, lses, hadamard, interpret=interpret)
    return merge_partials(parts, lses.transpose(0, 2, 1), hadamard, interpret=interpret)
