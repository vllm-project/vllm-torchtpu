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

import contextlib
import dataclasses
import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import cost_hint, tight_vmem
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa,
    msa_attention,
    msa_attention_k27,
    msa_attention_lse,
    msa_dcp_send_merge,
    msa_fp4,
    msa_indexer,
    msa_prefill_pairs,
    msa_select,
    msa_write,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    page_table as page_table_lib,
)

_NEG_INF = float("-inf")
# The fewest tokens for which `local_candidates` picks a width per row block.
_MIN_CANDIDATE_TOKENS = 1024
# K21 "cw" (indexer_decode_k21): smaller batches pick their
# scan width too past this many columns.
_K21_CW_MIN_COLS = 1024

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
# Pages per kernel step of those 8-token tiles, and the step widths below it
# (`msa_attention_lse._kernel` runs a group at the narrowest width holding its
# pages). With served-like selections (per-rank unions of 16-20 pages per
# 8-token tile at DCP 2) 16-page groups split most tiles into a full group and
# a small one; 24 pages run them in one step. Each width is a step body of the
# kernel's code, which a served step fetches again at every layer's call, so
# few widths beat tight padding: 24 pages at widths 8 / 16 keep the kernel
# below the 16-page one's size (AOT at 16 rows: 5.2k vs 5.6k bundles; 32 pages
# at widths 4..24: 9.8k). Every KV cache dtype takes them.
_SMALL_BATCH_PAGES_PER_STEP = 24
DECODE_STEP_WIDTHS = (8, 16)
# msa_decode_pair_widths: paired decode calls run at these step widths; with
# msa_decode_pair4's sets of tiles of similar page counts
# (`msa_attention_lse._sorted_step_groups`) the narrower widths fit more sets.
# At DCP 8 most 8-token tiles hold 2-7 of a rank's pages (r5 748ba9a07e bench:
# -4..-6.5% a call against (8, 16) at 64..512 tokens, flat at 16). Same
# outputs; the lse can differ in the last bit (another summation split).
DECODE_PAIR_STEP_WIDTHS = (4, 8, 12, 16)
# msa_decode_pair_lean: calls of at least `msa_attention_lse._LEAN_MIN_TOKENS`
# tokens add a 6-page width for sets of 5-6 pages (bench at DCP 8, ~4.7 pages
# a tile: -1.3% a 192-token call, -1.0% at 384; with the lean sets -2.2% at
# 64, -4.4% at 96); smaller calls keep the fewer bodies.
DECODE_PAIR_STEP_WIDTHS_LARGE = (4, 6, 8, 12, 16)
# msa_decode_pair_lean: pages per group of those paired calls from DCP 8 on: a
# rank's 8-token tile holds 1-9 pages there, so a 24-page group never fills
# and only adds a 24-page width body (kernel bench, DCP 8 one-call decode
# region, with p @ v chained: -1.3% at 48 tokens, -3.3% at 128, -2.9% at 192,
# -2..-2.4% at 288..448).
DECODE_PAIR_PAGES_PER_STEP = 16
# msa_decode_opt (`msa_attention_lse.decode_opt`) applies to
# decode batches of at least this many tokens.
_DECODE_OPT_MIN_TOKENS = 129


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
):
    """`msa_select._kernel` over this rank's columns (column ``c`` is block
    ``c * dcp + rank``), also returning the picked scores. The rank is read
    from SMEM so that every rank runs the same program."""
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
    picked_scores, picked_blocks = [], []
    for _ in range(topk):
        best_score = jnp.max(s, axis=1, keepdims=True)
        best = jnp.min(jnp.where(s == best_score, cols, width), axis=1, keepdims=True)
        picked_scores.append(best_score)
        picked_blocks.append(jnp.where(best_score > _NEG_INF, best * dcp + rank, -1))
        s = jnp.where(cols == best, _NEG_INF, s)
    score_out_ref[...] = jnp.concatenate(picked_scores, axis=1)
    block_out_ref[...] = jnp.concatenate(picked_blocks, axis=1)


def _stream_block(widths_ref, scores_ref, s_ref, sem, *, rows, chunk, step, depth=2):
    """Row block ``program_id(0)``'s first ``widths_ref[i]`` columns of the
    HBM ``scores_ref [columns, R]``, copied (chunks, then steps) into slot
    ``i % depth`` of ``s_ref [depth, columns, rows]`` (DMA semaphores
    `sem`), which it returns; the next ``depth - 1`` blocks' columns are
    copied into the other slots meanwhile (sequential grid). A
    ``[depth, columns, rows / L, L]`` `s_ref` gets each column's rows as one
    ``[rows / L, L]`` tile (a copy per ``L`` rows), so a column loads as a
    vreg with no sublane relayout."""
    i, slot = pl.program_id(0), pl.program_id(0) % depth
    num_blocks = pl.num_programs(0)
    if len(s_ref.shape) == 4 and s_ref.shape[2] * s_ref.shape[3] != rows:
        raise ValueError(f"{rows}-row blocks in {s_ref.shape[2:]} column tiles")

    def copies(block, slot, op):
        n_chunks = widths_ref[block] // chunk
        n_steps = widths_ref[block] % chunk // step

        def copy(base, size):
            if len(s_ref.shape) == 4:
                lanes = s_ref.shape[3]
                for g in range(s_ref.shape[2]):
                    op(
                        pltpu.make_async_copy(
                            scores_ref.at[
                                pl.ds(base, size),
                                pl.ds(block * rows + g * lanes, lanes),
                            ],
                            s_ref.at[slot, pl.ds(base, size), g],
                            sem.at[slot],
                        )
                    )
                return
            op(
                pltpu.make_async_copy(
                    scores_ref.at[pl.ds(base, size), pl.ds(block * rows, rows)],
                    s_ref.at[slot, pl.ds(base, size)],
                    sem.at[slot],
                )
            )

        def chunk_copy(j, carry):
            copy(pl.multiple_of(j * chunk, chunk), chunk)
            return carry

        def step_copy(j, carry):
            copy(pl.multiple_of(n_chunks * chunk + j * step, step), step)
            return carry

        jax.lax.fori_loop(0, n_chunks, chunk_copy, 0)
        jax.lax.fori_loop(0, n_steps, step_copy, 0)

    def start(ahead):
        # Block i + ahead goes to the slot block i + ahead - depth left.
        @pl.when(i + ahead < num_blocks)
        def _():
            copies(i + ahead, (i + ahead) % depth, lambda c: c.start())

    @pl.when(i == 0)
    def _():
        for ahead in range(depth - 1):
            start(ahead)

    start(depth - 1)
    copies(i, slot, lambda c: c.wait())
    return s_ref.at[slot]


def _candidates_kernel_t(
    rank_ref,
    widths_ref,
    scores_ref,
    pos_ref,
    score_out_ref,
    block_out_ref,
    s_ref,
    *sem,
    block_size,
    topk,
    init_blocks,
    local_blocks,
    dcp,
    chunk,
    pretransposed,
    step=None,
    stream=False,
    peel=False,
):
    """`_candidates_kernel` with the row block transposed in VMEM: columns
    on sublanes, rows on lanes (``pos_ref [1, rows]``, outputs ``[topk,
    rows]``). Each pick's max and first index then reduce across vregs and
    sublanes on the VPU instead of across lanes on the XLU, which bound the
    row-major picks (~310 bundles per pick of a 256 x 128 block in the LLO).
    `pretransposed` scores already come as ``[columns, rows]``.

    Row block ``i`` scans only its first ``widths_ref[i]`` columns (a
    multiple of `step` covering every block its rows see): the scores span
    the whole max-model-len width, mostly past every row's context. One
    body loops over the width in `chunk`-column steps, so the code does not
    grow with the widths: with a body per static width (20 at 4,096
    columns, ~70k bundles), a 157k-context 8K-token pick took 970 us, and
    149 us with only the bodies up to its 768 columns compiled.

    `step` (pretransposed only, a divisor of `chunk`): the widths are
    multiples of `step`, and the columns past the last whole chunk are
    scanned in `step`-column steps by a second body.

    `stream` (pretransposed, sequential grid): `scores_ref` stays in HBM and
    each row block copies in only its first ``widths_ref[i]`` columns, into
    one of two `s_ref` slots (``[2, columns, rows]``, DMA semaphores `sem`),
    while the previous block picks. The whole ``[columns, rows]`` block is
    otherwise copied in for every row block, mostly columns past the width.

    The masked scores go to `s_ref` while the first pick folds them; every
    later pick reads them back, drops the previous pick and folds again:
    one pass per pick.

    `peel` (whole-chunk scans only, indexer_prefill_glue
    "peel"): the first chunk (every row block has one) runs outside the
    loop, so a one-chunk row block runs no loop."""
    rank = rank_ref[0]
    step = chunk if step is None else step
    if peel and step != chunk:
        raise ValueError("peel needs whole-chunk scans")
    width = widths_ref[pl.program_id(0)]
    rows = pos_ref.shape[1]
    src, dst = scores_ref, s_ref
    if stream:
        src = dst = _stream_block(
            widths_ref, scores_ref, s_ref, sem[0], rows=rows, chunk=chunk, step=step
        )
    pick_rows_t(
        src,
        dst,
        pos_ref[...] // block_size + 1,  # [1, rows]
        width,
        rank,
        score_out_ref,
        block_out_ref,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        dcp=dcp,
        chunk=chunk,
        step=step,
        scores_ref=None if pretransposed else scores_ref,
        peel=peel,
    )


def pick_rows_t(
    src,
    dst,
    num_visible,
    width,
    rank,
    score_out_ref,
    block_out_ref,
    *,
    topk,
    init_blocks,
    local_blocks,
    dcp,
    chunk,
    step,
    scores_ref=None,
    peel=False,
):
    """`_candidates_kernel_t`'s picks of one row block: the first `width`
    columns of `src` (``[columns, rows]`` VMEM scores; with `scores_ref`,
    ``[rows, columns]`` scores read from it instead) masked by each row's
    visible block count `num_visible` (``[1, rows]``) into `dst`, then
    `topk` passes, written to ``score_out_ref`` / ``block_out_ref [topk,
    rows]``. Also run on a tile's VMEM scores by indexer_fused_picks
    (`msa_indexer`). `peel`: `_candidates_kernel_t`'s first-chunk peel."""
    pretransposed = scores_ref is None
    num_chunks = width // chunk
    num_steps = width % chunk // step
    tail = num_chunks * chunk
    rows = num_visible.shape[1]
    # Each fold slot keeps the max of its columns and the first column
    # holding it; the slots of a chunk's sub-slices fold independently.
    # Row blocks wider than 256 rows fold fewer slots: one fold step stays
    # _FOLD_VREGS vregs, and each pick's cross-sublane reductions cover more
    # rows. Every slot keeps its first column holding the max, so the picks
    # do not depend on the slot count.
    slots = min(_FOLD_SLOTS, max(8, _FOLD_VREGS * 8 * 128 // rows))
    slots = slots if chunk % slots == 0 else chunk
    iota = jax.lax.broadcasted_iota(jnp.int32, (slots, rows), 0)
    empty = (
        jnp.full((slots, rows), _NEG_INF, jnp.float32),
        jnp.full((slots, rows), _NO_COLUMN, jnp.int32),
    )

    def fold(acc, s, cols):
        best, col = acc
        return jnp.maximum(best, s), jnp.where(s > best, cols, col)

    def emit(k, acc):
        best, col = acc
        best_score = jnp.max(best, axis=0, keepdims=True)
        best = jnp.min(
            jnp.where(best == best_score, col, _NO_COLUMN), axis=0, keepdims=True
        )
        score_out_ref[pl.ds(k, 1), :] = best_score
        block_out_ref[pl.ds(k, 1), :] = jnp.where(
            best_score > _NEG_INF, best * dcp + rank, -1
        )
        return best

    def scan(body, acc):
        # Whole chunks, then the tail in steps: columns in increasing order.
        first = 0
        if peel:
            acc, first = body(0, chunk, acc), 1
        acc = jax.lax.fori_loop(
            first,
            num_chunks,
            lambda j, a: body(pl.multiple_of(j * chunk, chunk), chunk, a),
            acc,
        )
        if step == chunk:
            return acc
        return jax.lax.fori_loop(
            0,
            num_steps,
            lambda j, a: body(pl.multiple_of(tail + j * step, step), step, a),
            acc,
        )

    def mask(base, size, acc):
        if not pretransposed:
            block = scores_ref[:, pl.ds(base, size)].T
        for h in range(0, size, slots):
            if pretransposed:
                s = src[pl.ds(base + h, slots), :]
            else:
                s = block[h : h + slots]
            cols = iota + (base + h)
            blocks = cols * dcp + rank
            visible = blocks < num_visible
            s = jnp.where(visible, s, _NEG_INF)
            s = jnp.where(
                visible & (blocks >= num_visible - local_blocks),
                msa_select._FORCED_LOCAL_SCORE,
                s,
            )
            s = jnp.where(
                visible & (blocks < init_blocks), msa_select._FORCED_INIT_SCORE, s
            )
            dst[pl.ds(base + h, slots), :] = s
            acc = fold(acc, s, cols)
        return acc

    def pick(k, picked):
        picked = jnp.broadcast_to(picked, (slots, rows))

        def drop_and_fold(base, size, acc):
            for h in range(0, size, slots):
                cols = iota + (base + h)
                s = dst[pl.ds(base + h, slots), :]
                s = jnp.where(cols == picked, _NEG_INF, s)
                dst[pl.ds(base + h, slots), :] = s
                acc = fold(acc, s, cols)
            return acc

        return emit(k, scan(drop_and_fold, empty))

    picked = emit(0, scan(mask, empty))
    jax.lax.fori_loop(1, topk, pick, picked)


# `_candidates_kernel_t` scans in steps of this many columns (AOT: ~51
# bundles per 128 x 256 step; 64- and 256-column steps measured 7% and 11%
# slower on a 157k-context 8K-token pick), and folds them into this many
# slots per row.
_PICK_CHUNK = 128
_FOLD_SLOTS = 32
_FOLD_VREGS = _FOLD_SLOTS * msa_select.DEFAULT_BLOCK_ROWS // (8 * 128)
_NO_COLUMN = 2**30

# Row blocks of a multiple of this many rows (a vreg's lanes) pick
# transposed (`_candidates_kernel_t`, `_merge_kernel_t`); smaller decode
# blocks would fill few lanes of each vreg.
_TRANSPOSED_ROWS = 128

# Streamed row blocks of this many rows (one f32 vreg) pick with
# `_candidates_kernel_dense`.
_DENSE_SUBLANES, _DENSE_LANES = 8, 128
_DENSE_ROWS = _DENSE_SUBLANES * _DENSE_LANES
# Row blocks `_candidates_kernel_dense` keeps copying in at once (where they
# fit half the VMEM limit, else 2): a block
# picks its few columns faster than they arrive at short contexts (anvil
# tpu7x, served large-class shape, 8K-token chunk: 2 -> 4 blocks 24.7 ->
# 16.3 us at 19K context, 37.4 -> 33.0 us at 166K).
_DENSE_STREAM_DEPTH = 4


def candidate_key_bits(score_bits: int | None, num_ids: int) -> int:
    """Low bits of a score's f32 pattern that `candidate_keys` replaces with
    an id below `num_ids`, or 0 where that is not exact.

    Scores that carry at most `score_bits` significant bits up to a positive
    factor shared by every score compared with them (bf16 maxima scaled per
    query row, `msa_indexer.ClassScores.score_bits`) stay ``2**-score_bits``
    apart relatively when distinct: ``2**(23 - score_bits)`` f32 units, so
    dropping fewer than ``23 - score_bits`` low bits keeps them distinct and
    in order. Truncating more than one f32 rounding below that gap would
    merge them; the margin is one bit."""
    bits = max(1, (num_ids - 1).bit_length())
    if score_bits is None or bits > 22 - score_bits:
        return 0
    return bits


def dense_key_bits(score_bits: int | None, num_cols: int, dcp: int) -> int:
    """`local_candidates`' key bits for ``num_cols`` columns of a rank's
    blocks (every block id below ``num_cols * dcp``)."""
    return candidate_key_bits(score_bits, num_cols * dcp)


# `candidate_keys`' stand-in for a -inf score (a finite key: a -inf pattern
# with id bits would be a NaN), below every real score.
_NO_SCORE_KEY = -1e38


def candidate_keys(scores: jax.Array, ids, key_bits: int) -> jax.Array:
    """f32 keys ordered as (score descending, id ascending), so a pick
    compares with one native f32 max / min (int32 ones take a compare and a
    select). Exact where `candidate_key_bits` says so, for finite scores
    above `_NO_SCORE_KEY` (map a -inf to it first).

    The key is the score's f32 pattern with its low `key_bits` truncated
    toward zero and the id in them, ``2**key_bits - 1 - id`` for a positive
    score and ``id`` for a negative one (a lower id is the larger key in
    either sign), its exponent one higher: a zero score's key is then a
    normal number, not a subnormal a flush to zero would merge; -0 is taken
    as +0, which it ties with."""
    low = (1 << key_bits) - 1
    # -0 as +0 (XLA folds an `x + 0.0`).
    u = jnp.where(scores == 0, 0, jax.lax.bitcast_convert_type(scores, jnp.int32))
    lo = ids ^ (low & ~(u >> 31))
    return jax.lax.bitcast_convert_type(((u & ~low) + (1 << 23)) | lo, jnp.float32)


def candidate_key_scores(keys: jax.Array, key_bits: int) -> tuple[jax.Array, ...]:
    """`candidate_keys`' (scores with their low `key_bits` truncated, ids);
    `_NO_SCORE_KEY`'s score is -inf and its id -1."""
    low = (1 << key_bits) - 1
    k = jax.lax.bitcast_convert_type(keys, jnp.int32)
    none = jax.lax.bitcast_convert_type(
        candidate_keys(jnp.float32(_NO_SCORE_KEY), 0, key_bits), jnp.int32
    )
    code = k & ~low
    ids = (k & low) ^ (low & ~(k >> 31))
    scores = jax.lax.bitcast_convert_type(code - (1 << 23), jnp.float32)
    none = code == (none & ~low)
    return jnp.where(none, _NEG_INF, scores), jnp.where(none, -1, ids)


def list_keys(scores: jax.Array, blocks: jax.Array, key_bits: int) -> jax.Array:
    """`candidate_keys` of picked lists: a missing pick ``(-inf, -1)`` takes
    the empty key, the least key, which `candidate_key_scores` reads back as
    ``(-inf, -1)``."""
    none = scores == _NEG_INF
    return candidate_keys(
        jnp.where(none, _NO_SCORE_KEY, scores),
        jnp.where(none, (1 << key_bits) - 1, blocks),
        key_bits,
    )


class CandidateKeys(NamedTuple):
    """Whether a step's packed candidates may cross DCP as `candidate_keys`
    (`send_candidate_words`' `key_bits`): every row's scores carry at most
    `score_bits` significant bits up to the row's positive factor, which every
    rank shares, where `exact` (a traced bool) holds."""

    score_bits: int
    exact: jax.Array


def _is_pow2(n: int) -> bool:
    return n > 0 and not n & (n - 1)


def _sorting_network(n: int) -> list[tuple[int, int]]:
    """Batcher's odd-even merge sort comparators for ``n`` (a power of two)
    values: ``(i, j)``, ``i < j``, each putting the greater value at ``i``
    sorts them descending (19 comparators for 8 values)."""

    def merge(lo, hi, r):  # `hi` inclusive
        step = 2 * r
        if step < hi - lo:
            yield from merge(lo, hi, step)
            yield from merge(lo + r, hi, step)
            yield from ((i, i + r) for i in range(lo + r, hi - r, step))
        else:
            yield (lo, lo + r)

    def sort(lo, hi):
        if hi > lo:
            mid = (lo + hi) // 2
            yield from sort(lo, mid)
            yield from sort(mid + 1, hi)
            yield from merge(lo, hi, 1)

    return list(sort(0, n - 1))


def _merge_top_keys(keys: tuple, xs: list) -> tuple:
    """The greatest ``len(keys)`` of ``keys`` (sorted descending, a power of
    two) and the new keys ``xs`` (at most as many, a power of two), sorted
    descending, by compare-exchanges of native f32 max / min: sort ``xs``,
    keep the greater of each ``keys[i]`` and its mirror in the reversed
    ``xs`` (a bitonic sequence holding the greatest), then a bitonic merge.
    For 16 keys and 8 new ones 110 max / min where inserting them one at a
    time takes 248; equal keys are equal values, so the result is the same."""
    xs = list(xs)
    for i, j in _sorting_network(len(xs)):
        xs[i], xs[j] = jnp.maximum(xs[i], xs[j]), jnp.minimum(xs[i], xs[j])
    return _merge_sorted_keys(keys, xs)


def _merge_sorted_keys(keys, xs) -> tuple:
    """The greatest ``len(keys)`` of ``keys`` and ``xs``, both sorted
    descending (``len(keys)`` a power of two, ``xs`` at most as many):
    the greater of each ``keys[i]`` and its mirror in the reversed ``xs``
    (a bitonic sequence holding the greatest), then a bitonic merge."""
    k, n = len(keys), len(xs)
    c = list(keys[: k - n]) + [
        jnp.maximum(keys[i], xs[k - 1 - i]) for i in range(k - n, k)
    ]
    d = k // 2
    while d:
        for i in range(k):
            if not i & d:
                hi, lo = c[i], c[i + d]
                c[i], c[i + d] = jnp.maximum(hi, lo), jnp.minimum(hi, lo)
        d //= 2
    return tuple(c)


def _candidates_kernel_dense(
    rank_ref,
    widths_ref,
    scores_ref,
    pos_ref,
    *refs,
    block_size,
    topk,
    init_blocks,
    local_blocks,
    dcp,
    chunk,
    step,
    num_blocks,
    key_bits=0,
    keys_out=False,
    exchange=None,
):
    """`_candidates_kernel_t`'s streamed picks of a `_DENSE_ROWS`-row block
    in one pass over its columns instead of `topk`.

    A column's scores for the block's rows are one ``[8, 128]`` vreg (row
    ``128 * g + l`` at ``[g, l]``, as ``pos_ref``), so every row keeps its
    own top-k as `topk` vreg pairs (score, block), sorted, and each column
    inserts into them elementwise: a strictly greater score moves the
    entries it beats down a level, so ties keep the lower block (columns run
    in increasing order). The picks then need no cross-sublane reduction:
    in `_candidates_kernel_t` each pick's fold reductions and loop setup
    were a fixed cost per pick and row block.

    ``widths_ref [3 * num_blocks]``: each block's copied width (a multiple
    of `step`, `_stream_block`), its scanned width (a multiple of 8), and
    its count of leading pairs of column groups (``2 * 8`` columns) that
    every row of the block sees and none of them forces.

    `key_bits` (`candidate_key_bits` of the blocks): each row keeps its
    top-k as `topk` `candidate_keys` of (score, block), so an insertion is
    a max and a min per level instead of a compare and four selects; the
    scores come out with their low `key_bits` truncated. `keys_out`: the
    keys themselves come out, in one ``[topk, rows]`` f32 output (``refs``
    then hold one output ref before the scratch).

    `exchange` (``(spec, axis, steps)``, with `keys_out`; `local_candidates`'
    `KeysExchange`): the picks' keys also stay in VMEM, and the send steps
    (`_send_keys_block`) whose source lanes the picks have passed run after
    each block, their outputs copied to the ranks (`_SendKeysExchange`) under
    the following blocks' picks; the last block runs the rest and waits for
    every rank's."""
    if exchange is not None:
        x_refs, refs = refs[:5], refs[5:]
        key_out_ref, recv_hbm, s_ref, sem, *x_scratch = refs
        rows = key_out_ref.shape[1]
    elif keys_out:
        key_out_ref, s_ref, sem = refs
        rows = key_out_ref.shape[1]
    else:
        score_out_ref, block_out_ref, s_ref, sem = refs
        rows = score_out_ref.shape[1]
    rank = rank_ref[0]
    i = pl.program_id(0)
    sub, lanes = pos_ref.shape
    s = _stream_block(
        widths_ref, scores_ref, s_ref, sem, rows=rows, chunk=chunk, step=step,
        depth=s_ref.shape[0],
    )  # fmt: skip
    num_visible = pos_ref[...] // block_size + 1
    first_local = num_visible - local_blocks

    def insert(lists, x, block):
        vals, blocks = lists
        gt = [x > v for v in vals]
        new_vals, new_blocks = [], []
        for level in range(topk):
            v = jnp.where(gt[level], x, vals[level])
            b = jnp.where(gt[level], block, blocks[level])
            if level:
                v = jnp.where(gt[level - 1], vals[level - 1], v)
                b = jnp.where(gt[level - 1], blocks[level - 1], b)
            new_vals.append(v)
            new_blocks.append(b)
        return tuple(new_vals), tuple(new_blocks)

    # A group's column keys merge into the lists at once (`_merge_top_keys`).
    merge_keys = key_bits and _is_pow2(topk) and _is_pow2(sub) and sub <= topk

    def insert_key(keys, x, block):
        # Sorted keys (distinct but for the empty ones): a level takes its
        # upper neighbour where x beats it, else x where x beats the level.
        x = candidate_keys(x, block, key_bits)
        return (jnp.maximum(keys[0], x),) + tuple(
            jnp.maximum(keys[level], jnp.minimum(x, keys[level - 1]))
            for level in range(1, topk)
        )

    def group(j, lists, masked=True):
        base = pl.multiple_of(j * sub, sub)
        cols = s[pl.ds(base, sub)]  # [sub columns, sub, lanes]
        xs = []
        for c in range(sub):
            block = (base + c) * dcp + rank
            x = cols[c]
            if masked:
                x = jnp.where(block >= first_local, msa_select._FORCED_LOCAL_SCORE, x)
                if init_blocks:
                    x = jnp.where(block < init_blocks, msa_select._FORCED_INIT_SCORE, x)
                x = jnp.where(
                    block < num_visible, x, _NO_SCORE_KEY if key_bits else _NEG_INF
                )
            if merge_keys:
                xs.append(candidate_keys(x, block, key_bits))
            else:
                lists = (insert_key if key_bits else insert)(lists, x, block)
        return _merge_top_keys(lists, xs) if merge_keys else lists

    def clear_pair(j, lists):
        return group(2 * j + 1, group(2 * j, lists, False), False)

    num_groups = widths_ref[num_blocks + i] // sub
    # The leading pairs of column groups that every row sees, none of them
    # forced, insert unmasked, two groups per loop step.
    clear_pairs = jnp.minimum(widths_ref[2 * num_blocks + i], num_groups // 2)
    if key_bits:
        no_key = candidate_keys(
            jnp.float32(_NO_SCORE_KEY), (1 << key_bits) - 1, key_bits
        )
        empty = (jnp.full((sub, lanes), no_key, jnp.float32),) * topk
    else:
        empty = (
            (jnp.full((sub, lanes), _NEG_INF, jnp.float32),) * topk,
            (jnp.full((sub, lanes), -1, jnp.int32),) * topk,
        )
    lists = jax.lax.fori_loop(0, clear_pairs, clear_pair, empty)
    lists = jax.lax.fori_loop(2 * clear_pairs, num_groups, group, lists)
    if keys_out:
        keys = jnp.stack(lists).reshape(topk, rows)
        key_out_ref[...] = keys
        if exchange is not None:
            spec, axis, steps = exchange
            _send_from_picks(
                keys, i, x_refs, recv_hbm, *x_scratch, spec=spec, axis=axis, steps=steps
            )
        return
    if key_bits:
        vals, blocks = candidate_key_scores(jnp.stack(lists), key_bits)
    else:
        vals, blocks = jnp.stack(lists[0]), jnp.stack(lists[1])
    score_out_ref[...] = vals.reshape(topk, rows)
    block_out_ref[...] = blocks.reshape(topk, rows)


def _send_from_picks(
    keys, i, x_refs, recv_hbm, kv, st, o_buf, *sems, spec, axis, steps
):
    """`_candidates_kernel_dense`'s `exchange` after row block ``i``'s picks
    ``keys [topk, rows]``: kept in ``kv [topk, R]``, then every send step
    whose source lanes are all picked (`_send_keys_block` from ``kv``, outputs
    in slot ``step % 2`` of ``o_buf``) runs and starts its copies; ``st``
    holds the next step and its first request."""
    rank_ref, src_ref, len_ref, dst_ref, num_ref = x_refs
    runs = (src_ref, len_ref, dst_ref)
    rows = keys.shape[1]
    width = kv.shape[1]
    num = num_ref[0]
    step_tokens = o_buf.shape[-1] * spec.split
    exchange = _SendKeysExchange(rank_ref[0], o_buf, recv_hbm, *sems, axis=axis)
    kv[:, pl.ds(pl.multiple_of(i * rows, rows), rows)] = keys

    @pl.when(i == 0)
    def _():
        st[0] = 0
        st[1] = 0
        exchange.signal()

    last = i == pl.num_programs(0) - 1

    def first(step):
        return _first_send_request(step, st[1], runs, num, step_tokens)

    def picked(step, q):
        # Every source lane the step reads (its last request's, a vreg more
        # for a window off a vreg) is below the picked rows.
        end = (step + 1) * step_tokens

        def later(q):
            return (q + 1 < num) & (dst_ref[_clamp(q + 1, dst_ref)] < end)

        q = _clamp(jax.lax.while_loop(later, lambda q: q + 1, q), dst_ref)
        return spec.heads * (src_ref[q] - dst_ref[q] + end) + 128 <= (i + 1) * rows

    def source(q, start):
        r = start & 127

        def load(sg, lane):
            at = pl.multiple_of(jnp.clip(start - r + lane, 0, width - 128), 128)
            return kv[pl.ds(8 * sg, 8), pl.ds(at, 128)]

        return load

    def send(step):
        q0 = first(step)
        st[1] = q0
        exchange.free(step)
        _send_keys_block(o_buf.at[step % 2], source, runs, num, q0, step, spec)
        exchange.start(step)
        return step + 1

    st[0] = jax.lax.while_loop(
        lambda step: (step < steps) & (last | picked(step, first(step))), send, st[0]
    )
    pl.when(last)(lambda: exchange.finish(steps - 1, steps))


def _pick_steps(
    num_cols: int, num_tokens: int, column_steps: bool, pretransposed: bool
) -> tuple[int, int]:
    """`local_candidates`' transposed scan ``(chunk, step)``: `_pick_chunk`,
    and the step its widths round to. Prefill picks round their widths to
    `_FOLD_SLOTS` columns: most row blocks see fewer than one chunk (an 8K
    chunk at 19k context sees 19 columns at DCP 8), and every scanned column
    costs `topk` passes over the block."""
    chunk = _pick_chunk(num_cols, pretransposed)
    step = (
        _FOLD_SLOTS
        if column_steps
        and pretransposed
        and num_tokens > _MIN_CANDIDATE_TOKENS
        and chunk % _FOLD_SLOTS == 0
        and num_cols % _FOLD_SLOTS == 0
        else chunk
    )
    return chunk, step


def _pick_chunk(num_cols: int, pretransposed: bool) -> int:
    """`_candidates_kernel_t`'s scan step: `_PICK_CHUNK` columns, or for
    pretransposed scores the widest sublane-aligned step dividing
    `num_cols`; else the whole width in one step (token-major scores are
    sliced on lanes, which take only whole vregs)."""
    steps = (_PICK_CHUNK,) if not pretransposed else (_PICK_CHUNK, 64, 32, 16, 8)
    return next((c for c in steps if num_cols % c == 0), num_cols)


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=["rank", "runs", "num_seqs"],
    meta_fields=[
        "axis",
        "num_tokens",
        "heads",
        "split",
        "run",
        "key_bits",
        "collective_id",
    ],
)
@dataclasses.dataclass(frozen=True)
class KeysExchange:
    """The row split's keys exchange of a step's picks, sent from the picks
    (`local_candidates`' `exchange`): what `send_candidate_keys_t(keys_t,
    runs, num_seqs, num_tokens, heads, split, run, key_bits, rotated=True,
    exchange=(axis, rank, collective_id))` of the picks' keys returns."""

    rank: jax.Array
    runs: tuple[jax.Array, jax.Array, jax.Array]
    num_seqs: jax.Array
    axis: str
    num_tokens: int
    heads: int
    split: int
    run: int
    key_bits: int
    collective_id: int


class KeysTo(NamedTuple):
    """Where a prefill step's large-class picks send their keys
    (`candidates_dcp`'s `keys_to`): the row split's keys exchange over `axis`
    (this rank ``rank``) in ``split`` shares of runs of ``run`` tokens, keys
    of `candidate_key_bits` for blocks below ``max_blocks``, on the barrier
    semaphore of `collective_id`."""

    axis: str
    rank: jax.Array
    split: int
    run: int
    max_blocks: int
    collective_id: int


@functools.partial(
    jax.jit,
    static_argnames=(
        "block_size",
        "topk",
        "init_blocks",
        "local_blocks",
        "dcp",
        "block_rows",
        "scores_in_hbm",
        "transposed_out",
        "column_steps",
        "score_bits",
        "keys_out",
        "peel",
        "dense",
        "dense_cols",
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
    scores_in_hbm: bool = False,
    transposed_out: bool = False,
    column_steps: bool = False,
    score_bits: int | None = None,
    keys_out: bool = False,
    exchange: KeysExchange | None = None,
    peel: bool = False,
    dense: bool = False,
    dense_cols: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array | None]:
    """This rank's top-k ``(scores [T, topk] f32, blocks [T, topk] i32)``.

    With `live_rows` (a traced count), only the row blocks holding rows
    ``[0, live_rows)`` are picked; the other rows' results are unset.
    `scores_in_hbm`: the scores stay in HBM, so XLA does not copy a whole
    table that fits VMEM in ahead of a call that reads its live rows only.
    `transposed_out`: ``[topk, T]`` outputs, the transposing kernel's own
    layout (row blocks of a multiple of 128 rows only). `column_steps`
    (idx_prefill_picks_v2, dcp_prefill_keys): prefill picks scan
    `_FOLD_SLOTS`-column steps past their whole chunks and stream only those
    columns in.
    `dense` (dcp_prefill_keys): streamed `_DENSE_ROWS`-row blocks pick with
    `_candidates_kernel_dense`; `score_bits`, `keys_out` and `exchange` apply
    to those picks only.
    `dense_cols` (with `dense`, a multiple of the scan chunk): those picks'
    column slots hold this many columns, not every column of the scores (the
    caller keeps the live row blocks' widths within it).
    `score_bits`: each row's scores carry at most this many significant bits
    up to a positive factor of the row (`candidate_key_bits`); the streamed
    `_DENSE_ROWS`-row picks then insert keys, and their scores come out with
    the key's low bits truncated, in the same order with the same ties.
    `keys_out` (with `transposed_out`): where the picks insert keys, they
    come out as ``(keys [topk, T] f32, None)``, `candidate_keys` with
    `dense_key_bits` (`candidate_key_scores` gives the scores and blocks).
    `exchange`: a third output, the keys exchange of the picks
    (`KeysExchange`), each send step run and copied to the ranks as soon as
    the picks have passed its rows (the transfer runs under the remaining
    picks instead of after them); None where the picks do not come out as
    keys or the picks' keys do not fit VMEM beside the streamed columns.
    `peel` (pretransposed whole-chunk scans of `_candidates_kernel_t`;
    indexer_prefill_glue "peel"): the first chunk outside the scan loop.

    ``scores [T, 1, P]`` are this rank's block scores (column ``c`` is global
    block ``c * dcp + rank``), or ``[P, T]`` transposed (the large tiles'
    layout in `msa_indexer`); forced blocks carry `msa_select`'s forced
    scores and missing picks are ``(-inf, -1)``.
    """
    with_exchange = exchange is not None
    pretransposed = scores.ndim == 2
    if pretransposed:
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
    block_rows = min(block_rows, max(8, -(-num_tokens // 8) * 8))
    if pretransposed:
        block_rows = -(-block_rows // _TRANSPOSED_ROWS) * _TRANSPOSED_ROWS
    pad = -num_tokens % block_rows
    s = scores if pretransposed else scores[:, 0]
    if pad and (live_rows is None or num_tokens < block_rows):
        s = jnp.pad(s, ((0, 0), (0, pad)) if pretransposed else ((0, pad), (0, 0)))
    if scores_in_hbm and not interpret:
        s = pltpu.with_memory_space_constraint(s, pltpu.HBM)
    # Without `live_rows` every row block runs, so a last block past the
    # scores always reads past them: in the c48 decode twin (384 tokens, DCP 2,
    # 4-bit) that halted every chip at warmup (j-433e936a). A class's grid
    # stops at its live rows, so its scores keep no padded copy (~17 us per
    # layer for the c48 mixed step's small tiles, j-c22c589e); its last block
    # reads past them only when the live rows reach it. Padding rows pick from
    # garbage and are dropped, as the kernels reduce within a row only.
    p = jnp.pad(pos, (0, pad))[:, None]
    num_blocks = (num_tokens + pad) // block_rows
    grid = (
        num_blocks
        if live_rows is None
        else jnp.clip(-(-live_rows // block_rows), 1, num_blocks),
    )
    params = dict(
        block_size=block_size,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        dcp=dcp,
    )
    transposed = block_rows % _TRANSPOSED_ROWS == 0
    if transposed:
        # Each row block scans the fewest whole steps holding every block
        # its rows see (a rank's blocks below n are among its first
        # ceil(n / dcp) columns). A decode batch scans the full width: its
        # scan is a few us, and picking a width would cost more. K21 "cw":
        # over a wide table (a 1M-token table at DCP 4 has 2,048 columns,
        # mostly past every request) it picks one as well: the same body, a
        # dynamic chunk count, so no code is added (~-10 us per layer at 128
        # and 256 decode rows, K21 mb1); row-major blocks are unchanged.
        chunk, step = _pick_steps(num_cols, num_tokens, column_steps, pretransposed)
        if num_tokens > _MIN_CANDIDATE_TOKENS or (
            num_cols > _K21_CW_MIN_COLS and "cw" in msa_indexer.decode_k21()
        ):
            if prefill_glue("rowmax"):
                # indexer_prefill_glue "rowmax": per 128-row
                # group first, XLA lays a wide-block reduce out badly (46 vs
                # 16 us at 67584 rows, anvil bench). Same maxima.
                group = math.gcd(block_rows, _TRANSPOSED_ROWS)
                last_pos = jnp.max(
                    jnp.max(p.reshape(-1, group), axis=1).reshape(num_blocks, -1),
                    axis=1,
                )
            else:
                last_pos = jnp.max(p.reshape(num_blocks, block_rows), axis=1)
            # `_widest_row` (the dense picks' cap test) counts the same.
            needed = -(-(last_pos // block_size + 1) // dcp)
            row_widths = jnp.minimum(-(-needed // step) * step, num_cols)
        else:
            row_widths = jnp.full((num_blocks,), num_cols, jnp.int32)
        # Prefill row blocks stream their widths' columns in (sequential
        # grid, no partial last block).
        stream = step != chunk and live_rows is not None and pad == 0
        widths_spec = [pl.BlockSpec(memory_space=pltpu.SMEM)]
        out_spec = pl.BlockSpec((topk, block_rows), lambda i: (0, i))
        out_dims = (topk, num_tokens + pad)
        scratch = [pltpu.VMEM((num_cols, block_rows), jnp.float32)]
        if stream:
            scratch = [
                pltpu.VMEM((2, num_cols, block_rows), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
            ]
        dense_stream = stream and dense and block_rows == _DENSE_ROWS
        if dense_stream:
            # Each block scans only the columns its rows see (`needed`, set
            # above: a streamed pick has more than _MIN_CANDIDATE_TOKENS
            # rows), in whole sublane groups (the copied widths stay whole
            # steps). This rank's columns below `clear_cols` hold blocks that
            # every row of the block sees and none forces.
            slot_cols = dense_cols or num_cols
            scan_widths = jnp.minimum(
                -(-needed // _DENSE_SUBLANES) * _DENSE_SUBLANES, slot_cols
            )
            # With `dense_cols`, a block past the live rows (the grid runs
            # one even with none; its picks are dropped) may see more.
            row_widths = jnp.minimum(row_widths, slot_cols)
            first_pos = jnp.min(p.reshape(num_blocks, block_rows), axis=1)
            unforced = first_pos // block_size + 1 - local_blocks
            clear_cols = jnp.maximum(-(-(unforced - rank_array(rank)[0]) // dcp), 0)
            clear_pairs = clear_cols // (2 * _DENSE_SUBLANES)
            if init_blocks:
                clear_pairs = jnp.zeros_like(clear_pairs)
            key_bits = dense_key_bits(score_bits, num_cols, dcp)
            keys_out = keys_out and key_bits > 0
            kernel = functools.partial(
                _candidates_kernel_dense,
                chunk=chunk,
                step=step,
                num_blocks=num_blocks,
                key_bits=key_bits,
                keys_out=keys_out,
                **params,
            )
            # As many blocks in flight as fit the budget `_pick_rows` keeps.
            slot_bytes = slot_cols * block_rows * 4
            depth = _DENSE_STREAM_DEPTH
            if depth * slot_bytes > msa_select._VMEM_LIMIT_BYTES // 2:
                depth = 2
            # The exchange keeps every row's keys in VMEM too.
            keys_bytes = topk * (num_tokens + pad) * 4
            if depth * slot_bytes + keys_bytes > msa_select._VMEM_LIMIT_BYTES * 3 // 4:
                exchange = None
            # Each column's rows as one vreg tile (`_stream_block`).
            scratch = [
                pltpu.VMEM(
                    (depth, slot_cols, _DENSE_SUBLANES, _DENSE_LANES), jnp.float32
                ),
                pltpu.SemaphoreType.DMA((depth,)),
            ]
            widths = jnp.concatenate([row_widths, scan_widths, clear_pairs])
            operands = (
                rank_array(rank),
                widths.astype(jnp.int32),
                s,
                pos.reshape(-1, _DENSE_LANES),
            )
            pos_spec = pl.BlockSpec((_DENSE_SUBLANES, _DENSE_LANES), lambda i: (i, 0))
        else:
            kernel = functools.partial(
                _candidates_kernel_t,
                chunk=chunk,
                pretransposed=pretransposed,
                step=step,
                stream=stream,
                **({"peel": True} if peel and pretransposed and step == chunk else {}),
                **params,
            )
            operands = (rank_array(rank), row_widths, s, p.T)
            pos_spec = pl.BlockSpec((1, block_rows), lambda i: (0, i))
    else:
        stream = dense_stream = False
        keys_out = False
        kernel = functools.partial(_candidates_kernel, **params)
        operands = (rank_array(rank), s, p)
        widths_spec = []
        pos_spec = pl.BlockSpec((block_rows, 1), lambda i: (i, 0))
        out_spec = pl.BlockSpec((block_rows, topk), lambda i: (i, 0))
        out_dims = (num_tokens + pad, topk)
        scratch = []
    if dense_cols is not None and not (dense_stream and dense_cols % chunk == 0):
        raise ValueError(
            f"dense_cols={dense_cols} needs the streamed dense picks, in whole chunks"
        )
    if not dense_stream:
        keys_out = False
    if not (keys_out and transposed_out):
        exchange = None
    out_dtypes = (jnp.float32,) if keys_out else (jnp.float32, jnp.int32)
    out_specs = [out_spec] * len(out_dtypes)
    out_shape = [jax.ShapeDtypeStruct(out_dims, d) for d in out_dtypes]
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    x_specs, x_operands, x_params = [], (), {}
    if exchange is not None:
        e = exchange
        n, part = e.heads * e.split, e.num_tokens // e.split
        blocks = _send_keys_t_blocks(
            topk, num_tokens + pad, e.num_tokens, e.heads, e.split, e.run
        )
        if blocks is None or jax.lax.axis_size(e.axis) != n:
            raise ValueError(f"no keys exchange of {e} over {num_tokens} picks")
        spec = _SendKeys(e.heads, e.split, e.run, e.key_bits, key_bits, True)
        kernel = functools.partial(
            kernel, exchange=(spec, e.axis, part // (128 * blocks))
        )
        x_specs = [smem] * 5
        x_operands = (
            jnp.reshape(e.rank, (1,)).astype(jnp.int32),
            *e.runs,
            jnp.reshape(e.num_seqs, (1,)).astype(jnp.int32),
        )
        out_specs.append(pl.BlockSpec(memory_space=pl.ANY))
        out_shape.append(jax.ShapeDtypeStruct((n, topk, part), jnp.int32))
        scratch = scratch + [
            pltpu.VMEM((topk, num_tokens + pad), jnp.float32),
            pltpu.SMEM((2,), jnp.int32),
            pltpu.VMEM((2, n, topk, 128 * blocks), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA(()),
        ]
        x_params = dict(collective_id=e.collective_id)
        if interpret:
            interpret = pltpu.InterpretParams()
    picked = tight_vmem.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            smem,
            *widths_spec,
            (
                pl.BlockSpec(memory_space=pl.ANY)
                if stream
                else pl.BlockSpec((num_cols, block_rows), lambda i: (0, i))
                if pretransposed
                else pl.BlockSpec((block_rows, num_cols), lambda i: (i, 0))
            ),
            pos_spec,
            *x_specs,
        ],
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",) if live_rows is None else ("arbitrary",),
            vmem_limit_bytes=msa_select._VMEM_LIMIT_BYTES,
            **x_params,
        ),
        interpret=interpret,
        cost_estimate=cost_hint.estimate("cands", num_tokens),
        name="minimax_m3_msa_dcp_candidates",
    )(*operands, *x_operands)
    sent = () if not with_exchange else (picked[1] if exchange is not None else None,)
    if keys_out:
        if not transposed_out:
            raise ValueError("keys come out transposed")
        return picked[0][:, :num_tokens], None, *sent
    picked_scores, picked_blocks = picked
    if transposed_out:
        if not transposed:
            raise ValueError(f"{block_rows}-row blocks pick row-major")
        return picked_scores[:, :num_tokens], picked_blocks[:, :num_tokens], *sent
    if transposed:
        picked_scores, picked_blocks = picked_scores.T, picked_blocks.T
    return picked_scores[:num_tokens], picked_blocks[:num_tokens], *sent


# `decode_candidates_packed`: rows per block (a vreg's lanes), columns per
# copy / transpose step, and column slots (one per sublane of 4 vregs).
_SLOT_ROWS = 128
_SLOT_CHUNK = 128
_SLOTS = 32
# dcp_tile_picks (r5 065e0ed279, 2903027440): decode-sized steps
# (`msa_indexer.is_prefill_step` false: up to 512 tokens at 64 requests of 8
# rows) of at least this many tokens pick in the indexer's tile rows
# (`_tile_candidates`, with slot candidates on); smaller ones gather their few
# score rows first, unless `DecodeOpt.one_class` puts their picks in token
# order already (`_token_rows`): those skip the score-row gather and move only
# the picks.
_TILE_PICKS_MIN_TOKENS = 128
_TILE_PICKS_ONE_CLASS_MIN_TOKENS = 1
# Rows of `_tile_candidates`' slot picks run as straight-line code; the
# blocks past them run in the kernel's loop. Each straight-line pair of
# blocks (at `pair` 2) adds ~5.6k bundles, and the in-model kernel's time
# follows its code size more than its blocks: all-straight-line, the same
# 6-block kernel cost 4.8 or 11.4 us at T=192 in two builds of the c128 plan
# (VMEM scores in both); at 2 straight-line blocks it is 4.9 us at T=192 and
# 7.4-11.8 us at T=256..448 (was 9.3-17.2; c128 plan twin j-c41d7970 vs
# j-90ea5903).
_SLOT_STATIC_MAX_ROWS = 2 * _SLOT_ROWS
# XLA runs a row gather of more indices than this as a SparseCore offload
# waited inline (f32[1152, 32] picks: 5.0 us + a 1.9 us relayout of its
# result, twin j-7254758b); up to it, a TensorCore gather fusion.
_TC_GATHER_MAX_ROWS = 1024


def _row_gather(x: jax.Array, idx: jax.Array) -> jax.Array:
    """``x[idx]`` as TensorCore gathers of at most `_TC_GATHER_MAX_ROWS` rows."""
    n = _TC_GATHER_MAX_ROWS
    parts = [x[idx[i : i + n]] for i in range(0, idx.shape[0], n)]
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts)


def _q_rows_kernel(x_ref, o_ref):
    heads, num_tokens, head_dim = x_ref.shape
    # Sublane-aligned stores: the runner's token buckets are multiples of 8.
    assert num_tokens % 8 == 0 and o_ref.shape[0] > heads * num_tokens, o_ref.shape
    for h in range(heads):  # 32-bit sublane-strided stores
        o_ref[pl.ds(h, num_tokens, stride=heads), :] = x_ref[h].astype(jnp.float32)
    pad = o_ref.shape[0] - heads * num_tokens
    o_ref[pl.ds(heads * num_tokens, pad), :] = jnp.zeros((pad, head_dim), jnp.float32)


def token_major_q_rows(
    index_q: jax.Array, pad: int, interpret: bool = False
) -> jax.Array:
    """``index_q [T, G, D]`` as the indexer's f32 query rows in (token, head)
    order, ``[T * G + pad, D]`` (`pad` zero rows), as
    ``jnp.pad(index_q.reshape(T * G, D).astype(f32))``, read from the
    head-major ``[G, T, D]`` view the queries arrive in: XLA's token-major
    bf16 copy went to HBM and back each index layer before the f32 pad.
    One block in VMEM: ~3 MiB at a decode step's most rows (64 requests x
    8 tokens x 4 heads)."""
    num_tokens, heads, head_dim = index_q.shape
    return pl.pallas_call(
        _q_rows_kernel,
        out_shape=jax.ShapeDtypeStruct(
            (num_tokens * heads + pad, head_dim), jnp.float32
        ),
        interpret=interpret,
        name="minimax_m3_msa_index_q_rows",
    )(jnp.transpose(index_q, (1, 0, 2)))


def _token_rows(
    picks: jax.Array, at: jax.Array, pad_row: jax.Array, heads: int
) -> jax.Array:
    """``picks[at].reshape(T, -1)`` for `_tile_candidates`' one-class rows
    ``at [T * G]`` (G = `heads`), each a real token's own (token, head) row
    or `pad_row`, from ``picks [R / G, G * W]``, the row-major reshape of the
    ``[R, W]`` picks, in which every padding token's rows pick as the pad row.
    When every request's rows start a tile (each request's rows a multiple
    of the tile's, e.g. 8-token decode requests at 4 heads: 32 rows), each
    real token's row is its own index and the picks are already token rows:
    a slice. Otherwise the row gather."""
    rows = at.shape[0]
    num_tokens, width = rows // heads, picks.shape[1]
    own = jnp.arange(rows, dtype=at.dtype)
    in_order = jnp.all((at == own) | (at == pad_row))

    def gathered():
        flat = picks.reshape(-1, width // heads)
        return _row_gather(flat, at).reshape(num_tokens, width)

    return jax.lax.cond(in_order, lambda: picks[:num_tokens], gathered)


def _block_row(b):
    """First row of row block `b` (static or traced)."""
    if isinstance(b, int):
        return b * _SLOT_ROWS
    return pl.multiple_of(b * _SLOT_ROWS, _SLOT_ROWS)


def _slot_candidates_kernel(
    rank_ref,
    live_ref,
    pos_ref,
    scores_hbm,
    out_ref,
    raw_ref,
    s_ref,
    state_ref,
    pos_state_ref,
    sem,
    chunks_ref,
    flag_ref,
    *,
    num_rows,
    block_size,
    topk,
    init_blocks,
    local_blocks,
    dcp,
    depth,
    pair,
    live,
    static_blocks,
):
    """`_candidates_kernel_t`'s picks in about one pass instead of `topk`.

    Each block of `_SLOT_ROWS` rows (lanes) copies only the 128-column
    chunks holding a block its rows see (the scores span max-model-len;
    a decode batch's rows mostly see a fraction of it), transposes them and
    masks them as `_candidates_kernel_t`. One pass then keeps, per row and
    column slot (column mod `_SLOTS`), the slot's `depth` best scores in the
    pick order (score descending, ties to the lower column: a strictly
    greater score moves an earlier one down). The picks merge the slots'
    lists head by head. A pick is exact while no slot has run out: a slot
    whose `depth`-th entry was picked may hold more scores below it, so
    that row stops there, and the next pass rebuilds the lists from the
    scores after its last pick (in the same order, i.e. not yet picked).
    Every pass picks at least `depth` scores per unfinished row; a pass
    runs only while some row of the block is unfinished. `pair` blocks pick
    together (their dependent reductions interleave).

    With `live`, the first `static_blocks` blocks always run, as straight-line
    code, and the blocks past them up to ``live_ref[0]`` (a traced count) in a
    loop; the other rows of ``out_ref`` are left unset.

    ``out_ref [rows, 2 * topk]``: `pack_candidates` of the picks."""
    rank = rank_ref[0]
    num_cols = scores_hbm.shape[1]
    max_chunks = num_cols // _SLOT_CHUNK
    num_blocks = -(-num_rows // _SLOT_ROWS)
    num_live = live_ref[0] if live else num_blocks
    if not live:
        static_blocks = num_blocks
    groups = _SLOT_CHUNK // _SLOTS
    max_passes = -(-topk // depth)
    neg = jnp.float32(_NEG_INF)
    iota = jax.lax.broadcasted_iota(jnp.int32, (_SLOTS, _SLOT_ROWS), 0)
    out_row = jax.lax.broadcasted_iota(jnp.int32, (topk, _SLOT_ROWS), 0)

    def count_chunks(b, carry=None):
        lanes = pl.ds(_block_row(b), _SLOT_ROWS)
        nv = pos_ref[:, lanes] // block_size + 1
        cols = jnp.maximum(nv - rank + dcp - 1, 0) // dcp
        chunks = jnp.minimum(-(-cols // _SLOT_CHUNK), max_chunks)
        chunks_ref[b] = jnp.max(chunks)
        return carry

    for b in range(static_blocks):
        count_chunks(b)
    if live:
        jax.lax.fori_loop(static_blocks, num_live, count_chunks, 0)

    def copy(b, j):
        # Live blocks are whole (`decode_candidates_packed`).
        rows = _SLOT_ROWS if live else min(_SLOT_ROWS, num_rows - b * _SLOT_ROWS)
        base = pl.multiple_of(j * _SLOT_CHUNK, _SLOT_CHUNK)
        return pltpu.make_async_copy(
            scores_hbm.at[pl.ds(_block_row(b), rows), pl.ds(base, _SLOT_CHUNK)],
            raw_ref.at[j, pl.ds(0, rows)],
            sem.at[j],
        )

    def start(b):
        def body(j, carry):
            copy(b, j).start()
            return carry

        jax.lax.fori_loop(0, chunks_ref[b], body, 0)

    def insert(lists, x, xc):
        # x's columns follow every listed one of their slots: x goes before
        # the entries it strictly beats (a sorted list beaten at one level is
        # beaten at every lower one), which shift down a level.
        vals, cols = lists
        gt = [x > v for v in vals]
        new_vals, new_cols = [], []
        for level in range(depth):
            v = jnp.where(gt[level], x, vals[level])
            c = jnp.where(gt[level], xc, cols[level])
            if level:
                v = jnp.where(gt[level - 1], vals[level - 1], v)
                c = jnp.where(gt[level - 1], cols[level - 1], c)
            new_vals.append(v)
            new_cols.append(c)
        return tuple(new_vals), tuple(new_cols)

    empty = (
        (jnp.full((_SLOTS, _SLOT_ROWS), _NEG_INF, jnp.float32),) * depth,
        (jnp.full((_SLOTS, _SLOT_ROWS), _NO_COLUMN, jnp.int32),) * depth,
    )

    def emit(items):
        """Up to `topk` picks per unfinished row from each ``(slot lists,
        block)`` item's lists, updating the block's state (picks, count,
        done, last pick). Several blocks' picks interleave: each pick is a
        chain of dependent reductions."""

        def step(carry):
            vals, cols, full, pops, out_s, out_b, cnt, active, done, ts, tc = carry
            m = jnp.max(vals[0], axis=0, keepdims=True)
            c = jnp.min(
                jnp.where(vals[0] == m, cols[0], _NO_COLUMN), axis=0, keepdims=True
            )
            real = m > _NEG_INF
            at = active & (out_row == cnt)
            out_s = jnp.where(at, m, out_s)
            out_b = jnp.where(at, jnp.where(real, c * dcp + rank, -1), out_b)
            pop = (cols[0] == c) & (active & real)
            vals = tuple(
                jnp.where(pop, vals[i + 1] if i + 1 < depth else neg, vals[i])
                for i in range(depth)
            )
            cols = tuple(
                jnp.where(pop, cols[i + 1] if i + 1 < depth else _NO_COLUMN, cols[i])
                for i in range(depth)
            )
            pops = pops + pop.astype(jnp.int32)
            ran_out = jnp.max(
                jnp.where(pop & full & (pops == depth), 1, 0), axis=0, keepdims=True
            )
            ts = jnp.where(active, m, ts)
            tc = jnp.where(active, c, tc)
            cnt = cnt + active.astype(jnp.int32)
            finished = active & ((~real) | (cnt >= topk))
            done = done | finished
            active = active & (ran_out == 0) & (~finished)
            return vals, cols, full, pops, out_s, out_b, cnt, active, done, ts, tc

        carries = []
        for (vals, cols), blk in items:
            done = pos_state_ref[blk, 1, 1:2] > 0
            carries.append(
                (
                    vals,
                    cols,
                    vals[depth - 1] > _NEG_INF,
                    jnp.zeros((_SLOTS, _SLOT_ROWS), jnp.int32),
                    state_ref[blk, 0],
                    pos_state_ref[blk, 0],
                    pos_state_ref[blk, 1, 0:1],
                    ~done,
                    done,
                    state_ref[blk, 1, 0:1],
                    pos_state_ref[blk, 1, 2:3],
                )
            )
        # Unrolled: Mosaic does not carry the [1, rows] lane state through
        # a loop (layouts differ in and out).
        for _ in range(topk):
            carries = [step(carry) for carry in carries]
        for carry, (_, blk) in zip(carries, items):
            _, _, _, _, out_s, out_b, cnt, _, done, ts, tc = carry
            state_ref[blk, 0] = out_s
            pos_state_ref[blk, 0] = out_b
            state_ref[blk, 1, 0:1] = ts
            pos_state_ref[blk, 1, 0:1] = cnt
            pos_state_ref[blk, 1, 1:2] = done.astype(jnp.int32)
            pos_state_ref[blk, 1, 2:3] = tc
            flag_ref[blk] = jnp.min(done.astype(jnp.int32))

    def first_pass(b, par):
        num_chunks = chunks_ref[b]
        nv = pos_ref[:, pl.ds(_block_row(b), _SLOT_ROWS)] // block_size + 1

        def first(j, lists):
            copy(b, j).wait()
            block = raw_ref[j].T
            for h in range(groups):
                base = j * _SLOT_CHUNK + h * _SLOTS
                s = block[h * _SLOTS : (h + 1) * _SLOTS]
                col = iota + base
                blocks = col * dcp + rank
                visible = blocks < nv
                s = jnp.where(visible, s, _NEG_INF)
                s = jnp.where(
                    visible & (blocks >= nv - local_blocks),
                    msa_select._FORCED_LOCAL_SCORE,
                    s,
                )
                s = jnp.where(
                    visible & (blocks < init_blocks), msa_select._FORCED_INIT_SCORE, s
                )
                s_ref[par, pl.ds(pl.multiple_of(base, _SLOTS), _SLOTS), :] = s
                lists = insert(lists, s, col)
            return lists

        state_ref[b, 0] = jnp.full((topk, _SLOT_ROWS), _NEG_INF, jnp.float32)
        state_ref[b, 1] = jnp.full((topk, _SLOT_ROWS), _NEG_INF, jnp.float32)
        pos_state_ref[b, 0] = jnp.full((topk, _SLOT_ROWS), -1, jnp.int32)
        pos_state_ref[b, 1] = jnp.zeros((topk, _SLOT_ROWS), jnp.int32)
        lists = jax.lax.fori_loop(0, num_chunks, first, empty)
        # The raw chunks are all read: copy the next block's meanwhile.
        if isinstance(b, int) and b + 1 < static_blocks:
            start(b + 1)
        elif live:
            pl.when(b + 1 < num_live)(functools.partial(start, b + 1))
        return lists

    def finish(b, par):
        num_chunks = chunks_ref[b]

        def again(p, carry):
            @pl.when(flag_ref[b] == 0)
            def _():
                ts = state_ref[b, 1, 0:1]
                tc = pos_state_ref[b, 1, 2:3]

                def rescan(j, lists):
                    for h in range(groups):
                        base = pl.multiple_of(j * _SLOT_CHUNK + h * _SLOTS, _SLOTS)
                        s = s_ref[par, pl.ds(base, _SLOTS), :]
                        col = iota + base
                        later = (s < ts) | ((s == ts) & (col > tc))
                        lists = insert(lists, jnp.where(later, s, _NEG_INF), col)
                    return lists

                emit([(jax.lax.fori_loop(0, num_chunks, rescan, empty), b)])

            return carry

        jax.lax.fori_loop(1, max_passes, again, 0)
        rows = _SLOT_ROWS if live else min(_SLOT_ROWS, num_rows - b * _SLOT_ROWS)
        picks = jnp.concatenate(
            [
                state_ref[b, 0],
                pos_state_ref[b, 0].astype(jnp.float32),
                jnp.zeros((_SLOT_ROWS - 2 * topk, _SLOT_ROWS), jnp.float32),
            ],
            axis=0,
        ).T
        out_ref[pl.ds(_block_row(b), rows), :] = picks[:rows, : 2 * topk]

    def run_group(b0, n):
        """Blocks ``b0 .. b0 + n - 1`` (`n` static), picking together."""
        blocks = [(b0 + i, i) for i in range(n)]
        emit([(first_pass(b, par), b) for b, par in blocks])
        for b, par in blocks:
            finish(b, par)

    start(0)
    for b0 in range(0, static_blocks, pair):
        run_group(b0, min(pair, static_blocks - b0))
    if live:
        # Blocks past the static ones: one body per group size, not one per
        # block, as the trip count is traced (straight-line groups overlap one
        # another's DMA waits and tails; looped ones do not).
        def group(g, carry):
            b0 = static_blocks + g * pair
            for n in range(1, pair + 1):
                full = b0 + n <= num_live
                fits = full if n == pair else full & (b0 + n + 1 > num_live)
                pl.when(fits)(functools.partial(run_group, b0, n))
            return carry

        tail = jnp.maximum(num_live - static_blocks, 0)
        jax.lax.fori_loop(0, -(-tail // pair), group, 0)


# `_stream_candidates_kernel`: a row's columns stream through the 8 sublanes
# of a vreg (column c through sublane c % 8).
_STREAMS = 8
# dcp_stream_candidates: `decode_candidates_packed` picks by
# `_stream_candidates_kernel` (else by `_slot_candidates_kernel`).
_STREAM_CANDIDATES_SLOT = "dcp_stream_candidates"
# Row blocks `_stream_candidates_kernel` picks together, in steps that pick
# at least `_STREAM_GROUP_MIN_BLOCKS` blocks (kernel bench, us a call, 1 -> 2
# blocks together: 512 rows 3.41 -> 3.23, 1024 rows 6.41 -> 6.02, 1664 rows
# 7.47 -> 6.84; 64 rows 0.91 -> 1.37 and 320 rows 1.91 -> 2.26).
_STREAM_GROUP = 2
_STREAM_GROUP_MIN_BLOCKS = 4


def _regroup_rows(y_ref, rows: jax.Array, g: int, width: int) -> jax.Array:
    """``rows [n, 128]`` (each row's `width` values, then zeros) as ``[n / g,
    g * width]``, g consecutive rows per output row (``g * width == 128``):
    each output lane group takes every g-th row of the ``y_ref [n, 128]``
    scratch, rolled into place."""
    n = rows.shape[0] // g
    y_ref[...] = rows
    group = jax.lax.broadcasted_iota(jnp.int32, (n, 128), 1) // width
    acc = y_ref[pl.ds(0, n, stride=g), :]
    for h in range(1, g):
        v = pltpu.roll(y_ref[pl.ds(h, n, stride=g), :], width * h, 1)
        acc = jnp.where(group == h, v, acc)
    return acc


def _beats(av, ac, bv, bc):
    """Pick order: score descending, ties to the lower column."""
    return (av > bv) | ((av == bv) & (ac < bc))


# A stream's columns of one 128-column chunk.
_CHUNK_STREAM = _SLOT_CHUNK // _STREAMS


def _sort_bitonic(v: list, c: list) -> None:
    """A bitonic list of vregs ``v`` / ``c`` (a power-of-2 count) sorted in
    place by `_beats`, best first."""
    dist = len(v) // 2
    while dist:
        for i in range(len(v)):
            if i & dist:
                continue
            k = i + dist
            win = _beats(v[i], c[i], v[k], c[k])
            v[i], v[k] = jnp.where(win, v[i], v[k]), jnp.where(win, v[k], v[i])
            c[i], c[k] = jnp.where(win, c[i], c[k]), jnp.where(win, c[k], c[i])
        dist //= 2


def _network_sort(vals: list, cols: list) -> tuple[list, list]:
    """A power-of-2 count of score vregs and their columns, sorted
    elementwise by `_beats` (best first)."""
    v, c = list(vals), list(cols)
    for i, k in _sorting_network(len(v)):
        win = _beats(v[i], c[i], v[k], c[k])
        v[i], v[k] = jnp.where(win, v[i], v[k]), jnp.where(win, v[k], v[i])
        c[i], c[k] = jnp.where(win, c[i], c[k]), jnp.where(win, c[k], c[i])
    return v, c


def _stream_top_of_both(vals, cols, ov, oc) -> tuple[list, list]:
    """The top ``len(vals)`` of two sorted lists, sorted: level i against the
    other list's last-but-i level (a bitonic list), then its sort."""
    topk = len(vals)
    v, c = [], []
    for i in range(topk):
        j = topk - 1 - i
        win = _beats(vals[i], cols[i], ov[j], oc[j])
        v.append(jnp.where(win, vals[i], ov[j]))
        c.append(jnp.where(win, cols[i], oc[j]))
    _sort_bitonic(v, c)
    return v, c


def _stream_row_picks(vals, cols, *, rank, dcp) -> jax.Array:
    """A block's 8 sublane lists (``topk`` levels of ``[8, rows]``, each
    sorted by `_beats`) merged across sublanes -> ``[rows, rows]`` f32: each
    row's picks then their block ids (-1 for a -inf pick), zeros after.

    Each pick is the best of the 8 lists' heads (a butterfly over sublanes),
    whose list then moves up a level: ~60 vector ops a pick, one chain that
    overlaps a caller's other work, where three bitonic merge rounds against
    the lists 4, 2 and 1 sublanes on took 144 compare-exchanges with all 64
    list vregs live. Columns are unique in a row (sublane s only holds
    columns s mod 8; an empty slot's `_NO_COLUMN` only behind -inf picks,
    which write id -1): the same picks."""
    topk = len(vals)
    vals, cols = list(vals), list(cols)
    picked, col = [], []
    for _ in range(topk):
        bv, bc = vals[0], cols[0]
        for d in (4, 2, 1):
            ov, oc = pltpu.roll(bv, d, 0), pltpu.roll(bc, d, 0)
            win = _beats(bv, bc, ov, oc)
            bv, bc = jnp.where(win, bv, ov), jnp.where(win, bc, oc)
        picked.append(bv[:1])
        col.append(bc[:1])
        took = (cols[0] == bc) & (vals[0] == bv)
        for i in range(topk - 1):
            vals[i] = jnp.where(took, vals[i + 1], vals[i])
            cols[i] = jnp.where(took, cols[i + 1], cols[i])
        vals[-1] = jnp.where(took, _NEG_INF, vals[-1])
        cols[-1] = jnp.where(took, _NO_COLUMN, cols[-1])
    picked = jnp.concatenate(picked, axis=0)  # [topk, rows]
    col = jnp.concatenate(col, axis=0)
    ids = jnp.where(picked > _NEG_INF, col * dcp + rank, -1)
    return jnp.concatenate(
        [
            picked,
            ids.astype(jnp.float32),
            jnp.zeros((_SLOT_ROWS - 2 * topk, _SLOT_ROWS), jnp.float32),
        ],
        axis=0,
    ).T


def _stream_masked(s, col, nv, *, rank, dcp, init_blocks, local_blocks):
    """Scores `s` of columns `col` for rows that see `nv` blocks: invisible
    blocks -inf, the forced local and initial blocks their forced scores."""
    blocks = col * dcp + rank
    visible = blocks < nv
    s = jnp.where(visible, s, _NEG_INF)
    s = jnp.where(
        visible & (blocks >= nv - local_blocks), msa_select._FORCED_LOCAL_SCORE, s
    )
    return jnp.where(visible & (blocks < init_blocks), msa_select._FORCED_INIT_SCORE, s)


def _stream_chunk_lists(scores_t, first_col, nv, masked) -> tuple[list, list]:
    """A chunk's ``[columns, rows]`` scores (column ``first_col + c`` in row
    ``c``) as `_STREAMS`-column score vregs and their columns, masked, in
    column order."""
    sub = jax.lax.broadcasted_iota(jnp.int32, (_STREAMS, _SLOT_ROWS), 0)
    vals, cols = [], []
    for g in range(scores_t.shape[0] // _STREAMS):
        col = sub + (first_col + g * _STREAMS)
        vals.append(masked(scores_t[g * _STREAMS : (g + 1) * _STREAMS], col, nv))
        cols.append(col)
    return vals, cols


def _store_token_rows(out_ref, rows_ref, picks, b, token_rows, topk):
    """Block `b`'s ``[rows, rows]`` picks as its ``rows / token_rows`` output
    rows (token_rows consecutive rows per output row)."""
    out_rows = _SLOT_ROWS // token_rows
    row0 = b * out_rows
    if not isinstance(b, int):
        row0 = pl.multiple_of(row0, out_rows)
    out_ref[pl.ds(row0, out_rows), :] = _regroup_rows(
        rows_ref, picks, token_rows, 2 * topk
    )


def _stream_candidates_kernel(
    rank_ref,
    live_ref,
    pos_ref,
    scores_hbm,
    out_ref,
    raw_ref,
    sem,
    chunks_ref,
    *rows_ref,
    num_rows,
    block_size,
    topk,
    init_blocks,
    local_blocks,
    dcp,
    live,
    group,
    token_rows,
):
    """`_slot_candidates_kernel`'s picks in one pass, with no dependent
    reductions: each block of `_SLOT_ROWS` rows (lanes) copies and masks the
    128-column chunks its rows see, as there; column ``c`` then streams
    through sublane ``c % 8``, which keeps its stream's `topk` best scores as
    a sorted list, one vreg per level. A chunk's `_CHUNK_STREAM` columns of a
    stream are sorted by a sorting network and merged into the list (a
    top-`topk` of two sorted lists, then a sort of that bitonic list); with
    `topk` above `_CHUNK_STREAM` they are inserted one at a time instead
    (columns arrive in increasing order, so a strictly greater score goes
    first). A last chunk whose second half no row of the group sees sorts
    its first half alone. The 8 lists of a row merge in 3 such rounds
    across sublanes, each against the lists `d` sublanes on. Every step
    orders by `_beats` (score descending, ties to the lower column): the
    same picks bit for bit.

    `group` blocks pick together (their insertion chains interleave), each
    with its own raw chunks (``raw_ref [group, chunks, rows, columns]``).
    With `live`, only the blocks below ``live_ref[0]`` (a traced count) run;
    the other rows of ``out_ref`` are left unset.

    ``out_ref [rows, 2 * topk]``: `pack_candidates` of the picks; with
    `token_rows` G > 1, ``[rows / G, G * 2 * topk]``, the row-major reshape
    of that (G consecutive rows per output row), regrouped through the
    ``rows_ref [rows per block, 128]`` scratch."""
    rank = rank_ref[0]
    num_cols = scores_hbm.shape[1]
    max_chunks = num_cols // _SLOT_CHUNK
    num_blocks = -(-num_rows // _SLOT_ROWS)
    num_live = live_ref[0] if live else num_blocks

    num_groups = -(-num_blocks // group)
    live_groups = -(-num_live // group) if live else num_groups

    def blk(gi, slot):
        """Block `slot` of group `gi` (the last block again past the end)."""
        b = gi * group + slot
        if isinstance(b, int):
            return min(b, num_blocks - 1)
        return jnp.minimum(b, num_blocks - 1)

    # Every group's count of half chunks (its blocks' most), straight-line:
    # the lane maxima overlap (one at a time, each waits out the reduction's
    # latency). An odd count ends in a chunk whose second half no row sees.
    half_chunk = _SLOT_CHUNK // 2
    for gi in range(num_groups):
        count = 0
        for slot in range(group):
            b = blk(gi, slot)
            nv = pos_ref[:, pl.ds(b * _SLOT_ROWS, _SLOT_ROWS)] // block_size + 1
            cols = jnp.maximum(nv - rank + dcp - 1, 0) // dcp
            halves = jnp.minimum(-(-cols // half_chunk), 2 * max_chunks)
            count = jnp.maximum(count, halves)
        chunks_ref[gi] = jnp.max(count)

    def copy(b, slot, j):
        # Live blocks are whole (`decode_candidates_packed`).
        rows = _SLOT_ROWS if live else min(_SLOT_ROWS, num_rows - b * _SLOT_ROWS)
        base = pl.multiple_of(j * _SLOT_CHUNK, _SLOT_CHUNK)
        return pltpu.make_async_copy(
            scores_hbm.at[pl.ds(_block_row(b), rows), pl.ds(base, _SLOT_CHUNK)],
            raw_ref.at[slot, j, pl.ds(0, rows)],
            sem.at[slot, j],
        )

    def start(gi):
        def body(j, carry):
            for slot in range(group):
                copy(blk(gi, slot), slot, j).start()
            return carry

        jax.lax.fori_loop(0, (chunks_ref[gi] + 1) // 2, body, 0)

    def insert(lists, x, xc):
        # x's column follows every listed one of its stream: x goes before the
        # entries it strictly beats, which shift down a level.
        vals, cols = lists
        gt = [x > v for v in vals]
        new_vals, new_cols = [], []
        for level in range(topk):
            v = jnp.where(gt[level], x, vals[level])
            c = jnp.where(gt[level], xc, cols[level])
            if level:
                v = jnp.where(gt[level - 1], vals[level - 1], v)
                c = jnp.where(gt[level - 1], cols[level - 1], c)
            new_vals.append(v)
            new_cols.append(c)
        return new_vals, new_cols

    top_of_both = _stream_top_of_both
    empty = (
        [jnp.full((_STREAMS, _SLOT_ROWS), _NEG_INF, jnp.float32)] * topk,
        [jnp.full((_STREAMS, _SLOT_ROWS), _NO_COLUMN, jnp.int32)] * topk,
    )
    masked = functools.partial(
        _stream_masked,
        rank=rank,
        dcp=dcp,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )

    def run_group(gi, carry):
        blocks = [blk(gi, slot) for slot in range(group)]
        nvs = [
            pos_ref[:, pl.ds(_block_row(b), _SLOT_ROWS)] // block_size + 1
            for b in blocks
        ]

        def chunk_columns(j, width=_SLOT_CHUNK):
            """Each block's chunk ``j``, its first `width` columns: ``width /
            _STREAMS`` masked score vregs and their columns, in column order."""
            out = []
            for slot, b in enumerate(blocks):
                copy(b, slot, j).wait()
                scores = raw_ref[slot, j, :, :width].T  # [columns, rows]
                out.append(
                    _stream_chunk_lists(scores, j * _SLOT_CHUNK, nvs[slot], masked)
                )
            return out

        def chunk(j, lists):
            lists = list(lists)
            columns = chunk_columns(j)
            for g in range(_CHUNK_STREAM):  # the blocks' chains interleave
                for slot, (vals, cols) in enumerate(columns):
                    lists[slot] = insert(lists[slot], vals[g], cols[g])
            return tuple(lists)

        def sorted_chunk(j, width=_SLOT_CHUNK):
            # Masked columns sort in as (-inf, column) where an inserted
            # list keeps (-inf, _NO_COLUMN): the same picks, as every -inf
            # pick's id is written -1 below.
            out = []
            for vals, cols in chunk_columns(j, width):
                vals, cols = _network_sort(vals, cols)
                pad = topk - len(vals)  # a half chunk's lists, `topk` long
                vals = vals + [jnp.full_like(vals[0], _NEG_INF)] * pad
                cols = cols + [jnp.full_like(cols[0], _NO_COLUMN)] * pad
                out.append((vals[:topk], cols[:topk]))
            return out

        def first_chunk(j, lists):
            return tuple(sorted_chunk(j))

        def next_chunk(j, lists, width=_SLOT_CHUNK):
            return tuple(
                top_of_both(vals, cols, ov, oc)
                for (vals, cols), (ov, oc) in zip(lists, sorted_chunk(j, width))
            )

        num_halves = chunks_ref[gi]
        num_chunks = (num_halves + 1) // 2
        if topk <= _CHUNK_STREAM:
            # Whole chunks, then a last chunk whose second half no row sees
            # sorts its first half only. A group whose rows see no column
            # keeps the empty lists.
            whole = num_halves // 2
            lists = jax.lax.fori_loop(
                0, jnp.minimum(whole, 1), first_chunk, (empty,) * group
            )
            lists = jax.lax.fori_loop(1, whole, next_chunk, lists)
            lists = jax.lax.fori_loop(
                whole,
                num_chunks,
                functools.partial(next_chunk, width=_SLOT_CHUNK // 2),
                lists,
            )
        else:
            lists = jax.lax.fori_loop(0, num_chunks, chunk, (empty,) * group)
        # The raw chunks are all read: copy the next group's meanwhile.
        if live:
            pl.when(gi + 1 < live_groups)(functools.partial(start, gi + 1))
        elif gi + 1 < num_groups:
            start(gi + 1)
        for b, (vals, cols) in zip(blocks, lists):
            picks = _stream_row_picks(vals, cols, rank=rank, dcp=dcp)
            if token_rows > 1:
                _store_token_rows(out_ref, rows_ref[0], picks, b, token_rows, topk)
                continue
            rows = _SLOT_ROWS if live else min(_SLOT_ROWS, num_rows - b * _SLOT_ROWS)
            out_ref[pl.ds(_block_row(b), rows), :] = picks[:rows, : 2 * topk]
        return carry

    start(0)
    if live:
        jax.lax.fori_loop(0, live_groups, run_group, 0)
    else:  # static groups: the last block may be partial
        for gi in range(num_groups):
            run_group(gi, 0)


def _flat_block_picks(
    scores_ref,
    pos_ref,
    out_ref,
    rows_ref,
    rank,
    b,
    chunks,
    *,
    block_size,
    topk,
    init_blocks,
    local_blocks,
    dcp,
    token_rows,
):
    """`_stream_candidates_kernel`'s picks of score rows ``[b * 128, (b + 1)
    * 128)`` (``topk == _CHUNK_STREAM``), read from ``scores_ref [rows, P]``
    in VMEM over its first `chunks` 128-column chunks (an int: straight-line
    code; traced: a loop), and stored as that kernel stores them with
    `token_rows` (`msa_indexer._kernel_v3_flat_picks`). Columns past the
    rows' visible blocks are masked: any count of chunks holding them gives
    the same picks."""
    row0 = pl.multiple_of(b * _SLOT_ROWS, _SLOT_ROWS)
    nv = pos_ref[:, pl.ds(row0, _SLOT_ROWS)] // block_size + 1
    masked = functools.partial(
        _stream_masked,
        rank=rank,
        dcp=dcp,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )

    def sorted_chunk(j):
        first = j * _SLOT_CHUNK
        if not isinstance(j, int):
            first = pl.multiple_of(first, _SLOT_CHUNK)
        scores = scores_ref[pl.ds(row0, _SLOT_ROWS), pl.ds(first, _SLOT_CHUNK)].T
        return _network_sort(*_stream_chunk_lists(scores, first, nv, masked))

    lists = sorted_chunk(0)
    if isinstance(chunks, int):
        for j in range(1, chunks):
            lists = _stream_top_of_both(*lists, *sorted_chunk(j))
    else:
        lists = jax.lax.fori_loop(
            1, chunks, lambda j, top: _stream_top_of_both(*top, *sorted_chunk(j)), lists
        )
    picks = _stream_row_picks(*lists, rank=rank, dcp=dcp)
    _store_token_rows(out_ref, rows_ref, picks, b, token_rows, topk)


def stream_candidates_supported(topk: int) -> bool:
    """Pick counts `_stream_candidates_kernel` merges (bitonic: a power of 2)."""
    return topk >= 1 and topk & (topk - 1) == 0


def slot_candidates_supported(num_cols: int, topk: int, depth: int) -> bool:
    """Shapes `decode_candidates_packed` takes."""
    return depth > 0 and num_cols % _SLOT_CHUNK == 0 and 0 < 2 * topk <= _SLOT_ROWS


@functools.partial(
    jax.jit,
    static_argnames=(
        "block_size",
        "topk",
        "init_blocks",
        "local_blocks",
        "dcp",
        "depth",
        "pair",
        "static_rows",
        "interpret",
        "stream",
        "step_rows",
        "token_rows",
    ),
)
def decode_candidates_packed(
    scores: jax.Array,
    pos: jax.Array,
    *,
    block_size: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    rank: int | jax.Array,
    dcp: int,
    depth: int,
    pair: int = 2,
    live_rows: jax.Array | None = None,
    static_rows: int = 0,
    interpret: bool = False,
    stream: bool | None = None,
    step_rows: int = 0,
    token_rows: int = 1,
) -> jax.Array:
    """``pack_candidates(*local_candidates(scores, pos, ...))`` (``[T, 2 *
    topk]`` f32, bit for bit) for token-major ``scores [T, 1, P]`` of a
    decode step (`slot_candidates_supported`), by `_stream_candidates_kernel`
    (`stream`, default dcp_stream_candidates, for a power-of-2 `topk`), else
    by `_slot_candidates_kernel` with slot lists `depth` deep
    (dcp_candidates_slots) and `pair` blocks picking together.

    With `live_rows` (a traced count; ``T`` a multiple of `_SLOT_ROWS`),
    only the row blocks holding rows ``[0, live_rows)`` are picked; the
    other rows' results are unset. The slot kernel also picks the blocks
    holding rows ``[0, static_rows)`` whatever `live_rows` is, as
    straight-line code (the rows a step usually has). `step_rows`: the rows
    a step picks when the scores are padded past them (0: all), which set
    how many blocks the stream kernel picks together.

    `token_rows` G > 1 (stream kernel, ``G * 2 * topk == 128``, ``T`` a
    multiple of `_SLOT_ROWS`): ``[T / G, G * 2 * topk]``, the row-major
    reshape of the picks, regrouped in the kernel (G index heads' rows of a
    token as one candidate row) instead of by an XLA relayout."""
    num_rows, num_heads, num_cols = scores.shape
    if num_heads != 1:
        raise NotImplementedError(
            f"MSA block selection expects one index head per rank, got {num_heads}."
        )
    num_blocks = -(-num_rows // _SLOT_ROWS)
    pair = max(1, min(pair, num_blocks))
    live = live_rows is not None
    if live and num_rows % _SLOT_ROWS:
        raise ValueError(
            f"live_rows needs whole {_SLOT_ROWS}-row blocks, got {num_rows} rows"
        )
    live_blocks = jnp.clip(
        -(-jnp.asarray(0 if live_rows is None else live_rows, jnp.int32) // _SLOT_ROWS),
        1,
        num_blocks,
    ).reshape(1)
    # Lanes past the rows see no block: every pick (-inf, -1), never stored.
    p = jnp.pad(
        pos, (0, num_blocks * _SLOT_ROWS - num_rows), constant_values=-block_size
    )[None]
    max_chunks = num_cols // _SLOT_CHUNK
    if stream is None:
        stream = bool(model_plan.value(_STREAM_CANDIDATES_SLOT))
    common = dict(
        num_rows=num_rows,
        block_size=block_size,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        dcp=dcp,
        live=live,
    )
    width = 2 * topk
    streams = stream and stream_candidates_supported(topk)
    if token_rows > 1 and (
        not streams or token_rows * width != _SLOT_ROWS or num_rows % _SLOT_ROWS
    ):
        raise ValueError(
            f"token_rows={token_rows} needs the stream kernel, {token_rows} * "
            f"{width} == {_SLOT_ROWS} values per row and whole {_SLOT_ROWS}-row "
            f"blocks, got {num_rows} rows"
        )
    if streams:
        # Blocks the step picks (a padded decode tile has more).
        rows = step_rows or num_rows
        group = _STREAM_GROUP if rows >= _STREAM_GROUP_MIN_BLOCKS * _SLOT_ROWS else 1
        kernel = functools.partial(
            _stream_candidates_kernel, group=group, token_rows=token_rows, **common
        )
        scratch = [
            pltpu.VMEM((group, max_chunks, _SLOT_ROWS, _SLOT_CHUNK), jnp.float32),
            pltpu.SemaphoreType.DMA((group, max_chunks)),
            pltpu.SMEM((-(-num_blocks // group),), jnp.int32),
        ]
        if token_rows > 1:
            scratch.append(pltpu.VMEM((_SLOT_ROWS, _SLOT_ROWS), jnp.float32))
    else:
        kernel = functools.partial(
            _slot_candidates_kernel,
            depth=depth,
            pair=pair,
            static_blocks=max(1, min(-(-static_rows // _SLOT_ROWS), num_blocks)),
            **common,
        )
        scratch = [
            pltpu.VMEM((max_chunks, _SLOT_ROWS, _SLOT_CHUNK), jnp.float32),
            pltpu.VMEM((pair, num_cols, _SLOT_ROWS), jnp.float32),
            pltpu.VMEM((num_blocks, 2, topk, _SLOT_ROWS), jnp.float32),
            pltpu.VMEM((num_blocks, 2, topk, _SLOT_ROWS), jnp.int32),
            pltpu.SemaphoreType.DMA((max_chunks,)),
            pltpu.SMEM((num_blocks,), jnp.int32),
            pltpu.SMEM((num_blocks,), jnp.int32),
        ]
    return tight_vmem.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct(
            (num_rows // token_rows, token_rows * width), jnp.float32
        ),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=msa_select._VMEM_LIMIT_BYTES
        ),
        interpret=interpret,
        cost_estimate=cost_hint.estimate("cands", num_rows),
        name="minimax_m3_msa_dcp_candidates",
    )(rank_array(rank), live_blocks, p, scores.reshape(num_rows, num_cols))


def pack_candidates(scores: jax.Array, blocks: jax.Array) -> jax.Array:
    """``[T, 2 * topk]`` f32: scores, then the block ids as f32 values, so one
    all-gather moves both.

    The ids travel as values (exact below 2**24; a block id is below
    max_model_len / block_size), not bitcast: a bitcast id is a subnormal
    f32 (and -1 a NaN), which a TPU collective may flush to zero or
    canonicalize, and every id would decode as block 0.
    """
    return jnp.concatenate([scores, blocks.astype(jnp.float32)], axis=-1)


def _pack_rows_t_kernel(s_ref, b_ref, o_ref, y_ref):
    """``[topk, rows]`` scores and blocks -> `pack_candidates` rows, ``G =
    128 // (2 * topk)`` consecutive rows per output row: one transpose
    through the ``[rows, 128]`` scratch (the rows' 2 * topk values, then
    zeros), then each output lane group takes every G-th scratch row."""
    topk, rows = s_ref.shape
    width = 2 * topk
    packed = jnp.concatenate(
        [
            s_ref[...],
            b_ref[...].astype(jnp.float32),
            jnp.zeros((128 - width, rows), jnp.float32),
        ],
        axis=0,
    ).T
    o_ref[...] = _regroup_rows(y_ref, packed, 128 // width, width)


# Rows per block of `pack_candidates_t` (anvil tpu7x, the 8K-token large
# class, 67584 rows: 1024 / 2048 / 4096 rows 39.6 / 26.7 / 23.5 us, against
# 44.9 us for XLA's transpose, concatenate and regroup).
_PACK_T_ROWS = (4096, 2048, 1024)


def _pack_t_rows(num_rows: int) -> int | None:
    return next((r for r in _PACK_T_ROWS if num_rows % r == 0), None)


def pack_candidates_t(
    scores_t: jax.Array,
    blocks_t: jax.Array,
    live_rows: jax.Array,
    *,
    tail_rows: int = 0,
    interpret: bool = False,
) -> jax.Array | None:
    """`pack_candidates` of ``[topk, R]`` picks (`local_candidates`'
    `transposed_out`), ``G = 128 // (2 * topk)`` consecutive rows per row:
    ``[R / G + tail_rows, 128]``, the bits of ``pack_candidates(s.T,
    b.T).reshape(-1, 128)`` in its first ``R / G`` rows. Only the row blocks
    holding rows ``[0, live_rows)`` are written (the `tail_rows` are for
    the caller to fill in place). None where a row block does not tile
    ``R``."""
    topk, num_rows = scores_t.shape
    width = 2 * topk
    if 128 % width:
        return None
    g = 128 // width
    rows = _pack_t_rows(num_rows)
    if rows is None:
        return None
    blocks = num_rows // rows
    return pl.pallas_call(
        _pack_rows_t_kernel,
        grid=(jnp.clip(-(-live_rows // rows), 1, blocks),),
        in_specs=[
            pl.BlockSpec((topk, rows), lambda i: (0, i)),
            pl.BlockSpec((topk, rows), lambda i: (0, i)),
        ],
        out_specs=pl.BlockSpec((rows // g, 128), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_rows // g + tail_rows, 128), jnp.float32),
        scratch_shapes=[pltpu.VMEM((rows, 128), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_pack_rows_t",
    )(scores_t, blocks_t)


def _copy_rows(op, src, src0, dst, dst0, sem, n, max_rows):
    """`op` on the copies of rows ``[src0, src0 + n)`` of `src` to rows
    ``dst0...`` of `dst` (``0 <= n <= max_rows``, traced): one copy per set
    bit of `n`, so every copy has a static size."""
    off = 0
    for bit in reversed(range(max_rows.bit_length())):
        size = 1 << bit
        copy = pltpu.make_async_copy(
            src.at[pl.ds(src0 + off, size)], dst.at[pl.ds(dst0 + off, size)], sem
        )
        pl.when(n & size != 0)(functools.partial(op, copy))
        off = off + (n & size)


def _row_runs_kernel(src_ref, len_ref, dst_ref, x_ref, o_ref, sem):
    max_rows = min(x_ref.shape[0], o_ref.shape[0])

    def each_run(op):
        def run(r, carry):
            n = len_ref[r]

            @pl.when(n > 0)
            def _():
                _copy_rows(
                    op, x_ref, src_ref[r], o_ref, dst_ref[r], sem.at[0], n, max_rows
                )

            return carry

        jax.lax.fori_loop(0, src_ref.shape[0], run, 0)

    each_run(lambda c: c.start())
    each_run(lambda c: c.wait())


def gather_row_runs(
    x: jax.Array,
    runs: tuple[jax.Array, jax.Array, jax.Array],
    num_rows: int,
    *,
    interpret: bool = False,
) -> jax.Array:
    """``[num_rows, W]`` rows of ``x [N, W]`` put by runs: ``runs = (src,
    lengths, dst)`` (int32 ``[R]``) copy rows ``[src[r], src[r] +
    lengths[r])`` of ``x`` to rows ``dst[r]...``; rows no run writes are
    unset. A gather of rows that come in a few runs (a step's requests),
    as DMAs of whole runs: XLA runs a row gather of thousands of rows as a
    SparseCore offload whose result the TensorCore waits for (f32 [8192,
    128]: ~6 us, anvil tpu7x)."""
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    anywhere = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        _row_runs_kernel,
        in_specs=[smem, smem, smem, anywhere],
        out_specs=anywhere,
        out_shape=jax.ShapeDtypeStruct((num_rows, x.shape[1]), x.dtype),
        scratch_shapes=[pltpu.SemaphoreType.DMA((1,))],
        interpret=interpret,
        name="minimax_m3_msa_dcp_row_runs",
    )(*runs, x)


def _clamp(i, ref):
    return jnp.clip(i, 0, ref.shape[0] - 1)


class _SendKeys(NamedTuple):
    """`send_candidate_keys_t`'s static lane exchange: ``heads`` rows per
    token, ``split`` shares in runs of ``run`` tokens, keys of `key_bits`
    from picks of `key_bits_in`, `rotated` outputs."""

    heads: int
    split: int
    run: int
    key_bits: int
    key_bits_in: int
    rotated: bool


def _first_send_request(step, q, runs, num, step_tokens):
    """The first request from ``q`` that ends past send step ``step``'s first
    token."""
    _, len_ref, dst_ref = runs
    t = step * step_tokens

    def before(q):
        q = _clamp(q, dst_ref)
        return dst_ref[q] + len_ref[q] <= t

    return jax.lax.while_loop(lambda q: (q < num) & before(q), lambda q: q + 1, q)


def _send_keys_block(o_ref, source, runs, num, q0, step, spec: _SendKeys):
    """Send step ``step``'s outputs ``o_ref [heads * split, topk, 128 *
    blocks]`` (blocks of ``128 * split`` tokens) from the picks' keys of the
    requests from ``q0`` on: ``source(q, start)`` gives request ``q``'s
    ``load(sg, lane)``, keys ``8 * sg ..`` (f32 ``[8, 128]``) of the vreg
    ``lane`` lanes on from the one holding source lane ``start`` (its step's
    first token).

    A share of a block's tokens takes ``group = 128 / (heads * split)``
    lanes from each of the ``n = heads * split`` source vregs the block
    spans, so a block is an ``n x n`` exchange of lane groups: one lane
    gather per source vreg puts its group for output ``k`` at group ``(k +
    m) % n``, then output ``k`` selects group ``(k + m) % n`` of source
    ``m`` (distinct groups, no move) and, unless `rotated`, rotates by
    ``k`` groups. Every (block, 8 keys) of a request is an independent chain
    of lane moves, all in one basic block, so their latencies overlap."""
    src_ref, len_ref, dst_ref = runs
    heads, split, run = spec.heads, spec.split, spec.run
    n = heads * split
    group = 128 // n
    _, topk, lanes = o_ref.shape
    tokens = 128 * split
    blocks = lanes // 128
    span = blocks * tokens * heads  # source lanes of a step's tokens

    shape = (8, 128)
    lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    gid, slot_lane = lane // group, lane % group

    def token(j, s):
        # Block token at position s of share j's lanes (runs of `run`).
        return split * run * (s // run) + run * j + s % run

    # Source m's lane for output k's slot s, placed at group (k + m) % n.
    gather = []
    for m in range(n):
        k = (gid - m) % n
        gather.append(heads * token(k % split, slot_lane) + k // split)
    # Output k's block token at each lane (as its lanes come out).
    out_tok = [
        token(k % split, (lane - group * k) % 128 if spec.rotated else lane)
        for k in range(n)
    ]
    key_bits = spec.key_bits
    empty = candidate_keys(jnp.float32(_NO_SCORE_KEY), (1 << key_bits) - 1, key_bits)
    o_ref[...] = jnp.full(o_ref.shape, jax.lax.bitcast_convert_type(empty, jnp.int32))
    t0 = step * blocks * tokens

    def request(q):
        qc = _clamp(q, dst_ref)
        start = step * span + heads * (src_ref[qc] - dst_ref[qc])
        r = start & 127
        load = source(q, start)
        lo = dst_ref[q] - t0
        hi = lo + len_ref[q]

        def chains(aligned):
            for blk in range(blocks):
                for sg in range(topk // 8):
                    keys = []
                    for v in range(n + (not aligned)):
                        k = load(sg, 128 * (blk * n + v))
                        if spec.key_bits_in != key_bits:
                            k = list_keys(
                                *candidate_key_scores(k, spec.key_bits_in), key_bits
                            )
                        k = jax.lax.bitcast_convert_type(k, jnp.int32)
                        if not aligned:
                            k = pltpu.roll(k, (128 - r) & 127, 1)
                        keys.append(k)
                    if not aligned:
                        keys = [
                            jnp.where(lane < 128 - r, keys[m], keys[m + 1])
                            for m in range(n)
                        ]
                    src = [
                        jnp.take_along_axis(
                            keys[m], gather[m], axis=1, mode="promise_in_bounds"
                        )
                        for m in range(n)
                    ]
                    for k in range(n):
                        x = src[0]
                        for m in range(1, n):
                            x = jnp.where(gid == (k + m) % n, src[m], x)
                        if not spec.rotated:
                            x = pltpu.roll(x, (128 - group * k) % 128, 1)
                        tok = out_tok[k] + blk * tokens
                        at = (k, pl.ds(8 * sg, 8), pl.ds(128 * blk, 128))
                        o_ref[at] = jnp.where((tok >= lo) & (tok < hi), x, o_ref[at])

        pl.when(r == 0)(lambda: chains(True))
        pl.when(r != 0)(lambda: chains(False))
        return q + 1

    jax.lax.while_loop(
        lambda q: (q < num) & (dst_ref[_clamp(q, dst_ref)] < t0 + blocks * tokens),
        request,
        q0,
    )


def _send_keys_t_kernel(
    src_ref, len_ref, dst_ref, num_ref, *refs, spec: _SendKeys, axis=None
):
    """`send_candidate_keys_t` of ``o_ref.shape[2] / 128`` blocks of ``128 *
    split`` tokens per grid step (`_send_keys_block`): ``o_ref [heads *
    split, topk, 128 * blocks]``.

    A step's first request's source window (``k_buf`` slot ``step % 2``) is
    copied in during the step before; a request it does not hold (a block
    shared by requests) copies its own window into slot 2 when it comes.

    With `axis` (`send_candidate_keys_t`'s `exchange`), ``o_ref`` is slot
    ``step % 2`` of a VMEM buffer whose outputs go to the ranks
    (`_SendKeysExchange`)."""
    c = pl.program_id(0)
    steps = pl.num_programs(0)
    if axis is None:
        k_hbm, o_ref, q_ref, k_buf, sem = refs
    else:
        rank_ref, k_hbm, out_hbm, q_ref, k_buf, sem, o_buf, *exchange_sems = refs
        o_ref = o_buf.at[c % 2]
        exchange = _SendKeysExchange(
            rank_ref[0], o_buf, out_hbm, *exchange_sems, axis=axis
        )
        pl.when(c == 0)(exchange.signal)
        exchange.free(c)
    runs = (src_ref, len_ref, dst_ref)
    width = k_hbm.shape[1]
    win = k_buf.shape[-1]
    step_tokens = o_ref.shape[2] * spec.split
    span = step_tokens * spec.heads
    num = num_ref[0]

    def window(step, q):
        # Request q's source lane of the step's first token (it may fall
        # outside the picks for tokens outside the request) and the start of
        # a window copied from there.
        q = _clamp(q, dst_ref)
        start = step * span + spec.heads * (src_ref[q] - dst_ref[q])
        base = jnp.clip(start - (start & 127), 0, width - win)
        return start, pl.multiple_of(base, 128)

    def copy(slot, base):
        src = k_hbm.at[:, pl.ds(base, win)]
        return pltpu.make_async_copy(src, k_buf.at[slot], sem.at[slot])

    @pl.when(c == 0)
    def _():
        q_ref[0] = _first_send_request(0, 0, runs, num, step_tokens)
        copy(0, window(0, q_ref[0])[1]).start()

    q0 = q_ref[0]
    slot = c % 2

    @pl.when(c + 1 < steps)
    def _():
        q_ref[0] = _first_send_request(c + 1, q0, runs, num, step_tokens)
        copy(1 - slot, window(c + 1, q_ref[0])[1]).start()

    copy(slot, window(c, q0)[1]).wait()
    in_window = window(c, q0)[1]

    def source(q, start):
        r = start & 127
        base = window(c, q)[1]
        # The lanes of the step's tokens (whole vregs from the one of its
        # first token), those inside the picks, in the step's window?
        lo_lane = jnp.maximum(start - r, 0)
        hi_lane = jnp.minimum(start - r + span + 128, width)
        inside = (lo_lane >= in_window) & (hi_lane <= in_window + win)

        @pl.when(jnp.logical_not(inside))
        def _():
            cp = copy(2, base)
            cp.start()
            cp.wait()

        at_slot = jnp.where(inside, slot, 2)
        off = start - r - jnp.where(inside, in_window, base)  # window lane of token t0

        def load(sg, lane):
            at = pl.multiple_of(jnp.clip(off + lane, 0, win - 128), 128)
            return k_buf[at_slot, pl.ds(8 * sg, 8), pl.ds(at, 128)]

        return load

    _send_keys_block(o_ref, source, runs, num, q0, c, spec)
    if axis is not None:
        exchange.start(c)
        pl.when(c == steps - 1)(lambda: exchange.finish(c, steps))


class _SendKeysExchange(NamedTuple):
    """The copies of each send step's outputs ``o_buf [2, n, topk, lanes]``
    (slot ``step % 2``) into the ranks' ``out_hbm [n, topk, steps * lanes]``
    (row ``me`` of rank ``k``'s from output ``k``), as the all-to-all of the
    outputs would leave them: each step's copies run under the next steps
    and retire two steps later; the received ones are waited for after the
    last step."""

    me: jax.Array
    o_buf: jax.Array
    out_hbm: jax.Array
    local_sem: jax.Array
    send_sem: jax.Array
    recv_sem: jax.Array
    axis: str

    def _remote(self, slot, step, peer):
        lanes = self.o_buf.shape[-1]
        return pltpu.make_async_remote_copy(
            self.o_buf.at[slot, peer],
            self.out_hbm.at[self.me, :, pl.ds(step * lanes, lanes)],
            self.send_sem.at[slot],
            self.recv_sem,
            device_id={self.axis: peer},
            device_id_type=pl.DeviceIdType.MESH,
        )

    def _copies(self, slot, step):
        n, lanes = self.o_buf.shape[1], self.o_buf.shape[-1]
        local = pltpu.make_async_copy(
            self.o_buf.at[slot, self.me],
            self.out_hbm.at[self.me, :, pl.ds(step * lanes, lanes)],
            self.local_sem.at[slot],
        )
        peers = [(self.me + k) % n for k in range(1, n)]
        return local, [self._remote(slot, step, p) for p in peers]

    def _retire(self, slot, step):
        local, sends = self._copies(slot, step)
        local.wait()
        for cp in sends:
            cp.wait_send()

    def signal(self):
        """Tell every rank this one has entered the call (its output is
        live); `start` of step 0 waits for every rank's."""
        barrier = pltpu.get_barrier_semaphore()
        for d in range(self.o_buf.shape[1]):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id={self.axis: jnp.int32(d)},
                device_id_type=pl.DeviceIdType.MESH,
            )

    def free(self, step):
        """Before step ``step`` builds its outputs: slot ``step % 2`` is free
        once the copies of two steps back are out."""
        pl.when(step >= 2)(lambda: self._retire(step % 2, step - 2))

    def start(self, step):
        """After step ``step``'s outputs are built: start their copies."""
        n = self.o_buf.shape[1]
        pl.when(step == 0)(lambda: pl.semaphore_wait(pltpu.get_barrier_semaphore(), n))
        local, sends = self._copies(step % 2, step)
        local.start()
        for cp in sends:
            cp.start()

    def finish(self, step, steps):
        """After the last step ``step`` of ``steps``: retire every copy and
        wait for the received ones (all equal-sized)."""
        n = self.o_buf.shape[1]
        slot = step % 2
        pl.when(step >= 1)(lambda: self._retire(1 - slot, step - 1))
        self._retire(slot, step)
        one = self._remote(slot, step, (self.me + 1) % n)

        def wait(_, carry):
            one.wait_recv()
            return carry

        jax.lax.fori_loop(0, steps * (n - 1), wait, 0)


# Blocks of `128 * split` tokens per `send_candidate_keys_t` grid step: each
# is independent work that hides the lane moves' latency.
_SEND_KEYS_T_BLOCKS = (4, 2, 1)


def _send_keys_t_blocks(topk, width, num_tokens, heads, split, run) -> int | None:
    """`send_candidate_keys_t`'s blocks per grid step for picks' keys ``[topk,
    width]``, None where the shapes do not tile."""
    n = heads * split
    part = num_tokens // split
    if (
        topk % 8
        or width % 128
        or width < 128
        or 128 % n
        or (128 // heads) % (split * run)
        or part * split != num_tokens
        or part % 128
    ):
        return None
    return next(b for b in _SEND_KEYS_T_BLOCKS if part % (128 * b) == 0)


def send_candidate_keys_t(
    keys_t: jax.Array,
    runs: tuple[jax.Array, jax.Array, jax.Array],
    num_seqs: jax.Array,
    num_tokens: int,
    heads: int,
    split: int,
    run: int,
    key_bits: int,
    *,
    key_bits_in: int | None = None,
    rotated: bool = False,
    exchange: "tuple[str, jax.Array, int] | None" = None,
    interpret: bool = False,
) -> jax.Array | None:
    """`send_candidate_words(rows, topk, split, run=run, key_bits=key_bits)`
    of the rows that ``gather_row_runs(pack_candidates_t(scores_t,
    blocks_t), runs, num_tokens)`` would give, straight from the transposed
    picks' keys ``keys_t [topk, R]`` (`local_candidates`' `keys_out` with
    `key_bits_in` bits, default `key_bits`; ``heads`` consecutive rows per
    token): ``[heads * split, topk, num_tokens / split]`` int32 keys. The
    pack and the row copies transposed the picks to token rows only for the
    send kernel to transpose them back: here each block of tokens is a lane
    exchange between vregs. A missing pick's key may carry its block in its
    id bits (`local_candidates`' keys): it decodes, and merges, as the empty
    key does.

    ``runs = (src, lengths, dst)``: request ``q``'s tokens ``dst[q] + i``,
    ``i < lengths[q]``, are packed rows ``src[q] + i`` (`gather_row_runs`),
    in token order, the first `num_seqs` with rows. Tokens of no run get
    the empty key. None where the shapes do not tile.

    `rotated`: output ``k``'s lanes come rotated by ``k * 128 / (heads *
    split)`` (as `jnp.roll`) in every 128-lane tile, which
    `merge_candidate_words`' `rotation` undoes once the ranks' lists are
    merged: one rotate per merged vreg instead of one per sent vreg.

    `exchange` (``(axis, rank, collective_id)``, inside a ``shard_map`` over
    `axis` of ``heads * split`` ranks, ``rank`` this rank's index): returns
    what ``jax.lax.all_to_all(out, axis, 0, 0, tiled=True)`` of the output
    would, each step's outputs copied straight to their ranks by DMA under
    the next steps' lane moves (`collective_id`: the barrier semaphore's)."""
    topk, width = keys_t.shape
    n = heads * split
    part = num_tokens // split
    blocks = _send_keys_t_blocks(topk, width, num_tokens, heads, split, run)
    if blocks is None:
        return None
    src, lengths, dst = runs
    win = min(128 * (blocks * split * heads + 1), width)  # a vreg more, off a vreg
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    anywhere = pl.BlockSpec(memory_space=pl.ANY)
    spec = _SendKeys(
        heads, split, run, key_bits, key_bits if key_bits_in is None else key_bits_in,
        rotated,
    )  # fmt: skip
    kernel = functools.partial(_send_keys_t_kernel, spec=spec)
    scalars = (src, lengths, dst, jnp.reshape(num_seqs, (1,)).astype(jnp.int32))
    scratch = [
        pltpu.SMEM((1,), jnp.int32),
        pltpu.VMEM((3, topk, win), jnp.float32),
        pltpu.SemaphoreType.DMA((3,)),
    ]
    out_shape = jax.ShapeDtypeStruct((n, topk, part), jnp.int32)
    if exchange is None:
        return pl.pallas_call(
            kernel,
            grid=(part // (128 * blocks),),
            in_specs=[smem] * 4 + [anywhere],
            out_specs=pl.BlockSpec((n, topk, 128 * blocks), lambda c: (0, 0, c)),
            out_shape=out_shape,
            scratch_shapes=scratch,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
            interpret=interpret,
            name="minimax_m3_msa_dcp_send_keys_t",
        )(*scalars, keys_t)
    axis, rank, collective_id = exchange
    if jax.lax.axis_size(axis) != n:
        raise ValueError(f"{n} outputs exchanged over {jax.lax.axis_size(axis)} ranks")
    return pl.pallas_call(
        functools.partial(kernel, axis=axis),
        grid=(part // (128 * blocks),),
        in_specs=[smem] * 5 + [anywhere],
        out_specs=anywhere,
        out_shape=out_shape,
        scratch_shapes=scratch
        + [pltpu.VMEM((2, n, topk, 128 * blocks), jnp.int32)]
        + [pltpu.SemaphoreType.DMA((2,))] * 2
        + [pltpu.SemaphoreType.DMA(())],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), collective_id=collective_id
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_send_keys_exchange",
    )(*scalars, jnp.reshape(rank, (1,)).astype(jnp.int32), keys_t)


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=["keys_t", "live", "small_rows", "runs", "num_seqs", "sent"],
    meta_fields=["num_tokens", "heads", "key_bits", "interpret", "sent_bits"],
)
@dataclasses.dataclass(frozen=True)
class ClassPicks:
    """`_class_candidates`' packed candidates before the rows are put together
    (a pytree: it rides through conds as their operand): the large class's
    transposed picks as keys ``[topk, R]`` (`local_candidates`' `keys_out`,
    `key_bits` bits; ``heads`` rows per token, rows below `live` set), the
    small class's packed rows and every request's run of rows
    (`gather_row_runs`' ``(src, lengths, dst)``). The candidates exchange of
    an all-large step sends keys straight from the picks (`send_keys`);
    everything else takes the rows (`candidate_rows`), which are then built
    where they are used."""

    keys_t: jax.Array
    live: jax.Array
    small_rows: jax.Array
    runs: tuple[jax.Array, jax.Array, jax.Array]
    num_seqs: jax.Array
    num_tokens: int
    heads: int
    key_bits: int
    interpret: bool
    # The picks' keys exchange of `sent_bits` keys, sent by the picks
    # themselves (`local_candidates`' `exchange`), or None.
    sent: jax.Array | None = None
    sent_bits: int = 0

    def rows(self) -> jax.Array:
        """The packed candidates ``[T, G * 2 * topk]`` (padding tokens' rows
        unset): the large class's packed picks with the small class's rows
        after them in place, one table to take each request's run from."""
        num_small = self.small_rows.shape[0]
        table = pack_candidates_t(
            *candidate_key_scores(self.keys_t, self.key_bits),
            self.live,
            tail_rows=num_small,
            interpret=self.interpret,
        )
        num_large = table.shape[0] - num_small
        table = jax.lax.dynamic_update_slice(table, self.small_rows, (num_large, 0))
        return gather_row_runs(
            table, self.runs, self.num_tokens, interpret=self.interpret
        )

    def send_keys(
        self, split: int, run: int, key_bits: int, exchange=None
    ) -> jax.Array | None:
        """`send_candidate_keys_t` of the picks, `rotated` (valid only where no
        request is small: the small class's rows are not in the picks), with
        its `exchange`."""
        return send_candidate_keys_t(
            self.keys_t,
            self.runs,
            self.num_seqs,
            self.num_tokens,
            self.heads,
            split,
            run,
            key_bits,
            key_bits_in=self.key_bits,
            rotated=True,
            exchange=exchange,
            interpret=self.interpret,
        )


def candidate_rows(candidates: "jax.Array | ClassPicks") -> jax.Array:
    """Packed candidates ``[T, G * 2 * topk]``, built from `ClassPicks`."""
    if isinstance(candidates, ClassPicks):
        return candidates.rows()
    return candidates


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
    if model_plan.value("dcp_merge_lane_select"):
        # Same selection with the candidates on the reduced (minor) axis:
        # [rows, topk, dcp * topk] -> max over lanes. XLA lays the
        # [rows, dcp * topk, topk] form out badly at some row counts (32
        # rows: 3.5 us vs 0.4 us at 24); the values are identical.
        slot = jnp.arange(topk, dtype=jnp.int32)[None, :, None]
        return jnp.max(jnp.where(place[:, None, :] == slot, b[:, None, :], -1), axis=2)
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


def _merge_kernel_t(c_ref, o_ref, *, topk: int):
    """`_merge_kernel` with each rank's block transposed in VMEM: candidate
    slots on sublanes, tokens on lanes, so a head's ``dcp * topk``
    candidates are whole vreg rows of the ranks' blocks (no lane shuffles)
    and each pick reduces across vregs and sublanes on the VPU instead of
    across lanes on the XLU. ``c_ref [dcp, Bt, G * 2 * topk]``, ``o_ref
    [Bt, G * topk]``."""
    dcp, block_t, width = c_ref.shape
    ranks = [c_ref[r].T for r in range(dcp)]  # [width, Bt] each
    out = []
    for g in range(width // (2 * topk)):
        base = g * 2 * topk
        s = jnp.concatenate([c[base : base + topk] for c in ranks], axis=0)
        b = jnp.concatenate(
            [c[base + topk : base + 2 * topk] for c in ranks], axis=0
        ).astype(jnp.int32)
        out.append(merge_lists_t(s, b, topk))
    o_ref[...] = jnp.concatenate(out, axis=0).T


def merge_lists_t(s: jax.Array, b: jax.Array, topk: int) -> jax.Array:
    """The `topk` picks ``[topk, Bt]`` of candidate slots ``s, b [n, Bt]``
    (scores, block ids; tokens on lanes): best score, lowest block among its
    ties, then that block dropped."""
    no_block = jnp.iinfo(jnp.int32).max
    out = []
    for _ in range(topk):
        best_score = jnp.max(s, axis=0, keepdims=True)  # [1, Bt]
        best = jnp.min(jnp.where(s == best_score, b, no_block), axis=0, keepdims=True)
        out.append(jnp.where(best_score > _NEG_INF, best, -1))
        s = jnp.where(b == best, _NEG_INF, s)
    return jnp.concatenate(out, axis=0)


def _reverse_rows(x: jax.Array) -> jax.Array:
    """``x[::-1]`` along the rows (Mosaic lowers no `rev`)."""
    return jnp.concatenate([x[i : i + 1] for i in range(x.shape[0] - 1, -1, -1)])


def _merge_sorted_t(lists, topk: int) -> tuple[jax.Array, jax.Array]:
    """The first `topk` of the union of sorted candidate lists, sorted: each
    list ``(s, b)`` is ``[topk, Bt]`` scores and block ids (tokens on lanes)
    in pick order (score descending, ties to the lower block, -inf entries
    last), and the lists' real blocks distinct. A tree of bitonic merges:
    two lists' first `topk` are the better of ``A[i]`` and ``B[topk - 1 -
    i]``, a bitonic list that half-cleaners of `topk / 2` .. 1 rows sort, so
    the picks take ``log2(topk) + 1`` dependent compare-exchanges per level
    where `merge_lists_t` takes `topk` dependent max / min reductions."""
    rows = jax.lax.broadcasted_iota(jnp.int32, lists[0][0].shape, 0)

    def ahead(sa, ba, sb, bb):
        return (sa > sb) | ((sa == sb) & (ba < bb))

    def exchange(a, b):
        """(the better, the worse) of entries ``a`` and ``b``, row by row."""
        first = ahead(*a, *b)
        better = jnp.where(first, a[0], b[0]), jnp.where(first, a[1], b[1])
        return better, (jnp.where(first, b[0], a[0]), jnp.where(first, b[1], a[1]))

    def merge(a, b):
        (s, bl), _ = exchange(a, (_reverse_rows(b[0]), _reverse_rows(b[1])))
        d = topk // 2
        while d >= 8:
            # Half-cleaners over whole vregs: rows i and i + d, no rotation.
            halves = []
            for lo in range(0, topk, 2 * d):
                top, rest = slice(lo, lo + d), slice(lo + d, lo + 2 * d)
                halves += exchange((s[top], bl[top]), (s[rest], bl[rest]))
            s = jnp.concatenate([h[0] for h in halves])
            bl = jnp.concatenate([h[1] for h in halves])
            d //= 2
        while d:
            # Row i (bit d clear) keeps the better of rows i and i + d.
            low = (rows & d) == 0
            ps = jnp.where(low, pltpu.roll(s, topk - d, 0), pltpu.roll(s, d, 0))
            pb = jnp.where(low, pltpu.roll(bl, topk - d, 0), pltpu.roll(bl, d, 0))
            keep = ahead(s, bl, ps, pb) == low
            s, bl = jnp.where(keep, s, ps), jnp.where(keep, bl, pb)
            d //= 2
        return s, bl

    while len(lists) > 1:
        lists = [merge(lists[i], lists[i + 1]) for i in range(0, len(lists), 2)]
    return lists[0]


def _merge_kernel_net(c_ref, o_ref, *, topk: int):
    """`_merge_kernel_t` by `_merge_sorted_t` (each rank's list is in pick
    order: `pack_candidates`, `decode_candidates_packed`); the same picks.
    ``c_ref [dcp, Bt, G * 2 * topk]``, ``o_ref [Bt, G * topk]``."""
    dcp, block_t, width = c_ref.shape
    ranks = [c_ref[r].T for r in range(dcp)]  # [width, Bt] each
    out = []
    for g in range(width // (2 * topk)):
        base = g * 2 * topk
        lists = [
            (c[base : base + topk], c[base + topk : base + 2 * topk].astype(jnp.int32))
            for c in ranks
        ]
        s, b = _merge_sorted_t(lists, topk)
        out.append(jnp.where(s > _NEG_INF, b, -1))
    o_ref[...] = jnp.concatenate(out, axis=0).T


# Candidate words: a list's `topk` scores (their f32 bits), then its block ids
# two per int32 word (id k in the low half, id k + topk / 2 in the high half):
# 1.5 * topk words per list where `pack_candidates` sends 2 * topk. Exact for
# block ids in [-1, CANDIDATE_WORD_MAX_BLOCKS).
CANDIDATE_WORD_MAX_BLOCKS = 2**15


def candidate_words(candidates: jax.Array, topk: int) -> jax.Array:
    """`pack_candidates` lists ``[..., 2 * topk]`` -> candidate words
    ``[..., 3 * topk // 2]`` int32."""
    half = topk // 2
    scores = jax.lax.bitcast_convert_type(candidates[..., :topk], jnp.int32)
    ids = candidates[..., topk:].astype(jnp.int32)
    pairs = (ids[..., :half] & 0xFFFF) | (ids[..., half:] << 16)
    return jnp.concatenate([scores, pairs], axis=-1)


def _head_words(lists: jax.Array, g: int, topk: int) -> jax.Array:
    """Head ``g``'s `candidate_words` of lists with the tokens on lanes:
    ``[G * 2 * topk, Bt]`` f32 -> ``[3 * topk // 2, Bt]`` int32."""
    half = topk // 2
    base = g * 2 * topk
    scores = jax.lax.bitcast_convert_type(lists[base : base + topk], jnp.int32)
    ids = lists[base + topk : base + 2 * topk].astype(jnp.int32)
    pairs = (ids[:half] & 0xFFFF) | (ids[half:] << 16)
    return jnp.concatenate([scores, pairs], axis=0)


def _head_keys(lists: jax.Array, g: int, topk: int, key_bits: int) -> jax.Array:
    """Head ``g``'s `list_keys` (their bits) of lists with the tokens on
    lanes: ``[G * 2 * topk, Bt]`` f32 -> ``[topk, Bt]`` int32."""
    base = g * 2 * topk
    keys = list_keys(
        lists[base : base + topk],
        lists[base + topk : base + 2 * topk].astype(jnp.int32),
        key_bits,
    )
    return jax.lax.bitcast_convert_type(keys, jnp.int32)


def _send_head(lists, g, topk, key_bits):
    if key_bits:
        return _head_keys(lists, g, topk, key_bits)
    return _head_words(lists, g, topk)


def share_words_t(rows: jax.Array, lanes: int, topk: int, key_bits: int = 0) -> list:
    """Every head's `candidate_words` of a block of tokens' lists ``rows [Bt,
    G * 2 * topk]`` f32, tokens on ``lanes >= Bt`` lanes (the padded tokens'
    words 0): ``[3 * topk // 2, lanes]`` int32 per head (with `key_bits`,
    ``[topk, lanes]`` keys). In a kernel."""
    if rows.shape[0] < lanes:  # a share padded to whole lane tiles
        pad = jnp.zeros((lanes - rows.shape[0], rows.shape[1]), rows.dtype)
        rows = jnp.concatenate([rows, pad], axis=0)
    lists = rows.T  # [G * 2 * topk, lanes]
    return [
        _send_head(lists, g, topk, key_bits) for g in range(rows.shape[1] // (2 * topk))
    ]


def _send_words_kernel(c_ref, o_ref, *, topk: int, key_bits: int = 0):
    """`candidate_words` of a block of tokens' lists, every head, slot-major:
    ``c_ref [Bt, G * 2 * topk]`` f32 -> ``o_ref [G, 1, 3 * topk // 2, Bt]``
    (or ``Bt`` padded to whole lane tiles, the padded tokens' words 0; with
    `key_bits`, ``[G, 1, topk, Bt]`` keys)."""
    heads = share_words_t(c_ref[...], o_ref.shape[-1], topk, key_bits)
    for g in range(o_ref.shape[0]):
        o_ref[g, 0] = heads[g]


def _send_words_runs_kernel(c_ref, o_ref, *, topk: int, key_bits: int = 0):
    """`_send_words_kernel` with the block's tokens dealt to the shares in
    runs: ``c_ref [Bt / (S * run), S, run, lanes]`` -> ``o_ref [G, S, W,
    Bt / S]``, share ``j`` holding runs ``j, j + S, ...``."""
    n, split, run, lanes = c_ref.shape
    for j in range(split):
        lists = c_ref[:, j].reshape(n * run, lanes).T  # [lanes, Bt / S]
        for g in range(o_ref.shape[0]):
            o_ref[g, j] = _send_head(lists, g, topk, key_bits)


# Tokens per block of `send_candidate_words`.
_SEND_WORDS_TOKENS = (512, 256, 128)
# Run-dealt sends take bigger blocks: the kernel's cost is mostly per grid
# step (anvil tpu7x, 8192 tokens: 512 / 2048 / 4096-token blocks 9.0 / 5.0 /
# 4.5 us per call).
_SEND_WORDS_RUN_TOKENS = (4096, 2048, 1024, 512, 256, 128)


def send_run_block(num_tokens: int, split: int, run: int) -> int | None:
    """`send_candidate_words`' tokens per block of run-dealt shares, or None
    where none tiles them."""
    # A block's share of the tokens is the output block's lane dim: whole
    # 128-lane tiles, or the whole share.
    block_t = next(
        (b for b in _SEND_WORDS_RUN_TOKENS
         if num_tokens % b == 0 and b % (split * run) == 0
         and ((b // split) % 128 == 0 or b == num_tokens)),
        None,
    )  # fmt: skip
    # A run is whole (8, 128) tiles of the f32 lists: the kernel's reshape
    # of the runs into rows is then free.
    if num_tokens % split or run % 8:
        return None
    return block_t


def send_candidate_words(
    candidates: jax.Array,
    topk: int,
    split: int,
    interpret: bool = False,
    pad_lanes: bool = False,
    *,
    run: int = 0,
    key_bits: int = 0,
) -> jax.Array | None:
    """Every head's `candidate_words` of the packed lists ``[T, G * 2 * topk]``
    for an all-to-all to the heads' owners: ``[G * split, 3 * topk // 2, T /
    split]`` int32, head ``g``'s share ``j`` of the tokens at ``g * split +
    j``, tokens on lanes. Share ``j`` is the ``j``-th consecutive ``T /
    split`` tokens, or with ``run``, the runs of ``run`` tokens ``i`` with
    ``i % split == j`` (`replica_rows`' rows). One pass, where XLA
    transposed the rows and then sliced, converted and regrouped them in
    five more. `pad_lanes`: each share's tokens padded with zero words to
    whole lane tiles, so a share of any multiple of 8 tokens takes one block.
    None where no token block tiles a share.

    `key_bits` (`candidate_key_bits`, exact for every row, `CandidateKeys`):
    each list goes as its `topk` `list_keys` instead, ``[G * split, topk, T
    / split]``: 2/3 of the words."""
    num_tokens, lanes = candidates.shape
    num_heads = lanes // (2 * topk)
    part = num_tokens // split
    width = topk if key_bits else 3 * topk // 2
    if part * split != num_tokens:
        return None
    if pad_lanes and (run or key_bits):
        raise NotImplementedError(
            "send_candidate_words does not support pad_lanes with run or key_bits"
        )
    if run:
        block_t = send_run_block(num_tokens, split, run)
        if block_t is None:
            return None
        out = pl.pallas_call(
            functools.partial(_send_words_runs_kernel, topk=topk, key_bits=key_bits),
            grid=(num_tokens // block_t,),
            in_specs=[
                pl.BlockSpec(
                    (block_t // (split * run), split, run, lanes),
                    lambda i: (i, 0, 0, 0),
                )
            ],
            out_specs=pl.BlockSpec(
                (num_heads, split, width, block_t // split), lambda i: (0, 0, 0, i)
            ),
            out_shape=jax.ShapeDtypeStruct((num_heads, split, width, part), jnp.int32),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            interpret=interpret,
            cost_estimate=cost_hint.estimate("send_words", num_tokens),
            name="minimax_m3_msa_dcp_send_words",
        )(candidates.reshape(num_tokens // (split * run), split, run, lanes))
        return out.reshape(num_heads * split, width, part)
    block_t = next((b for b in _SEND_WORDS_TOKENS if part % b == 0), None)
    out_part, in_block = part, block_t
    if block_t is None and pad_lanes and part % 8 == 0:
        out_part = block_t = -(-part // 128) * 128
        in_block = part
    if block_t is None:
        return None
    blocks = out_part // block_t
    out = pl.pallas_call(
        functools.partial(_send_words_kernel, topk=topk, key_bits=key_bits),
        grid=(split * blocks,),
        in_specs=[pl.BlockSpec((in_block, lanes), lambda i: (i, 0))],
        out_specs=pl.BlockSpec(
            (num_heads, 1, width, block_t), lambda i: (0, i // blocks, 0, i % blocks)
        ),
        out_shape=jax.ShapeDtypeStruct((num_heads, split, width, out_part), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        cost_estimate=cost_hint.estimate("send_words", num_tokens),
        name="minimax_m3_msa_dcp_send_words",
    )(candidates)
    return out.reshape(num_heads * split, width, out_part)


def merge_words_t(c_ref, topk: int, in_pick_order: bool = False) -> jax.Array:
    """The picks ``[topk, Bt]`` of one head's candidate words from every rank,
    slot-major ``c_ref [dcp, 3 * topk // 2, Bt]`` (tokens on lanes; in a
    kernel). `in_pick_order` (`sorted_merge_supported` lists): every rank's
    list is in pick order, merged by `_merge_sorted_t` (the same picks)."""
    lists = []
    for r in range(c_ref.shape[0]):
        s = jax.lax.bitcast_convert_type(c_ref[r, :topk], jnp.float32)
        pairs = c_ref[r, topk:]
        b = jnp.concatenate(
            [
                jax.lax.shift_right_arithmetic(pairs << 16, 16),
                jax.lax.shift_right_arithmetic(pairs, 16),
            ],
            axis=0,
        )
        lists.append((s, b))
    if in_pick_order:
        s, b = _merge_sorted_t(lists, topk)
        return jnp.where(s > _NEG_INF, b, -1)
    s = jnp.concatenate([s for s, _ in lists], axis=0)
    return merge_lists_t(s, jnp.concatenate([b for _, b in lists], axis=0), topk)


def replica_rows(x: jax.Array, j, replicas: int, run: int) -> jax.Array:
    """Rows ``[T / replicas, ...]`` of ``x [T, ...]`` in the runs of ``run``
    rows ``i`` with ``i % replicas == j``, in order."""
    x = x.reshape(x.shape[0] // (replicas * run), replicas, run, *x.shape[1:])
    x = jax.lax.dynamic_index_in_dim(x, j, axis=1, keepdims=False)
    return x.reshape(-1, *x.shape[2:])


def replica_tokens(num_tokens: int, j, replicas: int, run: int) -> jax.Array:
    """The token of each of `replica_rows`' rows ``[num_tokens / replicas]``,
    lane-dense: per-token values computed at these tokens are those rows
    without `replica_rows`' ``[T / (replicas * run), replicas, run]`` view,
    whose `run`-wide minor dim pads every run to a vreg row."""
    i = jnp.arange(num_tokens // replicas, dtype=jnp.int32)
    return i // run * (replicas * run) + j * run + i % run


def buffer_slot(base, block, *, dcp: int, replicas: int, part: int):
    """Slot in a head-parallel round's page buffer of block ``block`` (a
    global block id, >= 0) of a request whose blocks start at logical block
    ``base`` (>= 0) of the round: logical block ``l = base + block // dcp``
    of rank ``block % dcp``, held by replica ``l % replicas`` at its row ``l
    // replicas`` of that rank's ``part`` rows."""
    logical = base + block // dcp
    j = logical % replicas
    return (j * dcp + block % dcp) * part + logical // replicas


def _merge_keys_t(lists: list, topk: int, key_bits: int, rotation=None) -> jax.Array:
    """`merge_lists_t` of every rank's `list_keys` ``[topk, Bt]``, each
    sorted descending (`local_candidates`' order): the real keys are
    distinct (distinct blocks), so the picks are the greatest `topk` keys in
    order, merged pairwise as sorted lists (`_merge_sorted_keys`). A pick
    compares each token's keys only, so a list's tokens go ``[Bt / 128,
    128]`` per key, whole vregs: the merge is elementwise. A `topk` that is
    not a power of two picks one greatest key at a time.

    `rotation` (traced lanes, with `send_candidate_keys_t`'s `rotated`): every
    list's tokens come rotated by it in each 128-lane tile (as `jnp.roll`);
    the merged keys are rotated back."""
    num_tokens = lists[0].shape[1]
    tiles = (num_tokens // _TRANSPOSED_ROWS, _TRANSPOSED_ROWS)

    def unrotate(keys):  # [topk, Bt]
        if rotation is None:
            return keys
        keys = pltpu.roll(keys.reshape(topk, *tiles), -rotation & 127, 2)
        return keys.reshape(topk, num_tokens)

    if not _is_pow2(topk):
        keys = jnp.concatenate(lists, axis=0)
        empty = candidate_keys(
            jnp.float32(_NO_SCORE_KEY), (1 << key_bits) - 1, key_bits
        )
        out = []
        for _ in range(topk):
            best = jnp.max(keys, axis=0, keepdims=True)  # [1, Bt]
            out.append(best)
            keys = jnp.where(keys == best, empty, keys)
        keys = unrotate(jnp.concatenate(out, axis=0))
        return candidate_key_scores(keys, key_bits)[1]
    lists = [tuple(x.reshape(topk, *tiles)) for x in lists]
    while len(lists) > 1:
        lists = [
            _merge_sorted_keys(a, b) for a, b in zip(lists[::2], lists[1::2])
        ] + lists[len(lists) & ~1 :]
    keys = unrotate(jnp.stack(lists[0]).reshape(topk, num_tokens))
    return candidate_key_scores(keys, key_bits)[1]


def _merge_words_kernel(
    c_ref,
    *refs,
    topk: int,
    slots: dict | None = None,
    key_bits: int = 0,
    rotated: bool = False,
):
    """`_merge_kernel_t` of one head's candidate words, slot-major: ``c_ref
    [dcp, 3 * topk // 2, Bt]`` (tokens on lanes, the candidates all-to-all's
    own layout, so no block is transposed), ``o_ref [Bt, topk]``. With
    `slots`, ``refs`` is ``(base_ref [1, Bt], o_ref)`` and each pick is
    written as its `buffer_slot` (-1 for no pick or a negative base). With
    `key_bits`, ``c_ref [dcp, topk, Bt]`` holds `list_keys`' bits, each
    rank's sorted descending (`_merge_keys_t`); `rotated`: ``refs`` starts
    with ``rot_ref [1]`` (SMEM), `_merge_keys_t`'s `rotation`."""
    dcp = c_ref.shape[0]
    rotation = None
    if rotated:
        rot_ref, *refs = refs
        rotation = rot_ref[0]
    if key_bits:
        lists = [
            jax.lax.bitcast_convert_type(c_ref[r], jnp.float32) for r in range(dcp)
        ]
        picks = _merge_keys_t(lists, topk, key_bits, rotation)  # [topk, Bt]
    else:
        picks = merge_words_t(c_ref, topk)  # [topk, Bt]
    *base_ref, o_ref = refs
    if slots is not None:
        base = base_ref[0][...]
        key = buffer_slot(base, jnp.maximum(picks, 0), **slots)
        picks = jnp.where((base >= 0) & (picks >= 0), key, -1)
    o_ref[...] = picks.T


def merge_candidate_words(
    words: jax.Array,
    topk: int,
    interpret: bool = False,
    *,
    slot_base: jax.Array | None = None,
    slots: dict | None = None,
    key_bits: int = 0,
    rotation: jax.Array | None = None,
) -> jax.Array:
    """`merge_candidates` of one head's `candidate_words` from every rank,
    slot-major ``[dcp, 3 * topk // 2, T]`` -> selection ``[T, topk]``.

    `slot_base` ``[T]`` int32 with `slots` (`buffer_slot`'s ``dcp,
    replicas, part``): each pick as its `buffer_slot` from the token's
    base, -1 for no pick or a negative base, computed on the picks while
    they are lane-dense. `key_bits`: the words are `send_candidate_words`'
    keys ``[dcp, topk, T]``. `rotation` (int32, with `key_bits`): the keys
    come rotated by that many lanes in each 128-lane tile, as `jnp.roll`
    (`send_candidate_keys_t`'s `rotated`)."""
    if rotation is not None and not key_bits:
        raise ValueError("rotated lists are keys")
    dcp, width, num_tokens = words.shape
    # Even blocks of at most `_MERGE_WORDS_BLOCK_TOKENS`, in whole lane tiles.
    blocks = -(-num_tokens // _MERGE_WORDS_BLOCK_TOKENS)
    block_t = -(-num_tokens // (blocks * _TRANSPOSED_ROWS)) * _TRANSPOSED_ROWS
    pad = blocks * block_t - num_tokens
    operands = [jnp.pad(words, ((0, 0), (0, 0), (0, pad)))]
    in_specs = [pl.BlockSpec((dcp, width, block_t), lambda i: (0, 0, i))]
    if rotation is not None:
        operands.append(jnp.reshape(rotation, (1,)).astype(jnp.int32))
        in_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
    if slot_base is not None:
        operands.append(jnp.pad(slot_base, (0, pad), constant_values=-1)[None])
        in_specs.append(pl.BlockSpec((1, block_t), lambda i: (0, i)))
    out = pl.pallas_call(
        functools.partial(
            _merge_words_kernel,
            topk=topk,
            slots=slots,
            key_bits=key_bits,
            rotated=rotation is not None,
        ),
        grid=((num_tokens + pad) // block_t,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((block_t, topk), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens + pad, topk), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_merge_words",
    )(*operands)
    return out[:num_tokens]


def _merge_kernel_rank_t(c_ref, o_ref, *, topk: int):
    """`_merge_kernel_t`'s picks by ranking: a real candidate's place is the
    number of real candidates ahead of it (a higher score, or the same score
    and a lower block; the blocks are distinct), so the ``dcp * topk``
    compare-sums are independent instead of `topk` dependent max / min
    steps. Pick ``k`` is the candidate in place ``k`` (-1 for none), as
    `merge_candidates` ranks them. ``c_ref [dcp, Bt, G * 2 * topk]``,
    ``o_ref [Bt, G * topk]``."""
    dcp, block_t, width = c_ref.shape
    ranks = [c_ref[r].T for r in range(dcp)]  # [width, Bt] each
    out = []
    for g in range(width // (2 * topk)):
        base = g * 2 * topk
        s = jnp.concatenate([c[base : base + topk] for c in ranks], axis=0)
        b = jnp.concatenate(
            [c[base + topk : base + 2 * topk] for c in ranks], axis=0
        ).astype(jnp.int32)
        real = s > _NEG_INF
        place = jnp.zeros(s.shape, jnp.int32)
        for j in range(s.shape[0]):
            s_j, b_j = s[j : j + 1], b[j : j + 1]
            ahead = real[j : j + 1] & ((s_j > s) | ((s_j == s) & (b_j < b)))
            place = place + ahead.astype(jnp.int32)
        place = jnp.where(real, place, topk)
        for k in range(topk):
            out.append(jnp.max(jnp.where(place == k, b, -1), axis=0, keepdims=True))
    o_ref[...] = jnp.concatenate(out, axis=0).T


# Merges of more than this many candidates per token (DCP 8: 128) run
# `_merge_kernel`: `merge_candidates`' [rows, n, n] ranking and the relayouts
# of the [dcp, rows, 2 * topk] candidates into rows cost ~3 ms per layer in the
# c64 mixed step (32768 rows; j-c1444339). Narrower merges (DCP 2, as c4/c16/c48
# serve) keep the dense ranking, cheap at n = 32.
_KERNEL_MERGE_MIN_CANDIDATES = model_plan.value("dcp_merge_kernel_min_candidates")
if _KERNEL_MERGE_MIN_CANDIDATES != 64:
    init_logger(__name__).warning(
        "dcp_merge_kernel_min_candidates=%d on: MSA DCP merges of "
        "at least that many candidates per token run as the Pallas merge kernel",
        _KERNEL_MERGE_MIN_CANDIDATES,
    )
_MERGE_BLOCK_TOKENS = 256
# Tokens per block of `merge_candidate_words`. The picks are a chain of
# dependent reductions, so wider blocks (more independent lanes per chain)
# win despite their spills (anvil tpu7x, a 4096-token merge: 256 / 512 / 1024
# tokens per block 15.0 / 13.7 / 13.0 us per call; 128-token chunks held in
# vregs 20.5 us).
_MERGE_WORDS_BLOCK_TOKENS = 1024
# dcp_merge_whole_tiles (r5 da64038af3, msa_dcp.py `_merge_block_tokens`):
# steps of `_TRANSPOSED_ROWS` up to this many tokens merge as one row block of
# whole transposed tiles. The call's cost follows its padded rows: T=192 no
# longer takes the lane-major kernel (15.0 -> 5.0 us standalone) and 288..384
# pad to 384 rows, not 512 (8.5 -> 6.5 us). Same selection.
# dcp_merge_small_tiles: every step up to this many tokens does, so steps
# under 128 tokens pad to one tile too (T=16..96: 5.0..6.9 -> 3.1..3.3 us,
# anvil tpu7x, identical picks).
_MERGE_ONE_BLOCK_MAX_TOKENS = 512


def sorted_merge_supported(dcp: int, topk: int) -> bool:
    """Whether `_merge_sorted_t` merges `dcp` lists of `topk`: a power-of-two
    number of lists of a power-of-two length."""
    # topk >= 8: lists of whole sublane tiles, the shapes compiled for TPU.
    return dcp > 0 and dcp & (dcp - 1) == 0 and topk >= 8 and topk & (topk - 1) == 0


def _net_merge_applies(num_tokens: int, dcp: int, topk: int) -> bool:
    """Whether `merge_head_candidates` runs `_merge_kernel_net`: decode-
    sized steps (one row block), `sorted_merge_supported` lists."""
    return num_tokens <= _MERGE_ONE_BLOCK_MAX_TOKENS and sorted_merge_supported(
        dcp, topk
    )


def _merge_block_tokens(num_tokens: int) -> int:
    if (
        model_plan.value("dcp_merge_small_tiles")
        and num_tokens <= _MERGE_ONE_BLOCK_MAX_TOKENS
    ) or (
        model_plan.value("dcp_merge_whole_tiles")
        and _TRANSPOSED_ROWS <= num_tokens <= _MERGE_ONE_BLOCK_MAX_TOKENS
    ):
        return -(-num_tokens // _TRANSPOSED_ROWS) * _TRANSPOSED_ROWS
    return min(_MERGE_BLOCK_TOKENS, -(-num_tokens // 8) * 8)


def merge_head_candidates(
    candidates: jax.Array,
    topk: int,
    interpret: bool = False,
    in_pick_order: bool = False,
) -> jax.Array:
    """`merge_candidates` per KV head: ``[dcp, T, G * 2 * topk]`` (each
    rank's `pack_candidates` of its ``G`` heads, head-major) -> selection
    ``[T, G, topk]``. `in_pick_order`: every list is in pick order (score
    descending, ties to the lower block, as `local_candidates` and
    `decode_candidates_packed` list them), which `_merge_kernel_net` needs."""
    dcp, num_tokens, width = candidates.shape
    num_heads = width // (2 * topk)
    if dcp * topk < _KERNEL_MERGE_MIN_CANDIDATES:
        rows = candidates.reshape(dcp, num_tokens * num_heads, 2 * topk)
        return merge_candidates(rows, topk).reshape(num_tokens, num_heads, topk)
    block_t = _merge_block_tokens(num_tokens)
    pad = -num_tokens % block_t
    c = jnp.pad(candidates, ((0, 0), (0, pad), (0, 0)))
    kernel = _merge_kernel_t if block_t % _TRANSPOSED_ROWS == 0 else _merge_kernel
    if (
        in_pick_order
        and kernel is _merge_kernel_t
        and _net_merge_applies(num_tokens, dcp, topk)
    ):
        kernel = _merge_kernel_net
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


def local_selection(candidates: jax.Array, topk: int) -> jax.Array:
    """`merge_head_candidates` of one rank's lists (dcp 1) ``[T, G * 2 * topk]``
    -> ``[T, G, topk]``: a list in pick order (`candidates_dcp`'s) is its
    own merge, each real candidate (score > -inf) in its place and -1 past
    them. An elementwise select, where the compare-reduce merge's
    ``[T * G, topk, topk]`` ranking also relaid out the lists around it."""
    num_tokens, width = candidates.shape
    lists = candidates.reshape(num_tokens, width // (2 * topk), 2 * topk)
    return jnp.where(
        lists[..., :topk] > _NEG_INF, lists[..., topk:].astype(jnp.int32), -1
    )


def _merge_kernel_lanes(c_ref, o_ref, *, topk: int):
    """`_merge_kernel_t` of one head's candidates already token-minor:
    ``c_ref [dcp, 2 * topk, Bt]``, ``o_ref [topk, Bt]``."""
    dcp = c_ref.shape[0]
    s = jnp.concatenate([c_ref[r, :topk] for r in range(dcp)], axis=0)
    b = jnp.concatenate([c_ref[r, topk:] for r in range(dcp)], axis=0).astype(jnp.int32)
    o_ref[...] = merge_lists_t(s, b, topk)


def merge_candidates_lanes(
    candidates: jax.Array, topk: int, interpret: bool = False
) -> jax.Array:
    """`merge_head_candidates` of one head per rank with the candidates
    token-minor, ``[dcp, 2 * topk, T]`` (T a multiple of
    `_TRANSPOSED_ROWS`) -> selection ``[topk, T]``
    (indexer_prefill_glue "lanes"): the transposed merge
    without its in-kernel transposes, and an all-to-all operand that is lane
    dense (``[.., T, 2 * topk]`` rows fill a quarter of each tile). Anvil
    bench on [8, 4096, 32]: 28.1 -> 15.3 us."""
    dcp, width, num_tokens = candidates.shape
    block_t = next(
        b for b in (_MERGE_BLOCK_TOKENS, _TRANSPOSED_ROWS) if num_tokens % b == 0
    )
    return pl.pallas_call(
        functools.partial(_merge_kernel_lanes, topk=topk),
        grid=(num_tokens // block_t,),
        in_specs=[pl.BlockSpec((dcp, width, block_t), lambda i: (0, 0, i))],
        out_specs=pl.BlockSpec((topk, block_t), lambda i: (0, i)),
        out_shape=jax.ShapeDtypeStruct((topk, num_tokens), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_merge_lanes",
    )(candidates)


# indexer_prefill_glue levers. "f32fold" folded the index
# heads of the first-version prefill picks by an f32 row gather; the prefill
# picks here fold them by a reshape (`_class_candidates`), so it is accepted
# and changes nothing.
_PREFILL_GLUE_SLOT = "indexer_prefill_glue"
_PREFILL_GLUE_LEVERS = ("f32fold", "peel", "rowmax", "lanes")


def prefill_glue(lever: str) -> bool:
    """indexer_prefill_glue holds `lever` (read at trace time; "+" or
    ","-separated)."""
    spec = model_plan.value(_PREFILL_GLUE_SLOT)
    items = [x.strip() for x in spec.replace(",", "+").split("+") if x.strip()]
    for item in items:
        if item not in _PREFILL_GLUE_LEVERS:
            raise ValueError(f"{_PREFILL_GLUE_SLOT}: unknown item {item!r} in {spec!r}")
    return lever in items


def _class_picks(
    scored: msa_indexer.ClassScores,
    block_q: int,
    transposed: bool,
    candidates,
    *,
    folded_cu: jax.Array,
    q_lens: jax.Array,
    seq_lens: jax.Array,
    rows: jax.Array,
    seq_of_token: jax.Array,
    peel: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """One tile class's packed picks ``[tiles * block_q, 2 * topk]``, picked
    in the layout it scored in, and each head's and token's row of them
    ``[G, T]`` (``rows``: `msa.fold_index_heads`' folded rows). `peel`:
    `local_candidates`' first-chunk peel."""
    lookup = msa_indexer.lookup
    # A column's query row sits at offset o of its request's folded rows,
    # token o mod q_len of it: position = len - q_len + o mod q_len.
    per_tile = functools.partial(lookup, index=scored.tile_seq)
    row = scored.tile_row0[:, None] + jnp.arange(block_q, dtype=jnp.int32)[None, :]
    offset = row - per_tile(folded_cu[:-1])[:, None]
    q_len = jnp.maximum(per_tile(q_lens), 1)[:, None]
    col_pos = (per_tile(seq_lens)[:, None] - q_len + offset % q_len).reshape(-1)
    # A class's scores are padded to its worst-case tile count (the large
    # class: 66 tiles of 512 at 8K tokens for ~14 real ones); pick in its
    # live tiles only.
    s, b = candidates(
        scored.scores if transposed else scored.scores[:, None, :],
        col_pos,
        live_rows=scored.num_tiles * block_q,
        **({"peel": True} if peel else {}),
    )
    picks = pack_candidates(s, b)
    # Each head's and token's column in this class (`_class_scores`).
    off = rows - lookup(scored.tile_start, seq_of_token)[None]
    col = (lookup(scored.first_tile, seq_of_token)[None] + off // block_q) * block_q
    return picks, jnp.clip(col + off % block_q, 0, picks.shape[0] - 1)


def _class_candidates(
    index_q: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    local_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    num_seqs: jax.Array,
    seq_id: jax.Array,
    candidates,
    *,
    interpret: bool,
    scale_cache: jax.Array | None,
    scale_row: int | None,
) -> jax.Array:
    """Packed candidates ``[T, G * 2 * topk]`` (`pack_candidates` per head,
    head-major) of a prefill-sized step: each `msa_indexer` tile class picks
    in the layout it scored in, and only the picks go back to token order.
    Gathering the classes' ``[P, columns]`` scores to ``[T, P]`` first (a
    concatenate, column gather and transpose, ~110 us per layer at c48)
    moved 32x the bytes, which the transposing pick kernel then turned back.

    ``index_q [T, G, D]``: ``G > 1`` heads are folded into each request's
    query rows (`msa.fold_index_heads`), as `msa.partial_block_scores` does.
    """
    num_tokens, num_heads, _ = index_q.shape
    if num_heads == 1:
        folded = index_q
        rows = jnp.arange(num_tokens, dtype=jnp.int32)[None]
    else:
        folded, rows = msa.fold_index_heads(index_q, local_lens, cu_q_lens)
        folded = folded[:, None]
    folded_cu = num_heads * cu_q_lens
    plan = msa_indexer.class_plan(
        folded,
        index_cache,
        local_lens,
        block_tables,
        folded_cu,
        num_seqs,
        **msa.block_score_options(num_heads),
        scale_cache=scale_cache,
        scale_row=scale_row,
        interpret=interpret,
        fp8_q=msa_indexer.fp8_queries_enabled(),
    )
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    max_num_seqs = q_lens.shape[0]
    seq_of_token = jnp.minimum(seq_id, max_num_seqs - 1)
    picks, cols = [], []
    for scored, block_q, transposed in (
        (plan.small(), plan.small_block_q, not plan.token_major),
        (plan.large(), plan.large_block_q, True),
    ):
        p, c = _class_picks(
            scored,
            block_q,
            transposed,
            candidates,
            folded_cu=folded_cu,
            q_lens=q_lens,
            seq_lens=seq_lens,
            rows=rows,
            seq_of_token=seq_of_token,
        )
        picks.append(p)
        cols.append(c)
    # A head's and token's picks: its large-class column if its request is
    # large, else its small-class one.
    col = jnp.where(
        msa_indexer.lookup(plan.is_large, seq_of_token)[None],
        picks[0].shape[0] + cols[1],
        cols[0],
    )
    if len(picks) == 2 and msa_fp4.k29_glue("nocat"):
        # k29_glue "nocat": each class's picks gathered from
        # its own array and selected (the concatenate copied every class's
        # padded picks, f32 [93184, 32] at 8K tokens: 23 us a layer).
        def flat(x):
            return jnp.broadcast_to(x, col.shape).reshape(-1)

        large = flat(msa_indexer.lookup(plan.is_large, seq_of_token)[None])
        packed = jnp.where(
            large[:, None], picks[1][flat(cols[1])], picks[0][flat(cols[0])]
        )
    else:
        packed = jnp.concatenate(picks, axis=0)[col.reshape(-1)]  # [G * T, 2 * topk]
    return (
        packed.reshape(num_heads, num_tokens, -1)
        .transpose(1, 0, 2)
        .reshape(num_tokens, -1)
    )


# Row block of a prefill tile class's picks: the large tiles' rows (a whole
# tile per block) up to this many. Per block the pick pays a fixed cost (its
# 16 picks' cross-sublane reductions, the column copy-in) that wider blocks
# spread over more rows: served large-class shape (1024 x 67584 f32 scores,
# 33 live tiles, 8K-token chunk), 256 -> 1024 rows 219.5 -> 129.4 us at 167K
# context and 120.6 -> 51.3 us at 19K (anvil tpu7x, identical picks).
_MAX_PICK_ROWS = 1024
# Tiles of more rows (kv4_indexer_large_block_q 2048) pick in whole tiles too,
# else in _MAX_PICK_ROWS-row blocks, when those fit (rows pick independently:
# the same bits in any block size).
_MAX_WIDE_PICK_ROWS = 2048
# Steps of more tokens than this take the whole-tile row blocks: measured at
# 8192-token steps only, so smaller prefill buckets keep the default blocks.
_WHOLE_TILE_PICK_MIN_TOKENS = 6144
# idx_prefill_picks_v2 at DCP 1: the large class picks with
# `_candidates_kernel_dense` (`_DENSE_ROWS`-row blocks, one insertion pass over
# the columns instead of `topk` passes, the same picks) in steps whose rows see
# at most this many columns: two column slots of it fill half the picks' VMEM
# limit. Wider steps pick with `_candidates_kernel_t`. Served large-class shape
# (8K-token chunk, 57344 x 8192 f32 scores; anvil tpu7x): 445 -> 271 us at 98K
# context, 615 -> 397 us at 147K.
_V2_DENSE_COLS = msa_select._VMEM_LIMIT_BYTES // 2 // (2 * _DENSE_ROWS * 4)


def _dense_v2_picks(num_cols: int, num_rows: int) -> bool:
    """Whether `local_candidates` streams the v2 large class's picks
    (pretransposed ``[num_cols, num_rows]`` scores, `column_steps`,
    `live_rows`) in `_DENSE_ROWS`-row blocks, which `dense` needs."""
    chunk, step = _pick_steps(num_cols, num_rows, True, True)
    return step != chunk and num_rows % _DENSE_ROWS == 0


def _widest_row(
    pos: jax.Array, live: jax.Array, block_size: int, dcp: int
) -> jax.Array:
    """Columns of a rank's scores that the widest of the first `live` rows
    (positions `pos`) sees: `local_candidates`' widest row block before its
    rounding (its `needed`)."""
    last = jnp.max(jnp.where(jnp.arange(pos.shape[0]) < live, pos, 0))
    return -(-(last // block_size + 1) // dcp)


def _pick_rows(block_q: int, transposed: bool, num_cols: int, num_tokens: int) -> dict:
    """`local_candidates`' `block_rows` for a tile class of `block_q`-row
    tiles over `num_cols` score columns in a `num_tokens`-token step: a
    whole tile per row block for pretransposed classes in steps of more
    than `_WHOLE_TILE_PICK_MIN_TOKENS` tokens, when the tile is a multiple
    of the default block whose fold slots (`_candidates_kernel_t`) divide
    the default block's and the streamed pick's two f32 column buffers fit
    in half its VMEM limit; else the default."""
    default = msa_select.DEFAULT_BLOCK_ROWS

    def fits(rows: int) -> bool:
        return (
            default < rows
            and block_q % rows == 0
            and rows % default == 0
            and (_FOLD_SLOTS * default) % rows == 0
            and 2 * num_cols * rows * 4 <= msa_select._VMEM_LIMIT_BYTES // 2
        )

    if not transposed or num_tokens <= _WHOLE_TILE_PICK_MIN_TOKENS:
        return {}
    if block_q <= _MAX_PICK_ROWS:
        return {"block_rows": block_q} if fits(block_q) else {}
    # Wider tiles (kv4_indexer_large_block_q 2048): whole tiles, else
    # _MAX_PICK_ROWS-row blocks of them.
    for rows in (block_q, _MAX_PICK_ROWS):
        if rows <= _MAX_WIDE_PICK_ROWS and fits(rows):
            return {"block_rows": rows}
    return {}


def _tile_positions(
    tile_seq, tile_row0, block_q, *, folded_cu, q_lens, seq_lens, num_heads
):
    """``[tiles, block_q]`` position of each row of each tile of a class of
    folded index rows (`_class_candidates_v2`): row offset o of a request's
    folded rows is its token o // G; rows outside the tile's request clip
    to its tokens."""
    per_tile = functools.partial(msa_indexer.lookup, index=tile_seq)
    row = tile_row0[:, None] + jnp.arange(block_q, dtype=jnp.int32)[None, :]
    offset = row - per_tile(folded_cu[:-1])[:, None]
    q_len = jnp.maximum(per_tile(q_lens), 1)[:, None]
    token = jnp.clip(offset // num_heads, 0, q_len - 1)
    return per_tile(seq_lens)[:, None] - q_len + token


def _score_levers(plan, index_cache, local_lens, positions, pick_options):
    """The large class's indexer score levers, all the same picks bit for
    bit (`msa_indexer._class_scores`): ``(plan.large kwargs, FusedPicks or
    None)``. Prefill tiles of folded 4-bit pages only
    (`msa_indexer.score_levers_supported`); else none.

    indexer_tile_clip: a tile scores only the pages its last row sees (the
    picks set every later block to -inf before reading it).
    indexer_prescaled_keys: the class's pages scaled to bf16 keys once.
    indexer_fused_picks: the picks of each tile taken in the scoring kernel
    from its VMEM scores (`pick_rows_t`).
    indexer_fp8_scores (with indexer_prescaled_keys; not bitwise): e4m3
    prescaled keys and queries in the unfused scoring kernel."""
    block_q = plan.large_block_q
    if not msa_indexer.score_levers_supported(index_cache, block_q):
        return {}, None
    block_size = pick_options["block_size"]
    rank, dcp = pick_options["rank"], pick_options["dcp"]
    levers = {}
    if model_plan.value("indexer_tile_clip"):

        def tile_lens(tile_seq, tile_row0, block_q):
            last = jnp.max(positions(tile_seq, tile_row0, block_q), axis=1)
            return local_seq_lens(last + 1, block_size=block_size, rank=rank, dcp=dcp)

        levers["tile_lens"] = tile_lens
    prescaled = model_plan.value("indexer_prescaled_keys")
    if prescaled:
        levers["prescaled"] = prescaled
        fp8_scores = model_plan.value("indexer_fp8_scores")
        if fp8_scores:
            levers["fp8_scores"] = fp8_scores
    fused = None
    pages_per_step = plan.large_pages_per_step
    max_pages = msa_indexer.fused_pages(plan.large_pages, block_q, pages_per_step)
    if (
        model_plan.value("indexer_fused_picks")
        and max_pages
        and block_q % _TRANSPOSED_ROWS == 0
    ):
        topk = pick_options["topk"]

        def make_pick(num_cols):
            chunk = _pick_chunk(num_cols, True)
            steps = chunk % _FOLD_SLOTS == 0 and num_cols % _FOLD_SLOTS == 0
            step = _FOLD_SLOTS if steps else chunk
            pick = functools.partial(
                pick_rows_t,
                topk=topk,
                init_blocks=pick_options["init_blocks"],
                local_blocks=pick_options["local_blocks"],
                dcp=dcp,
                chunk=chunk,
                step=step,
            )
            return pick, step

        fused = msa_indexer.FusedPicks(
            positions=positions,
            make_pick=make_pick,
            block_size=block_size,
            dcp=dcp,
            topk=topk,
            rank=rank_array(rank)[0],
            max_pages=max_pages,
        )
    return levers, fused


# idx_prefill_picks_v2: copied from r5 (d66d93b7fb31)
# src/vllm_torchtpu/models/minimax_m3/kernels/msa_dcp.py `_class_candidates`
# (r5 31374b8471, e4b6d2fa69, c58a10b285, e04f3f4d15, 0e4f137bd4, 856aae7af4,
# 8e9b373aa4, 74277ee347, ea97fa7c51, 1cc334c832).
def _class_candidates_v2(
    index_q: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    local_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    num_seqs: jax.Array,
    seq_id: jax.Array,
    candidates,
    *,
    interpret: bool,
    scale_cache: jax.Array | None,
    scale_row: int | None,
    scheduling_group_id: int | None = None,
) -> jax.Array:
    """Packed candidates ``[T, G * 2 * topk]`` (`pack_candidates` per head,
    head-major) of a prefill-sized step: each `msa_indexer` tile class picks
    in the layout it scored in, and only the picks go back to token order.
    Gathering the classes' ``[P, columns]`` scores to ``[T, P]`` first (a
    concatenate, column gather and transpose, ~110 us per layer at c48)
    moved 32x the bytes, which the transposing pick kernel then turned back.

    ``index_q [T, G, D]``: the ``G`` heads are folded into each request's
    query rows token-major (request ``s`` owns rows ``[G * cu[s], G * cu[s +
    1])``, token ``t``'s head ``h`` at row ``G * t + h``): a reshape, where
    `msa.fold_index_heads`' head-major rows cost a 4T-row gather (89.5 us
    per layer at 8K tokens). Rows are scored and picked independently, so
    the picks are the same bits in either order.

    `scheduling_group_id`: the large class's scoring and picks join that XLA
    scheduling group (the caller's asynchronous call overlaps them).
    """
    num_tokens, num_heads, head_dim = index_q.shape
    if msa_indexer._ROW_ALIGN % num_heads:
        raise NotImplementedError(
            f"{num_heads} index heads per rank: a token's folded rows must not "
            f"straddle a {msa_indexer._ROW_ALIGN}-row tile start"
        )
    folded = index_q.reshape(num_heads * num_tokens, 1, head_dim)
    folded_cu = num_heads * cu_q_lens
    plan = msa_indexer.class_plan(
        folded,
        index_cache,
        local_lens,
        block_tables,
        folded_cu,
        num_seqs,
        **msa.block_score_options(num_heads),
        scale_cache=scale_cache,
        scale_row=scale_row,
        interpret=interpret,
        fp8_q=msa_indexer.fp8_queries_enabled(),
    )
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    max_num_seqs = q_lens.shape[0]
    seq_of_token = jnp.minimum(seq_id, max_num_seqs - 1)

    # A column's query row sits at offset o of its request's folded rows,
    # token o // G of it: position = len - q_len + o // G. Tile rows outside
    # the request (never gathered back) clip to its tokens.
    positions = functools.partial(
        _tile_positions,
        folded_cu=folded_cu,
        q_lens=q_lens,
        seq_lens=seq_lens,
        num_heads=num_heads,
    )

    def class_picks(scored, block_q, transposed, group, in_hbm, tail_rows=0):
        """A class's packed picks ``[R / G (+ tail_rows), G * 2 * topk]``
        (rows past its live tiles unset) and each token's row in them."""
        live = scored.num_tiles * block_q
        if scored.picks is not None:
            # indexer_fused_picks: picked by the scoring kernel.
            s, b = scored.picks
            if group is not None:
                s = xla_metadata.set_xla_metadata(s, _scheduling_group_id=group)
        else:
            col_pos = positions(scored.tile_seq, scored.tile_row0, block_q).reshape(-1)
            # A class's scores are padded to its worst-case tile count (the
            # large class: 66 tiles of 512 at 8K tokens for ~14 real ones);
            # pick in its live tiles only.
            scores = scored.scores
            in_group = contextlib.nullcontext()
            if group is not None:
                # `scores` is the scoring kernel's own output: the annotation
                # lands on the kernel call.
                scores = xla_metadata.set_xla_metadata(
                    scores, _scheduling_group_id=group
                )
                in_group = xla_metadata.set_xla_metadata(_scheduling_group_id=group)
            pick = functools.partial(
                candidates,
                scores if transposed else scores[:, None, :],
                col_pos,
                live_rows=live,
                scores_in_hbm=in_hbm,
                transposed_out=transposed,
                column_steps=True,
            )
            rows = _pick_rows(block_q, transposed, scores.shape[0], num_tokens)
            kw = candidates.keywords
            with in_group:
                # DCP 1 (the measured shape), not under a scheduling group,
                # which annotates the pick's own call (sc_exchange_sched_group).
                if (
                    kw["dcp"] == 1
                    and group is None
                    and transposed
                    and not in_hbm
                    and _dense_v2_picks(*scores.shape)
                ):
                    s, b = jax.lax.cond(
                        _widest_row(col_pos, live, kw["block_size"], kw["dcp"])
                        <= _V2_DENSE_COLS,
                        lambda: pick(
                            dense=True,
                            block_rows=_DENSE_ROWS,
                            dense_cols=min(_V2_DENSE_COLS, scores.shape[0]),
                        ),
                        lambda: pick(**rows),
                    )
                else:
                    s, b = pick(**rows)
        # A token's G rows are consecutive in every tile (tiles start at
        # multiples of _ROW_ALIGN rows), so its picks move as one row of G
        # lists: a gather of T rows of G * 2 * topk, already token-major,
        # instead of G * T lane-padded rows of 2 * topk.
        if block_q % num_heads:
            raise NotImplementedError(f"{block_q}-row tiles of {num_heads} heads")
        packed = None
        if transposed:
            # The transposed picks go straight to the grouped rows (one
            # Pallas pass over the live tiles; XLA's transpose, concatenate
            # and regroup wrote and reread 4x lane-padded [R, 2 * topk]).
            if num_heads * 2 * s.shape[0] == 128:
                packed = pack_candidates_t(
                    s, b, live, tail_rows=tail_rows, interpret=interpret
                )
            if packed is None:
                s, b = s.T, b.T
        if packed is None:
            packed_c = pack_candidates(s, b)
            packed = packed_c.reshape(-1, num_heads * packed_c.shape[1])
            if tail_rows:
                packed = jnp.pad(packed, ((0, tail_rows), (0, 0)))
        # Each token's first column in this class (`_class_scores`).
        start = msa_indexer.lookup(scored.tile_start, seq_of_token)
        off = num_heads * jnp.arange(num_tokens, dtype=jnp.int32) - start
        col = (
            msa_indexer.lookup(scored.first_tile, seq_of_token) + off // block_q
        ) * block_q
        num_rows = packed.shape[0] - tail_rows
        return packed, jnp.clip((col + off % block_q) // num_heads, 0, num_rows - 1)

    # The small class's scores (decode-sized requests; a static worst-case
    # table, 20 MiB at 8K tokens) stay in HBM: XLA otherwise copies the whole
    # table into VMEM ahead of a pick that reads its live tiles only.
    def small_picks():
        return class_picks(
            plan.small(), plan.small_block_q, not plan.token_major, None, True
        )

    levers, fused = _score_levers(
        plan, index_cache, local_lens, positions, candidates.keywords
    )

    def large_picks(tail_rows=0):
        """The large class's packed picks (`class_picks`) under the
        indexer score levers. indexer_fused_picks: steps whose large
        requests hold more pages than its VMEM tile block pick unfused."""

        def run(fused_picks):
            return class_picks(
                plan.large(**levers, fused_picks=fused_picks),
                plan.large_block_q,
                True,
                scheduling_group_id,
                False,
                tail_rows=tail_rows,
            )

        if fused is None:
            return run(None)
        pages = -(-local_lens // msa_fp4.page_tokens(index_cache))
        fits = jnp.max(jnp.where(plan.is_large, pages, 0)) <= fused.max_pages
        return jax.lax.cond(fits, lambda: run(fused), lambda: run(None))

    # A token's picks: its large-class row if its request is large, else its
    # small-class one.
    large = msa_indexer.lookup(plan.is_large, seq_of_token)
    if msa_fp4.k29_glue("nocat"):
        # k29_glue "nocat": each class's picks gathered from
        # its own array and selected (the concatenate copied every class's
        # padded picks, f32 [93184, 32] at 8K tokens: 23 us a layer). The
        # default below has no concatenate either and skips an empty small
        # class; "nocat" scores it unconditionally.
        small_rows, small_col = small_picks()
        large_rows, large_col = large_picks()
        return jnp.where(large[:, None], large_rows[large_col], small_rows[small_col])
    # Most prefill steps hold no small request: the small class is scored,
    # picked and packed under a cond (its kernels and glue for zero rows cost
    # ~8.5 us a layer of 8K-token steps), else its rows are zeros that no
    # token reads. The cond's empty branch takes its shapes from a trace of
    # the class (trace time only).
    small_shape = jax.eval_shape(small_picks)
    has_small = jnp.any(
        (jnp.arange(max_num_seqs) < num_seqs) & ~plan.is_large & (q_lens > 0)
    )
    small_rows, small_col = jax.lax.cond(
        has_small,
        small_picks,
        lambda: tuple(jnp.zeros(x.shape, x.dtype) for x in small_shape),
    )
    # The large class's packed picks, with the small class's rows after them
    # in place: one table for the gather, no concatenate.
    num_small = small_rows.shape[0]
    table, large_col = large_picks(tail_rows=num_small)
    num_large = table.shape[0] - num_small
    table = jax.lax.dynamic_update_slice(table, small_rows, (num_large, 0))
    col = jnp.where(large, large_col, num_large + small_col)
    return table[col]  # [T, G * 2 * topk]


# dcp_prefill_keys: `_class_candidates_keys`' row blocks. `_MAX_PICK_ROWS`-row
# blocks pick with `_candidates_kernel_dense`, which has no per-pick
# reductions; `_DENSE_ROWS`-row tiles are whole at every bucket.
def _pick_rows_dense(
    block_q: int, transposed: bool, num_cols: int, num_tokens: int
) -> dict:
    """`local_candidates`' `block_rows` for a tile class of `block_q`-row
    tiles over `num_cols` score columns in a `num_tokens`-token step: a
    whole tile per row block for pretransposed classes in steps of more
    than `_WHOLE_TILE_PICK_MIN_TOKENS` tokens, when the tile is a multiple
    of the default block whose fold slots (`_candidates_kernel_t`) divide
    the default block's and the streamed pick's two f32 column buffers fit
    in half its VMEM limit; else the default.

    `_DENSE_ROWS`-row tiles over whole `_FOLD_SLOTS`-column steps are whole
    at every step: a prefill class's live tiles then stream into
    `_candidates_kernel_dense` (`local_candidates` decides that; a class of
    one tile would pick unstreamed, still correct)."""
    default = msa_select.DEFAULT_BLOCK_ROWS
    whole = (
        transposed
        and (
            num_tokens > _WHOLE_TILE_PICK_MIN_TOKENS
            or (block_q == _DENSE_ROWS and num_cols % _FOLD_SLOTS == 0)
        )
        and default < block_q <= _MAX_PICK_ROWS
        and block_q % default == 0
        and (_FOLD_SLOTS * default) % block_q == 0
        and 2 * num_cols * block_q * 4 <= msa_select._VMEM_LIMIT_BYTES // 2
    )
    return {"block_rows": block_q} if whole else {}


# dcp_prefill_keys: the D tree's `_class_candidates`
# (src/vllm_torchtpu/models/minimax_m3/kernels/msa_dcp.py at aa71fc0610).
def _class_candidates_keys(
    index_q: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    local_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    num_seqs: jax.Array,
    seq_id: jax.Array,
    candidates,
    *,
    interpret: bool,
    scale_cache: jax.Array | None,
    scale_row: int | None,
    scheduling_group_id: int | None = None,
    causal: tuple[int, jax.Array, int] | None = None,
    keys_to: KeysTo | None = None,
) -> tuple["jax.Array | ClassPicks", CandidateKeys | None]:
    """Packed candidates ``[T, G * 2 * topk]`` (`pack_candidates` per head,
    head-major; the rows of padding tokens, past ``cu_q_lens[-1]``, unset;
    as `ClassPicks` where the large class packs transposed) of a
    prefill-sized step, and whether they may cross as keys
    (`CandidateKeys`: the large class's scores carry few bits and the step
    has no small-class request; None where they never do): each
    `msa_indexer` tile class picks
    in the layout it scored in, and only the picks go back to token order.
    Gathering the classes' ``[P, columns]`` scores to ``[T, P]`` first (a
    concatenate, column gather and transpose, ~110 us per layer at c48)
    moved 32x the bytes, which the transposing pick kernel then turned back.

    ``index_q [T, G, D]``: the ``G`` heads are folded into each request's
    query rows token-major (request ``s`` owns rows ``[G * cu[s], G * cu[s +
    1])``, token ``t``'s head ``h`` at row ``G * t + h``): a reshape, where
    `msa.fold_index_heads`' head-major rows cost a 4T-row gather (89.5 us
    per layer at 8K tokens). Rows are scored and picked independently, so
    the picks are the same bits in either order.

    `scheduling_group_id`: the large class's scoring and picks join that XLA
    scheduling group (the caller's asynchronous call overlaps them).

    `causal` ``(block_size, rank, dcp)``: the large class's tiles score only
    this rank's pages their last token sees (`local_seq_lens` of its
    position); the picks mask every page past a token's own either way.

    `keys_to`: where the large class's keyed picks also send their keys
    exchange (`ClassPicks.sent`), when the step's shapes take it.
    """
    num_tokens, num_heads, head_dim = index_q.shape
    if msa_indexer._ROW_ALIGN % num_heads:
        raise NotImplementedError(
            f"{num_heads} index heads per rank: a token's folded rows must not "
            f"straddle a {msa_indexer._ROW_ALIGN}-row tile start"
        )
    folded = index_q.reshape(num_heads * num_tokens, 1, head_dim)
    folded_cu = num_heads * cu_q_lens
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    visible_lens = None
    if causal is not None:
        block_size, rank, dcp = causal

        def visible_lens(seq, row):
            pos = msa_indexer.lookup(seq_lens - q_lens, seq) + row // num_heads
            return local_seq_lens(pos + 1, block_size=block_size, rank=rank, dcp=dcp)

    plan = msa_indexer.class_plan(
        folded,
        index_cache,
        local_lens,
        block_tables,
        folded_cu,
        num_seqs,
        **msa.block_score_options(num_heads),
        scale_cache=scale_cache,
        scale_row=scale_row,
        interpret=interpret,
        fp8_q=msa_indexer.fp8_queries_enabled(),
        visible_lens=visible_lens,
    )
    max_num_seqs = q_lens.shape[0]
    seq_of_token = jnp.minimum(seq_id, max_num_seqs - 1)

    def keys_exchange(scored, first_row, width):
        # `keys_to`'s exchange of the class's picks (every request's run as
        # if large: the keys cross only for steps with no small request).
        if keys_to is None:
            return None
        topk = candidates.keywords["topk"]
        bits = candidate_key_bits(scored.score_bits, keys_to.max_blocks)
        split, run = keys_to.split, keys_to.run
        if (
            not bits
            or send_run_block(num_tokens, split, run) is None
            or _send_keys_t_blocks(topk, width, num_tokens, num_heads, split, run)
            is None
            or jax.lax.axis_size(keys_to.axis) != num_heads * split
        ):
            return None
        run_len = jnp.where(jnp.arange(max_num_seqs) < num_seqs, q_lens, 0)
        runs = (first_row + cu_q_lens[:-1], run_len, cu_q_lens[:-1])
        return KeysExchange(
            keys_to.rank, runs, num_seqs, keys_to.axis, num_tokens, num_heads,
            split, run, bits, keys_to.collective_id,
        )  # fmt: skip

    def class_picks(
        scored, block_q, transposed, group, in_hbm, tail_rows=0, unpacked=False,
        peel=False,
    ):  # fmt: skip
        """A class's packed picks ``[R / G (+ tail_rows), G * 2 * topk]``
        (rows past its live tiles unset), each token's row in them and each
        request's offset of its tokens' rows (`first_row`). `unpacked`: where
        `pack_candidates_t` would pack keyed picks, ``(keys_t, live_rows,
        key_bits, sent)`` (`local_candidates`' `keys_out`, and its `exchange`
        of `keys_exchange` or None) in their place."""
        # A column's query row sits at offset o of its request's folded rows,
        # token o // G of it: position = len - q_len + o // G. Tile rows
        # outside the request (never gathered back) clip to its tokens.
        per_tile = functools.partial(msa_indexer.lookup, index=scored.tile_seq)
        row = scored.tile_row0[:, None] + jnp.arange(block_q, dtype=jnp.int32)[None, :]
        offset = row - per_tile(folded_cu[:-1])[:, None]
        q_len = jnp.maximum(per_tile(q_lens), 1)[:, None]
        token = jnp.clip(offset // num_heads, 0, q_len - 1)
        col_pos = (per_tile(seq_lens)[:, None] - q_len + token).reshape(-1)
        # A class's scores are padded to its worst-case tile count (the large
        # class: 66 tiles of 512 at 8K tokens for ~14 real ones); pick in
        # its live tiles only.
        scores = scored.scores
        in_group = contextlib.nullcontext()
        if group is not None:
            # `scores` is the scoring kernel's own output: the annotation
            # lands on the kernel call.
            scores = xla_metadata.set_xla_metadata(scores, _scheduling_group_id=group)
            in_group = xla_metadata.set_xla_metadata(_scheduling_group_id=group)
        live = scored.num_tiles * block_q
        # Keys (`ClassPicks`) where the transposed picks would pack in Pallas.
        keys_out = (
            unpacked
            and transposed
            and num_heads * 2 * candidates.keywords["topk"] == 128
            and _pack_t_rows(scores.shape[1]) is not None
        )
        # Token t of request q (in this class) is row t + first_row[q].
        first_row = (scored.first_tile * block_q - scored.tile_start) // num_heads
        exchange = None
        if keys_out:
            exchange = keys_exchange(scored, first_row, scores.shape[1])
        with in_group:
            s, b, *sent = candidates(
                scores if transposed else scores[:, None, :],
                col_pos,
                live_rows=live,
                scores_in_hbm=in_hbm,
                transposed_out=transposed,
                score_bits=scored.score_bits,
                keys_out=keys_out,
                exchange=exchange,
                column_steps=True,
                dense=True,
                **_pick_rows_dense(block_q, transposed, scores.shape[0], num_tokens),
                **({"peel": True} if peel else {}),
            )
        sent = sent[0] if sent else None
        # A token's G rows are consecutive in every tile (tiles start at
        # multiples of _ROW_ALIGN rows), so its picks move as one row of G
        # lists: a gather of T rows of G * 2 * topk, already token-major,
        # instead of G * T lane-padded rows of 2 * topk.
        if block_q % num_heads:
            raise NotImplementedError(f"{block_q}-row tiles of {num_heads} heads")
        packed = None
        if transposed:
            # The transposed picks go straight to the grouped rows (one
            # Pallas pass over the live tiles; XLA's transpose, concatenate
            # and regroup wrote and reread 4x lane-padded [R, 2 * topk]).
            if b is None:  # `keys_out`
                key_bits = dense_key_bits(
                    scored.score_bits, scores.shape[0], candidates.keywords["dcp"]
                )
                packed = (s, live, key_bits, sent)
            elif num_heads * 2 * s.shape[0] == 128 and _pack_t_rows(s.shape[1]):
                packed = pack_candidates_t(
                    s, b, live, tail_rows=tail_rows, interpret=interpret
                )
            if packed is None:
                s, b = s.T, b.T
        if packed is None:
            packed_c = pack_candidates(s, b)
            packed = packed_c.reshape(-1, num_heads * packed_c.shape[1])
            if tail_rows:
                packed = jnp.pad(packed, ((0, tail_rows), (0, 0)))
        # Each token's first column in this class (`_class_scores`).
        start = msa_indexer.lookup(scored.tile_start, seq_of_token)
        off = num_heads * jnp.arange(num_tokens, dtype=jnp.int32) - start
        col = (
            msa_indexer.lookup(scored.first_tile, seq_of_token) + off // block_q
        ) * block_q
        if isinstance(packed, tuple):
            num_rows = s.shape[1] // num_heads
        else:
            num_rows = packed.shape[0] - tail_rows
        return (
            packed,
            jnp.clip((col + off % block_q) // num_heads, 0, num_rows - 1),
            first_row,
        )

    # The small class's scores (decode-sized requests; a static worst-case
    # table, 20 MiB at 8K tokens) stay in HBM: XLA otherwise copies the whole
    # table into VMEM ahead of a pick that reads its live tiles only.
    def small_picks():
        return class_picks(
            plan.small(), plan.small_block_q, not plan.token_major, None, True
        )

    # A token's picks: its large-class row if its request is large, else its
    # small-class one.
    large = msa_indexer.lookup(plan.is_large, seq_of_token)
    has_small = jnp.any(
        (jnp.arange(max_num_seqs) < num_seqs) & ~plan.is_large & (q_lens > 0)
    )
    large_scored = plan.large()
    keys = None
    if large_scored.score_bits is not None:
        keys = CandidateKeys(large_scored.score_bits, ~has_small)
    if msa_fp4.k29_glue("nocat"):
        # k29_glue "nocat": each class's picks gathered from
        # its own array and selected (the concatenate copied every class's
        # padded picks, f32 [93184, 32] at 8K tokens: 23 us a layer). The
        # default below has no concatenate either and skips an empty small
        # class; "nocat" scores it unconditionally.
        small_rows, small_col, _ = small_picks()
        large_rows, large_col, _ = class_picks(
            large_scored, plan.large_block_q, True, scheduling_group_id, False,
            peel=prefill_glue("peel"),
        )  # fmt: skip
        rows = jnp.where(large[:, None], large_rows[large_col], small_rows[small_col])
        return rows, keys
    # Most prefill steps hold no small request: the small class is scored,
    # picked and packed under a cond (its kernels and glue for zero rows cost
    # ~8.5 us a layer of 8K-token steps), else its rows are zeros that no
    # token reads. The cond's empty branch takes its shapes from a trace of
    # the class (trace time only).
    small_shape = jax.eval_shape(small_picks)
    small_rows, _, small_first = jax.lax.cond(
        has_small,
        small_picks,
        lambda: tuple(jnp.zeros(x.shape, x.dtype) for x in small_shape),
    )
    # The large class's packed picks, with the small class's rows after them
    # in place: one table to take the tokens' rows from, no concatenate.
    num_small = small_rows.shape[0]
    table, _, large_first = class_picks(
        large_scored,
        plan.large_block_q,
        True,
        scheduling_group_id,
        False,
        tail_rows=num_small,
        unpacked=True,
        peel=prefill_glue("peel"),
    )
    if isinstance(table, tuple):
        num_large = table[0].shape[1] // num_heads
    else:
        num_large = table.shape[0] - num_small
    # Each request's tokens are one run of rows of its class.
    first = jnp.where(plan.is_large, large_first, num_large + small_first)
    run_len = jnp.where(jnp.arange(max_num_seqs) < num_seqs, q_lens, 0)
    runs = (first + cu_q_lens[:-1], run_len, cu_q_lens[:-1])
    if isinstance(table, tuple):
        # The rows are put together where they are used (`ClassPicks`).
        keys_t, live, key_bits, sent = table
        picks = ClassPicks(
            keys_t, live, small_rows, runs, num_seqs, num_tokens, num_heads, key_bits,
            interpret, sent,
            0 if sent is None else candidate_key_bits(
                large_scored.score_bits, keys_to.max_blocks
            ),
        )  # fmt: skip
        return picks, keys
    table = jax.lax.dynamic_update_slice(table, small_rows, (num_large, 0))
    rows = gather_row_runs(table, runs, num_tokens, interpret=interpret)
    return rows, keys  # [T, G * 2 * topk]


def _write_tokens(
    k: jax.Array,
    v: jax.Array,
    index_k: jax.Array,
    kv_cache: jax.Array,
    index_cache: jax.Array,
    scale_cache: jax.Array | None,
    pages: jax.Array,
    pos: jax.Array,
    *,
    max_num_seqs: int,
    interpret: bool,
    kv_head_major: jax.Array | None = None,
    kv_packed: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Write a step's K/V rows and index keys at their owner `pages`
    (4-bit caches with `scale_cache`; `kv_head_major` / `kv_packed` as
    `msa.write_fp4`): ``(kv_cache, index_cache, scale_cache)``."""
    if scale_cache is not None:
        return msa.write_fp4(
            kv_cache,
            index_cache,
            scale_cache,
            k,
            v,
            index_k,
            pages,
            pos,
            max_num_seqs=max_num_seqs,
            kv_head_major=kv_head_major,
            kv_packed=kv_packed,
            interpret=interpret,
        )
    kv_rows = jnp.concatenate([k, v], axis=-1).reshape(k.shape[0], -1)
    kv_cache, index_cache = msa.write_caches(
        [msa_write.Rows(kv_cache, kv_rows), msa_write.Rows(index_cache, index_k)],
        pages,
        pos,
        max_num_seqs=max_num_seqs,
        interpret=interpret,
    )
    return kv_cache, index_cache, None


def msa_write_dcp(
    k: jax.Array,
    v: jax.Array,
    index_k: jax.Array,
    kv_cache: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    *,
    rank: int | jax.Array,
    dcp: int,
    scale_cache: jax.Array | None = None,
    interpret: bool = False,
    kv_head_major: jax.Array | None = None,
    kv_packed: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """The writes of `msa_write_and_candidates_dcp` alone, the same cache
    bytes, for a Shared layer of MSA index reuse (`index_reuse`: it attends
    over a Full layer's selection, so it scores nothing). Returns
    ``(kv_cache, index_cache[, scale_cache])``; `kv_head_major` / `kv_packed`
    (with `k` / `v` None) as `msa.write_fp4`."""
    num_tokens = index_k.shape[0]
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
    kv_cache, index_cache, scale_cache = _write_tokens(
        k,
        v,
        index_k,
        kv_cache,
        index_cache,
        scale_cache,
        pages,
        pos,
        max_num_seqs=max_num_seqs,
        interpret=interpret,
        kv_head_major=kv_head_major,
        kv_packed=kv_packed,
    )
    if scale_cache is None:
        return kv_cache, index_cache
    return kv_cache, index_cache, scale_cache


def msa_write_and_candidates_dcp(
    k: jax.Array,
    v: jax.Array,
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
    interpret: bool = False,
    decode_rows: int | None = None,
    index_q_rotated: bool = False,
) -> tuple[jax.Array, ...]:
    """First half of the DCP forward: write this rank's tokens, score its
    blocks and pick its candidates.

    With 4-bit caches (`msa_fp4`, one KV head per rank) pass `scale_cache`;
    it is returned updated after `index_cache`.

    Shapes as `msa.msa_forward`, except that a rank may hold ``G >= 1`` KV
    heads (DCP wider than a KV head's replicas): ``k``/``v``/``index_q
    [T, G, D]``, cache rows ``[K_0 | V_0 | ... | K_G-1 | V_G-1]``, and the
    single index-key head shared by all. ``block_tables`` are vLLM's logical
    DCP blocks of ``dcp * block_size`` tokens. Returns ``(kv_cache,
    index_cache, candidates [T, G * 2 * topk] f32)``: `pack_candidates` per
    head, head-major.
    """
    num_tokens, num_heads, _ = k.shape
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
    kv_cache, index_cache, scale_cache = _write_tokens(
        k,
        v,
        index_k,
        kv_cache,
        index_cache,
        scale_cache,
        pages,
        pos,
        max_num_seqs=max_num_seqs,
        interpret=interpret,
    )
    packed = candidates_dcp(
        index_q,
        index_cache,
        seq_lens,
        block_tables,
        cu_q_lens,
        distribution,
        block_size=block_size,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        rank=rank,
        dcp=dcp,
        scale_cache=scale_cache,
        interpret=interpret,
        tokens=(seq_id, pos, valid),
        decode_rows=decode_rows,
        index_q_rotated=index_q_rotated,
    )
    if fp4:
        return kv_cache, index_cache, scale_cache, packed
    return kv_cache, index_cache, packed


def candidates_dcp(
    index_q: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    block_size: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    rank: int | jax.Array,
    dcp: int,
    scale_cache: jax.Array | None = None,
    interpret: bool = False,
    tokens: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    decode_rows: int | None = None,
    scheduling_group_id: int | None = None,
    index_q_rotated: bool = False,
    queries_rotated: bool = False,
    with_keys: bool = False,
    keys_to: KeysTo | None = None,
) -> jax.Array | tuple[jax.Array, CandidateKeys | None]:
    """The scoring half of `msa_write_and_candidates_dcp` over caches that
    already hold the step's writes: this rank's packed candidates ``[T, G *
    2 * topk]`` (prefill-sized steps leave the rows of padding tokens unset;
    ``index_q [T, G, D]``, unrotated unless `queries_rotated`:
    `msa_fp4.rotate_queries` already applied, 4-bit caches only). `tokens`: the step's
    `msa.token_positions`, when the caller has them. `block_size`: tokens
    per page of the KV cache (`msa.page_size`). `decode_rows`: the most query
    rows of a decode request (1 + speculative tokens); a step with more tokens
    than ``max_num_seqs`` such requests scores per tile class, with no
    conditional (`msa_indexer.is_prefill_step`). `scheduling_group_id`
    (sc_exchange_sched_group): an XLA scheduling group for the large tile
    class's scoring and picks (`_class_candidates_v2` or
    `_class_candidates_keys`; prefill-sized steps; dropped by the default
    `_class_candidates`). `index_q_rotated` / `queries_rotated`: a 4-bit
    cache's ``index_q`` is already rotated (`msa_fp4.queries_prerotated`).
    `with_keys`: returns ``(candidates, keys)``, `keys` the step's
    `CandidateKeys` (None for steps whose candidates never cross as keys,
    always None unless dcp_prefill_keys), `candidates` possibly `ClassPicks`
    (`candidate_rows` gives the rows). `keys_to`: `_class_candidates_keys`'
    (prefill-sized steps under dcp_prefill_keys)."""
    num_tokens, num_heads, _ = index_q.shape
    rank = rank_array(rank)[0]
    max_num_seqs = seq_lens.shape[0]
    if tokens is None:
        tokens = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    seq_id, pos, _ = tokens
    fp4 = scale_cache is not None
    scale_row = msa_fp4.index_scale_row(num_heads) if fp4 else None
    rotated = index_q_rotated or queries_rotated
    if queries_rotated and not fp4:
        raise ValueError("rotated index queries need a 4-bit index cache")
    if fp4:
        index_q = msa_fp4.rotate_queries_unless(index_q, rotated)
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
    prefill = msa_indexer.is_prefill_step(
        num_heads * num_tokens,
        max_num_seqs,
        None if decode_rows is None else num_heads * decode_rows,
    )
    if scheduling_group_id is not None and not prefill:
        raise ValueError(
            f"a scheduling group needs a prefill-sized step, got {num_tokens} tokens"
        )
    if prefill and model_plan.value("dcp_prefill_keys"):
        packed, keys = _class_candidates_keys(
            index_q,
            index_cache,
            seq_lens,
            local_lens,
            block_tables,
            cu_q_lens,
            distribution[2],
            seq_id,
            candidates,
            interpret=interpret,
            scale_cache=scale_cache,
            scale_row=scale_row,
            scheduling_group_id=scheduling_group_id,
            causal=(block_size, rank, dcp),
            keys_to=keys_to,
        )
        return (packed, keys) if with_keys else candidate_rows(packed)
    if prefill:
        class_candidates = _class_candidates
        if model_plan.value("idx_prefill_picks_v2"):
            class_candidates = functools.partial(
                _class_candidates_v2, scheduling_group_id=scheduling_group_id
            )
        packed = class_candidates(
            index_q,
            index_cache,
            seq_lens,
            local_lens,
            block_tables,
            cu_q_lens,
            distribution[2],
            seq_id,
            candidates,
            interpret=interpret,
            scale_cache=scale_cache,
            scale_row=scale_row,
        )
        return (packed, None) if with_keys else packed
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
        min_tokens = (
            _TILE_PICKS_ONE_CLASS_MIN_TOKENS
            if msa_indexer.decode_opt().one_class
            else _TILE_PICKS_MIN_TOKENS
        )
        if num_tokens >= min_tokens and model_plan.value("dcp_tile_picks"):
            packed = _tile_candidates(
                index_q,
                index_cache,
                seq_lens,
                local_lens,
                block_tables,
                cu_q_lens,
                distribution[2],
                seq_id,
                candidates,
                block_size=block_size,
                topk=topk,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                rank=rank,
                dcp=dcp,
                interpret=interpret,
                scale_cache=scale_cache,
                scale_row=scale_row,
            )
            if packed is not None:
                return (packed, None) if with_keys else packed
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
    depth = model_plan.value("dcp_candidates_slots")
    if slot_candidates_supported(scores.shape[-1], topk, depth):
        packed = decode_candidates_packed(
            scores,
            jnp.tile(pos, num_heads),
            block_size=block_size,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            rank=rank,
            dcp=dcp,
            depth=depth,
            interpret=interpret,
        )  # [G * T, 2 * topk]
    else:
        cand_scores, cand_blocks = candidates(scores, jnp.tile(pos, num_heads))
        packed = pack_candidates(cand_scores, cand_blocks)  # [G * T, 2 * topk]
    packed = packed.reshape(num_heads, num_tokens, -1).transpose(1, 0, 2)
    packed = packed.reshape(num_tokens, -1)
    return (packed, None) if with_keys else packed


def _tile_candidates(
    index_q: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    local_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    num_seqs: jax.Array,
    seq_id: jax.Array,
    candidates,
    *,
    block_size: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    rank: jax.Array,
    dcp: int,
    interpret: bool,
    scale_cache: jax.Array | None,
    scale_row: int | None,
) -> jax.Array | None:
    """`candidates_dcp`'s packed candidates ``[T, G * 2 * topk]`` of a decode
    step, picked where `msa_indexer`'s tiles left the scores: each small tile
    row (a head's token of the tile's request) picks from its own scores in
    place, and only the ``[T * G, 2 * topk]`` picks go back to token order,
    instead of every score row (``[G * T, P]`` f32) before picking. Requests
    of the large class (a short prefill chunk) score and pick as in
    `_class_candidates`, under a conditional a decode step skips, unless
    `DecodeOpt.one_class` puts them in the small tiles. Same bits as the
    gathered path, except a large-class request's under `one_class` (the
    two paths pad its decode tiles differently: scores may move by an
    ulp). None where it does not apply (the small tiles are
    not token-major, or the slot kernel does not take them)."""
    num_tokens, num_heads, _ = index_q.shape
    depth = model_plan.value("dcp_candidates_slots")
    # A padding token picks from a spare row whose one visible block is
    # forced (below).
    if depth <= 0 or not (local_blocks > 0 or init_blocks > 0):
        return None
    one_class = msa_indexer.decode_opt().one_class
    q_rows = None
    if one_class:
        # Every request scores in the small tiles, which need only its rows
        # to be contiguous: keep index_q's own (token, head) order rather
        # than folding it to (head, token), a row gather every layer.
        folded = index_q.reshape(num_tokens * num_heads, -1)
        if num_tokens % 8 == 0:  # else `_class_scores` pads the folded rows
            # Padded by the widest decode tile (`class_plan` pads more if needed).
            q_rows = token_major_q_rows(index_q, msa_indexer._SMALL_TILE_Q, interpret)
        rows = (
            jnp.arange(num_tokens, dtype=jnp.int32)[None] * num_heads
            + jnp.arange(num_heads, dtype=jnp.int32)[:, None]
        )
    else:
        folded, rows = msa.fold_index_heads(index_q, local_lens, cu_q_lens)
    folded_cu = num_heads * cu_q_lens
    plan = msa_indexer.class_plan(
        folded[:, None],
        index_cache,
        local_lens,
        block_tables,
        folded_cu,
        num_seqs,
        **msa.block_score_options(num_heads),
        scale_cache=scale_cache,
        scale_row=scale_row,
        interpret=interpret,
        fp8_q=msa_indexer.fp8_queries_enabled(),
        small_spare_tiles=1,
        small_rows_multiple=_SLOT_ROWS,
        shared_q_pad=False,
        one_class=one_class,
        small_q_rows=q_rows,
    )
    if not plan.token_major:
        return None
    lookup = msa_indexer.lookup
    bq = plan.small_block_q
    has_pad = cu_q_lens[-1] < num_tokens

    def positions(tile_seq, tile_row0, num_tiles):
        """Each tile row's position and the rows to pick: the tile's
        request's rows hold its tokens head by head (token by token with
        `one_class`), from the request's first position."""
        max_tiles = tile_seq.shape[0]
        cu0, cu1 = lookup(cu_q_lens, tile_seq), lookup(cu_q_lens, tile_seq + 1)
        q_len = jnp.maximum(cu1 - cu0, 1)
        row = tile_row0[:, None] + jnp.arange(bq, dtype=jnp.int32)[None, :]
        rel = row - num_heads * cu0[:, None]
        own = (
            (jnp.arange(max_tiles, dtype=jnp.int32) < num_tiles)[:, None]
            & (rel >= 0)
            & (row < num_heads * cu1[:, None])
        )
        first_pos = lookup(seq_lens, tile_seq) - q_len
        # A row of another request (an aligned tile start) or of no tile sees
        # no block.
        row_pos = jnp.where(
            own,
            first_pos[:, None]
            + (rel // num_heads if one_class else rel % q_len[:, None]),
            -block_size,
        ).reshape(-1)
        # Padding tokens pick as a token at position 0 (`msa.token_positions`)
        # from one spare row past the live tiles, which nothing writes: its
        # one visible block (block 0 on rank 0) is forced, so its scores are
        # never read. One-class steps pick so in every row of no request from
        # the real tokens' G * cu_q_lens[-1] rows through the step's G * T: in
        # token order those rows are the padding tokens', which then need no
        # select (`_token_rows`).
        pad_row = num_tiles * bq
        live_rows = pad_row + has_pad.astype(jnp.int32)
        row_idx = jnp.arange(row_pos.shape[0])
        pad_rows = row_idx == pad_row
        if one_class:
            step_rows = jnp.where(has_pad, num_heads * num_tokens, 0)
            pad_rows |= (
                ~own.reshape(-1)
                & (row_idx >= num_heads * cu_q_lens[-1])
                & (row_idx < step_rows)
            )
            live_rows = jnp.maximum(live_rows, step_rows)
        return jnp.where(pad_rows & has_pad, 0, row_pos), live_rows

    # One-class picks come out as token rows (a token's G heads' picks in one
    # row), regrouped in the kernel where they fill its 128 lanes.
    regroups = (
        one_class
        and bool(model_plan.value(_STREAM_CANDIDATES_SLOT))
        and stream_candidates_supported(topk)
        and num_heads * 2 * topk == _SLOT_ROWS
    )
    token_rows = num_heads if regroups else 1
    # Flat picks replace the stream kernel's call below (token rows need it):
    # its own code, so the same bits.
    flat_picks = None
    dopt, q_rows_n = msa_indexer.decode_opt(), num_heads * num_tokens
    in_stream = (
        0 < dopt.picks_min_rows <= q_rows_n and q_rows_n not in dopt.picks_skip_rows
    )
    if regroups and topk == _CHUNK_STREAM and in_stream:

        def flat_rows(tile_seq, tile_row0, num_tiles, tile_q):
            assert tile_q == bq
            row_pos, live_rows = positions(tile_seq, tile_row0, num_tiles)
            num_blocks = row_pos.size // _SLOT_ROWS
            blocks = jnp.clip(-(-live_rows // _SLOT_ROWS), 1, num_blocks)
            return row_pos, jnp.stack([rank, blocks]).astype(jnp.int32)

        flat_picks = msa_indexer.FlatPicks(
            rows=flat_rows,
            pick=functools.partial(
                _flat_block_picks,
                block_size=block_size,
                topk=topk,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                dcp=dcp,
                token_rows=token_rows,
            ),
            rows_per_block=_SLOT_ROWS,
            rows_per_out=token_rows,
            out_cols=token_rows * 2 * topk,
        )
    small = plan.small() if flat_picks is None else plan.small(flat_picks=flat_picks)
    pad_row = small.num_tiles * bq
    if small.picks is not None:
        picks = small.picks
    else:
        if not slot_candidates_supported(small.scores.shape[-1], topk, depth):
            return None
        row_pos, live_rows = positions(small.tile_seq, small.tile_row0, small.num_tiles)
        picks = decode_candidates_packed(
            small.scores[:, None],
            row_pos,
            block_size=block_size,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            rank=rank,
            dcp=dcp,
            depth=depth,
            live_rows=live_rows,
            # A decode step's live rows: its G * T rows, when no tile starts
            # unaligned (each request's rows a multiple of the alignment), up to
            # `_SLOT_STATIC_MAX_ROWS`.
            static_rows=(
                min(num_heads * num_tokens, _SLOT_STATIC_MAX_ROWS)
                if model_plan.value(_STREAM_CANDIDATES_SLOT)
                else num_heads * num_tokens
            ),
            step_rows=num_heads * num_tokens,
            interpret=interpret,
            token_rows=token_rows,
        )  # [tiles * bq / token_rows, token_rows * 2 * topk]
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_of_token = jnp.minimum(seq_id, seq_lens.shape[0] - 1)
    real = tok < cu_q_lens[-1]
    if plan.max_large == 0:
        small_tok = real
    else:
        large_tok = real & lookup(plan.is_large, seq_of_token)
        small_tok = real & ~large_tok
    # Each token's head h sits at folded row `rows[h, t]`.
    at = (lookup(small.first_tile, seq_of_token) * bq)[None] + (
        rows - lookup(small.tile_start, seq_of_token)[None]
    )
    at = jnp.where(small_tok[None], at, pad_row).T.reshape(-1)  # [T * G]
    if one_class:
        # Already token rows at token_rows G, else a row-major reshape.
        token_picks = picks.reshape(-1, num_heads * 2 * topk)
        packed = _token_rows(token_picks, at, pad_row, num_heads)
    else:
        packed = _row_gather(picks, at).reshape(num_tokens, -1)
    if plan.max_large == 0:
        return packed

    def large_picks():
        lpicks, col = _class_picks(
            plan.large(),
            plan.large_block_q,
            True,
            candidates,
            folded_cu=folded_cu,
            q_lens=cu_q_lens[1:] - cu_q_lens[:-1],
            seq_lens=seq_lens,
            rows=rows,
            seq_of_token=seq_of_token,
            peel=prefill_glue("peel"),
        )
        return _row_gather(lpicks, col.T.reshape(-1)).reshape(num_tokens, -1)

    large = jax.lax.cond(
        jnp.any(plan.is_large), large_picks, lambda: jnp.zeros_like(packed)
    )
    return jnp.where(large_tok[:, None], large, packed)


# ---- Decode indexer split over the DCP groups (msa_index_split)
#
# The index keys have one head, written alike by every DCP group (each group
# keeps all of its context's index keys over its ranks), while each group
# scores them with its own index-query heads. Member ``r`` of every group
# holds the same pages (block ``b`` with ``b % dcp == r``), so the ``NG``
# groups' member-``r`` ranks can split those pages instead of each scoring
# all of them: part ``p`` takes this rank's columns ``c`` with ``c % NG ==
# p`` and scores them for all ``NG * G`` index heads (the heads fold into one
# request's rows, so each key push into the MXU serves 4x the rows). A part
# is a virtual DCP rank: column ``c' `` of part ``p`` is column ``c' * NG +
# p``, i.e. block ``c' * (NG * dcp) + p * dcp + r``, so `local_candidates`
# with ``dcp' = NG * dcp`` and ``rank' = p * dcp + r`` picks its top-k
# unchanged. The owner of each head merges the ``NG`` parts' lists
# (`merge_packed_candidates`): the top-k of a union of disjoint top-k lists
# under one total order (score descending, ties to the lower block) is the
# top-k of the whole, so the merged candidates equal
# `msa_write_and_candidates_dcp`'s bit for bit.


def split_part_tables(block_tables: jax.Array, max_num_seqs: int, part, parts: int):
    """The block-table columns ``part, part + parts, ...`` of every request,
    ``[max_num_seqs * ceil(P / parts)]`` (past-the-end columns repeat the
    last one; `local_seq_lens` keeps them unread)."""
    tables = block_tables.reshape(max_num_seqs, -1)
    width = tables.shape[1]
    if width % parts == 0:
        # A dynamic index of the transposed table: ~2.3 us per layer less than
        # the column gather at 32 x 4096 entries (anvil, tpu7x).
        cols = tables.T.reshape(width // parts, parts, max_num_seqs)
        return jax.lax.dynamic_index_in_dim(cols, part, 1, keepdims=False).T.reshape(-1)
    cols = jnp.arange(-(-width // parts), dtype=jnp.int32) * parts + part
    return tables[:, jnp.minimum(cols, width - 1)].reshape(-1)


def split_candidates(
    index_q: jax.Array,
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
    part: int | jax.Array,
    parts: int,
    dcp: int,
    cache_heads: int,
    scale_cache: jax.Array | None = None,
    interpret: bool = False,
    index_q_rotated: bool = False,
) -> jax.Array:
    """Part `part` of `parts` of a decode step's local candidates, for every
    index head: ``index_q [T, H, D]`` (all ``H = parts * G`` index heads,
    unrotated) -> packed ``[H, T, 2 * topk]`` (`pack_candidates`) over this
    rank's columns ``c % parts == part``. `cache_heads` is ``G`` (the KV
    heads this rank's caches hold; it sets the 4-bit index scale row).
    Decode-sized steps only (the transposed indexer tiles). `index_q_rotated`
    as `candidates_dcp`'s."""
    num_tokens, num_heads, _ = index_q.shape
    rank = rank_array(rank)[0]
    part = rank_array(part)[0]
    block_size = msa.page_size(index_cache)
    max_num_seqs = seq_lens.shape[0]
    _, pos, _ = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    vrank, vdcp = part * dcp + rank, parts * dcp
    fp4 = scale_cache is not None
    if fp4:
        index_q = msa_fp4.rotate_queries_unless(index_q, index_q_rotated)
    lens = local_seq_lens(seq_lens, block_size=block_size, rank=vrank, dcp=vdcp)
    tables = split_part_tables(block_tables, max_num_seqs, part, parts)
    scores = msa.partial_block_scores(
        index_q,
        index_cache,
        lens,
        tables,
        cu_q_lens,
        distribution[2],
        shards=1,
        interpret=interpret,
        scale_cache=scale_cache,
        scale_row=msa_fp4.index_scale_row(cache_heads) if fp4 else None,
    )  # [H, T, P']
    scores = scores.reshape(num_heads * num_tokens, 1, -1)
    picks = dict(
        block_size=block_size,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        rank=vrank,
        dcp=vdcp,
        interpret=interpret,
    )
    depth = model_plan.value("dcp_candidates_slots")
    if slot_candidates_supported(scores.shape[-1], topk, depth):
        # Copies only the column chunks the rows see (a part's columns span
        # max-model-len): ~1 / 4 of them at a 200k context.
        packed = decode_candidates_packed(
            scores, jnp.tile(pos, num_heads), depth=depth, **picks
        )
    else:
        packed = pack_candidates(
            *local_candidates(scores, jnp.tile(pos, num_heads), **picks)
        )
    return packed.reshape(num_heads, num_tokens, -1)


def merge_packed_candidates(candidates: jax.Array, topk: int) -> jax.Array:
    """Packed top-k ``[T, 2 * topk]`` of ``n`` packed lists ``[n, T, 2 *
    topk]`` over disjoint blocks, in `local_candidates`' order (score
    descending, ties to the lower block; missing picks ``(-inf, -1)``)."""
    n, num_tokens, _ = candidates.shape
    s = candidates[..., :topk].transpose(1, 0, 2).reshape(num_tokens, n * topk)
    b = candidates[..., topk:].transpose(1, 0, 2).reshape(num_tokens, n * topk)
    real = s > _NEG_INF
    s_i, b_i = s[:, :, None], b[:, :, None]
    s_j, b_j = s[:, None, :], b[:, None, :]
    ahead = real[:, None, :] & ((s_j > s_i) | ((s_j == s_i) & (b_j < b_i)))
    place = jnp.where(real, jnp.sum(ahead, axis=2, dtype=jnp.int32), topk)
    hit = place[:, :, None] == jnp.arange(topk, dtype=jnp.int32)[None, None, :]
    out_s = jnp.max(jnp.where(hit, s_i, _NEG_INF), axis=1)
    out_b = jnp.max(jnp.where(hit, b_i, -1.0), axis=1)
    return jnp.concatenate([out_s, out_b], axis=-1)


def split_merge(
    parts_candidates: jax.Array, group: int | jax.Array, cache_heads: int, topk: int
) -> jax.Array:
    """This rank's candidates ``[T, G * 2 * topk]`` (as
    `msa_write_and_candidates_dcp` returns them) from every part's packed
    lists of every index head ``[parts, H, T, 2 * topk]``: group `group`
    owns index heads ``[group * G, (group + 1) * G)``."""
    parts, num_heads, num_tokens, width = parts_candidates.shape
    group = rank_array(group)[0]
    mine = jax.lax.dynamic_slice_in_dim(
        parts_candidates, group * cache_heads, cache_heads, axis=1
    )  # [parts, G, T, 2K]
    merged = [merge_packed_candidates(mine[:, h], topk) for h in range(cache_heads)]
    return jnp.concatenate(merged, axis=-1)


def _fp8_opt() -> str:
    """msa_prefill_fp8_opt (read when traced)."""

    return model_plan.value("msa_prefill_fp8_opt")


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
    interpret: bool = False,
    return_selected: bool = False,
    merge_to: tuple | None = None,
    pairs_heads_per_call: int = 0,
    pairs_fused_epilogue: bool = False,
    dcp_send=None,
) -> tuple[jax.Array, ...]:
    """Second half of the DCP forward: attend over the selected blocks this
    rank holds.

    With a 4-bit `kv_cache` pass its `scale_cache`; `q` must then be rotated
    (`msa_fp4.rotate_queries`) and the partial output is in the rotated
    basis (callers rotate their own queries before the gather and unrotate
    their own merged heads, a 1 / DCP share of the group's each).

    ``q [T, G * Hg, D]`` holds every query head of the group's ``G`` KV heads
    (KV head ``h`` owns query heads ``[h * Hg, (h + 1) * Hg)``), or ``[G * Hg,
    T, D]`` with `q_head_major`; ``candidates [dcp, T, G * 2 * topk]`` every
    rank's candidates, each list in pick order (`candidates_dcp`'s:
    `merge_head_candidates` with `in_pick_order`; at dcp 1 the one list is
    the selection, `local_selection`). Returns
    the partial head-major, as the kernel writes it, ``(out [G * Hg, T, D],
    lse [G * Hg, T] f32)``: the LSE merge reduce-scatters heads along the
    leading axis (`ops.msa.merge_head_partials`), or the merge's all-to-all
    sends each rank its block (`attend_and_merge`). With `return_selected`
    the merged selection ``[T, G, topk]`` int32 follows (MSA index reuse,
    `index_reuse`). With `merge_to` (dcp_fused_comms, `_attend_selected`)
    the all-to-all merge's inputs instead of the partial.
    `pairs_heads_per_call` (`msa_local_heads`, DCP 1 only):
    the page-major kernel (`_attend_pairs`) reads each KV head's queries from
    the whole q and writes one out, in calls of that many KV heads; 0 (the
    default) slices q per KV head and concatenates the outs.
    `pairs_fused_epilogue` (msa_pairs_fused_epilogue, with
    `pairs_heads_per_call`, 4-bit caches): where the steps run that in-place
    kernel on every prefill step (msa_prefill_pairs_always), out comes back
    final: ``[T, G * Hg * D]`` token-major rows, unrotated, rows with lse
    -inf zeroed (`msa_prefill_pairs_v2._kernel.epilogue`); elsewhere
    head-major as above (callers tell by ``out.ndim``).
    `dcp_send` as `_attend_selected`'s.
    """
    num_tokens = q.shape[1 if q_head_major else 0]
    rank = rank_array(rank)[0]
    block_size = msa.page_size(kv_cache)
    max_num_seqs = seq_lens.shape[0]
    block_tables_2d = block_tables.reshape(max_num_seqs, -1)
    pages_per_seq = block_tables_2d.shape[1]
    seq_id, pos, valid = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    # [T, G, topk]
    if dcp == 1:
        selected = local_selection(candidates[0], topk)
    else:
        selected = merge_head_candidates(
            candidates, topk, interpret, in_pick_order=model_plan.value("dcp_merge_net")
        )
    out = _attend_selected(
        q,
        kv_cache,
        selected,
        block_tables,
        (seq_id, pos, valid),
        num_tokens=num_tokens,
        rank=rank,
        block_size=block_size,
        pages_per_seq=pages_per_seq,
        dcp=dcp,
        sm_scale=sm_scale,
        scale_cache=scale_cache,
        q_head_major=q_head_major,
        interpret=interpret,
        merge_to=merge_to,
        pairs_heads_per_call=pairs_heads_per_call,
        pairs_fused_epilogue=pairs_fused_epilogue,
        dcp_send=dcp_send,
    )
    if return_selected:
        return (*out, selected)
    return out


def msa_attend_selected_dcp(
    q: jax.Array,
    kv_cache: jax.Array,
    selected: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    *,
    sm_scale: float,
    rank: int | jax.Array,
    dcp: int,
    scale_cache: jax.Array | None = None,
    q_head_major: bool = False,
    interpret: bool = False,
    merge_to: tuple | None = None,
    pairs_heads_per_call: int = 0,
    dcp_send=None,
    keys: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """`msa_attend_dcp` after the candidate merge: attend over the merged
    ``selected [T, G, topk]`` int32 (the same on every rank of the group; MSA
    index reuse hands a Full layer's to the Shared layers after it), or with
    `keys` (``selected`` None) over this rank's page keys of it, already in
    the `dcp_send` head order (`msa_dcp_heads.exchange_keys`)."""
    num_tokens = q.shape[1 if q_head_major else 0]
    rank = rank_array(rank)[0]
    block_size = msa.page_size(kv_cache)
    max_num_seqs = seq_lens.shape[0]
    block_tables_2d = block_tables.reshape(max_num_seqs, -1)
    pages_per_seq = block_tables_2d.shape[1]
    seq_id, pos, valid = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    return _attend_selected(
        q,
        kv_cache,
        selected,
        block_tables,
        (seq_id, pos, valid),
        num_tokens=num_tokens,
        rank=rank,
        block_size=block_size,
        pages_per_seq=pages_per_seq,
        dcp=dcp,
        sm_scale=sm_scale,
        scale_cache=scale_cache,
        q_head_major=q_head_major,
        interpret=interpret,
        merge_to=merge_to,
        pairs_heads_per_call=pairs_heads_per_call,
        dcp_send=dcp_send,
        keys=keys,
    )


def _attend_selected(
    q: jax.Array,
    kv_cache: jax.Array,
    selected: jax.Array,
    block_tables: jax.Array,
    tokens: tuple[jax.Array, jax.Array, jax.Array],
    *,
    num_tokens: int,
    rank: jax.Array,
    block_size: int,
    pages_per_seq: int,
    dcp: int,
    sm_scale: float,
    scale_cache: jax.Array | None,
    q_head_major: bool,
    interpret: bool,
    merge_to: tuple | None = None,
    pairs_heads_per_call: int = 0,
    pairs_fused_epilogue: bool = False,
    dcp_send=None,
    keys: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """The attention of `msa_attend_dcp` over a merged selection (or its page
    `keys`, as `msa_attend_selected_dcp` takes them).

    `merge_to` ``(axis, replicas)`` (dcp_fused_comms; a 4-bit decode step
    over several KV heads that `msa_attention_lse.one_call_decode`): the
    attention call also sends each rank its query heads' partials and
    returns the all-to-all merge's ``(parts [dcp, Hl, T, D], lse [dcp, T,
    Hl])`` (`msa_attention_lse.merge_inputs`), not the partial.

    `dcp_send` ``(DcpSend, order)`` (decode steps of 4-bit caches): the
    call's KV head ``h`` is the group's head ``order[h]`` (the kernel reads
    its query heads; the selections are ordered here), and it
    sends each head block of the partial to its owner rank
    (`msa_attention_lse._attention_call` `dcp_send`); the partial comes back
    in that head order, the received buffers after it. Not with
    `merge_to`."""
    seq_id, pos, valid = tokens
    send = None
    if dcp_send is not None:
        spec, order = dcp_send
        send = (spec, order, rank)
        if keys is None:
            selected = msa_dcp_send_merge.order_heads(selected, order)
    own_block = pos // block_size
    local_key = jnp.where(
        valid & (own_block % dcp == rank),
        seq_id * pages_per_seq + own_block // dcp,
        -1,
    )
    if keys is None:
        # Page keys (seq * pages_per_seq + logical block) of the selected
        # blocks this rank holds, as `msa.sparse_attention`; [T, G, topk].
        mine = (selected >= 0) & (selected % dcp == rank) & valid[:, None, None]
        keys = jnp.where(
            mine, seq_id[:, None, None] * pages_per_seq + selected // dcp, -1
        )
    num_heads = keys.shape[1]
    small = num_tokens <= DCP_SMALL_BATCH_TOKENS
    decode_opt = {}
    paired = (
        small
        and msa_attention_lse.decode_pair()
        and model_plan.value("msa_decode_pair_widths")
        and num_tokens <= msa_attention_lse._DECODE_MAX_TOKENS
    )
    # msa_decode_pair_lean: paired calls of at least `_LEAN_MIN_TOKENS` tokens
    # add the 6-page width, and 16-page groups from DCP 8 on.
    lean = paired and model_plan.value("msa_decode_pair_lean")
    if small:
        block_q = msa_attention.SMALL_BATCH_BLOCK_Q
        decode_opt = (
            msa_attention_lse.decode_opt()
            if num_tokens >= _DECODE_OPT_MIN_TOKENS
            else {}
        )
        pages_per_step = decode_opt.get(
            "pages_per_step",
            DECODE_PAIR_PAGES_PER_STEP
            if lean and dcp >= 8
            else _SMALL_BATCH_PAGES_PER_STEP,
        )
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
    if small:
        pair_widths = DECODE_PAIR_STEP_WIDTHS
        if lean and msa_attention_lse.decode_wide_widths(num_tokens):
            pair_widths = DECODE_PAIR_STEP_WIDTHS_LARGE
        common["step_widths"] = decode_opt.get(
            "step_widths", pair_widths if paired else DECODE_STEP_WIDTHS
        )
    # msa_wide_decode_max_tokens: decode batches up to that many tokens keep
    # the decode attention (no prefill tiles, page cache or page-major pairs).
    prefill_sized = num_tokens >= max(
        _MIN_CANDIDATE_TOKENS, msa_attention_lse.decode_max_tokens() + 1
    )
    if prefill_sized:  # prefill-sized steps only
        common["step_widths"] = msa_attention_lse.PREFILL_STEP_WIDTHS
        common["row_split"] = msa_attention_lse.PREFILL_ROW_SPLIT
        if msa_attention_lse.PREFILL_BLOCK_Q:
            common["block_q"] = msa_attention_lse.PREFILL_BLOCK_Q
        if msa_attention_lse.PREFILL_PAGES_PER_STEP:
            common["pages_per_step"] = msa_attention_lse.PREFILL_PAGES_PER_STEP
        if scale_cache is not None:
            common["page_cache_slots"] = msa_attention_lse.PREFILL_PAGE_CACHE_SLOTS
            common["page_cache_bf16"] = msa_attention_lse.PREFILL_PAGE_CACHE_BF16
        elif _fp8_opt():
            common["prefill_precision"] = _fp8_opt()
    table = page_table_lib.prefetch(block_tables, kv_cache.shape[0])
    args = (local_key, pos % block_size + 1, table)
    tiles = functools.partial(
        _attend_tiles,
        common=common,
        num_heads=num_heads,
        prefill=prefill_sized,
        # Decode: each token's request row, so the work list can carry the
        # pages (`msa_attention_lse._one_call_heads`).
        token_rows=(
            (seq_id * pages_per_seq, pages_per_seq)
            if small and msa_attention_lse.decode_packed_ids()
            else None
        ),
        dcp_send=send,
    )
    if merge_to is not None:
        if (
            scale_cache is None
            or not small
            or num_tokens >= _MIN_CANDIDATE_TOKENS
            or num_heads == 1
        ):
            raise ValueError(
                f"head merge in the attention call: a 4-bit decode step over "
                f"several KV heads, got {num_tokens} tokens, {num_heads} KV heads"
            )
        axis, replicas = merge_to
        # The same call `_attend_tiles` makes (packed ids included), merging.
        rows = {}
        if msa_attention_lse.decode_packed_ids():
            rows = dict(token_base=seq_id * pages_per_seq, row_words=pages_per_seq)
        return msa_attention_lse.msa_sparse_attention_lse_heads(
            q, kv_cache, keys, *args, head_major=True, **common,
            scale_cache=scale_cache, **rows,
            merge_to=(axis, dcp, replicas, interpret), merge_rank=rank,
        )  # fmt: skip
    if send is not None:
        if scale_cache is None or not small:
            raise ValueError("dcp_send: decode steps of a 4-bit cache")
        return tiles(q, kv_cache, keys, scale_cache, args)
    threshold = msa_prefill_pairs.threshold()
    if scale_cache is None or not prefill_sized or not threshold:
        return tiles(q, kv_cache, keys, scale_cache, args)
    msa_attention_lse._proof(
        "msa_prefill_pairs",
        "MSA prefill attention page-major in steps whose 16-token tiles hold "
        f"more than {threshold}x the pages their tokens select",
    )
    pairs = functools.partial(
        _attend_pairs,
        num_heads=num_heads,
        sm_scale=sm_scale,
        q_head_major=q_head_major,
        interpret=interpret,
        heads_per_call=pairs_heads_per_call,
    )
    if msa_prefill_pairs.always(threshold):
        # No cond with the tiles' head-major out: the fused epilogue's rows
        # may come back.
        return pairs(
            q, kv_cache, keys, scale_cache, args, fused_epilogue=pairs_fused_epilogue
        )
    # Page-major attention costs per selected pair, the tiles per page of
    # each tile's union: steps whose tokens share most pages keep the tiles.
    return jax.lax.cond(
        msa_attention_lse.union_inflation(
            keys, msa_prefill_pairs.PAIR_BLOCK, threshold, interpret=interpret
        ),
        lambda ops: pairs(*ops),
        lambda ops: tiles(*ops),
        (q, kv_cache, keys, scale_cache, args),
    )


def _attend_pairs_k27(
    q,
    kv_cache,
    keys,
    scale_cache,
    args,
    *,
    num_heads,
    sm_scale,
    q_head_major,
    interpret,
):
    """Route `_attend_pairs` through K27 (`msa_attention_k27`) across one or
    more KV heads (e.g. PP8 TP=1 G=4 with pt32), using per-head
    `msa_prefill_pairs` as K27's runtime cache-overflow fallback. Returns
    head-major ``(out [G * Hg, T, D], lse [G * Hg, T])``, or None when K27 is
    off or does not support these shapes."""
    lv = msa_attention_k27.levers()
    if lv is None or scale_cache is None:
        return None
    if "maxfree" not in msa_attention_lse.max_free_levers():
        return None
    precision = msa_attention_lse.prefill_precision_levers(None)
    if "qk8" not in precision or "pv8" in precision:
        return None
    if msa_attention_lse.PREFILL_PAGE_CACHE_BF16:
        return None
    cache_size = lv["k"] or msa_attention_lse.PREFILL_PAGE_CACHE_SLOTS
    if not cache_size:
        return None
    q_per_head = q.shape[0 if q_head_major else 1] // num_heads
    if q_per_head != 16:
        return None
    local_page, local_limit, table = args
    num_tokens = keys.shape[0]
    W = lv["w"]
    limit = msa_attention.MAX_TOKENS_PER_CALL
    step = limit - limit % W
    t_pad = ((num_tokens + W - 1) // W) * W
    if t_pad > step:
        t_pad = ((t_pad + step - 1) // step) * step
    elif lv["q"] == 3:
        t_pad = max(W, 1 << (t_pad - 1).bit_length())
    pad = t_pad - num_tokens
    step_eff = min(t_pad, step)
    eff_cache = min(cache_size, step_eff * keys.shape[-1])
    key_bound = page_table_lib.num_keys(table)
    if t_pad % step_eff or not msa_attention_k27.supported(
        step_eff, keys.shape[-1], q_per_head, eff_cache, key_bound, lv
    ):
        return None
    if lv["q"] == 3 and (
        (step_eff * keys.shape[-1]) & (step_eff * keys.shape[-1] - 1)
        or (step_eff * keys.shape[-1]) % 128
    ):
        return None
    sc, row0 = msa_fp4.split_scales(scale_cache)
    lp_pad = jnp.pad(local_page, (0, pad), constant_values=-1)
    ll_pad = jnp.pad(local_limit, (0, pad))
    k27_hm = bool(lv["h"])
    module = msa_prefill_pairs.kernel_module()
    outs = []
    for h in range(num_heads):
        heads = slice(h * q_per_head, (h + 1) * q_per_head)
        q_h = q[heads].transpose(1, 0, 2) if q_head_major else q[:, heads]
        q_h_pad = jnp.pad(q_h, ((0, pad), (0, 0), (0, 0)))
        sel_h_pad = jnp.pad(keys[:, h], ((0, pad), (0, 0)), constant_values=-1)

        def fallback(h=h, q_h=q_h):
            out, lse = module.msa_sparse_attention_lse_pairs(
                q_h,
                kv_cache,
                keys[:, h],
                local_page,
                local_limit,
                table,
                sm_scale=sm_scale,
                scale_cache=scale_cache,
                head=h,
                k_scale_row=2 * h,
                v_scale_row=2 * h + 1,
                q_head_major=False,
                interpret=interpret,
            )
            if k27_hm:
                return (
                    jnp.pad(out, ((0, 0), (0, pad), (0, 0))),
                    jnp.pad(lse, ((0, 0), (0, pad)), constant_values=-jnp.inf),
                )
            return (
                jnp.pad(out.transpose(1, 0, 2), ((0, pad), (0, 0), (0, 0))),
                jnp.pad(lse.T, ((0, pad), (0, 0)), constant_values=-jnp.inf),
            )

        res = msa_attention_k27.call(
            q_h_pad,
            kv_cache,
            sc,
            sel_h_pad,
            lp_pad,
            ll_pad,
            table,
            head=h,
            k_row=2 * h + row0,
            v_row=2 * h + 1 + row0,
            sm_scale=sm_scale,
            cache_size=cache_size,
            lv=lv,
            fallback=fallback,
            interpret=interpret,
        )
        if res is None:
            return None
        if k27_hm:
            o_h, l_h = res[0][:, :num_tokens], res[1][:, :num_tokens]
        else:
            o_h, l_h = (
                res[0][:num_tokens].transpose(1, 0, 2),
                res[1][:num_tokens].T,
            )
        outs.append((o_h, l_h))
    msa_attention_lse._proof(
        f"{msa_attention_k27.SLOT}:pairs",
        f"MSA prefill page-major K27 attention ({num_heads} KV heads) {lv}",
    )
    if num_heads == 1:
        return outs[0]
    return tuple(jnp.concatenate(x, axis=0) for x in zip(*outs))


def _attend_pairs(
    q,
    kv_cache,
    keys,
    scale_cache,
    args,
    *,
    num_heads,
    sm_scale,
    q_head_major,
    interpret,
    heads_per_call=0,
    fused_epilogue=False,
):
    """`_attend_selected` page-major (`msa_prefill_pairs`), KV head by KV head.
    `heads_per_call` (> 0, the v2 kernel, `msa_local_heads`): the KV heads'
    queries read from the whole q and their outputs written into one out
    (`msa_sparse_attention_lse_pairs_heads`), the same bits; with
    `fused_epilogue` its final token-major rows (`msa_attend_dcp`). With
    msa_prefill_pairs_v3, every KV head in one call when that kernel takes
    them together (token-major queries, 16 query heads a KV head). When
    msa_prefill_k27 is armed on a 4-bit max-free qk8 call, K27 runs per KV
    head with per-head pairs as its cache-overflow fallback."""
    k27_out = _attend_pairs_k27(
        q,
        kv_cache,
        keys,
        scale_cache,
        args,
        num_heads=num_heads,
        sm_scale=sm_scale,
        q_head_major=q_head_major,
        interpret=interpret,
    )
    if k27_out is not None:
        return k27_out
    q_per_head = q.shape[0 if q_head_major else 1] // num_heads
    module = msa_prefill_pairs.kernel_module()
    in_place = getattr(module, "msa_sparse_attention_lse_pairs_heads", None)
    if (
        in_place is not None
        and heads_per_call
        and num_heads > 1
        and num_heads % heads_per_call == 0
        and q_per_head % module._HEAD_ALIGN == 0
    ):
        local_page, local_limit, table = args
        return in_place(
            q,
            kv_cache,
            keys,
            local_page,
            local_limit,
            table,
            sm_scale=sm_scale,
            scale_cache=scale_cache,
            heads_per_call=heads_per_call,
            q_head_major=q_head_major,
            interpret=interpret,
            unpack_hoist=bool(model_plan.value("msa_prefill_pairs_unpack_hoist")),
            fused_epilogue=fused_epilogue,
        )
    if (
        msa_prefill_pairs.v3()
        and num_heads > 1
        and not q_head_major
        and q_per_head % 16 == 0
    ):
        return msa_prefill_pairs.msa_sparse_attention_lse_pairs(
            q,
            kv_cache,
            keys,
            *args,
            sm_scale=sm_scale,
            scale_cache=scale_cache,
            interpret=interpret,
        )
    outs = []
    for h in range(num_heads):  # KV head h owns query heads [h * Hg, (h + 1) * Hg)
        heads = slice(h * q_per_head, (h + 1) * q_per_head)
        outs.append(
            msa_prefill_pairs.kernel_module().msa_sparse_attention_lse_pairs(
                q[heads] if q_head_major else q[:, heads],
                kv_cache,
                keys[:, h],
                *args,
                sm_scale=sm_scale,
                scale_cache=scale_cache,
                head=h,
                k_scale_row=2 * h,
                v_scale_row=2 * h + 1,
                q_head_major=q_head_major,
                interpret=interpret,
            )
        )
    if num_heads == 1:
        return outs[0]
    return tuple(jnp.concatenate(x, axis=0) for x in zip(*outs))


def _attend_tiles(
    q,
    kv_cache,
    keys,
    scale_cache,
    args,
    *,
    common,
    num_heads,
    prefill,
    token_rows=None,
    dcp_send=None,
):
    """`_attend_selected` by query tiles over their pages' unions
    (`msa_attention_lse`); `token_rows` as
    `msa_attention_lse.msa_sparse_attention_lse_heads`'."""
    tiers = (
        msa_attention_lse.adaptive_tiers()
        if scale_cache is not None and prefill and common.get("page_cache_slots")
        else []
    )
    if tiers:
        # Several kernel configurations in the program; each call runs one,
        # by how wide its selections are (the others' outputs are not
        # computed).
        msa_attention_lse._proof(
            msa_attention_lse.ADAPTIVE_SLOT,
            "MSA prefill tiles per call: "
            + "; ".join(
                f"> {threshold} pages per "
                + (
                    f"{common['block_q']}-token tile"
                    if stat == "mean"
                    else f"widest sampled {common['block_q']}-token tile"
                )
                + f" -> block_q {kw['block_q']}, "
                f"tile pages {kw['page_cache_tile_pages']}"
                + (
                    f", pages per step {kw['pages_per_step']}"
                    if "pages_per_step" in kw
                    else ""
                )
                + (f", widths {kw['step_widths']}" if "step_widths" in kw else "")
                for threshold, kw, stat in tiers
            ),
        )

        def attend(kw):
            def run(operands):
                q_, kv_, keys_, sc_, *args_ = operands
                if num_heads == 1:
                    return msa_attention_lse.msa_sparse_attention_lse(
                        q_,
                        kv_,
                        keys_[:, 0],
                        *args_,
                        head=0,
                        head_major=True,
                        **kw,
                        **msa._fp4_attention_kwargs(sc_),
                    )
                return msa_attention_lse.msa_sparse_attention_lse_heads(
                    q_, kv_, keys_, *args_, head_major=True, **kw, scale_cache=sc_
                )

            return run

        operands = (q, kv_cache, keys, scale_cache, *args)
        if len(tiers) == 1 and tiers[0][2] == "mean":
            threshold, wide_kw, _ = tiers[0]
            return jax.lax.cond(
                msa_attention_lse.wide_selection(keys, common["block_q"], threshold),
                attend(dict(common, **wide_kw)),
                attend(common),
                operands,
            )

        # More tiers: nested two-branch conds, the last tier outermost. A
        # lax.switch over three or more kernels makes the served compiler
        # inline the attention code into every layer instead of sharing it
        # (prefill programs 4-7x more bundles, wide prefill steps ~10%
        # slower); two-branch conds keep it shared.
        def nest(i):
            if i == 0:
                return lambda tier_ops: attend(common)(tier_ops[1])
            kw = tiers[i - 1][1]
            return lambda tier_ops: jax.lax.cond(
                tier_ops[0] >= i,
                lambda o: attend(dict(common, **kw))(o[1]),
                nest(i - 1),
                tier_ops,
            )

        index = msa_attention_lse.adaptive_tier(keys, common["block_q"], tiers)
        return nest(len(tiers))((index, operands))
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
        # KV head h's K / V scales are scale-page rows 2h / 2h + 1. Only this
        # (served, 4-bit) call takes the work list's page ids.
        rows = {}
        if token_rows is not None:
            rows = dict(token_base=token_rows[0], row_words=token_rows[1])
        return msa_attention_lse.msa_sparse_attention_lse_heads(
            q,
            kv_cache,
            keys,
            *args,
            head_major=True,
            **common,
            scale_cache=scale_cache,
            **rows,
            **(
                {}
                if dcp_send is None
                else dict(dcp_send=dcp_send[0], send_ids=dcp_send[1:])
            ),
        )
    if dcp_send is not None:
        raise ValueError("dcp_send: a 4-bit cache of several KV heads")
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


def gather_by_permute(x: jax.Array, rank: jax.Array, axis: str, dcp: int) -> jax.Array:
    """Every rank's `x` in rank order, ``[dcp, *x.shape]``, by ``dcp - 1``
    collective permutes (rank ``r`` gets rank ``r + s``'s `x` from shift
    ``s``). For decode-sized operands of a DCP pair (two cores of one
    chip): each XLA all-gather there blocks the TensorCore for its latency
    (3.2 us per layer at c4 b3, j-c71e5160). Across chips (DCP 8) the
    permutes' starts cost more than the all-gather (c64 twin j-f92f5540)."""
    out = jnp.zeros((dcp, *x.shape), x.dtype)
    out = jax.lax.dynamic_update_index_in_dim(out, x, rank, 0)
    for shift in range(1, dcp):
        perm = [(src, (src - shift) % dcp) for src in range(dcp)]
        received = jax.lax.ppermute(x, axis, perm)
        out = jax.lax.dynamic_update_index_in_dim(
            out, received, (rank + shift) % dcp, 0
        )
    return out


def all_to_all_by_permute(
    x: jax.Array, rank: jax.Array, axis: str, dcp: int
) -> jax.Array:
    """`jax.lax.all_to_all` of ``x [dcp, ...]`` along its leading axis (block
    ``d`` goes to rank ``d``; block ``s`` of the result came from rank
    ``s``), by `gather_by_permute`'s permutes. For decode-sized blocks: each
    XLA all-to-all costs its latency on the TensorCore (~1.3 us per layer at
    c4 decode, j-c71e5160)."""
    out = jnp.zeros_like(x)
    own = jax.lax.dynamic_index_in_dim(x, rank, 0, False)
    out = jax.lax.dynamic_update_index_in_dim(out, own, rank, 0)
    for shift in range(1, dcp):
        perm = [(src, (src - shift) % dcp) for src in range(dcp)]
        send = jax.lax.dynamic_index_in_dim(x, (rank - shift) % dcp, 0, False)
        received = jax.lax.ppermute(send, axis, perm)
        out = jax.lax.dynamic_update_index_in_dim(
            out, received, (rank + shift) % dcp, 0
        )
    return out


def _exchange_partials(
    parts: jax.Array, lses: jax.Array, rank: jax.Array, axis: str, dcp: int
) -> tuple[jax.Array, jax.Array]:
    """`all_to_all_by_permute` of ``parts [dcp, Hl, T, D]`` and ``lses [dcp,
    T, Hl]`` f32 in one set of permutes: the LSEs' bits ride as one more uint16
    head row (a permute copies bytes; every permute start costs ~1 us on the
    TensorCore at decode, c4 twin j-6bbe97e2)."""
    num_ranks, num_heads, num_tokens, head_dim = parts.shape
    if parts.dtype.itemsize != 2 or 2 * num_heads > head_dim:
        raise ValueError(
            f"16-bit partials with 2 * heads <= head_dim, got {parts.dtype} "
            f"{parts.shape}"
        )
    # As 16-bit integers: float copies may canonicalize NaN or flush
    # subnormal bit patterns (the LSE halves are arbitrary bits).
    words = jax.lax.bitcast_convert_type(parts, jnp.uint16)
    if model_plan.value("dcp_lse_planes"):
        init_logger(__name__).warning_once(
            "dcp_lse_planes=1 on: DCP partial LSEs exchanged as lane planes"
        )
        return _exchange_partials_planes(words, parts.dtype, lses, rank, axis, dcp)
    bits = jax.lax.bitcast_convert_type(lses, jnp.uint16)  # [dcp, T, Hl, 2]
    bits = bits.reshape(num_ranks, 1, num_tokens, 2 * num_heads)
    bits = jnp.pad(bits, ((0, 0), (0, 0), (0, 0), (0, head_dim - 2 * num_heads)))
    both = all_to_all_by_permute(
        jnp.concatenate([words, bits], axis=1), rank, axis, dcp
    )
    bits = both[:, num_heads, :, : 2 * num_heads].reshape(
        num_ranks, num_tokens, num_heads, 2
    )
    return (
        jax.lax.bitcast_convert_type(both[:, :num_heads], parts.dtype),
        jax.lax.bitcast_convert_type(bits, lses.dtype),
    )


def _exchange_partials_planes(
    words: jax.Array, dtype, lses: jax.Array, rank: jax.Array, axis: str, dcp: int
) -> tuple[jax.Array, jax.Array]:
    """`_exchange_partials` (dcp_lse_planes) with each LSE's
    low and high 16 bits in two lane planes (lanes ``[0, Hl)`` and ``[Hl,
    2 Hl)``) of the extra row, not interleaved: the receiver joins two
    contiguous lane slices with a shift and an or, where the interleaved
    pairs cost XLA a stride-2 lane slice (~5 us per layer at c48 T=96,
    j-224a8aae). The same bits arrive."""
    num_ranks, num_heads, num_tokens, head_dim = words.shape
    u = jax.lax.bitcast_convert_type(lses, jnp.uint32)  # [dcp, T, Hl]
    lo = (u & 0xFFFF).astype(jnp.uint16)
    hi = (u >> 16).astype(jnp.uint16)
    bits = jnp.concatenate([lo, hi], axis=-1)[:, None]  # [dcp, 1, T, 2 Hl]
    bits = jnp.pad(bits, ((0, 0), (0, 0), (0, 0), (0, head_dim - 2 * num_heads)))
    both = all_to_all_by_permute(
        jnp.concatenate([words, bits], axis=1), rank, axis, dcp
    )
    row = both[:, num_heads]
    lo = row[..., :num_heads].astype(jnp.uint32)
    hi = row[..., num_heads : 2 * num_heads].astype(jnp.uint32)
    return (
        jax.lax.bitcast_convert_type(both[:, :num_heads], dtype),
        jax.lax.bitcast_convert_type((hi << 16) | lo, lses.dtype),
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


# `attend_and_merge`'s `selection` (MSA index reuse, `index_reuse`):
# "candidates" takes the local candidates (the default program), "return"
# also returns the merged selection (a Full layer), "given" takes a merged
# selection instead of candidates (a Shared layer).
SELECTIONS = ("candidates", "return", "given")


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
    selection: str = "candidates",
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """The attention half of the DCP forward over one KV head, inside a
    ``shard_map`` over `axis` (the DCP group): this rank's head-major query
    heads ``q [Hl, T, D]`` (rotated for a 4-bit cache, then pass its
    `scale_cache` and `hadamard`) and packed ``candidates [T, 2 * topk]`` ->
    its heads' merged output ``[T, Hl * D]``.

    The query heads and candidates are all-gathered, `msa_attend_dcp` runs
    over the group's heads, and each rank's head block of the partial and
    its LSEs go to their owner by all-to-all for `merge_partials`. As XLA
    collectives in one program they move the head-major buffers as laid out;
    torch's all-to-all of them cost ~890 us per layer at 8K tokens (c4 twin,
    j-c60806bf).

    MSA index reuse (`index_reuse`, `SELECTIONS`): with ``selection``
    "return" this rank's copy of the merged selection ``[T, 1, topk]`` int32
    follows the output (a Full layer); with "given", ``candidates`` is that
    merged selection (the same on every rank) and is attended as it is (a
    Shared layer: no candidate gather, no merge)."""
    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}, got {selection!r}")
    num_heads, num_tokens, head_dim = q.shape
    rank = rank_array(rank)[0]
    q_all = _gather_heads(q, rank, axis, dcp)
    # Decode-sized operands of a pair move by permutes (latency); a prefill
    # step's partials by XLA's all-to-all, which writes them in place.
    small = dcp == 2 and num_tokens <= DCP_SMALL_BATCH_TOKENS
    selected = None
    if selection == "given":
        out, lse = msa_attend_selected_dcp(
            q_all,
            kv_cache,
            candidates,
            seq_lens,
            block_tables,
            cu_q_lens,
            sm_scale=sm_scale,
            rank=rank,
            dcp=dcp,
            scale_cache=scale_cache,
            q_head_major=True,
            interpret=interpret,
        )
    else:
        if small:
            cand_all = gather_by_permute(candidates, rank, axis, dcp)
        else:
            cand_all = jax.lax.all_gather(candidates, axis, axis=0)
        out, lse, *rest = msa_attend_dcp(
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
            return_selected=selection == "return",
        )
        if rest:
            (selected,) = rest
    # Block r of each result came from rank r: its partial of this rank's heads.
    parts = out.reshape(dcp, num_heads, num_tokens, head_dim)
    lses = lse.reshape(dcp, num_heads, num_tokens).transpose(0, 2, 1)
    if small:
        parts, lses = _exchange_partials(parts, lses, rank, axis, dcp)
    else:
        parts = jax.lax.all_to_all(parts, axis, 0, 0, tiled=True)
        lses = jax.lax.all_to_all(lses, axis, 0, 0, tiled=True)
    merged = merge_partials(parts, lses, hadamard, interpret=interpret)
    if selected is not None:
        return merged, selected
    return merged
