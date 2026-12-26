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

import dataclasses
import functools
import typing

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_attention,
    msa_attention_lse,
    msa_fp4,
    msa_indexer,
    msa_prefill_pairs,
    msa_select,
    msa_write,
)
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

_NEG_INF = float("-inf")
# Below every forced score (`msa_select._FORCED_LOCAL_SCORE`, `_FORCED_INIT_SCORE`).
_UNFORCED_MAX = msa_select._FORCED_LOCAL_SCORE / 10
# The fewest tokens for which `local_candidates` picks a width per row block.
_MIN_CANDIDATE_TOKENS = 1024
# K21 "cw" (TPU_MINIMAX_M3_INDEXER_DECODE_K21): smaller batches pick their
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
# TPU_MINIMAX_M3_MSA_DECODE_OPT (`msa_attention_lse.decode_opt`) applies to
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


def _stk(layer, scale_share: int) -> dict:
    """The stacked-cache kwargs (`layer`, `scale_share`) for a callee, only
    with stacked caches: callees without them keep working per layer."""
    return {} if layer is None else dict(layer=layer, scale_share=scale_share)


def _lay(layer) -> dict:
    """The `layer` kwarg alone (index-cache readers: msa_indexer / msa block
    scores read the index pages' folded scales, no scale stack)."""
    return {} if layer is None else dict(layer=layer)


def _view(cache, layer):
    """A cache's per-layer shape for shape reads: with `layer`, the caches
    are ``[L, ...]`` layer stacks (the scale pages ``[L / scale_share, ...]``),
    each layer's view drops the leading dim."""
    if layer is None or cache is None:
        return cache
    return jax.ShapeDtypeStruct(cache.shape[1:], cache.dtype)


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


def _candidates_kernel_t(
    rank_ref,
    widths_ref,
    scores_ref,
    pos_ref,
    score_out_ref,
    block_out_ref,
    s_ref,
    *,
    block_size,
    topk,
    init_blocks,
    local_blocks,
    dcp,
    chunk,
    pretransposed,
):
    """`_candidates_kernel` with the row block transposed in VMEM: columns
    on sublanes, rows on lanes (``pos_ref [1, rows]``, outputs ``[topk,
    rows]``). Each pick's max and first index then reduce across vregs and
    sublanes on the VPU instead of across lanes on the XLU, which bound the
    row-major picks (~310 bundles per pick of a 256 x 128 block in the LLO).
    `pretransposed` scores already come as ``[columns, rows]``.

    Row block ``i`` scans only its first ``widths_ref[i]`` columns (a
    multiple of `chunk` covering every block its rows see): the scores span
    the whole max-model-len width, mostly past every row's context. One
    body loops over the width in `chunk`-column steps, so the code does not
    grow with the widths: with a body per static width (20 at 4,096
    columns, ~70k bundles), a 157k-context 8K-token pick took 970 us, and
    149 us with only the bodies up to its 768 columns compiled.

    The masked scores go to `s_ref` while the first pick folds them; every
    later pick reads them back, drops the previous pick and folds again:
    one pass per pick."""
    rank = rank_ref[0]
    num_chunks = widths_ref[pl.program_id(0)] // chunk
    rows = pos_ref.shape[1]
    num_visible = pos_ref[...] // block_size + 1  # [1, rows]
    # Each fold slot keeps the max of its columns and the first column
    # holding it; the slots of a chunk's sub-slices fold independently.
    slots = _FOLD_SLOTS if chunk % _FOLD_SLOTS == 0 else chunk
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

    def mask(j, acc):
        base = pl.multiple_of(j * chunk, chunk)
        if not pretransposed:
            block = scores_ref[:, pl.ds(base, chunk)].T
        for h in range(0, chunk, slots):
            if pretransposed:
                s = scores_ref[pl.ds(base + h, slots), :]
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
            s_ref[pl.ds(base + h, slots), :] = s
            acc = fold(acc, s, cols)
        return acc

    def pick(k, picked):
        picked = jnp.broadcast_to(picked, (slots, rows))

        def drop_and_fold(j, acc):
            base = pl.multiple_of(j * chunk, chunk)
            for h in range(0, chunk, slots):
                cols = iota + (base + h)
                s = s_ref[pl.ds(base + h, slots), :]
                s = jnp.where(cols == picked, _NEG_INF, s)
                s_ref[pl.ds(base + h, slots), :] = s
                acc = fold(acc, s, cols)
            return acc

        return emit(k, jax.lax.fori_loop(0, num_chunks, drop_and_fold, empty))

    picked = emit(0, jax.lax.fori_loop(0, num_chunks, mask, empty))
    jax.lax.fori_loop(1, topk, pick, picked)


# `_candidates_kernel_t` scans in steps of this many columns (AOT: ~51
# bundles per 128 x 256 step; 64- and 256-column steps measured 7% and 11%
# slower on a 157k-context 8K-token pick), and folds them into this many
# slots per row.
_PICK_CHUNK = 128
_FOLD_SLOTS = 32
_NO_COLUMN = 2**30

# Row blocks of a multiple of this many rows (a vreg's lanes) pick
# transposed (`_candidates_kernel_t`, `_merge_kernel_t`); smaller decode
# blocks would fill few lanes of each vreg.
_TRANSPOSED_ROWS = 128


def _pick_chunk(num_cols: int, pretransposed: bool) -> int:
    """`_candidates_kernel_t`'s scan step: `_PICK_CHUNK` columns, or for
    pretransposed scores the widest sublane-aligned step dividing
    `num_cols`; else the whole width in one step (token-major scores are
    sliced on lanes, which take only whole vregs)."""
    steps = (_PICK_CHUNK,) if not pretransposed else (_PICK_CHUNK, 64, 32, 16, 8)
    return next((c for c in steps if num_cols % c == 0), num_cols)


@functools.partial(
    jax.jit,
    static_argnames=(
        "block_size",
        "topk",
        "init_blocks",
        "local_blocks",
        "dcp",
        "block_rows",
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
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """This rank's top-k ``(scores [T, topk] f32, blocks [T, topk] i32)``.

    With `live_rows` (a traced count), only the row blocks holding rows
    ``[0, live_rows)`` are picked; the other rows' results are unset.

    ``scores [T, 1, P]`` are this rank's block scores (column ``c`` is global
    block ``c * dcp + rank``), or ``[P, T]`` transposed (the large tiles'
    layout in `msa_indexer`); forced blocks carry `msa_select`'s forced
    scores and missing picks are ``(-inf, -1)``.
    """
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
        # Each row block scans the fewest whole chunks holding every block
        # its rows see (a rank's blocks below n are among its first
        # ceil(n / dcp) columns). A decode batch scans the full width: its
        # scan is a few us, and picking a width would cost more. K21 "cw":
        # over a wide table (a 1M-token table at DCP 4 has 2,048 columns,
        # mostly past every request) it picks one as well: the same body, a
        # dynamic chunk count, so no code is added (~-10 us per layer at 128
        # and 256 decode rows, K21 mb1); row-major blocks are unchanged.
        chunk = _pick_chunk(num_cols, pretransposed)
        if num_tokens > _MIN_CANDIDATE_TOKENS or (
            num_cols > _K21_CW_MIN_COLS and "cw" in msa_indexer.decode_k21()
        ):
            last_pos = jnp.max(p.reshape(num_blocks, block_rows), axis=1)
            needed = -(-(last_pos // block_size + 1) // dcp)
            row_widths = jnp.minimum(-(-needed // chunk) * chunk, num_cols)
        else:
            row_widths = jnp.full((num_blocks,), num_cols, jnp.int32)
        kernel = functools.partial(
            _candidates_kernel_t, chunk=chunk, pretransposed=pretransposed, **params
        )
        operands = (rank_array(rank), row_widths, s, p.T)
        widths_spec = [pl.BlockSpec(memory_space=pltpu.SMEM)]
        pos_spec = pl.BlockSpec((1, block_rows), lambda i: (0, i))
        out_spec = pl.BlockSpec((topk, block_rows), lambda i: (0, i))
        out_dims = (topk, num_tokens + pad)
        scratch = [pltpu.VMEM((num_cols, block_rows), jnp.float32)]
    else:
        kernel = functools.partial(_candidates_kernel, **params)
        operands = (rank_array(rank), s, p)
        widths_spec = []
        pos_spec = pl.BlockSpec((block_rows, 1), lambda i: (i, 0))
        out_spec = pl.BlockSpec((block_rows, topk), lambda i: (i, 0))
        out_dims = (num_tokens + pad, topk)
        scratch = []
    picked_scores, picked_blocks = tight_vmem.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            *widths_spec,
            (
                pl.BlockSpec((num_cols, block_rows), lambda i: (0, i))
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
    )(*operands)
    if transposed:
        picked_scores, picked_blocks = picked_scores.T, picked_blocks.T
    return picked_scores[:num_tokens], picked_blocks[:num_tokens]


# `decode_candidates_packed`: rows per block (a vreg's lanes), columns per
# copy / transpose step, and column slots (one per sublane of 4 vregs).
_SLOT_ROWS = 128
_SLOT_CHUNK = 128
_SLOTS = 32


def _slot_candidates_kernel(
    rank_ref,
    pos_ref,
    scores_ref,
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
    loop_blocks=False,
    sentinel=False,
    scores_in_vmem=False,
    static_blocks=None,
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

    ``out_ref [rows, 2 * topk]``: `pack_candidates` of the picks.

    `loop_blocks` (pair 1, whole blocks): the blocks run in a loop rather than
    unrolled, so the code holds one block's passes (a parent kernel whose code is
    reloaded at every call). The same picks.

    `sentinel`: the same picks by shorter dependent chains. A row stops at a
    sentinel entry instead of a per-pick run-out reduction (`emit`), list
    columns and the block's column count are f32 (exact integers), every pass
    of a block runs one emit body, and later passes rescan only the 32-column
    groups a row sees. `scores_in_vmem` (with `sentinel`, whole blocks):
    ``scores_ref`` is in VMEM and its chunks are transposed from there
    (``raw_ref`` and ``sem`` unused).

    `static_blocks` (whole blocks): ``rank_ref[1]`` is a traced count of live
    blocks; the first `static_blocks` blocks run straight-line whatever it is,
    the live ones past them in a loop, and the other rows of ``out_ref`` are
    left unset."""
    rank = rank_ref[0]
    num_cols = scores_ref.shape[1]
    max_chunks = num_cols // _SLOT_CHUNK
    num_blocks = -(-num_rows // _SLOT_ROWS)
    live = static_blocks is not None
    num_live = rank_ref[1] if live else num_blocks
    straight = static_blocks if live else num_blocks
    groups = _SLOT_CHUNK // _SLOTS
    max_passes = -(-topk // depth)
    neg = jnp.float32(_NEG_INF)
    iota = jax.lax.broadcasted_iota(jnp.int32, (_SLOTS, _SLOT_ROWS), 0)
    if sentinel:
        # The lists' doubled columns (`emit`) as f32 (exact: below 2**24), so a
        # pick's lowest-column reduction is a chain of f32 mins.
        col2_iota = (2 * iota).astype(jnp.float32)
        no_col = jnp.float32(_NO_COLUMN)
    out_row = jax.lax.broadcasted_iota(jnp.int32, (topk, _SLOT_ROWS), 0)

    assert not loop_blocks or (pair == 1 and num_rows % _SLOT_ROWS == 0), (
        pair,
        num_rows,
    )
    assert not live or (not loop_blocks and num_rows % _SLOT_ROWS == 0), num_rows
    whole = loop_blocks or live
    assert not scores_in_vmem or (sentinel and num_rows % _SLOT_ROWS == 0), (
        sentinel,
        num_rows,
    )

    def row0_of(b):
        """A block's first row (lane), aligned for a static or a loop index b."""
        if isinstance(b, int):
            return b * _SLOT_ROWS
        return pl.multiple_of(b * _SLOT_ROWS, _SLOT_ROWS)

    def lanes_of(b):
        return pl.ds(row0_of(b), _SLOT_ROWS)

    # `sentinel`: chunks_ref holds each block's column count instead.
    for b in range(num_blocks):
        lanes = lanes_of(b)
        nv = pos_ref[:, lanes] // block_size + 1
        cols = jnp.maximum(nv - rank + dcp - 1, 0) // dcp
        if sentinel:
            # f32 (exact): an int32 lane max lowers to two dependent cross-lane reductions.
            chunks_ref[b] = jnp.max(cols.astype(jnp.float32)).astype(jnp.int32)
        else:
            chunks = jnp.minimum(-(-cols // _SLOT_CHUNK), max_chunks)
            chunks_ref[b] = jnp.max(chunks)

    def spans(b, width):
        """`sentinel`: block ``b``'s spans of ``width`` (a power of two)
        columns holding a column one of its rows sees (a shift: the count is
        not negative)."""
        last = (chunks_ref[b] + width - 1) >> (width.bit_length() - 1)
        return jnp.minimum(last, -(-num_cols // width))

    def num_chunks(b):
        return spans(b, _SLOT_CHUNK) if sentinel else chunks_ref[b]

    def copy(b, j):
        rows = _SLOT_ROWS if whole else min(_SLOT_ROWS, num_rows - b * _SLOT_ROWS)
        base = pl.multiple_of(j * _SLOT_CHUNK, _SLOT_CHUNK)
        return pltpu.make_async_copy(
            scores_ref.at[pl.ds(row0_of(b), rows), pl.ds(base, _SLOT_CHUNK)],
            raw_ref.at[j, pl.ds(0, rows)],
            sem.at[j],
        )

    def start(b):
        def body(j, carry):
            copy(b, j).start()
            return carry

        jax.lax.fori_loop(0, num_chunks(b), body, 0)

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

    empty_vals = (jnp.full((_SLOTS, _SLOT_ROWS), _NEG_INF, jnp.float32),) * depth
    if sentinel:
        empty = (empty_vals, (jnp.full((_SLOTS, _SLOT_ROWS), no_col, jnp.float32),) * depth)
    else:
        empty = (empty_vals, (jnp.full((_SLOTS, _SLOT_ROWS), _NO_COLUMN, jnp.int32),) * depth)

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

        def sentinel_step(carry):
            """`step` on doubled f32 columns (`col2`): a full slot's list is
            refilled from below by a sentinel just after its last entry (same
            score, column ``2 c + 1``); a row stops when the sentinel wins a
            pick, i.e. when the slot's unlisted scores could hold the next pick,
            with no per-pick reduction of its own."""
            vals, cols, fill_v, fill_c, pp, out_s, out_b, cnt, active, done, ts, tc = carry
            m = jnp.max(vals[0], axis=0, keepdims=True)
            c = jnp.min(jnp.where(vals[0] == m, cols[0], no_col), axis=0, keepdims=True)
            ci = c.astype(jnp.int32)
            real = m > _NEG_INF
            live = active & ~(real & ((ci & 1) == 1))
            at = live & (out_row == cnt)
            out_s = jnp.where(at, m, out_s)
            out_b = jnp.where(at, jnp.where(real, (ci >> 1) * dcp + rank, -1), out_b)
            # Ungated: a row that does not take this pick never reads its lists again.
            # Levels below the head shift for the previous pick only now (off
            # this pick's chain); the head shifts at once.
            vals = vals[:1] + tuple(
                jnp.where(pp, vals[i + 1] if i + 1 < depth else fill_v, vals[i])
                for i in range(1, depth)
            )
            cols = cols[:1] + tuple(
                jnp.where(pp, cols[i + 1] if i + 1 < depth else fill_c, cols[i])
                for i in range(1, depth)
            )
            pop = cols[0] == c
            vals = (jnp.where(pop, vals[1] if depth > 1 else fill_v, vals[0]),) + vals[1:]
            cols = (jnp.where(pop, cols[1] if depth > 1 else fill_c, cols[0]),) + cols[1:]
            ts = jnp.where(live, m, ts)
            tc = jnp.where(live, c, tc)
            cnt = cnt + live.astype(jnp.int32)
            finished = live & ((~real) | (cnt >= topk))
            done = done | finished
            active = live & (~finished)
            return vals, cols, fill_v, fill_c, pop, out_s, out_b, cnt, active, done, ts, tc

        carries = []
        for (vals, cols), blk in items:
            done = pos_state_ref[blk, 1, 1:2] > 0
            if sentinel:  # (fill_v, fill_c, previous pops): `sentinel_step`
                runout = (
                    jnp.where(vals[depth - 1] > _NEG_INF, vals[depth - 1], neg),
                    cols[depth - 1] + 1,
                    jnp.zeros((_SLOTS, _SLOT_ROWS), jnp.bool_),
                )
            else:  # (full, pops): `step`
                runout = (
                    vals[depth - 1] > _NEG_INF,
                    jnp.zeros((_SLOTS, _SLOT_ROWS), jnp.int32),
                )
            carries.append(
                (
                    vals,
                    cols,
                    *runout,
                    state_ref[blk, 0],
                    pos_state_ref[blk, 0],
                    pos_state_ref[blk, 1, 0:1],
                    ~done,
                    done,
                    state_ref[blk, 1, 0:1],
                    pos_state_ref[blk, 1, 2:3].astype(jnp.float32)
                    if sentinel
                    else pos_state_ref[blk, 1, 2:3],
                )
            )
        # Unrolled: Mosaic does not carry the [1, rows] lane state through
        # a loop (layouts differ in and out).
        for _ in range(topk):
            carries = [(sentinel_step if sentinel else step)(carry) for carry in carries]
        for carry, (_, blk) in zip(carries, items):
            out_s, out_b, cnt, _, done, ts, tc = carry[-7:]
            state_ref[blk, 0] = out_s
            pos_state_ref[blk, 0] = out_b
            state_ref[blk, 1, 0:1] = ts
            pos_state_ref[blk, 1, 0:1] = cnt
            pos_state_ref[blk, 1, 1:2] = done.astype(jnp.int32)
            if sentinel:
                pos_state_ref[blk, 1, 2:3] = tc.astype(jnp.int32)
                flag_ref[blk] = jnp.min(done.astype(jnp.float32)).astype(jnp.int32)
            else:
                pos_state_ref[blk, 1, 2:3] = tc
                flag_ref[blk] = jnp.min(done.astype(jnp.int32))

    def init_state(b):
        state_ref[b, 0] = jnp.full((topk, _SLOT_ROWS), _NEG_INF, jnp.float32)
        state_ref[b, 1] = jnp.full((topk, _SLOT_ROWS), _NEG_INF, jnp.float32)
        pos_state_ref[b, 0] = jnp.full((topk, _SLOT_ROWS), -1, jnp.int32)
        pos_state_ref[b, 1] = jnp.zeros((topk, _SLOT_ROWS), jnp.int32)

    def start_next(b):
        """The raw chunks are all read: copy the next block's meanwhile."""
        if scores_in_vmem:
            return
        if loop_blocks:
            pl.when(b + 1 < num_blocks)(lambda: start(b + 1))
        elif live and not (isinstance(b, int) and b + 1 < straight):
            if not (isinstance(b, int) and b + 1 >= num_blocks):
                pl.when(b + 1 < num_live)(lambda: start(b + 1))
        elif b + 1 < num_blocks:
            start(b + 1)

    def first_pass(b):
        num_chunks = chunks_ref[b]
        nv = pos_ref[:, lanes_of(b)] // block_size + 1
        par = b % pair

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

        init_state(b)
        lists = jax.lax.fori_loop(0, num_chunks, first, empty)
        start_next(b)
        return lists

    def later_passes(b):
        num_chunks = chunks_ref[b]
        par = b % pair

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

    def sentinel_first_lists(b):
        """Pass 0's slot lists of block ``b``: its chunks transposed, masked,
        stored to ``s_ref`` for later passes and inserted."""
        nv = pos_ref[:, lanes_of(b)] // block_size + 1
        par = b % pair

        def first(j, lists):
            if scores_in_vmem:
                base = pl.multiple_of(j * _SLOT_CHUNK, _SLOT_CHUNK)
                block = scores_ref[lanes_of(b), pl.ds(base, _SLOT_CHUNK)].T
            else:
                copy(b, j).wait()
                block = raw_ref[j].T
            for h in range(groups):
                base = j * _SLOT_CHUNK + h * _SLOTS
                s = slot_mask(
                    block[h * _SLOTS : (h + 1) * _SLOTS], iota + base, nv, rank,
                    dcp=dcp, init_blocks=init_blocks, local_blocks=local_blocks,
                )
                s_ref[par, pl.ds(pl.multiple_of(base, _SLOTS), _SLOTS), :] = s
                lists = insert(lists, s, col2_iota + (2 * base).astype(jnp.float32))
            return lists

        lists = jax.lax.fori_loop(0, spans(b, _SLOT_CHUNK), first, empty)
        start_next(b)
        return lists

    def sentinel_rescan_lists(b):
        """A later pass's slot lists of block ``b``: its stored scores after
        its last picks (``ts``, ``tc``), or empty lists once every row is
        done. Only the groups holding a column a row sees: past them every
        score is -inf, which no list takes."""
        par = b % pair
        ts = state_ref[b, 1, 0:1]
        tc = pos_state_ref[b, 1, 2:3].astype(jnp.float32)

        def rescan(g, lists):
            base = pl.multiple_of(g * _SLOTS, _SLOTS)
            s = s_ref[par, pl.ds(base, _SLOTS), :]
            col2 = col2_iota + (2 * base).astype(jnp.float32)
            later = (s < ts) | ((s == ts) & (col2 > tc))
            return insert(lists, jnp.where(later, s, _NEG_INF), col2)

        trips = jnp.where(flag_ref[b] == 0, spans(b, _SLOTS), 0)
        return jax.lax.fori_loop(0, trips, rescan, empty)

    def passes(blocks):
        """The passes over `blocks` before `finish`: `sentinel` runs up to
        `max_passes` passes while a row of one is unfinished, all with one
        emit (a finished block's emit changes nothing); else the first pass
        (`finish` runs a block's later ones)."""
        if not sentinel:
            emit([(first_pass(b), b) for b in blocks])
            return
        for b in blocks:
            init_state(b)
            flag_ref[b] = 0

        def again(p, carry):
            @pl.when(functools.reduce(jnp.logical_or, [flag_ref[b] == 0 for b in blocks]))
            def _():
                emit([
                    (jax.lax.cond(p == 0, functools.partial(sentinel_first_lists, b),
                                  functools.partial(sentinel_rescan_lists, b)), b)
                    for b in blocks
                ])

            return carry

        jax.lax.fori_loop(0, max_passes, again, 0)

    def finish(b):
        if not sentinel:
            later_passes(b)
        rows = _SLOT_ROWS if whole else min(_SLOT_ROWS, num_rows - b * _SLOT_ROWS)
        picks = jnp.concatenate(
            [
                state_ref[b, 0],
                pos_state_ref[b, 0].astype(jnp.float32),
                jnp.zeros((_SLOT_ROWS - 2 * topk, _SLOT_ROWS), jnp.float32),
            ],
            axis=0,
        ).T
        out_ref[pl.ds(row0_of(b), rows), :] = picks[:rows, : 2 * topk]

    if not scores_in_vmem:
        start(0)
    if loop_blocks:
        def block(b, carry):
            passes([b])
            finish(b)
            return carry

        jax.lax.fori_loop(0, num_blocks, block, 0)
        return
    for b0 in range(0, straight, pair):
        blocks = list(range(b0, min(b0 + pair, straight)))
        passes(blocks)
        for b in blocks:
            finish(b)
    if live:
        def live_block(b, carry):
            passes([b])
            finish(b)
            return carry

        jax.lax.fori_loop(straight, jnp.maximum(num_live, straight), live_block, 0)


def slot_candidates_supported(num_cols: int, topk: int, depth: int) -> bool:
    """Shapes `decode_candidates_packed` takes."""
    return depth > 0 and num_cols % _SLOT_CHUNK == 0 and 0 < 2 * topk <= _SLOT_ROWS


def _scores_operand(x, vmem):
    """`decode_candidates_packed`'s scores operand; `vmem` (KV_STACK): constrained to VMEM. Under the stacked caches
    XLA placed the block scores (the small / large cond's output) in HBM instead of VMEM, and the kernel re-read
    them over DMA (+1.7 us per layer, T48 / T64 mb j-6254a05d); same values either way."""
    if not vmem:
        return x
    from jax.experimental.pallas import tpu as pltpu  # noqa: PLC0415
    return pltpu.with_memory_space_constraint(x, pltpu.VMEM)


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
        "interpret",
        "scores_vmem",
        "static_rows",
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
    interpret: bool = False,
    scores_vmem: bool = False,
    live_rows: jax.Array | None = None,
    static_rows: int = 0,
) -> jax.Array:
    """``pack_candidates(*local_candidates(scores, pos, ...))`` (``[T, 2 *
    topk]`` f32, bit for bit) for token-major ``scores [T, 1, P]`` of a
    decode step (`slot_candidates_supported`), by `_slot_candidates_kernel`
    with slot lists `depth` deep (TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS).

    With `live_rows` (a traced count; ``T`` a multiple of `_SLOT_ROWS`) only
    the row blocks holding rows ``[0, live_rows)`` are picked, and the other
    rows' results are unset; the blocks holding rows ``[0, static_rows)`` run
    whatever `live_rows` is, as straight-line code."""
    num_rows, num_heads, num_cols = scores.shape
    if num_heads != 1:
        raise NotImplementedError(
            f"MSA block selection expects one index head per rank, got {num_heads}."
        )
    num_blocks = -(-num_rows // _SLOT_ROWS)
    static_blocks = None
    rank = rank_array(rank)
    if live_rows is not None:
        if num_rows % _SLOT_ROWS:
            raise ValueError(
                f"live_rows needs whole {_SLOT_ROWS}-row blocks, got {num_rows} rows"
            )
        static_blocks = max(1, min(-(-static_rows // _SLOT_ROWS), num_blocks))
        live = -(-jnp.asarray(live_rows, jnp.int32) // _SLOT_ROWS)
        live_blocks = jnp.clip(live, 1, num_blocks)
        rank = jnp.concatenate([rank[:1], live_blocks.reshape(1)])
    parts = decode_candidates_parts(
        num_rows, num_cols, block_size=block_size, topk=topk, init_blocks=init_blocks,
        local_blocks=local_blocks, dcp=dcp, depth=depth, pair=pair,
        static_blocks=static_blocks,
    )
    # Lanes past the rows see no block: every pick (-inf, -1), never stored.
    p = jnp.pad(
        pos, (0, parts["pos_lanes"] - num_rows), constant_values=-block_size
    )[None]
    return tight_vmem.pallas_call(
        parts["kern"],
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct((num_rows, 2 * topk), jnp.float32),
        scratch_shapes=list(parts["scratch"]),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=msa_select._VMEM_LIMIT_BYTES
        ),
        interpret=interpret,
        name="minimax_m3_msa_dcp_candidates",
    )(rank, p, _scores_operand(scores.reshape(num_rows, num_cols), scores_vmem))


def decode_candidates_parts(
    num_rows: int,
    num_cols: int,
    *,
    block_size: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    dcp: int,
    depth: int,
    pair: int = 2,
    loop_blocks: bool = False,
    sentinel: bool = False,
    scores_in_vmem: bool = False,
    static_blocks: int | None = None,
) -> dict:
    """`decode_candidates_packed`'s body for a parent kernel (MKB stage.run): kern(rank_smem [1], pos VMEM
    [1, pos_lanes] i32 (lanes past num_rows = -block_size), scores HBM/ANY [num_rows, num_cols],
    out VMEM [num_rows, 2 * topk] f32, *scratch). The served call uses the same body and scratch.
    loop_blocks: the blocks in a loop, one at a time (`_slot_candidates_kernel`;
    pair 1). sentinel / scores_in_vmem: `_slot_candidates_kernel`'s (the scores
    operand VMEM: no chunk copies). static_blocks: `_slot_candidates_kernel`'s
    (rank_smem [2]: rank, live blocks)."""
    num_blocks = -(-num_rows // _SLOT_ROWS)
    pair = 1 if loop_blocks else max(1, min(pair, num_blocks))
    kernel = functools.partial(
        _slot_candidates_kernel,
        num_rows=num_rows,
        block_size=block_size,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        dcp=dcp,
        depth=depth,
        pair=pair,
        loop_blocks=loop_blocks,
        sentinel=sentinel,
        scores_in_vmem=scores_in_vmem,
        static_blocks=static_blocks,
    )
    max_chunks = num_cols // _SLOT_CHUNK
    raw_chunks = 1 if scores_in_vmem else max_chunks
    scratch = (
        pltpu.VMEM((raw_chunks, _SLOT_ROWS, _SLOT_CHUNK), jnp.float32),
        pltpu.VMEM((pair, num_cols, _SLOT_ROWS), jnp.float32),
        pltpu.VMEM((num_blocks, 2, topk, _SLOT_ROWS), jnp.float32),
        pltpu.VMEM((num_blocks, 2, topk, _SLOT_ROWS), jnp.int32),
        pltpu.SemaphoreType.DMA((max_chunks,)),
        pltpu.SMEM((num_blocks,), jnp.int32),
        pltpu.SMEM((num_blocks,), jnp.int32),
    )
    vmem = 4 * (raw_chunks * _SLOT_ROWS * _SLOT_CHUNK + pair * num_cols * _SLOT_ROWS
                + 4 * num_blocks * topk * _SLOT_ROWS + num_rows * 2 * topk)
    return dict(kern=kernel, scratch=scratch, pos_lanes=num_blocks * _SLOT_ROWS, vmem_bytes=vmem)


def slot_mask(s, col, nv, rank, *, dcp, init_blocks, local_blocks):
    """`_prefill_slot_kernel`'s first-pass mask of scores `s` at columns
    `col` for rows seeing `nv` blocks: invisible blocks (and any NaN / inf
    garbage there) -inf, the local / init blocks forced."""
    blocks = col * dcp + rank
    visible = blocks < nv
    s = jnp.where(visible, s, _NEG_INF)
    s = jnp.where(
        visible & (blocks >= nv - local_blocks), msa_select._FORCED_LOCAL_SCORE, s
    )
    return jnp.where(visible & (blocks < init_blocks), msa_select._FORCED_INIT_SCORE, s)


def slot_insert(lists, x, xc):
    """Insert scores `x` (columns `xc`, increasing between calls) into the
    slot lists ``(vals, cols)`` (`depth` levels each, best first; a strict
    ``>``, so ties keep the earlier, lower column)."""
    vals, cols = lists
    depth = len(vals)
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


def slot_pick(carry, *, topk, dcp, rank, out_row):
    """One pick of `_prefill_slot_kernel.emit` over a `_SLOT_ROWS`-lane
    block's slot lists: the best level-0 entry (lowest column on ties), popped;
    a row stops (`ran_out`) when it pops a full slot's last entry."""
    vals, cols, full, pops, out_s, out_b, cnt, active, done, ts, tc = carry
    depth = len(vals)
    neg = jnp.float32(_NEG_INF)
    m = jnp.max(vals[0], axis=0, keepdims=True)
    c = jnp.min(jnp.where(vals[0] == m, cols[0], _NO_COLUMN), axis=0, keepdims=True)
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


def _prefill_slot_kernel(
    rank_ref,
    groups_ref,
    scores_ref,
    pos_ref,
    score_out_ref,
    block_out_ref,
    s_ref,
    state_ref,
    pos_state_ref,
    flag_ref,
    *,
    block_size,
    topk,
    init_blocks,
    local_blocks,
    dcp,
    depth,
    pair,
    step,
):
    """`_slot_candidates_kernel`'s picks over a prefill tile class's
    transposed scores (``[columns, rows]``, as `msa_indexer` wrote them):
    the grid step's `pair` blocks of `_SLOT_ROWS` rows (lanes) each scan
    their first ``groups_ref[i] * _SLOTS`` columns (every block their rows
    see) once, keeping per row and column slot (column mod `_SLOTS`) the
    slot's `depth` best scores in pick order; further passes run only for
    rows whose slot ran out. ``score_out_ref / block_out_ref [topk, rows]``
    as `_candidates_kernel_t`'s outputs, bit for bit."""
    rank = rank_ref[0]
    num_steps = groups_ref[pl.program_id(0)] // step
    max_passes = -(-topk // depth)
    iota = jax.lax.broadcasted_iota(jnp.int32, (_SLOTS, _SLOT_ROWS), 0)
    out_row = jax.lax.broadcasted_iota(jnp.int32, (topk, _SLOT_ROWS), 0)

    insert = slot_insert

    empty = (
        (jnp.full((_SLOTS, _SLOT_ROWS), _NEG_INF, jnp.float32),) * depth,
        (jnp.full((_SLOTS, _SLOT_ROWS), _NO_COLUMN, jnp.int32),) * depth,
    )

    def emit(items):
        pick = functools.partial(
            slot_pick, topk=topk, dcp=dcp, rank=rank, out_row=out_row
        )

        carries = []
        for (vals, cols), b in items:
            done = pos_state_ref[b, 1, 1:2] > 0
            carries.append(
                (
                    vals,
                    cols,
                    vals[depth - 1] > _NEG_INF,
                    jnp.zeros((_SLOTS, _SLOT_ROWS), jnp.int32),
                    state_ref[b, 0],
                    pos_state_ref[b, 0],
                    pos_state_ref[b, 1, 0:1],
                    ~done,
                    done,
                    state_ref[b, 1, 0:1],
                    pos_state_ref[b, 1, 2:3],
                )
            )
        for _ in range(topk):
            carries = [pick(carry) for carry in carries]
        for carry, (_, b) in zip(carries, items):
            _, _, _, _, out_s, out_b, cnt, _, done, ts, tc = carry
            state_ref[b, 0] = out_s
            pos_state_ref[b, 0] = out_b
            state_ref[b, 1, 0:1] = ts
            pos_state_ref[b, 1, 0:1] = cnt
            pos_state_ref[b, 1, 1:2] = done.astype(jnp.int32)
            pos_state_ref[b, 1, 2:3] = tc
            flag_ref[b] = jnp.min(done.astype(jnp.int32))

    def first_pass(b):
        lanes = pl.ds(b * _SLOT_ROWS, _SLOT_ROWS)
        nv = pos_ref[:, lanes] // block_size + 1

        def first(j, lists):
            for h in range(step):
                base = pl.multiple_of((j * step + h) * _SLOTS, _SLOTS)
                s = scores_ref[pl.ds(base, _SLOTS), lanes]
                col = iota + base
                s = slot_mask(
                    s, col, nv, rank, dcp=dcp, init_blocks=init_blocks,
                    local_blocks=local_blocks,
                )  # fmt: skip
                s_ref[b, pl.ds(base, _SLOTS), :] = s
                lists = insert(lists, s, col)
            return lists

        state_ref[b, 0] = jnp.full((topk, _SLOT_ROWS), _NEG_INF, jnp.float32)
        state_ref[b, 1] = jnp.full((topk, _SLOT_ROWS), _NEG_INF, jnp.float32)
        pos_state_ref[b, 0] = jnp.full((topk, _SLOT_ROWS), -1, jnp.int32)
        pos_state_ref[b, 1] = jnp.zeros((topk, _SLOT_ROWS), jnp.int32)
        return jax.lax.fori_loop(0, num_steps, first, empty)

    def finish(b):
        def again(p, carry):
            @pl.when(flag_ref[b] == 0)
            def _():
                ts = state_ref[b, 1, 0:1]
                tc = pos_state_ref[b, 1, 2:3]

                def rescan(j, lists):
                    for h in range(step):
                        base = pl.multiple_of((j * step + h) * _SLOTS, _SLOTS)
                        s = s_ref[b, pl.ds(base, _SLOTS), :]
                        col = iota + base
                        later = (s < ts) | ((s == ts) & (col > tc))
                        lists = insert(lists, jnp.where(later, s, _NEG_INF), col)
                    return lists

                emit([(jax.lax.fori_loop(0, num_steps, rescan, empty), b)])

            return carry

        jax.lax.fori_loop(1, max_passes, again, 0)
        lanes = pl.ds(b * _SLOT_ROWS, _SLOT_ROWS)
        score_out_ref[:, lanes] = state_ref[b, 0]
        block_out_ref[:, lanes] = pos_state_ref[b, 0]

    emit([(first_pass(b), b) for b in range(pair)])
    for b in range(pair):
        finish(b)


# `_prefill_rows_kernel`: rows per dense block (8 row tiles of 128 lanes, one
# vreg per column) and the columns per DMA chunk it streams.
_DENSE_TILES = 8
_DENSE_ROWS = _DENSE_TILES * _SLOT_ROWS
# Chunk buffers: one being scanned while the next ones arrive.
_RING = 3
# Columns per DMA piece and per scan trip (the last chunk's are dynamic).
_QUAD = 128


def _pow2(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


def _ahead(a, b):
    """Whether entry ``b = (score, column)`` comes before ``a`` in pick
    order: score descending, ties to the lower column."""
    return (b[0] > a[0]) | ((b[0] == a[0]) & (b[1] < a[1]))


def _exchange(a, b):
    """A comparator of the merge networks; ``None`` is an empty entry
    (after every real one), placed without a compare."""
    if b is None:
        return a, b
    if a is None:
        return b, a
    sw = _ahead(a, b)
    first = (jnp.where(sw, b[0], a[0]), jnp.where(sw, b[1], a[1]))
    second = (jnp.where(sw, a[0], b[0]), jnp.where(sw, a[1], b[1]))
    return first, second


def _first(a, b):
    if a is None or b is None:
        return b if a is None else a
    sw = _ahead(a, b)
    return jnp.where(sw, b[0], a[0]), jnp.where(sw, b[1], a[1])


def _bitonic_sort(x):
    """Sorts a bitonic list (a power-of-two length) into pick order."""
    x = list(x)
    n = len(x)
    m = n // 2
    while m:
        for start in range(0, n, 2 * m):
            for i in range(start, start + m):
                x[i], x[i + m] = _exchange(x[i], x[i + m])
        m //= 2
    return x


def _merge_lists(a, b, keep: int):
    """The first `keep` entries (a power of two) of two pick-ordered lists
    of one power-of-two length: all of them while they fit, else the
    better of each pair a[i], b[n-1-i] (the first n of the union, bitonic)."""
    n = len(a)
    if 2 * n <= keep:
        return _bitonic_sort(a + b[::-1])
    return _bitonic_sort([_first(a[i], b[n - 1 - i]) for i in range(n)])


def _prefill_rows_kernel(
    rank_ref,
    needed_ref,
    nv_min_ref,
    scores_ref,
    pos_ref,
    score_out_ref,
    block_out_ref,
    buf_ref,
    rescan_ref,
    sem,
    lv_ref,
    lc_ref,
    tv_ref,
    tc_ref,
    mv_ref,
    mc_ref,
    pick_v_ref,
    pick_c_ref,
    ev_ref,
    ec_ref,
    stage_v_ref,
    stage_c_ref,
    piece_ref,
    *,
    num_rows,
    chunk,
    block_size,
    topk,
    init_blocks,
    local_blocks,
    dcp,
    depth,
):
    """`_prefill_slot_kernel`'s picks, merged with rows dense in the vregs.

    A grid step takes `_DENSE_TILES` row blocks of `_SLOT_ROWS` rows and
    streams in (by DMA, `_RING - 1` chunks ahead) the chunks of `chunk`
    columns its rows see. Each row block keeps per row and column slot
    (column mod `_SLOTS`) the slot's `depth` best scores in pick order
    (`slot_insert`, columns on sublanes as `_prefill_slot_kernel`; the
    lists wait in VMEM between chunks, masks only where a quad of
    `_QUAD` columns holds an init, local or invisible block); merge
    networks join the slots of sublanes ``s, s + 8, ...`` into eight lists
    per row. Those lists are transposed (a sublane-strided load) so that
    each vreg holds one entry of all the step's rows (row block on
    sublanes): the last merges are elementwise. The picks are exact up to
    the first that is the last entry of a full slot (a slot may hold more
    scores below it); row blocks with such a row rescan the scores after
    its last exact pick (as `_prefill_slot_kernel`'s later passes) and take
    the rest of its picks from that pass."""
    step = pl.program_id(0)
    rank = rank_ref[0]
    keep = _pow2(topk)
    width = _pow2(depth)
    neg = jnp.float32(_NEG_INF)
    dense = (_DENSE_TILES, _SLOT_ROWS)
    slot_rows = (_SLOTS, _SLOT_ROWS)
    iota = jax.lax.broadcasted_iota(jnp.int32, slot_rows, 0)
    whole = num_rows % _DENSE_ROWS == 0
    needed = needed_ref[step]
    num_chunks = -(-needed // chunk)
    quads = chunk // _QUAD

    def piece(block, t, c, dst, sem_id, op):
        """`op` on the copy of row block `t`'s chunk `c` (none past the
        rows): the rescans'."""
        row0 = block * _DENSE_ROWS + t * _SLOT_ROWS
        cp = pltpu.make_async_copy(
            scores_ref.at[
                pl.ds(pl.multiple_of(c * chunk, chunk), chunk),
                pl.ds(pl.multiple_of(row0, _SLOT_ROWS), _SLOT_ROWS),
            ],
            dst,
            sem.at[sem_id],
        )
        if whole:
            op(cp)
        else:
            pl.when(row0 < num_rows)(lambda: op(cp))

    def chunk_copies(block, c, ring, block_needed, op):
        """`op` on the copies of grid step `block`'s chunk `c`, in pieces of
        `_QUAD` columns (the ones its rows see)."""
        for k in range(quads):
            col0 = c * chunk + k * _QUAD
            cols = pl.ds(pl.multiple_of(col0, _QUAD), _QUAD)
            dst = buf_ref.at[ring, pl.ds(k * _QUAD, _QUAD)]
            if whole:
                row0 = pl.multiple_of(block * _DENSE_ROWS, _DENSE_ROWS)
                src = scores_ref.at[cols, pl.ds(row0, _DENSE_ROWS)]
                copies = [
                    (
                        None,
                        pltpu.make_async_copy(
                            src, dst.at[:, pl.ds(0, _DENSE_ROWS)], sem.at[ring]
                        ),
                    )
                ]
            else:
                copies = []
                for t in range(_DENSE_TILES):
                    row0 = block * _DENSE_ROWS + t * _SLOT_ROWS
                    rows = pl.ds(pl.multiple_of(row0, _SLOT_ROWS), _SLOT_ROWS)
                    lanes = pl.ds(t * _SLOT_ROWS, _SLOT_ROWS)
                    copies.append(
                        (
                            row0,
                            pltpu.make_async_copy(
                                scores_ref.at[cols, rows],
                                dst.at[:, lanes],
                                sem.at[ring],
                            ),
                        )
                    )
            for row0, cp in copies:
                live = col0 < block_needed
                if row0 is not None:
                    live = live & (row0 < num_rows)
                pl.when(live)(lambda cp=cp: op(cp))

    def list_rows(t, lvl):
        return pl.ds(pl.multiple_of((t * depth + lvl) * _SLOTS, _SLOTS), _SLOTS)

    def empty_lists():
        return (
            (jnp.full(slot_rows, neg),) * depth,
            (jnp.full(slot_rows, _NO_COLUMN, jnp.int32),) * depth,
        )

    def scan(t, c, src, clean, lists, after=None):
        """`lists` with chunk `c` (`src`, ``[chunk, 128]`` of row block `t`)
        inserted, up to the last `_QUAD` columns the step's rows see."""
        nv = pos_ref[pl.ds(t, 1), :] // block_size + 1

        def quad(i, lists, clean):
            for h in range(_QUAD // _SLOTS):
                g = i * (_QUAD // _SLOTS) + h
                col = iota + (c * chunk + g * _SLOTS)
                x = src[pl.ds(pl.multiple_of(g * _SLOTS, _SLOTS), _SLOTS), :]
                if not clean:
                    x = slot_mask(
                        x, col, nv, rank, dcp=dcp, init_blocks=init_blocks,
                        local_blocks=local_blocks,
                    )  # fmt: skip
                if after is not None:
                    ts, tc = after
                    x = jnp.where((x < ts) | ((x == ts) & (col > tc)), x, neg)
                lists = slot_insert(lists, x, col)
            return lists

        trips = jnp.minimum(quads, (needed - c * chunk + _QUAD - 1) // _QUAD)
        if clean is None:
            # Only the quads holding an init block or a row's last (local or
            # invisible) blocks are masked.
            lo, hi = clean_quads(c, t, trips)
            lists = jax.lax.fori_loop(
                0, lo, functools.partial(quad, clean=False), lists
            )
            lists = jax.lax.fori_loop(
                lo, hi, functools.partial(quad, clean=True), lists
            )
            return jax.lax.fori_loop(
                hi, trips, functools.partial(quad, clean=False), lists
            )
        return jax.lax.fori_loop(0, trips, functools.partial(quad, clean=clean), lists)

    def clean_quads(c, t, trips):
        """The range of chunk `c`'s quads (of `trips`) whose blocks every
        row of row block `t` sees, none an init or local block."""
        col0 = c * chunk
        # Column j's block j * dcp + rank: init below `init_blocks`, local
        # (or invisible) from the row block's least nv - local_blocks.
        first = (jnp.maximum(init_blocks - rank, 0) + dcp - 1) // dcp
        end = (
            nv_min_ref[step * _DENSE_TILES + t] - local_blocks - rank + dcp - 1
        ) // dcp
        lo = jnp.clip((first - col0 + _QUAD - 1) // _QUAD, 0, trips)
        hi = jnp.clip((end - col0) // _QUAD, lo, trips)
        return lo, hi

    def fold_slots(t, lists):
        """Merge row block `t`'s slots ``s + 8 q`` (q < 4) into one list per
        sublane s, stored as ``tv/tc [t, entry]``; the first in pick order
        of its slots' last entries (empty for a slot that is not full) as
        ``ev/ec [t]`` (`exact_prefix`)."""
        vals, cols = lists
        quarters = range(_SLOTS // _DENSE_TILES)
        rows = [slice(q * _DENSE_TILES, (q + 1) * _DENSE_TILES) for q in quarters]
        parts = [
            [(vals[lvl][r], cols[lvl][r]) for lvl in range(depth)]
            + [None] * (width - depth)
            for r in rows
        ]
        while len(parts) > 1:
            parts = [
                _merge_lists(parts[i], parts[i + 1], keep)
                for i in range(0, len(parts), 2)
            ]
        last = None
        for r in rows:
            last = _first(last, (vals[depth - 1][r], cols[depth - 1][r]))
        for shift in (4, 2, 1):
            last = _first(last, tuple(pltpu.roll(x, shift, 0) for x in last))
        ev_ref[pl.ds(t, 1), :] = last[0][0:1]
        ec_ref[pl.ds(t, 1), :] = last[1][0:1]
        empty = (jnp.full(dense, neg), jnp.full(dense, _NO_COLUMN, jnp.int32))
        folded = parts[0] + [None] * (keep - len(parts[0]))
        for e, entry in enumerate(folded):
            r = pl.ds(pl.multiple_of((t * keep + e) * _DENSE_TILES, 8), _DENSE_TILES)
            entry = empty if entry is None else entry
            tv_ref[r, :] = entry[0]
            tc_ref[r, :] = entry[1]

    def transposed(ref, start, stride):
        return ref[pl.ds(start, _DENSE_TILES, stride=stride), :]

    def merged():
        """The first `topk` picks of every row, row block on sublanes."""
        stride = keep * _DENSE_TILES

        def src(q):
            return [
                (
                    transposed(tv_ref, e * 8 + q, stride),
                    transposed(tc_ref, e * 8 + q, stride),
                )
                for e in range(keep)
            ]

        lists = _DENSE_TILES
        half = 0
        while lists > 2:

            def body(m, carry, src=src, half=half):
                res = _merge_lists(src(2 * m), src(2 * m + 1), keep)
                for e, entry in enumerate(res):
                    r = pl.ds(pl.multiple_of((m * keep + e) * 8, 8), 8)
                    mv_ref[half, r, :] = entry[0]
                    mc_ref[half, r, :] = entry[1]
                return carry

            jax.lax.fori_loop(0, lists // 2, body, 0)
            lists //= 2

            def src(q, half=half):
                return [
                    (
                        mv_ref[
                            half, pl.ds(pl.multiple_of((q * keep + e) * 8, 8), 8), :
                        ],
                        mc_ref[
                            half, pl.ds(pl.multiple_of((q * keep + e) * 8, 8), 8), :
                        ],
                    )
                    for e in range(keep)
                ]

            half = 1 - half
        return _merge_lists(src(0), src(1), keep)

    def exact_prefix(picks):
        """Per row, how many of `picks` are exact: up to the first that is
        the last entry of a full slot list (`topk` when none is)."""
        best = (ev_ref[...], ec_ref[...])
        flagged = (best[0] > neg) & ~_ahead(best, picks[topk - 1])
        count = sum((~_ahead(p, best)).astype(jnp.int32) for p in picks[:topk])
        return jnp.where(flagged, count, topk)

    def store_picks(picks, n):
        for k, (v, c) in enumerate(picks[:topk]):
            pick_v_ref[pl.ds(k * 8, 8), :] = v
            pick_c_ref[pl.ds(k * 8, 8), :] = c
        pick_c_ref[pl.ds(topk * 8, 8), :] = n

    def load_picks():
        picks = [
            (pick_v_ref[pl.ds(k * 8, 8), :], pick_c_ref[pl.ds(k * 8, 8), :])
            for k in range(topk)
        ]
        return picks, pick_c_ref[pl.ds(topk * 8, 8), :]

    def prefetch(block, block_needed, ring0):
        """Start grid step `block`'s first `_RING - 1` chunks."""
        for c in range(_RING - 1):
            chunk_copies(
                block, c, (ring0 + c) % _RING, block_needed, lambda cp: cp.start()
            )

    def load_lists(t):
        return (
            tuple(lv_ref[list_rows(t, lvl), :] for lvl in range(depth)),
            tuple(lc_ref[list_rows(t, lvl), :] for lvl in range(depth)),
        )

    # First pass: chunk by chunk (`_RING - 1` in flight; the next grid
    # step's first ones while this one merges), row block by row block.
    @pl.when(step == 0)
    def _():
        piece_ref[0] = 0
        prefetch(0, needed, 0)

    base = piece_ref[0]
    for t in range(_DENSE_TILES):
        vals, cols = empty_lists()
        for lvl in range(depth):
            lv_ref[list_rows(t, lvl), :] = vals[lvl]
            lc_ref[list_rows(t, lvl), :] = cols[lvl]

    def first(c, carry):
        ring = (base + c) % _RING
        chunk_copies(step, c, ring, needed, lambda cp: cp.wait())
        chunk_copies(
            step, c + _RING - 1, (base + c + _RING - 1) % _RING, needed,
            lambda cp: cp.start(),
        )  # fmt: skip

        def tile(t, carry):
            src = buf_ref.at[
                ring, :, pl.ds(pl.multiple_of(t * _SLOT_ROWS, _SLOT_ROWS), _SLOT_ROWS)
            ]
            lists = scan(t, c, src, None, load_lists(t))
            for lvl in range(depth):
                lv_ref[list_rows(t, lvl), :] = lists[0][lvl]
                lc_ref[list_rows(t, lvl), :] = lists[1][lvl]
            return carry

        return jax.lax.fori_loop(0, _DENSE_TILES, tile, carry)

    jax.lax.fori_loop(0, num_chunks, first, 0)

    @pl.when(step + 1 < pl.num_programs(0))
    def _():
        prefetch(step + 1, needed_ref[step + 1], (base + num_chunks) % _RING)

    piece_ref[0] = base + num_chunks

    def fold(t, carry):
        fold_slots(t, load_lists(t))
        return carry

    jax.lax.fori_loop(0, _DENSE_TILES, fold, 0)
    picks = merged()
    store_picks(picks, exact_prefix(picks))

    def unfinished():
        """Bit t set: row block t has a row with inexact picks (one vector
        to scalar move for all of them)."""
        n = pick_c_ref[pl.ds(topk * 8, 8), :]
        rows = jnp.max((n < topk).astype(jnp.int32), axis=1, keepdims=True)
        tile_bit = jax.lax.broadcasted_iota(jnp.int32, rows.shape, 0)
        return jnp.sum(rows << tile_bit)

    def again(p, mask):
        @pl.when(mask != 0)
        def _():
            done, n = load_picks()
            ts, tc = done[0]
            for k in range(1, topk):
                ts = jnp.where(n > k, done[k][0], ts)
                tc = jnp.where(n > k, done[k][1], tc)
            # Row block t's thresholds on its lanes, broadcast over sublanes.
            pick_v_ref[pl.ds(topk * 8, 8), :] = ts
            pick_c_ref[pl.ds((topk + 1) * 8, 8), :] = tc

            def tile(t, carry):
                @pl.when(((mask >> t) & 1) != 0)
                def _():
                    after = (
                        jnp.broadcast_to(
                            pick_v_ref[pl.ds(topk * 8 + t, 1), :], slot_rows
                        ),
                        jnp.broadcast_to(
                            pick_c_ref[pl.ds((topk + 1) * 8 + t, 1), :], slot_rows
                        ),
                    )

                    def rescan(c, lists):
                        piece(step, t, c, rescan_ref, _RING, lambda cp: cp.start())
                        piece(step, t, c, rescan_ref, _RING, lambda cp: cp.wait())
                        return scan(t, c, rescan_ref, False, lists, after)

                    fold_slots(
                        t, jax.lax.fori_loop(0, num_chunks, rescan, empty_lists())
                    )

                return carry

            jax.lax.fori_loop(0, _DENSE_TILES, tile, 0)
            more = merged()
            n_more = exact_prefix(more)
            out = []
            for k in range(topk):
                v, c = done[k]
                for m in range(k + 1):
                    v = jnp.where((n <= k) & (n == m), more[k - m][0], v)
                    c = jnp.where((n <= k) & (n == m), more[k - m][1], c)
                out.append((v, c))
            store_picks(out, jnp.minimum(n + n_more, topk))

        return unfinished()

    # Later passes only for a grid step with inexact picks (one vector to
    # scalar move per pass).
    first_mask = unfinished()

    @pl.when(first_mask != 0)
    def _():
        jax.lax.fori_loop(1, -(-topk // depth), again, first_mask)

    picks, _ = load_picks()
    for k, (v, c) in enumerate(picks):
        stage_v_ref[pl.ds(k, _DENSE_TILES, stride=topk), :] = v
        stage_c_ref[pl.ds(k, _DENSE_TILES, stride=topk), :] = jnp.where(
            v > neg, c * dcp + rank, -1
        )
    for t in range(_DENSE_TILES):
        lanes = pl.ds(t * _SLOT_ROWS, _SLOT_ROWS)
        score_out_ref[:, lanes] = stage_v_ref[pl.ds(t * topk, topk), :]
        block_out_ref[:, lanes] = stage_c_ref[pl.ds(t * topk, topk), :]


def _rows_chunk(num_cols: int) -> int:
    return next(c for c in (512, 256, 128) if num_cols % c == 0)


def prefill_rows_supported(
    num_cols: int, num_tokens: int, topk: int, depth: int
) -> bool:
    """Scores `prefill_slot_candidates` takes with ``select="rows"``."""
    return (
        prefill_slot_candidates_supported(num_cols, topk, depth)
        and num_cols % _QUAD == 0
        and num_tokens % _SLOT_ROWS == 0
        and depth <= topk <= 16
    )


def _prefill_rows_candidates(
    scores, pos, *, block_size, topk, init_blocks, local_blocks, rank, dcp, depth,
    live_rows, interpret,
):  # fmt: skip
    """`prefill_slot_candidates`' picks by `_prefill_rows_kernel`."""
    num_cols, num_tokens = scores.shape
    if not prefill_rows_supported(num_cols, num_tokens, topk, depth):
        raise NotImplementedError(
            f"prefill rows candidates: {num_cols} columns, {num_tokens} rows, "
            f"topk {topk}, depth {depth}"
        )
    chunk = _rows_chunk(num_cols)
    num_blocks = -(-num_tokens // _DENSE_ROWS)
    rows = num_blocks * _DENSE_ROWS
    p = jnp.pad(pos, (0, rows - num_tokens))
    nv = (p // block_size + 1).reshape(num_blocks, _DENSE_ROWS)
    needed = jnp.clip(-(-jnp.max(nv, axis=1) // dcp), 1, num_cols).astype(jnp.int32)
    nv_min = jnp.min(nv.reshape(-1, _SLOT_ROWS), axis=1).astype(jnp.int32)
    grid = (
        num_blocks
        if live_rows is None
        else jnp.clip(-(-live_rows // _DENSE_ROWS), 1, num_blocks),
    )
    keep = _pow2(topk)
    kernel = functools.partial(
        _prefill_rows_kernel,
        num_rows=num_tokens,
        chunk=chunk,
        block_size=block_size,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        dcp=dcp,
        depth=depth,
    )
    out_spec = pl.BlockSpec((topk, _DENSE_ROWS), lambda i: (0, i))
    fold_rows = _DENSE_TILES * keep * _DENSE_TILES
    merge_rows = (_DENSE_TILES // 2) * keep * 8
    picked_scores, picked_blocks = tight_vmem.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec((_DENSE_TILES, _SLOT_ROWS), lambda i: (i, 0)),
        ],
        out_specs=[out_spec, out_spec],
        out_shape=[
            jax.ShapeDtypeStruct((topk, rows), jnp.float32),
            jax.ShapeDtypeStruct((topk, rows), jnp.int32),
        ],
        scratch_shapes=[
            # A row tile wider than the step's rows: -2% at 324k-token prefixes.
            pltpu.VMEM((_RING, chunk, _DENSE_ROWS + _SLOT_ROWS), jnp.float32),
            pltpu.VMEM((chunk, _SLOT_ROWS), jnp.float32),
            pltpu.SemaphoreType.DMA((_RING + 1,)),
            pltpu.VMEM((_DENSE_TILES * depth * _SLOTS, _SLOT_ROWS), jnp.float32),
            pltpu.VMEM((_DENSE_TILES * depth * _SLOTS, _SLOT_ROWS), jnp.int32),
            pltpu.VMEM((fold_rows, _SLOT_ROWS), jnp.float32),
            pltpu.VMEM((fold_rows, _SLOT_ROWS), jnp.int32),
            pltpu.VMEM((2, merge_rows, _SLOT_ROWS), jnp.float32),
            pltpu.VMEM((2, merge_rows, _SLOT_ROWS), jnp.int32),
            pltpu.VMEM(((topk + 1) * 8, _SLOT_ROWS), jnp.float32),
            pltpu.VMEM(((topk + 2) * 8, _SLOT_ROWS), jnp.int32),
            pltpu.VMEM((_DENSE_TILES, _SLOT_ROWS), jnp.float32),
            pltpu.VMEM((_DENSE_TILES, _SLOT_ROWS), jnp.int32),
            pltpu.VMEM((_DENSE_TILES * topk, _SLOT_ROWS), jnp.float32),
            pltpu.VMEM((_DENSE_TILES * topk, _SLOT_ROWS), jnp.int32),
            pltpu.SMEM((1,), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=msa_select._VMEM_LIMIT_BYTES,
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_prefill_slot_candidates_rows",
    )(
        rank_array(rank),
        needed,
        nv_min,
        scores,
        p.reshape(rows // _SLOT_ROWS, _SLOT_ROWS),
    )
    return picked_scores.T[:num_tokens], picked_blocks.T[:num_tokens]


def prefill_slot_candidates_supported(num_cols: int, topk: int, depth: int) -> bool:
    """Transposed class scores `prefill_slot_candidates` takes."""
    return depth > 0 and num_cols % _SLOTS == 0 and 0 < topk <= _SLOT_ROWS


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
        "select",
        "interpret",
    ),
)
def prefill_slot_candidates(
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
    select: str = "",
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """`local_candidates` of transposed ``scores [P, T]`` (bit for bit) by
    `_prefill_slot_kernel` with slot lists `depth` deep
    (TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS): ``(scores [T, topk],
    blocks [T, topk])``; with `live_rows`, rows past the live row blocks
    are unset. `select` (TPU_MINIMAX_M3_PREFILL_SLOT_SELECT): "rows" picks
    by `_prefill_rows_kernel` where `prefill_rows_supported` (same
    candidates bit for bit; the log line names the kernel that ran)."""
    num_cols, num_tokens = scores.shape
    if not prefill_slot_candidates_supported(num_cols, topk, depth):
        raise NotImplementedError(
            f"prefill slot candidates: {num_cols} columns, topk {topk}, depth {depth}"
        )
    if select not in ("", "rows"):
        raise ValueError(f"prefill slot candidates: unknown select {select!r}")
    if select and not prefill_rows_supported(num_cols, num_tokens, topk, depth):
        select = ""
    # Path proof in served logs: once per traced shape.
    init_logger(__name__).warning_once(
        "[prefill-slot-cand] on: depth=%d cols=%d rows=%d dcp=%d select=%s",
        depth,
        num_cols,
        num_tokens,
        dcp,
        select or "slots",
    )
    if select == "rows":
        return _prefill_rows_candidates(
            scores,
            pos,
            block_size=block_size,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            rank=rank,
            dcp=dcp,
            depth=depth,
            live_rows=live_rows,
            interpret=interpret,
        )
    pair = max(1, min(pair, -(-num_tokens // _SLOT_ROWS)))
    block_rows = pair * _SLOT_ROWS
    pad = -num_tokens % block_rows
    s = scores
    if pad and (live_rows is None or num_tokens < block_rows):
        s = jnp.pad(s, ((0, 0), (0, pad)))
    p = jnp.pad(pos, (0, pad))[None]
    num_blocks = (num_tokens + pad) // block_rows
    grid = (
        num_blocks
        if live_rows is None
        else jnp.clip(-(-live_rows // block_rows), 1, num_blocks),
    )
    # Scan steps of up to 128 columns (4 slot groups) dividing the width.
    step = next(g for g in (4, 2, 1) if (num_cols // _SLOTS) % g == 0)
    chunk = step * _SLOTS
    last_pos = jnp.max(p.reshape(num_blocks, block_rows), axis=1)
    needed = -(-(last_pos // block_size + 1) // dcp)
    groups = jnp.minimum(-(-needed // chunk) * chunk, num_cols) // _SLOTS
    kernel = functools.partial(
        _prefill_slot_kernel,
        block_size=block_size,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        dcp=dcp,
        depth=depth,
        pair=pair,
        step=step,
    )
    out_spec = pl.BlockSpec((topk, block_rows), lambda i: (0, i))
    picked_scores, picked_blocks = tight_vmem.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec((num_cols, block_rows), lambda i: (0, i)),
            pl.BlockSpec((1, block_rows), lambda i: (0, i)),
        ],
        out_specs=[out_spec, out_spec],
        out_shape=[
            jax.ShapeDtypeStruct((topk, num_tokens + pad), jnp.float32),
            jax.ShapeDtypeStruct((topk, num_tokens + pad), jnp.int32),
        ],
        scratch_shapes=[
            pltpu.VMEM((pair, num_cols, _SLOT_ROWS), jnp.float32),
            pltpu.VMEM((pair, 2, topk, _SLOT_ROWS), jnp.float32),
            pltpu.VMEM((pair, 2, topk, _SLOT_ROWS), jnp.int32),
            pltpu.SMEM((pair,), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",) if live_rows is None else ("arbitrary",),
            vmem_limit_bytes=msa_select._VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name="minimax_m3_msa_prefill_slot_candidates",
    )(rank_array(rank), groups.astype(jnp.int32), s, p)
    return picked_scores.T[:num_tokens], picked_blocks.T[:num_tokens]


@functools.partial(
    jax.jit,
    static_argnames=(
        "block_size",
        "topk",
        "init_blocks",
        "local_blocks",
        "dcp",
        "depth",
        "interpret",
    ),
)
def prefill_fused_fallback(
    scores: jax.Array,
    pos: jax.Array,
    picked_scores: jax.Array,
    picked_blocks: jax.Array,
    live_rows: jax.Array,
    *,
    block_size: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    rank: int | jax.Array,
    dcp: int,
    depth: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """`prefill_slot_candidates` of the TPU_MINIMAX_M3_INDEXER_FUSED_PICKS
    picks (`msa_indexer._kernel_v3`'s first slot-list pass over the class
    scores it wrote, ``picked_scores [topk, T]`` f32 and ``picked_blocks
    [2 * topk, T]`` s32 whose row `topk` is 1 for rows done in that pass):
    `_prefill_slot_kernel` reruns only the `_SLOT_ROWS`-row blocks of the
    live rows with a row not done, writing into the picks in place (a grid
    of one step re-picking block 0 when none is flagged: no conditional).
    A done row's first-pass picks are its final ones (later passes touch
    only rows still active), so ``(scores [T, topk], blocks [T, topk])``
    equal `prefill_slot_candidates`' bit for bit on the live rows."""
    num_cols, num_tokens = scores.shape
    if num_tokens % _SLOT_ROWS or not prefill_slot_candidates_supported(
        num_cols, topk, depth
    ):
        raise NotImplementedError(
            f"fused picks fallback: {num_cols} columns, {num_tokens} rows, topk {topk}"
        )
    num_blocks = num_tokens // _SLOT_ROWS
    done = picked_blocks[topk].reshape(num_blocks, _SLOT_ROWS)
    live_blocks = jnp.clip(-(-live_rows // _SLOT_ROWS), 1, num_blocks)
    flagged = (jnp.min(done, axis=1) == 0) & (
        jnp.arange(num_blocks, dtype=jnp.int32) < live_blocks
    )
    num_flagged = jnp.sum(flagged.astype(jnp.int32))
    ids = jnp.nonzero(flagged, size=num_blocks, fill_value=0)[0].astype(jnp.int32)
    p = pos.astype(jnp.int32)[None]
    step = next(g for g in (4, 2, 1) if (num_cols // _SLOTS) % g == 0)
    chunk = step * _SLOTS
    last_pos = jnp.max(p.reshape(num_blocks, _SLOT_ROWS), axis=1)
    needed = -(-(last_pos // block_size + 1) // dcp)
    groups = jnp.minimum(-(-needed // chunk) * chunk, num_cols) // _SLOTS
    kernel = functools.partial(
        _prefill_slot_kernel,
        block_size=block_size,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        dcp=dcp,
        depth=depth,
        pair=1,
        step=step,
    )

    def fallback_kernel(ids_ref, rank_ref, groups_ref, scores_ref, pos_ref, ps_in,
                        pb_in, *rest):  # fmt: skip
        del ids_ref, ps_in, pb_in
        kernel(rank_ref, groups_ref, scores_ref, pos_ref, *rest)

    def at_block(i, ids_ref):
        return (0, ids_ref[i])

    out_spec = pl.BlockSpec((topk, _SLOT_ROWS), at_block)
    out_scores, out_blocks = tight_vmem.pallas_call(
        fallback_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(jnp.maximum(num_flagged, 1),),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec((num_cols, _SLOT_ROWS), at_block),
                pl.BlockSpec((1, _SLOT_ROWS), at_block),
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=[out_spec, out_spec],
            scratch_shapes=[
                pltpu.VMEM((1, num_cols, _SLOT_ROWS), jnp.float32),
                pltpu.VMEM((1, 2, topk, _SLOT_ROWS), jnp.float32),
                pltpu.VMEM((1, 2, topk, _SLOT_ROWS), jnp.int32),
                pltpu.SMEM((1,), jnp.int32),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct(picked_scores.shape, jnp.float32),
            jax.ShapeDtypeStruct(picked_blocks.shape, jnp.int32),
        ],
        input_output_aliases={5: 0, 6: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=msa_select._VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name="minimax_m3_msa_prefill_fused_fallback",
    )(ids, rank_array(rank), groups[ids], scores, p, picked_scores, picked_blocks)
    return out_scores.T, out_blocks[:topk].T


def _prefill_candidates(
    scores, pos, *, depth, min_ctx=0, live_rows=None, select="", **kw
):
    """`local_candidates`, or `prefill_slot_candidates` for transposed
    class scores it takes. With ``min_ctx`` the slot kernel runs only when
    a live row's position reaches it (``lax.cond``; both pick the same
    candidates bit for bit, the slot lists win on long contexts only)."""
    if not (
        scores.ndim == 2
        and prefill_slot_candidates_supported(scores.shape[0], kw["topk"], depth)
    ):
        return local_candidates(scores, pos, live_rows=live_rows, **kw)

    def slot(s, p, lr):
        return prefill_slot_candidates(
            s, p, depth=depth, live_rows=lr, select=select, **kw
        )

    if min_ctx <= 0:
        return slot(scores, pos, live_rows)

    def base(s, p, lr):
        return local_candidates(s, p, live_rows=lr, **kw)

    live = pos
    if live_rows is not None:
        live = jnp.where(jnp.arange(pos.shape[0]) < live_rows, pos, -1)
    long_ctx = jnp.max(live) >= min_ctx
    if live_rows is None:
        return jax.lax.cond(
            long_ctx, lambda s, p: slot(s, p, None), lambda s, p: base(s, p, None),
            scores, pos,
        )
    return jax.lax.cond(long_ctx, slot, base, scores, pos, live_rows)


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
    if envs.TPU_MINIMAX_M3_DCP_MERGE_LANE_SELECT:
        # Same selection with the candidates on the reduced (minor) axis:
        # [rows, topk, dcp * topk] -> max over lanes. XLA lays the
        # [rows, dcp * topk, topk] form out badly at some row counts (32
        # rows: 3.5 us vs 0.4 us at 24); the values are identical.
        slot = jnp.arange(topk, dtype=jnp.int32)[None, :, None]
        return jnp.max(jnp.where(place[:, None, :] == slot, b[:, None, :], -1), axis=2)
    slot = jnp.arange(topk, dtype=jnp.int32)[None, None, :]
    return jnp.max(jnp.where(place[:, :, None] == slot, b_i, -1), axis=1)


def merge_candidates_t(candidates: jax.Array, topk: int) -> jax.Array:
    """`merge_head_candidates` of every rank's packed candidates with the
    tokens on lanes, ``[dcp, G * 2 * topk, T]`` -> selection ``[T, G, topk]``:
    `merge_candidates`' ranking with the candidates on the leading axes, so
    its [n, n, T] compares and reductions run whole vregs of tokens
    (TPU_MINIMAX_M3_DCP_CANDIDATES_T). The same selection."""
    dcp, width, num_tokens = candidates.shape
    out = []
    for g in range(width // (2 * topk)):
        base = g * 2 * topk
        s = candidates[:, base : base + topk].reshape(dcp * topk, num_tokens)
        b = (
            candidates[:, base + topk : base + 2 * topk]
            .astype(jnp.int32)
            .reshape(dcp * topk, num_tokens)
        )
        real = s > _NEG_INF
        s_i, b_i = s[:, None], b[:, None]
        s_j, b_j = s[None], b[None]
        ahead = real[None] & ((s_j > s_i) | ((s_j == s_i) & (b_j < b_i)))
        place = jnp.where(real, jnp.sum(ahead, axis=1, dtype=jnp.int32), topk)
        slot = jnp.arange(topk, dtype=jnp.int32)[:, None, None]
        out.append(jnp.max(jnp.where(place[None] == slot, b[None], -1), axis=1))
    return jnp.stack(out, axis=0).transpose(2, 0, 1)  # [T, G, topk]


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


def _merge_kernel_t(c_ref, o_ref, *, topk: int, f32_blocks: bool = False):
    """`_merge_kernel` with each rank's block transposed in VMEM: candidate
    slots on sublanes, tokens on lanes, so a head's ``dcp * topk``
    candidates are whole vreg rows of the ranks' blocks (no lane shuffles)
    and each pick reduces across vregs and sublanes on the VPU instead of
    across lanes on the XLU. ``c_ref [dcp, Bt, G * 2 * topk]``, ``o_ref
    [Bt, G * topk]``. `f32_blocks`: the blocks stay f32 (exact integers
    below 2**24), so the lowest-block reduction is a chain of f32 mins."""
    ranks = [c_ref[r].T for r in range(c_ref.shape[0])]  # [width, Bt] each
    out = _merge_ranks_t(ranks, topk=topk, f32_blocks=f32_blocks)
    o_ref[...] = (out.astype(jnp.int32) if f32_blocks else out).T


def _merge_ranks_t(ranks, *, topk: int, f32_blocks: bool = False):
    """`_merge_kernel_t`'s picks from each rank's transposed block ``[G * 2 *
    topk, Bt]``: ``[G * topk, Bt]`` (f32 when `f32_blocks`)."""
    width = ranks[0].shape[0]
    out = []
    for g in range(width // (2 * topk)):
        base = g * 2 * topk
        s = jnp.concatenate([c[base : base + topk] for c in ranks], axis=0)
        b = jnp.concatenate([c[base + topk : base + 2 * topk] for c in ranks], axis=0)
        if not f32_blocks:
            b = b.astype(jnp.int32)
        out.append(_merge_lists_t(s, b, topk))
    return jnp.concatenate(out, axis=0)


def _merge_lists_t(s: jax.Array, b: jax.Array, topk: int) -> jax.Array:
    """The `topk` picks ``[topk, Bt]`` of candidate slots ``s, b [n, Bt]``
    (scores, int32 or f32 block ids; tokens on lanes): best score, lowest
    block among its ties, then that block dropped; -1 past the candidates."""
    f32_blocks = b.dtype == jnp.float32
    no_block = jnp.float32(2**30) if f32_blocks else jnp.iinfo(jnp.int32).max
    out = []
    for _ in range(topk):
        best_score = jnp.max(s, axis=0, keepdims=True)  # [1, Bt]
        best = jnp.min(jnp.where(s == best_score, b, no_block), axis=0, keepdims=True)
        out.append(jnp.where(best_score > _NEG_INF, best, -1.0 if f32_blocks else -1))
        s = jnp.where(b == best, _NEG_INF, s)
    return jnp.concatenate(out, axis=0)


# Candidate words (TPU_MINIMAX_M3_HP_CANDIDATE_WORDS): a list's `topk` scores
# (their f32 bits), then its block ids two per int32 word (id k in the low
# half, id k + topk / 2 in the high half): 1.5 * topk words per list where
# `pack_candidates` sends 2 * topk. Exact for block ids in [-1,
# CANDIDATE_WORD_MAX_BLOCKS).
CANDIDATE_WORD_MAX_BLOCKS = 2**15


def candidate_words(candidates: jax.Array, topk: int) -> jax.Array:
    """`pack_candidates` lists ``[..., 2 * topk]`` -> candidate words
    ``[..., 3 * topk // 2]`` int32."""
    half = topk // 2
    scores = jax.lax.bitcast_convert_type(candidates[..., :topk], jnp.int32)
    ids = candidates[..., topk:].astype(jnp.int32)
    pairs = (ids[..., :half] & 0xFFFF) | (ids[..., half:] << 16)
    return jnp.concatenate([scores, pairs], axis=-1)


def _send_words_kernel(c_ref, o_ref, *, topk: int):
    """`candidate_words` of a block of tokens' lists, every head, slot-major:
    ``c_ref [Bt, G * 2 * topk]`` f32 -> ``o_ref [G, 1, 3 * topk // 2, Bt]``."""
    half = topk // 2
    lists = c_ref[...].T  # [G * 2 * topk, Bt]
    for g in range(o_ref.shape[0]):
        base = g * 2 * topk
        scores = jax.lax.bitcast_convert_type(lists[base : base + topk], jnp.int32)
        ids = lists[base + topk : base + 2 * topk].astype(jnp.int32)
        pairs = (ids[:half] & 0xFFFF) | (ids[half:] << 16)
        o_ref[g, 0] = jnp.concatenate([scores, pairs], axis=0)


# Tokens per block of `send_candidate_words`.
_SEND_WORDS_TOKENS = (512, 256, 128)


def send_candidate_words(
    candidates: jax.Array, topk: int, split: int, interpret: bool = False
) -> jax.Array | None:
    """Every head's `candidate_words` of the packed lists ``[T, G * 2 * topk]``
    for an all-to-all to the heads' owners: ``[G * split, 3 * topk // 2, T /
    split]`` int32, head ``g``'s share ``j`` of the tokens (consecutive) at
    ``g * split + j``, tokens on lanes. One pass, where XLA transposes the
    rows and then slices, converts and regroups them. None where no token
    block tiles a share."""
    num_tokens, lanes = candidates.shape
    num_heads = lanes // (2 * topk)
    part = num_tokens // split
    block_t = next((b for b in _SEND_WORDS_TOKENS if part % b == 0), None)
    if block_t is None or part * split != num_tokens:
        return None
    width = 3 * topk // 2
    blocks = part // block_t
    out = pl.pallas_call(
        functools.partial(_send_words_kernel, topk=topk),
        grid=(num_tokens // block_t,),
        in_specs=[pl.BlockSpec((block_t, lanes), lambda i: (i, 0))],
        out_specs=pl.BlockSpec(
            (num_heads, 1, width, block_t), lambda i: (0, i // blocks, 0, i % blocks)
        ),
        out_shape=jax.ShapeDtypeStruct((num_heads, split, width, part), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_send_words",
    )(candidates)
    return out.reshape(num_heads * split, width, part)


def _merge_words_kernel(c_ref, o_ref, *, topk: int):
    """`_merge_kernel_t` of one head's candidate words, slot-major: ``c_ref
    [dcp, 3 * topk // 2, Bt]`` (tokens on lanes, the candidates all-to-all's
    own layout, so no block is transposed), ``o_ref [Bt, topk]``."""
    dcp = c_ref.shape[0]
    s, b = [], []
    for r in range(dcp):
        s.append(jax.lax.bitcast_convert_type(c_ref[r, :topk], jnp.float32))
        pairs = c_ref[r, topk:]
        b += [jax.lax.shift_right_arithmetic(pairs << 16, 16)]
        b += [jax.lax.shift_right_arithmetic(pairs, 16)]
    s, b = jnp.concatenate(s, axis=0), jnp.concatenate(b, axis=0)
    o_ref[...] = _merge_lists_t(s, b, topk).T


# Tokens per grid step of `merge_candidate_words` (8-TC anvil, c48 DCP4 share
# of 4096 tokens: 8.13 us at 256, 6.57 at 512, 5.76 at 1024).
_MERGE_WORDS_BLOCK_TOKENS = 1024


def merge_candidate_words(
    words: jax.Array, topk: int, interpret: bool = False
) -> jax.Array:
    """`merge_head_candidates` of one head's `candidate_words` from every
    rank, slot-major ``[dcp, 3 * topk // 2, T]`` -> selection ``[T, topk]``."""
    dcp, width, num_tokens = words.shape
    block_t = min(
        _MERGE_WORDS_BLOCK_TOKENS,
        -(-num_tokens // _TRANSPOSED_ROWS) * _TRANSPOSED_ROWS,
    )
    pad = -num_tokens % block_t
    w = jnp.pad(words, ((0, 0), (0, 0), (0, pad)))
    out = pl.pallas_call(
        functools.partial(_merge_words_kernel, topk=topk),
        grid=((num_tokens + pad) // block_t,),
        in_specs=[pl.BlockSpec((dcp, width, block_t), lambda i: (0, 0, i))],
        out_specs=pl.BlockSpec((block_t, topk), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens + pad, topk), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_merge_words",
    )(w)
    return out[:num_tokens]


# Tests: `_merge_kernel_rank_t` drops pick 0 (place 0 counts as place 1).
_MUTATE_RANK = False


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
        if _MUTATE_RANK:
            place = jnp.maximum(place, 1)
        place = jnp.where(real, place, topk)
        for k in range(topk):
            out.append(jnp.max(jnp.where(place == k, b, -1), axis=0, keepdims=True))
    o_ref[...] = jnp.concatenate(out, axis=0).T


# Merges of at least this many candidates per token (DCP 8: 128) run
# `_merge_kernel`: `merge_candidates`' [rows, n, n] ranking and the relayouts
# of the [dcp, rows, 2 * topk] candidates into rows cost ~3 ms per layer in the
# c64 mixed step (32768 rows; j-c1444339). Narrower merges (DCP 2, as c4/c16/c48
# serve) keep the dense ranking, cheap at n = 32.
_KERNEL_MERGE_MIN_CANDIDATES = envs.TPU_MINIMAX_M3_DCP_MERGE_KERNEL_MIN_CANDIDATES
if _KERNEL_MERGE_MIN_CANDIDATES != 64:
    init_logger(__name__).warning(
        "TPU_MINIMAX_M3_DCP_MERGE_KERNEL_MIN_CANDIDATES=%d on: MSA DCP merges of "
        "at least that many candidates per token run as the Pallas merge kernel",
        _KERNEL_MERGE_MIN_CANDIDATES,
    )
_MERGE_BLOCK_TOKENS = 256


def merge_head_candidates(
    candidates: jax.Array, topk: int, interpret: bool = False
) -> jax.Array:
    """`merge_candidates` per KV head: ``[dcp, T, G * 2 * topk]`` (each
    rank's `pack_candidates` of its ``G`` heads, head-major) -> selection
    ``[T, G, topk]``."""
    dcp, num_tokens, width = candidates.shape
    num_heads = width // (2 * topk)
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


class _PickClass(typing.NamedTuple):
    """One tile class's picks: ``scores [n, topk]`` f32 and ``blocks [n,
    topk]`` s32 (row = the class's query row), and where each request's rows
    start (`msa_indexer.ClassScores`)."""

    scores: jax.Array
    blocks: jax.Array
    first_tile: jax.Array
    tile_start: jax.Array
    block_q: int


# `unfold_picks`: output tokens per tile, lanes per aligned window, and the
# most VMEM its one grid step may hold (both classes' picks, the factor rows,
# the output).
_UNFOLD_TILE = 128
_LANE = 128
_UNFOLD_MAX_VMEM = 32 << 20


def _unfold_vmem_bytes(classes, num_tokens: int, num_heads: int) -> int:
    picks = sum(2 * c.scores.size * 4 for c in classes)
    return picks + 8 * num_heads * num_tokens * 4 + num_tokens * _LANE * 4


def unfold_picks_ok(
    classes, num_tokens: int, num_heads: int, lanes: bool = False
) -> bool:
    """Whether `unfold_picks` takes these picks: both classes, whole lane
    blocks of picks, whole token tiles, every head's lists in one row, and a
    step that fits its VMEM bound (with `lanes`, the lanes kernel's lists
    scratch too: its bound when the lists are handed on untransposed)."""
    topk = classes[0].scores.shape[1]
    scratch = num_heads * 2 * topk * num_tokens * 4 if lanes else 0
    return (
        len(classes) == 2
        and _unfold_vmem_bytes(classes, num_tokens, num_heads) + scratch
        <= _UNFOLD_MAX_VMEM
        and all(c.scores.shape[0] % _LANE == 0 for c in classes)
        and num_heads * 2 * topk <= _LANE
        and topk % 4 == 0
        and num_tokens % _UNFOLD_TILE == 0
    )


def _unfold_kernel(
    first_ref, count_ref, start_ref, len_ref, large_ref, col_ref, row_ref,
    s0_ref, b0_ref, s1_ref, b1_ref, f_ref, o_ref, *, heads, topk, scaled,
):  # fmt: skip
    """`unfold_picks`: each output tile of tokens takes, per request and head
    crossing it, one run of its class's pick columns: two aligned lane blocks
    of both classes rotated to the run's first column (lane = token), clipped
    columns set to the class's first / last column, the fp8hl factor applied,
    then one transpose puts the tokens on sublanes and the head's lists in
    its lanes."""
    width = 2 * topk
    lane = jax.lax.broadcasted_iota(jnp.int32, (width, _LANE), 1)
    is_score = jax.lax.broadcasted_iota(jnp.int32, (width, _LANE), 0) < topk
    row = jax.lax.broadcasted_iota(jnp.int32, (_UNFOLD_TILE, heads * width), 0)
    out_lane = jax.lax.broadcasted_iota(jnp.int32, (_UNFOLD_TILE, heads * width), 1)
    classes = ((s0_ref, b0_ref), (s1_ref, b1_ref))

    def block(s_ref, b_ref, j):
        """Lane block `j` (clamped into the picks) as ``[2 topk, 128]``."""
        nb = s_ref.shape[1] // _LANE
        lanes = pl.ds(pl.multiple_of(jnp.clip(j, 0, nb - 1) * _LANE, _LANE), _LANE)
        return jnp.concatenate([s_ref[:, lanes], b_ref[:, lanes].astype(jnp.float32)])

    def rotated(lo, hi, r):
        """Lanes ``r ..`` of the two blocks ``lo | hi``."""
        shift = (_LANE - r) % _LANE
        sel = lane[: lo.shape[0]] < _LANE - r
        return jnp.where(sel, pltpu.roll(lo, shift, 1), pltpu.roll(hi, shift, 1))

    def edges(s_ref, b_ref):
        """The class's first and last column, ``[2 topk, 1]`` each."""
        last = s_ref.shape[1] - 1
        return (
            block(s_ref, b_ref, 0)[:, 0:1],
            block(s_ref, b_ref, last // _LANE)[:, last % _LANE : last % _LANE + 1],
        )

    edge = [edges(*c) for c in classes]

    def tile(i, carry):
        tok0 = i * _UNFOLD_TILE

        def segment(k, acc):
            start, length, large = start_ref[k], len_ref[k], large_ref[k] == 1
            in_seg = (row + tok0 >= start) & (row + tok0 < start + length)
            for h in range(heads):
                c = col_ref[k * heads + h] + tok0 - start
                kk = jnp.floor_divide(c, _LANE)
                r = c - kk * _LANE
                w = []
                for (sr, br), (v0, vn) in zip(classes, edge):
                    x = rotated(block(sr, br, kk), block(sr, br, kk + 1), r)
                    x = jnp.where(lane + c < 0, v0, x)
                    w.append(jnp.where(lane + c > sr.shape[1] - 1, vn, x))
                x = jnp.where(large, w[1], w[0])
                if scaled:
                    f0 = row_ref[k * heads + h] + tok0 - start
                    fk = jnp.floor_divide(f0, _LANE)
                    nb = f_ref.shape[1] // _LANE

                    def f_block(j, nb=nb):
                        j = pl.multiple_of(jnp.clip(j, 0, nb - 1) * _LANE, _LANE)
                        return f_ref[:, pl.ds(j, _LANE)]

                    f = rotated(f_block(fk), f_block(fk + 1), f0 - fk * _LANE)[0:1]
                    scale = large & is_score & (jnp.abs(x) < _UNFORCED_MAX)
                    x = jnp.where(scale, x * f, x)
                x = jnp.pad(x, ((h * width, (heads - 1 - h) * width), (0, 0))).T
                take = in_seg & (out_lane >= h * width) & (out_lane < (h + 1) * width)
                acc = jnp.where(take, x, acc)
            return acc

        first = first_ref[i]
        acc = jnp.zeros((_UNFOLD_TILE, heads * width), jnp.float32)
        acc = jax.lax.fori_loop(first, first + count_ref[i], segment, acc)
        o_ref[pl.ds(pl.multiple_of(tok0, _UNFOLD_TILE), _UNFOLD_TILE), :] = acc
        return carry

    jax.lax.fori_loop(0, o_ref.shape[0] // _UNFOLD_TILE, tile, 0)


def _unfold_kernel_lanes(
    first_ref, count_ref, start_ref, len_ref, large_ref, col_ref, row_ref,
    s0_ref, b0_ref, s1_ref, b1_ref, f_ref, o_ref, *acc, heads, topk, scaled,
):  # fmt: skip
    """`_unfold_kernel` with the lists built tokens-on-lanes: each tile's
    segment-head runs land in rows of ``acc_ref [G * 2 topk, T]`` (lane =
    token), and a tile is transposed once at the end, not once per segment
    and head. The first segment of every tile runs in a loop with no inner
    loop (tiles interleave), the rest (tiles a request starts in) after it.
    The same values as `_unfold_kernel`, bit for bit. Without the scratch
    ``acc``, ``o_ref`` is that ``[G * 2 topk, T]`` and nothing is
    transposed."""
    transposed = not acc
    acc_ref = o_ref if transposed else acc[0]
    width = 2 * topk
    lane = jax.lax.broadcasted_iota(jnp.int32, (width, _LANE), 1)
    tok_lane = jax.lax.broadcasted_iota(jnp.int32, (1, _UNFOLD_TILE), 1)
    is_score = jax.lax.broadcasted_iota(jnp.int32, (width, _LANE), 0) < topk
    classes = ((s0_ref, b0_ref), (s1_ref, b1_ref))
    tiles = acc_ref.shape[1] // _UNFOLD_TILE

    def block(s_ref, b_ref, j):
        nb = s_ref.shape[1] // _LANE
        lanes = pl.ds(pl.multiple_of(jnp.clip(j, 0, nb - 1) * _LANE, _LANE), _LANE)
        return jnp.concatenate([s_ref[:, lanes], b_ref[:, lanes].astype(jnp.float32)])

    def rotated(lo, hi, r):
        shift = (_LANE - r) % _LANE
        sel = lane[: lo.shape[0]] < _LANE - r
        return jnp.where(sel, pltpu.roll(lo, shift, 1), pltpu.roll(hi, shift, 1))

    def edges(s_ref, b_ref):
        last = s_ref.shape[1] - 1
        return (
            block(s_ref, b_ref, 0)[:, 0:1],
            block(s_ref, b_ref, last // _LANE)[:, last % _LANE : last % _LANE + 1],
        )

    edge = [edges(*c) for c in classes]

    def segment(i, k, acc):
        """Segment `k`'s runs into tile `i`'s lists ``acc [G * 2 topk, 128]``."""
        tok0 = i * _UNFOLD_TILE
        start, length, large = start_ref[k], len_ref[k], large_ref[k] == 1
        in_seg = (tok_lane + tok0 >= start) & (tok_lane + tok0 < start + length)
        out = []
        for h in range(heads):
            c = col_ref[k * heads + h] + tok0 - start
            kk = jnp.floor_divide(c, _LANE)
            r = c - kk * _LANE
            w = []
            for (sr, br), (v0, vn) in zip(classes, edge):
                x = rotated(block(sr, br, kk), block(sr, br, kk + 1), r)
                x = jnp.where(lane + c < 0, v0, x)
                w.append(jnp.where(lane + c > sr.shape[1] - 1, vn, x))
            x = jnp.where(large, w[1], w[0])
            if scaled:
                f0 = row_ref[k * heads + h] + tok0 - start
                fk = jnp.floor_divide(f0, _LANE)
                nb = f_ref.shape[1] // _LANE

                def f_block(j, nb=nb):
                    j = pl.multiple_of(jnp.clip(j, 0, nb - 1) * _LANE, _LANE)
                    return f_ref[:, pl.ds(j, _LANE)]

                f = rotated(f_block(fk), f_block(fk + 1), f0 - fk * _LANE)[0:1]
                scale = large & is_score & (jnp.abs(x) < _UNFORCED_MAX)
                x = jnp.where(scale, x * f, x)
            out.append(jnp.where(in_seg, x, acc[h * width : (h + 1) * width]))
        return jnp.concatenate(out) if heads > 1 else out[0]

    def cols(i):
        return pl.ds(pl.multiple_of(i * _UNFOLD_TILE, _UNFOLD_TILE), _UNFOLD_TILE)

    def first(i, carry):
        zero = jnp.zeros((heads * width, _UNFOLD_TILE), jnp.float32)
        acc_ref[:, cols(i)] = segment(i, first_ref[i], zero)
        return carry

    def rest(i, carry):
        def more(k, acc):
            return segment(i, k, acc)

        f = first_ref[i]
        acc_ref[:, cols(i)] = jax.lax.fori_loop(
            f + 1, f + count_ref[i], more, acc_ref[:, cols(i)]
        )
        return carry

    def emit(i, carry):
        rows = pl.ds(pl.multiple_of(i * _UNFOLD_TILE, _UNFOLD_TILE), _UNFOLD_TILE)
        o_ref[rows, :] = acc_ref[:, cols(i)].T
        return carry

    jax.lax.fori_loop(0, tiles, first, 0, unroll=_UNFOLD_UNROLL)
    jax.lax.fori_loop(0, tiles, rest, 0)
    if not transposed:
        jax.lax.fori_loop(0, tiles, emit, 0, unroll=_UNFOLD_UNROLL)


# `_unfold_kernel_lanes`: tiles a loop step of its straight-line passes.
_UNFOLD_UNROLL = 4


def unfold_picks(
    classes,
    is_large: jax.Array,
    cu_q_lens: jax.Array,
    row_scale: jax.Array | None,
    num_heads: int,
    num_tokens: int,
    *,
    interpret: bool = False,
    lanes: bool = False,
    transposed: bool = False,
) -> jax.Array:
    """`_class_candidates`' packed candidates ``[T, G * 2 * topk]`` from the
    two classes' picks (TPU_MINIMAX_M3_INDEXER_UNFOLD_PICKS), bit for bit: a
    request's tokens of one head take consecutive columns of its class's
    picks (``first_tile * block_q + row - tile_start``, its folded rows
    consecutive), so each token tile copies a run per request and head
    crossing it (`_unfold_kernel`), clipped into the class as the gather is;
    the padding tokens after the last request are a run of the last request
    slot. ``row_scale`` (PrefillOpt fp8hl) rescales the large class's
    unforced scores per folded row, as the gather path does. `lanes`
    (TPU_MINIMAX_M3_INDEXER_UNFOLD_LANES): `_unfold_kernel_lanes`, the same
    bits. `transposed` (with `lanes`): the kernel's tokens-minor lists, so the
    result is the transpose of a ``[G * 2 * topk, T]`` array (for consumers
    that read the tokens on lanes, `merge_candidates_t`)."""
    if transposed and not lanes:
        raise ValueError("unfold_picks: transposed lists need lanes")
    topk = classes[0].scores.shape[1]
    max_num_seqs = cu_q_lens.shape[0] - 1
    total = num_tokens
    real = cu_q_lens[-1:]
    # Requests, then the padding tokens (as the last request slot does).
    seg_seq = jnp.arange(max_num_seqs + 1, dtype=jnp.int32).at[-1].set(max_num_seqs - 1)
    start = jnp.concatenate([cu_q_lens[:-1], real])
    length = jnp.concatenate([cu_q_lens[1:] - cu_q_lens[:-1], total - real])
    large = msa_indexer.lookup(is_large, seg_seq).astype(jnp.int32)
    head = jnp.arange(num_heads, dtype=jnp.int32)[None, :]
    rows0 = num_heads * start[:, None] + head * length[:, None]  # fold layout
    col = []
    for cls in classes:
        tile_start = msa_indexer.lookup(cls.tile_start, seg_seq)[:, None]
        first_tile = msa_indexer.lookup(cls.first_tile, seg_seq)[:, None]
        col.append(first_tile * cls.block_q + rows0 - tile_start)
    col = jnp.where(large[:, None] == 1, col[1], col[0]).reshape(-1)
    tiles = total // _UNFOLD_TILE
    tok0 = jnp.arange(tiles, dtype=jnp.int32) * _UNFOLD_TILE
    count = functools.partial(jnp.searchsorted, method="compare_all")
    first = count(start + length, tok0, side="right").astype(jnp.int32)
    last = count(start, tok0 + _UNFOLD_TILE, side="left").astype(jnp.int32)
    scaled = row_scale is not None
    factor = (
        jnp.pad(row_scale[None], ((0, 7), (0, 0)))
        if scaled
        else jnp.zeros((8, _LANE), jnp.float32)
    )
    kernel = functools.partial(
        _unfold_kernel_lanes if lanes else _unfold_kernel,
        heads=num_heads,
        topk=topk,
        scaled=scaled,
    )
    width = num_heads * 2 * topk
    scratch = []
    if lanes and not transposed:
        scratch = [pltpu.VMEM((width, total), jnp.float32)]
    out_shape = (width, total) if transposed else (total, width)
    picks = [x.T for c in classes for x in (c.scores, c.blocks)]  # lane-dense
    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=7,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 5,
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=scratch,
        ),
        out_shape=jax.ShapeDtypeStruct(out_shape, jnp.float32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_unfold_vmem_bytes(classes, total, num_heads)
            + (width * total * 4 if scratch else 0)
            + (16 << 20),
        ),
        interpret=interpret,
        name="minimax_m3_msa_dcp_unfold_picks",
    )(
        first, last - first, start, length, large, col, rows0.reshape(-1), *picks,
        factor,
    )  # fmt: skip
    return out.T if transposed else out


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
    fused_picks: dict | None = None,
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
    causal: msa_indexer.CausalPages | None = None,
) -> jax.Array:
    """Packed candidates ``[T, G * 2 * topk]`` (`pack_candidates` per head,
    head-major) of a prefill-sized step: each `msa_indexer` tile class picks
    in the layout it scored in, and only the picks go back to token order.
    Gathering the classes' ``[P, columns]`` scores to ``[T, P]`` first (a
    concatenate, column gather and transpose, ~110 us per layer at c48)
    moved 32x the bytes, which the transposing pick kernel then turned back.

    ``index_q [T, G, D]``: ``G > 1`` heads are folded into each request's
    query rows (`msa.fold_index_heads`), as `msa.partial_block_scores` does;
    `msa.HeadMajorQueries` are folded from their gather (`msa.fold_head_major`).

    `fused_picks` (TPU_MINIMAX_M3_INDEXER_FUSED_PICKS: `prefill_slot_candidates`'
    arguments, `msa_indexer.FusedPicks`): the large class picks in its
    scoring kernel where it can (`msa_indexer.fused_picks_fit`), the rows a
    slot ran out for by `prefill_fused_fallback`; same candidates bit for bit.
    """
    num_tokens, num_heads, _ = index_q.shape
    if isinstance(index_q, msa.HeadMajorQueries):
        folded, rows = msa.fold_head_major(index_q, local_lens, cu_q_lens, interpret)
        folded = folded[:, None]
    elif num_heads == 1:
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
        **_lay(layer),
    )
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    max_num_seqs = q_lens.shape[0]
    seq_of_token = jnp.minimum(seq_id, max_num_seqs - 1)

    def positions(tile_seq, tile_row0, block_q):
        # A column's query row sits at offset o of its request's folded rows,
        # token o mod q_len of it: position = len - q_len + o mod q_len.
        per_tile = functools.partial(msa_indexer.lookup, index=tile_seq)
        row = tile_row0[:, None] + jnp.arange(block_q, dtype=jnp.int32)[None, :]
        offset = row - per_tile(folded_cu[:-1])[:, None]
        q_len = jnp.maximum(per_tile(q_lens), 1)[:, None]
        return (per_tile(seq_lens)[:, None] - q_len + offset % q_len).reshape(-1)

    # TPU_MINIMAX_M3_INDEXER_CAUSAL_CLAMP: the large tiles' page bound
    # (ignored with the flag off).
    large_kw = {"causal": causal, "fp8hl": True}
    if fused_picks is not None:
        # TPU_MINIMAX_M3_INDEXER_FUSED_PICKS: the large class's kernel runs
        # the slot lists' first pass and picks as it scores.
        large_kw["picks"] = msa_indexer.FusedPicks(
            pos_fn=functools.partial(positions, block_q=plan.large_block_q),
            **fused_picks,
        )
    classes = []
    for scored, block_q, transposed in (
        (plan.small(), plan.small_block_q, not plan.token_major),
        (plan.large(**large_kw), plan.large_block_q, True),
    ):
        col_pos = positions(scored.tile_seq, scored.tile_row0, block_q)
        # A class's scores are padded to its worst-case tile count (the large
        # class: 66 tiles of 512 at 8K tokens for ~14 real ones); pick in
        # its live tiles only.
        if scored.picks is not None:
            s, b = prefill_fused_fallback(
                scored.scores,
                col_pos,
                *scored.picks,
                scored.num_tiles * block_q,
                interpret=interpret,
                **fused_picks,
            )
        else:
            s, b = candidates(
                scored.scores if transposed else scored.scores[:, None, :],
                col_pos,
                live_rows=scored.num_tiles * block_q,
            )
        classes.append(_PickClass(s, b, scored.first_tile, scored.tile_start, block_q))
        large_scale = scored.row_scale
    if envs.TPU_MINIMAX_M3_INDEXER_UNFOLD_PICKS and unfold_picks_ok(
        classes,
        num_tokens,
        num_heads,
        lanes=envs.TPU_MINIMAX_M3_INDEXER_UNFOLD_LANES
        and not envs.TPU_MINIMAX_M3_DCP_CANDIDATES_T,
    ):
        return unfold_picks(
            classes, plan.is_large, cu_q_lens, large_scale, num_heads, num_tokens,
            interpret=interpret,
            lanes=envs.TPU_MINIMAX_M3_INDEXER_UNFOLD_LANES
            or envs.TPU_MINIMAX_M3_DCP_CANDIDATES_T,
            transposed=envs.TPU_MINIMAX_M3_DCP_CANDIDATES_T,
        )  # fmt: skip
    return _gather_picks(
        classes, plan.is_large, rows, seq_of_token, large_scale, num_heads, num_tokens
    )


def _gather_picks(
    classes, is_large, rows, seq_of_token, large_scale, num_heads, num_tokens
):
    """`_class_candidates`' packed candidates ``[T, G * 2 * topk]``: each head's
    and token's picks gathered from its class (`_PickClass`), at folded row
    ``rows [G, T]`` of request ``seq_of_token [T]``."""
    picks, cols = [], []
    for cls in classes:
        picks.append(pack_candidates(cls.scores, cls.blocks))
        block_q = cls.block_q
        # Each head's and token's column in this class (`_class_scores`).
        start = msa_indexer.lookup(cls.tile_start, seq_of_token)[None]
        off = rows - start
        col = (
            msa_indexer.lookup(cls.first_tile, seq_of_token)[None] + off // block_q
        ) * block_q
        cols.append(jnp.clip(col + off % block_q, 0, picks[-1].shape[0] - 1))
    # A head's and token's picks: its large-class column if its request is
    # large, else its small-class one.
    col = jnp.where(
        msa_indexer.lookup(is_large, seq_of_token)[None],
        picks[0].shape[0] + cols[1],
        cols[0],
    )
    if len(picks) == 2 and msa_fp4.k29_glue("nocat"):
        # TPU_MINIMAX_M3_K29_GLUE "nocat": each class's picks gathered from
        # its own array and selected (the concatenate copied every class's
        # padded picks, f32 [93184, 32] at 8K tokens: 23 us a layer).
        def flat(x):
            return jnp.broadcast_to(x, col.shape).reshape(-1)

        large = flat(msa_indexer.lookup(is_large, seq_of_token)[None])
        packed = jnp.where(
            large[:, None], picks[1][flat(cols[1])], picks[0][flat(cols[0])]
        )
    else:
        packed = jnp.concatenate(picks, axis=0)[col.reshape(-1)]  # [G * T, 2 * topk]
    if large_scale is not None:
        # The large class scored scaled query rows (PrefillOpt fp8hl): its
        # picked scores back in each row's own scale; forced and masked
        # scores stay as they are.
        factor = jnp.where(
            msa_indexer.lookup(is_large, seq_of_token)[None],
            large_scale[rows],
            1.0,
        ).reshape(-1, 1)
        topk = packed.shape[1] // 2
        s = packed[:, :topk]
        s = jnp.where(jnp.abs(s) < _UNFORCED_MAX, s * factor, s)
        packed = jnp.concatenate([s, packed[:, topk:]], axis=1)
    return (
        packed.reshape(num_heads, num_tokens, -1)
        .transpose(1, 0, 2)
        .reshape(num_tokens, -1)
    )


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
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
    kv_packed: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Write a step's K/V rows and index keys at their owner `pages`
    (4-bit caches with `scale_cache`; `kv_packed` as `msa.write_fp4`):
    ``(kv_cache, index_cache, scale_cache)``. With `layer`, the caches are
    ``[L, ...]`` layer stacks written at row `layer` (the scale pages at
    ``layer // scale_share``)."""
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
            interpret=interpret,
            layer=layer,
            scale_share=scale_share,
            kv_packed=kv_packed,
        )
    kv_rows = jnp.concatenate([k, v], axis=-1).reshape(k.shape[0], -1)
    kv_cache, index_cache = msa.write_caches(
        [msa_write.Rows(kv_cache, kv_rows), msa_write.Rows(index_cache, index_k)],
        pages,
        pos,
        max_num_seqs=max_num_seqs,
        interpret=interpret,
        layer=layer,
        scale_share=scale_share,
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
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
    kv_packed: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """The writes of `msa_write_and_candidates_dcp` alone, the same cache
    bytes, for a Shared layer of MSA index reuse (`index_reuse`: it attends
    over a Full layer's selection, so it scores nothing). Returns
    ``(kv_cache, index_cache[, scale_cache])``; `kv_packed` (with `k` / `v`
    None) as `msa.write_fp4`. With `layer` (int or traced
    int32), the caches are ``[L, ...]`` layer stacks written at row `layer`
    and the scale pages ``[L / scale_share, ...]`` at ``layer //
    scale_share`` (its `msa_fp4.SharedScales` row0 static)."""
    num_tokens = index_k.shape[0]
    rank = rank_array(rank)[0]
    block_size = msa.page_size(_view(kv_cache, layer))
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
        layer=layer,
        scale_share=scale_share,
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
    return_scores: bool = False,
    decode_rows: int | None = None,
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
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
    head, head-major. `return_scores` (a decode step of one index head, the
    fused DCP call's "cs"): this rank's block scores ``[T, 1, P]`` in place
    of the candidates (the fused call picks them). With `layer`, stacked
    caches as `msa_write_dcp`.
    """
    num_tokens, num_heads, _ = k.shape
    rank = rank_array(rank)[0]
    block_size = msa.page_size(_view(kv_cache, layer))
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
        layer=layer,
        scale_share=scale_share,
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
        return_scores=return_scores,
        decode_rows=decode_rows,
        layer=layer,
        scale_share=scale_share,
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
    return_scores: bool = False,
    decode_rows: int | None = None,
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
) -> jax.Array:
    """The scoring half of `msa_write_and_candidates_dcp` over caches that
    already hold the step's writes: this rank's packed candidates ``[T, G *
    2 * topk]`` (unrotated ``index_q [T, G, D]``, or `msa.HeadMajorQueries`).
    `tokens`: the step's
    `msa.token_positions`, when the caller has them. `block_size`: tokens
    per page of the KV cache (`msa.page_size`). `decode_rows`: the most query
    rows of a decode request (1 + speculative tokens); a step with more tokens
    than ``max_num_seqs`` such requests scores per tile class, with no
    conditional (`msa_indexer.is_prefill_step`). With `layer`, stacked
    caches as `msa_write_dcp` (forwarded to the indexer calls)."""
    num_tokens, num_heads, _ = index_q.shape
    rank = rank_array(rank)[0]
    max_num_seqs = seq_lens.shape[0]
    if tokens is None:
        tokens = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    seq_id, pos, _ = tokens
    fp4 = scale_cache is not None
    scale_row = msa_fp4.index_scale_row(num_heads) if fp4 else None
    prefill = msa_indexer.is_prefill_step(
        num_heads * num_tokens,
        max_num_seqs,
        None if decode_rows is None else num_heads * decode_rows,
    )
    if isinstance(index_q, msa.HeadMajorQueries):
        # Rotated where `_class_candidates` folds them, row by row.
        index_q = dataclasses.replace(index_q, rotate=fp4)
        if not prefill:
            index_q = index_q.token_major()
    elif fp4:
        index_q = msa_fp4.rotate_queries(index_q)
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
    if prefill:
        if return_scores:
            raise ValueError("return_scores: decode steps only")
        prefill_depth = envs.TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS
        if prefill_depth:
            candidates = functools.partial(
                _prefill_candidates,
                depth=prefill_depth,
                min_ctx=envs.TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS_MIN_CTX,
                select=envs.TPU_MINIMAX_M3_PREFILL_SLOT_SELECT,
                **candidates.keywords,
            )
        fused_picks = None
        if prefill_depth and envs.TPU_MINIMAX_M3_INDEXER_FUSED_PICKS:
            fused_picks = dict(
                rank=rank,
                block_size=block_size,
                topk=topk,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                dcp=dcp,
                depth=prefill_depth,
            )
        packed = _class_candidates(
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
            fused_picks=fused_picks,
            layer=layer,
            scale_share=scale_share,
            causal=msa_indexer.CausalPages(
                seq_lens, rank, dcp, block_size, heads=num_heads
            ),
        )
        return packed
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
            **_lay(layer),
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
            **_lay(layer),
        ).reshape(num_heads * num_tokens, 1, -1)
    depth = envs.TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS
    if return_scores:
        if num_heads != 1 or not slot_candidates_supported(scores.shape[-1], topk, depth):
            raise ValueError("return_scores: one index head and the slot candidates")
        return scores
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
    return packed.reshape(num_tokens, -1)


# ---- Decode indexer split over the DCP groups (TPU_MINIMAX_M3_MSA_INDEX_SPLIT)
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
    loop: bool = False,
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
) -> jax.Array:
    """Part `part` of `parts` of a decode step's local candidates, for every
    index head: ``index_q [T, H, D]`` (all ``H = parts * G`` index heads,
    unrotated) -> packed ``[H, T, 2 * topk]`` (`pack_candidates`) over this
    rank's columns ``c % parts == part``. `cache_heads` is ``G`` (the KV
    heads this rank's caches hold; it sets the 4-bit index scale row).
    Decode-sized steps only (the transposed indexer tiles). `loop`: score the
    indexer's small class with the gridless body (`mkb.indexer_loop`, the
    same bits; `split_indexer_plan` gives its operands). With `layer`, stacked caches
    as `msa_write_dcp`."""
    num_tokens, num_heads, _ = index_q.shape
    rank = rank_array(rank)[0]
    part = rank_array(part)[0]
    block_size = msa.page_size(_view(index_cache, layer))
    max_num_seqs = seq_lens.shape[0]
    seq_id, pos, _ = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    vrank, vdcp = part * dcp + rank, parts * dcp
    fp4 = scale_cache is not None
    if fp4:
        index_q = msa_fp4.rotate_queries(index_q)
    lens = local_seq_lens(seq_lens, block_size=block_size, rank=vrank, dcp=vdcp)
    tables = split_part_tables(block_tables, max_num_seqs, part, parts)
    depth = envs.TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS
    prefill = msa_indexer.is_prefill_step(num_heads * num_tokens, max_num_seqs)
    tile_picks = msa_indexer.decode_opt().tile_picks and not prefill
    if tile_picks and (layer is not None or loop or depth <= 0 or local_blocks <= 0):
        _log_tile_picks_inert(layer is not None, loop, depth, local_blocks)
        tile_picks = False
    if tile_picks:
        packed = _split_tile_candidates(
            index_q, index_cache, seq_lens, lens, tables, cu_q_lens, distribution[2],
            seq_id, vrank, block_size=block_size, topk=topk, init_blocks=init_blocks,
            local_blocks=local_blocks, dcp=vdcp, depth=depth, interpret=interpret,
            scale_cache=scale_cache,
            scale_row=msa_fp4.index_scale_row(cache_heads) if fp4 else None,
        )  # fmt: skip
        if packed is not None:
            return packed
        _log_tile_picks_inert(False, False, depth, local_blocks)
    candidates = functools.partial(
        _split_part_candidates,
        num_heads=num_heads,
        block_size=block_size,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        dcp=vdcp,
        interpret=interpret,
        scores_vmem=layer is not None,
    )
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
        **({"loop": True} if loop else {}),
        **_lay(layer),
        # KV_STACK: the candidates inside the indexer's decode conditional (its
        # f32 scores bounced VMEM -> HBM -> VMEM between the two under the
        # stacks, +2.9 us per layer at T128); same values.
        **({} if layer is None else {"post": candidates, "post_args": (pos, vrank)}),
    )  # [H, T, P'] (with `layer`: the packed candidates)
    packed = scores if layer is not None else candidates(scores, pos, vrank)
    return packed.reshape(num_heads, num_tokens, -1)


@functools.cache
def _log_tile_picks_inert(stacked: bool, loop: bool, depth: int, local_blocks: int):
    init_logger(__name__).warning(
        "TPU_MINIMAX_M3_INDEXER_DECODE_OPT tilepicks is inert here (stacked caches %s, "
        "loop %s, candidate slots %d, local blocks %d, or tiles not token-major): "
        "the split candidates take the gathered path.",
        stacked,
        loop,
        depth,
        local_blocks,
    )


def _split_tile_candidates(
    index_q, index_cache, seq_lens, lens, tables, cu_q_lens, num_seqs, seq_id, rank, *,
    block_size, topk, init_blocks, local_blocks, dcp, depth, interpret, scale_cache,
    scale_row,
):
    """`split_candidates`' packed ``[H, T, 2 * topk]`` of a decode step under
    DecodeOpt oneclass + tilepicks: every request scores in the indexer's
    decode tiles, its rows in token-major ``(token, head)`` order (no head
    fold), and each tile row picks its candidates where the tiles left its
    scores; only the ``[H * T, 2 * topk]`` picks move to (head, token) order,
    instead of every ``[H * T, P]`` score row. Each row's scores and picks are
    the folded path's (a row's dot products depend on its own query and its
    request's pages only). None where it does not apply (the small tiles are
    not token-major, or the slot kernel does not take them)."""
    num_tokens, num_heads, head_dim = index_q.shape
    rows = num_heads * num_tokens
    folded_cu = num_heads * cu_q_lens
    plan = msa_indexer.class_plan(
        index_q.reshape(rows, 1, head_dim),
        index_cache,
        lens,  # shards=1: -(-lens // 1)
        tables,
        folded_cu,
        num_seqs,
        **msa.block_score_options(num_heads),
        scale_cache=scale_cache,
        scale_row=scale_row,
        interpret=interpret,
        fp8_q=msa_indexer.fp8_queries_enabled(),
        one_class=True,
        small_spare_tiles=1,
        small_rows_multiple=_SLOT_ROWS,
        # No large class: the queries pad by a small tile's read past the last row.
        q_pad=msa_indexer.DEFAULT_BLOCK_Q,
    )
    if not plan.token_major:
        return None
    small = plan.small()
    if not slot_candidates_supported(small.scores.shape[-1], topk, depth):
        return None
    lookup = msa_indexer.lookup
    bq = plan.small_block_q
    max_tiles = small.tile_seq.shape[0]
    seq = small.tile_seq
    cu0, cu1 = lookup(folded_cu, seq), lookup(folded_cu, seq + 1)
    q_len = jnp.maximum(lookup(cu_q_lens, seq + 1) - lookup(cu_q_lens, seq), 1)
    row = small.tile_row0[:, None] + jnp.arange(bq, dtype=jnp.int32)[None, :]
    rel = row - cu0[:, None]
    own = (
        (jnp.arange(max_tiles, dtype=jnp.int32) < small.num_tiles)[:, None]
        & (rel >= 0)
        & (row < cu1[:, None])
    )
    first_pos = lookup(seq_lens, seq) - q_len
    # A row of another request (an aligned tile start) or of no tile sees no block.
    row_pos = jnp.where(own, first_pos[:, None] + rel // num_heads, -block_size)
    row_pos = row_pos.reshape(-1)
    # Padding tokens pick as a token at position 0 (`msa.token_positions`)
    # from one spare row past the live tiles, which nothing writes: its one
    # visible block (block 0 on rank 0) is forced, so its scores are never read.
    pad_row = small.num_tiles * bq
    has_pad = cu_q_lens[-1] < num_tokens
    row_pos = jnp.where((jnp.arange(row_pos.shape[0]) == pad_row) & has_pad, 0, row_pos)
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
        live_rows=pad_row + has_pad.astype(jnp.int32),
        # At most two blocks straight-line (each pair adds ~5k bundles).
        static_rows=min(rows, 2 * _SLOT_ROWS),
        interpret=interpret,
    )  # [tiles * bq, 2 * topk]
    # Token t's head h is query row t * H + h, in its request's tiles from
    # the request's first tile (at its aligned start row).
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_of_token = jnp.minimum(seq_id, seq_lens.shape[0] - 1)
    real = tok < cu_q_lens[-1]
    q_row = tok[None] * num_heads + jnp.arange(num_heads, dtype=jnp.int32)[:, None]
    first_row = lookup(small.first_tile, seq_of_token) * bq
    at = (first_row - lookup(small.tile_start, seq_of_token))[None] + q_row
    at = jnp.where(real[None], at, pad_row).reshape(-1)  # [H * T], (head, token)
    return _row_gather(picks, at).reshape(num_heads, num_tokens, -1)


# Rows per `_row_gather` piece: a larger row gather ran as a SparseCore
# offload, waited inline.
_TC_GATHER_MAX_ROWS = 1024


def _row_gather(x: jax.Array, idx: jax.Array) -> jax.Array:
    """``x[idx]`` as TensorCore gathers of at most `_TC_GATHER_MAX_ROWS` rows."""
    n = _TC_GATHER_MAX_ROWS
    parts = [x[idx[i : i + n]] for i in range(0, idx.shape[0], n)]
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts)


def _split_part_candidates(scores, pos, rank, *, num_heads, block_size, topk, init_blocks, local_blocks, dcp,
                           interpret, scores_vmem):
    """`split_candidates`' part candidates: scores ``[H, T, P']`` -> packed ``[H * T, 2 * topk]``."""
    scores = scores.reshape(num_heads * pos.shape[0], 1, -1)
    picks = dict(
        block_size=block_size,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        rank=rank,
        dcp=dcp,
        interpret=interpret,
    )
    depth = envs.TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS
    if slot_candidates_supported(scores.shape[-1], topk, depth):
        # Copies only the column chunks the rows see (a part's columns span
        # max-model-len): ~1 / 4 of them at a 200k context.
        return decode_candidates_packed(
            scores, jnp.tile(pos, num_heads), depth=depth, scores_vmem=scores_vmem, **picks
        )
    return pack_candidates(*local_candidates(scores, jnp.tile(pos, num_heads), **picks))


class SplitIndexerPlan(typing.NamedTuple):
    """`split_indexer_plan`: the layer-invariant operands of `split_candidates`'
    indexer, for a parent kernel that scores with
    `mkb.indexer_loop.block_scores_loop_body`.

    The query rows are ``pad(fold_index_heads(rotate_queries(index_q), lens,
    cu_q_lens)[0].f32, (0, plan.q_pad))``; the scores ``[max_tiles * block_q,
    padded pages]`` give the ``[H, T, width]`` partial block scores as rows
    ``col_rows`` (pages padded to `width`), when ``not any(is_large)``."""

    plan: msa_indexer.IndexerPlan  # small class, with its static configuration
    col_rows: jax.Array  # [H * T] scores row of head h, token t at h * T + t
    lens: jax.Array  # [max_num_seqs] local lengths (vrank of vdcp)
    tables: jax.Array  # this part's block tables (flat)
    is_large: jax.Array  # [max_num_seqs] requests the large class scores
    max_large: int  # 0: no large class (no conditional)
    width: int  # pages of the served scores


def split_indexer_plan(
    num_tokens: int,
    num_heads: int,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    rank: int | jax.Array,
    part: int | jax.Array,
    parts: int,
    dcp: int,
    cache_heads: int,
    scale_cache: jax.Array | None = None,
) -> SplitIndexerPlan:
    """The indexer plan `split_candidates` (same arguments; `num_heads` index
    heads of `num_tokens` tokens) scores with: its chain
    `msa.partial_block_scores` -> `_partial_block_scores_folded` ->
    `msa._block_scores` -> `msa_indexer.block_scores` -> `class_plan`'s small
    class, unscored (`_class_scores(plan_only=True)`)."""
    rank = rank_array(rank)[0]
    part = rank_array(part)[0]
    block_size = msa.page_size(index_cache)
    max_num_seqs = seq_lens.shape[0]
    head_dim = index_cache.shape[-1]
    vrank, vdcp = part * dcp + rank, parts * dcp
    fp4 = scale_cache is not None
    lens = local_seq_lens(seq_lens, block_size=block_size, rank=vrank, dcp=vdcp)
    tables = split_part_tables(block_tables, max_num_seqs, part, parts)
    # Metadata only: the folded query values are not used.
    _, rows = msa.fold_index_heads(
        jnp.zeros((num_tokens, num_heads, head_dim), jnp.bfloat16), lens, cu_q_lens
    )
    plan = msa_indexer.class_plan(
        jnp.zeros((num_heads * num_tokens, 1, head_dim), jnp.bfloat16),
        index_cache,
        lens,  # shards=1: -(-lens // 1)
        tables,
        num_heads * cu_q_lens,
        distribution[2],
        **msa.block_score_options(num_heads),
        scale_cache=scale_cache,
        scale_row=msa_fp4.index_scale_row(cache_heads) if fp4 else None,
        fp8_q=msa_indexer.fp8_queries_enabled(),
    )
    ip = plan.small(plan_only=True)
    if ip.v3_options is None:
        raise NotImplementedError("split_indexer_plan: table-runs decode tiles only")
    padded = -(-ip.pages_per_seq // ip.pages_per_step) * ip.pages_per_step
    # block_scores' small_only rows, by the one-hot lookup
    # (TPU_MINIMAX_M3_INDEXER_COL_LOOKUP) or the gather: the same indices.
    col_rows = msa_indexer.lookup(ip.col, rows.reshape(-1).astype(ip.col.dtype))
    return SplitIndexerPlan(
        ip, col_rows, lens, tables, plan.is_large, plan.max_large,
        max(padded, plan.large_pages),
    )  # fmt: skip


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
    """TPU_MINIMAX_M3_MSA_PREFILL_FP8_OPT (read when traced)."""
    from vllm_torchtpu import envs

    return envs.TPU_MINIMAX_M3_MSA_PREFILL_FP8_OPT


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
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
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
    rank's candidates. Returns
    the partial head-major, as the kernel writes it, ``(out [G * Hg, T, D],
    lse [G * Hg, T] f32)``: the LSE merge reduce-scatters heads along the
    leading axis (`ops.msa.merge_head_partials`), or the merge's all-to-all
    sends each rank its block (`attend_and_merge`). With `return_selected`
    the merged selection ``[T, G, topk]`` int32 follows (MSA index reuse,
    `index_reuse`). With `layer`, stacked caches as `msa_write_dcp`.
    """
    num_tokens = q.shape[1 if q_head_major else 0]
    rank = rank_array(rank)[0]
    block_size = msa.page_size(_view(kv_cache, layer))
    max_num_seqs = seq_lens.shape[0]
    block_tables_2d = block_tables.reshape(max_num_seqs, -1)
    pages_per_seq = block_tables_2d.shape[1]
    seq_id, pos, valid = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    selected = merge_head_candidates(candidates, topk, interpret)  # [T, G, topk]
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
        layer=layer,
        scale_share=scale_share,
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
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """`msa_attend_dcp` after the candidate merge: attend over the merged
    ``selected [T, G, topk]`` int32 (the same on every rank of the group; MSA
    index reuse hands a Full layer's to the Shared layers after it). With
    `layer`, stacked caches as `msa_write_dcp`."""
    num_tokens = q.shape[1 if q_head_major else 0]
    rank = rank_array(rank)[0]
    block_size = msa.page_size(_view(kv_cache, layer))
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
        layer=layer,
        scale_share=scale_share,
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
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """The attention of `msa_attend_dcp` over a merged selection."""
    seq_id, pos, valid = tokens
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
    small = num_tokens <= DCP_SMALL_BATCH_TOKENS
    decode_opt = {}
    if small:
        block_q = msa_attention.SMALL_BATCH_BLOCK_Q
        decode_opt = (
            msa_attention_lse.decode_opt()
            if num_tokens >= _DECODE_OPT_MIN_TOKENS
            else {}
        )
        pages_per_step = decode_opt.get("pages_per_step", _SMALL_BATCH_PAGES_PER_STEP)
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
        common["step_widths"] = decode_opt.get("step_widths", DECODE_STEP_WIDTHS)
    if num_tokens >= _MIN_CANDIDATE_TOKENS:  # prefill-sized steps only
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
    table = page_table_lib.prefetch(block_tables, _view(kv_cache, layer).shape[0])
    args = (local_key, pos % block_size + 1, table)
    tile_attention = functools.partial(
        _attend_tiles,
        common=common,
        num_heads=num_heads,
        prefill=num_tokens >= _MIN_CANDIDATE_TOKENS,
        layer=layer,
        scale_share=scale_share,
    )

    def tiles(q, *operands):
        # A pair's heads as two arrays join here, in the tile branch only.
        return tile_attention(_joined_heads(q), *operands)

    threshold = msa_prefill_pairs.threshold()
    pairs_min = min(
        envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_MIN_TOKENS or _MIN_CANDIDATE_TOKENS,
        _MIN_CANDIDATE_TOKENS,
    )
    if scale_cache is None or num_tokens < pairs_min or not threshold:
        return tiles(q, kv_cache, keys, scale_cache, args)
    if num_tokens < _MIN_CANDIDATE_TOKENS:
        msa_attention_lse._proof(
            "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_MIN_TOKENS",
            f"MSA attention page-major also in {num_tokens}-token steps "
            f"(pairs from {pairs_min} tokens)",
        )
    msa_attention_lse._proof(
        "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS",
        "MSA prefill attention page-major in steps whose 16-token tiles hold "
        f"more than {threshold}x the pages their tokens select",
    )
    if isinstance(q, _PairHeads):
        msa_attention_lse._proof(
            "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_SPLIT_Q",
            "MSA prefill pairs kernel takes the DCP pair's query heads as "
            "this rank's and the peer's arrays (staged by the kernel, or "
            "joined in its call)",
        )
    pairs = functools.partial(
        _attend_pairs,
        num_heads=num_heads,
        sm_scale=sm_scale,
        q_head_major=q_head_major,
        interpret=interpret,
        layer=layer,
        scale_share=scale_share,
    )
    if msa_prefill_pairs.always(threshold):
        return pairs(q, kv_cache, keys, scale_cache, args)
    if envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_STATIC:
        msa_attention_lse._proof(
            "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_STATIC",
            "MSA prefill attention page-major in every prefill step "
            "(no union test, no conditional)",
        )
        return pairs(q, kv_cache, keys, scale_cache, args)
    # Page-major attention costs per selected pair, the tiles per page of
    # each tile's union: steps whose tokens share most pages keep the tiles.
    return jax.lax.cond(
        msa_attention_lse.union_inflation(
            keys, msa_prefill_pairs.PAIR_BLOCK, threshold
        ),
        lambda ops: pairs(*ops),
        lambda ops: tiles(*ops),
        (q, kv_cache, keys, scale_cache, args),
    )


def _attend_pairs(
    q, kv_cache, keys, scale_cache, args, *, num_heads, sm_scale, q_head_major,
    interpret, layer=None, scale_share=1,
):
    """`_attend_selected` page-major (`msa_prefill_pairs`), KV head by KV head.
    A pair's heads as two arrays (`_PairHeads`) go to the kernel as they are
    for one KV head; more KV heads take them joined."""
    if isinstance(q, _PairHeads):
        if num_heads == 1:
            return msa_prefill_pairs.msa_sparse_attention_lse_pairs(
                q.own,
                kv_cache,
                keys[:, 0],
                *args,
                sm_scale=sm_scale,
                scale_cache=scale_cache,
                head=0,
                k_scale_row=0,
                v_scale_row=1,
                q_head_major=q_head_major,
                interpret=interpret,
                q_peer=q.peer,
                rank=q.rank,
                **_stk(layer, scale_share),
            )
        q = _joined_heads(q)
    q_per_head = q.shape[0 if q_head_major else 1] // num_heads
    outs = []
    for h in range(num_heads):  # KV head h owns query heads [h * Hg, (h + 1) * Hg)
        heads = slice(h * q_per_head, (h + 1) * q_per_head)
        outs.append(
            msa_prefill_pairs.msa_sparse_attention_lse_pairs(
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
                **_stk(layer, scale_share),
            )
        )
    if num_heads == 1:
        return outs[0]
    return tuple(jnp.concatenate(x, axis=0) for x in zip(*outs))


def _attend_tiles(
    q, kv_cache, keys, scale_cache, args, *, common, num_heads, prefill,
    layer=None, scale_share=1,
):
    """`_attend_selected` by query tiles over their pages' unions
    (`msa_attention_lse`). With `layer`, stacked caches (`msa_write_dcp`)."""
    common = dict(common, **_stk(layer, scale_share))
    tiers = (
        msa_attention_lse.adaptive_tiers()
        if scale_cache is not None
        and prefill
        and common.get("page_cache_slots")
        else []
    )
    if tiers:
        # Several kernel configurations in the program; each call runs one,
        # by how wide its selections are (the others' outputs are not
        # computed).
        msa_attention_lse._proof(
            msa_attention_lse.ADAPTIVE_ENV,
            "MSA prefill tiles per call: "
            + "; ".join(
                f"> {threshold} pages per "
                + (f"{common['block_q']}-token tile" if stat == "mean"
                   else f"widest sampled {common['block_q']}-token tile")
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
    weight = _lse_weights(lse_ref[...])
    _store_merged(
        lambda r, h: jnp.broadcast_to(weight[r, :, h : h + 1], parts_ref.shape[2:]),
        parts_ref, rest[0] if rotated else None, rest[-1],
    )


def _lse_weights(lse):
    """Every rank's merge weight from its LSEs ``[dcp, ...]`` (f32, any
    layout): torch.logsumexp over the ranks; a token no rank attended (every
    lse -inf) gets NaN weights, which the last select turns into zeros."""
    peak = jnp.max(lse, axis=0)
    peak = jnp.where(jnp.isinf(peak), 0.0, peak)
    total = peak + jnp.log(jnp.sum(jnp.exp(lse - peak[None]), axis=0))
    weight = jnp.exp(lse - total[None])
    return jnp.where(weight > 0, weight, 0.0)  # NaN (no rank attended) -> 0


def _store_merged(weight_of, parts_ref, hadamard_ref, o_ref):
    """``o_ref [Bt, Hl * D]`` = the weighted sum over the ranks of ``parts_ref
    [dcp, Hl, Bt, D]``, head by head, with ``weight_of(r, h)`` (f32 ``[Bt,
    D]``), unrotated by ``hadamard_ref`` (``x @ H / D``) unless None."""
    dcp, num_heads, _, head_dim = parts_ref.shape
    for h in range(num_heads):
        merged = None
        for r in range(dcp):
            # A plain product: a rank that attended nothing for a token has
            # a zero partial (`msa_sparse_attention_lse`), never NaN, so no
            # select guards it (a compare and a select per element, ~20% of
            # the kernel's bundles).
            term = parts_ref[r, h].astype(jnp.float32) * weight_of(r, h)
            merged = term if merged is None else merged + term
        merged = merged.astype(o_ref.dtype)
        if hadamard_ref is not None:
            merged = jnp.dot(
                merged, hadamard_ref[...], preferred_element_type=jnp.float32
            )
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
    if envs.TPU_MINIMAX_M3_DCP_LSE_PLANES:
        init_logger(__name__).warning_once(
            "TPU_MINIMAX_M3_DCP_LSE_PLANES=1 on: DCP partial LSEs exchanged as lane planes"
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
    """`_exchange_partials` (TPU_MINIMAX_M3_DCP_LSE_PLANES) with each LSE's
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


class _PairHeads(typing.NamedTuple):
    """A DCP 2 pair's head-major query heads as two arrays
    (TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_SPLIT_Q): this rank's ``own [Hl, T, D]``,
    the other rank's ``peer`` and this ``rank``. The pairs kernel copies them
    into its query buffer in rank order (`_attend_pairs`); every other
    consumer takes `_joined_heads`."""

    own: jax.Array
    peer: jax.Array
    rank: jax.Array

    @property
    def shape(self) -> tuple[int, int, int]:
        heads, tokens, dim = self.own.shape
        return (2 * heads, tokens, dim)


def _joined_heads(q):
    """`q` as one head-major array (`_PairHeads` joined in rank order)."""
    if not isinstance(q, _PairHeads):
        return q
    both = jnp.concatenate([q.own, q.peer, q.own])
    return jax.lax.dynamic_slice_in_dim(both, q.rank * q.own.shape[0], q.shape[0])


def _gather_heads(
    q: jax.Array, rank: jax.Array, axis: str, dcp: int, split: bool = False
) -> jax.Array | _PairHeads:
    """The group's head-major query heads ``[dcp * Hl, T, D]`` from this
    rank's ``q [Hl, T, D]``. A pair swaps its halves by one collective
    permute: XLA's all-gather of the 16 MB c4 / c16 queries took 158 us per
    layer in the twin (j-094494a7), a permute plus the concatenation ~51 us
    on the same core pair in a standalone bench (j-a7bf7869; all-gather ~90)."""
    if dcp != 2:
        return jax.lax.all_gather(q, axis, axis=0, tiled=True)
    other = jax.lax.ppermute(q, axis, [(0, 1), (1, 0)])
    if split:  # joined where needed (`_joined_heads`)
        return _PairHeads(q, other, rank)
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
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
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
    Shared layer: no candidate gather, no merge). With `layer`, stacked
    caches as `msa_write_dcp`."""
    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}, got {selection!r}")
    num_heads, num_tokens, head_dim = q.shape
    rank = rank_array(rank)[0]
    # Decode-sized operands of a pair move by permutes (latency); a prefill
    # step's partials by XLA's all-to-all, which writes them in place.
    small = dcp == 2 and num_tokens <= DCP_SMALL_BATCH_TOKENS
    split = (
        dcp == 2 and not small and envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_SPLIT_Q
    )
    q_all = _gather_heads(q, rank, axis, dcp, split=split)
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
            layer=layer,
            scale_share=scale_share,
        )
    elif (
        selection == "candidates"
        and not small
        and envs.TPU_MINIMAX_M3_DCP_CANDIDATES_T
        and dcp * topk < _KERNEL_MERGE_MIN_CANDIDATES
    ):
        # TPU_MINIMAX_M3_DCP_CANDIDATES_T: the candidates cross and merge with
        # the tokens on lanes (`merge_candidates_t`); the prefill indexer's
        # unfold kernel leaves them so. The same selection.
        cand_all = jax.lax.all_gather(candidates.T, axis, axis=0)
        picks = merge_candidates_t(cand_all, topk)
        out, lse = msa_attend_selected_dcp(
            q_all,
            kv_cache,
            picks,
            seq_lens,
            block_tables,
            cu_q_lens,
            sm_scale=sm_scale,
            rank=rank,
            dcp=dcp,
            scale_cache=scale_cache,
            q_head_major=True,
            interpret=interpret,
            layer=layer,
            scale_share=scale_share,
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
            layer=layer,
            scale_share=scale_share,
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
