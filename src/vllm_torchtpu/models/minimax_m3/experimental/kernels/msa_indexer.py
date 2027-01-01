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
"""Pallas lightning-indexer block scores for MiniMax Sparse Attention.

For every query token and every KV page of its request, the score of the
page is the max over its tokens of ``index_q . index_k`` (no scale: only the
order matters). Each request's tokens are cut into query tiles of
`block_q` rows; a grid step scores one tile against `pages_per_step` pages
read straight from the paged index cache, so a request's index keys are read
once per tile. The cache packs consecutive tokens into 32-bit words
(`packed_page`); each packing slot is scored separately, which a max does not
mind.

Long (prefill) requests' scores are produced transposed,
``[pages, tiles * block_q]``, so each output block is lane-aligned, and
gathered back to ``[tokens, pages]``; the short (decode) requests' 128-page
groups are lane-aligned either way and come out token-major.
"""

import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import cost_hint
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_fp4
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    page_table as page_table_lib,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels.packed_page import (
    check_page_dtype,
    unpack_page,
)

DEFAULT_BLOCK_Q = 128
DEFAULT_LARGE_BLOCK_Q = 512
# indexer_large_pages_per_step: pages per grid step of the
# large (prefill) class, a multiple of 32 (default 32). Wider steps amortize
# the per-step cost over more pages; the scores are bit-identical (each page
# maximum is one dot, whatever the grid).
LARGE_PAGES_PER_STEP_SLOT = "indexer_large_pages_per_step"
DEFAULT_PAGES_PER_STEP = int(model_plan.value(LARGE_PAGES_PER_STEP_SLOT))
if DEFAULT_PAGES_PER_STEP <= 0 or DEFAULT_PAGES_PER_STEP % 32:
    raise ValueError(
        f"{LARGE_PAGES_PER_STEP_SLOT} must be a positive multiple of 32, got "
        f"{DEFAULT_PAGES_PER_STEP}"
    )
# The block_q class (decode, MTP verify) runs the v3 DMA ring; 128 pages per
# step keep more bytes in flight (j-dba77583: 32 req x 8 tokens at 128K,
# 1.95 -> 1.66 ms). The large prefill class keeps DEFAULT_PAGES_PER_STEP.
DEFAULT_SMALL_PAGES_PER_STEP = 128
DEFAULT_KERNEL = "v3"
# Rows per token-major query tile of the block_q class (see `block_scores`).
_SMALL_TILE_Q = 64
# Folded 4-bit and fp8 pages are scored transposed (`_chunk_maxima_t`), whose
# cost grows with the tile's rows: by default 32 holds a decode request of 4
# folded index heads x 8 (MTP) tokens; callers with one index head per rank
# pass `transposed_tile_q=8` (`msa.block_score_options`).
_SMALL_TILE_Q_TRANSPOSED = 32
# Large prefill tiles: v3's DMA ring, as the small class. v2's 32 BlockSpec
# page inputs cost ~1,900 scalar bundles per 32-page step beside ~2,500 of
# vector work (AOT); v3 is bit-identical and -17..-24% per indexer call at
# the c48 / c64 DCP 2 / c4 mixed-step shapes (bench j-5eb4a611).
DEFAULT_LARGE_KERNEL = "v3"
_TILE_SHIFT = 16
# tile_info = query row of the tile << _ROW_SHIFT | request of the tile
_ROW_SHIFT = 10
_SEQ_MASK = (1 << _ROW_SHIFT) - 1
# f32 query rows are read at element offsets that are multiples of the sublane tile.
_ROW_ALIGN = 8
_GROUP_MASK = (1 << _TILE_SHIFT) - 1

logger = init_logger(__name__)

# indexer_v2=1: kernel v3 scores the prefill tiles of fp8 and
# 4-bit pages on the MXU in fp8 x fp8 (twice the bf16 rate) instead of
# widening the keys to bf16. Each query row is scaled so its largest |q| is
# _FP8_Q_MAX and split into two fp8 terms, hi + lo, which fill the contraction
# depth paired pages spend on zeros (`_chunk_maxima_split`): the same MXU work
# as a paired bf16 tile at half the rate, with ~8 significant bits per query
# element. The maxima are scaled back per row: a positive per-row scale keeps
# the order of the row's page scores, and the scaled-back scores stay
# comparable across rows and heads (`merge_head_candidates`). Not
# bit-identical to bf16 queries.
INDEXER_V2_SLOT = "indexer_v2"
_FP8_Q_MAX = 256.0


def fp8_queries_enabled() -> bool:
    return model_plan.value(INDEXER_V2_SLOT) == "1"


if DEFAULT_PAGES_PER_STEP != 32:
    logger.info(
        "%s=%d: MSA indexer prefill tiles score %d pages per grid step.",
        LARGE_PAGES_PER_STEP_SLOT,
        DEFAULT_PAGES_PER_STEP,
        DEFAULT_PAGES_PER_STEP,
    )

if fp8_queries_enabled():
    logger.info(
        "%s=1: MSA indexer prefill block scores use fp8 queries (fp8 x fp8 MXU).",
        INDEXER_V2_SLOT,
    )


def _kernel_v1(
    # Scalar prefetch
    work_ref,  # [groups] tile << _TILE_SHIFT | page group within the request
    tile_seq_ref,  # [tiles] request of each tile
    block_tables_ref,  # [max_num_seqs * pages_per_seq]
    # In
    q_ref,  # [Bq, D]
    *refs,  # G x [1, S / p, p, D] index-cache pages, then the output
):
    pages_per_step = len(refs) - 1
    page_refs, o_ref = refs[:pages_per_step], refs[pages_per_step]
    q = q_ref[...].astype(jnp.bfloat16)
    maxima = []
    for page_ref in page_refs:
        page_max = None
        for keys in unpack_page(page_ref):
            s = jax.lax.dot_general(
                keys, q, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            m = jnp.max(s, axis=0, keepdims=True)
            page_max = m if page_max is None else jnp.maximum(page_max, m)
        maxima.append(page_max)
    o_ref[...] = jnp.concatenate(maxima, axis=0)


# Scores per dot in `_kernel_v2`: bounds the f32 ``[pages * S, block_q]``
# product kept in VMEM (2 MiB).
_MAX_SCORE_ELEMS = 512 * 1024


def _page_keys(page_ref) -> jax.Array:
    """``[1, S / p, p, D]`` page -> bf16 ``[S, D]`` keys in packing order.

    One width-changing bitcast of the packed 32-bit words: the token order
    inside the page changes, which a max over the page does not see.
    """
    words = page_ref.bitcast(jnp.uint32)[0, :, 0, :]
    return _words_keys(words, page_ref.dtype)


# Folded 4-bit pages: scale the keys (``[S, D]`` bf16, before the dot) rather
# than the f32 scores (``[S, Bq]``, after it): fewer elements per page, the
# same per-key scale (rounded to bf16 with the key, far finer than fp8 keys).
SCALE_KEYS = True


def _folded_keys(words: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A 4-bit page with its scales folded in (`msa_fp4.scales_in_page`):
    ``[S / 8 + 1, D]`` words -> (unscaled bf16 keys ``[S, D]``, the per-slot
    scales of the last word row as a ``[1, S]`` f32 lane vector)."""
    keys = pltpu.bitcast(words[:-1], jnp.int4).astype(jnp.bfloat16)
    return keys, pltpu.bitcast(words[-1:], jnp.float32)


def _scale_rows_to_column(rows: list[jax.Array]) -> jax.Array:
    """The group's ``[1, S]`` slot-scale rows -> one ``[n * S, 1]`` column in
    the score rows' (page-major) order, non-finite read as 0. One transpose
    of the stacked ``[n, S]`` rows per dot group: a ``[1, S] -> [S, 1]``
    transpose per page made the 4-bit indexer 50% slower than fp8."""
    stacked = rows[0] if len(rows) == 1 else jnp.concatenate(rows, axis=0)  # [n, S]
    stacked = jnp.where(jnp.isfinite(stacked), stacked, 0.0)
    cols = stacked.T  # [S, n]
    return jnp.concatenate([cols[:, g : g + 1] for g in range(len(rows))], axis=0)


def _words_keys(words: jax.Array, dtype) -> jax.Array:
    """Packed ``[S / p, D]`` words -> bf16 ``[S, D]`` keys. A 4-bit (uint8)
    cache's int4 values come out unscaled, in slot order (`msa_fp4`)."""
    if dtype == jnp.uint8:
        return pltpu.bitcast(words, jnp.int4).astype(jnp.bfloat16)
    return pltpu.bitcast(words, dtype).astype(jnp.bfloat16)


def _scale_column(scale_page: jax.Array, row: int) -> jax.Array:
    """``[8, 128]`` scale page -> ``[128, 1]`` scales of its slots for scale-page
    row `row`. An unwritten slot's scale may be any bits; non-finite reads as 0."""
    col = scale_page.T[:, row : row + 1]
    return jnp.where(jnp.isfinite(col), col, 0.0)


def _kernel_v2(
    # Scalar prefetch
    work_ref,  # [groups] tile << _TILE_SHIFT | page group within the request
    tile_seq_ref,  # [tiles] request of each tile
    block_tables_ref,  # [max_num_seqs * pages_per_seq]
    # In
    q_ref,  # [Bq, D]
    *refs,  # G x [1, S / p, p, D] index-cache pages, [G x [1, 8, 128] scale pages], out
    scale_row: int | None = None,
):
    """`_kernel_v1` with the pages' keys unpacked by one bitcast each and
    stacked, so each dot keeps the query tile latched across many pages.

    With `scale_row` (4-bit caches) each page is followed, after all pages,
    by its scale page, and a key's score is scaled before the block max."""
    num_inputs = len(refs) - 1
    pages_per_step = num_inputs if scale_row is None else num_inputs // 2
    page_refs, o_ref = refs[:pages_per_step], refs[num_inputs]
    scale_refs = refs[pages_per_step:num_inputs]
    q = q_ref[...].astype(jnp.bfloat16)
    block_q = q.shape[0]
    page_size = _page_tokens(page_refs[0].shape[1], page_refs[0].dtype)
    pages_per_dot = max(
        1, min(pages_per_step, _MAX_SCORE_ELEMS // (page_size * block_q))
    )
    maxima = []
    folded = msa_fp4.scales_in_page(page_refs[0].shape[1], page_refs[0].dtype)
    for first in range(0, pages_per_step, pages_per_dot):
        group = page_refs[first : first + pages_per_dot]
        if folded:
            pairs = [_folded_keys(r.bitcast(jnp.uint32)[0, :, 0, :]) for r in group]
            keys = [k for k, _ in pairs]
        else:
            keys = [_page_keys(r) for r in group]
        keys = keys[0] if len(keys) == 1 else jnp.concatenate(keys, axis=0)
        col = _scale_rows_to_column([c for _, c in pairs]) if folded else None
        if folded and SCALE_KEYS:
            keys = keys * col.astype(jnp.bfloat16)
        s = jax.lax.dot_general(
            keys, q, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        if folded and not SCALE_KEYS:
            s = s * col
        elif scale_row is not None:
            cols = [
                _scale_column(r[0], scale_row)
                for r in scale_refs[first : first + pages_per_dot]
            ]
            s = s * (cols[0] if len(cols) == 1 else jnp.concatenate(cols, axis=0))
        maxima.append(jnp.max(s.reshape(len(group), page_size, block_q), axis=1))
    o_ref[...] = maxima[0] if len(maxima) == 1 else jnp.concatenate(maxima, axis=0)


def _page_tokens(rows_per_page: int, dtype) -> int:
    """Tokens per page: 4-bit (uint8) caches hold 8 per 32-bit word (a folded
    page's extra word row holds scales, not tokens)."""
    if dtype == jnp.uint8:
        return msa_fp4.data_rows(rows_per_page) * msa_fp4.TOKENS_PER_WORD
    return rows_per_page * (4 // jnp.dtype(dtype).itemsize)


# Pages per dot in `_kernel_v3`: 2 x 16 pages, paired along the contraction.
_PAGES_PER_CHUNK = 32
# `_kernel_v3` issues the ahead group's descriptors during its first chunks
# (during all of them with `DecodeOpt.spread` and in `_kernel_v3_tiles`).
_DMA_ISSUE_CHUNKS = 2
# Page groups in `_kernel_v3`'s DMA ring.
_RING_SLOTS = 3
# `DecodeOpt.pair`'s ring: 5 slots, 3 work items ahead. A step's two items
# wait for their pages at its start, so the second item's pages were started
# by the first item of the previous step (a whole body earlier); the four
# slots a step scores and issues into are distinct.
_PAIR_RING_SLOTS = 5
_PAIR_AHEAD = 3


class DecodeOpt(NamedTuple):
    """`indexer_decode_opt` for the transposed (decode) class."""

    issue: bool = False  # full groups start their copies without per-page checks
    slots: int = _RING_SLOTS  # page groups in the DMA ring
    quad: bool = False  # fp8 queries, four pages per MXU row
    # A page copy below the group's live pages reads its block-table entry
    # unclamped (it is inside the request's row).
    noclamp: bool = False
    # Bodies specialised on whether the ahead group is full: a full one starts
    # its copies unpredicated, in the same straight-line body.
    full: bool = False
    # The last scored chunk of a body runs as dots of this many pages, so the
    # maxima left after the body's last matmul are a few pages' (0: off).
    tail: int = 0
    # One body per count of scored chunks (1 .. all), not per power of two:
    # a group's partial last chunks are not scored.
    every_count: bool = False
    # One body per even count of scored chunks (2, 4, 6, ...): half of
    # `every_count`'s bodies, at most one chunk scored past the live pages.
    even_counts: bool = False
    # Score token-major with the query tile as the stationary MXU operand
    # (pushed once per chunk) and the pages' keys streamed through it,
    # instead of pushing every page's keys as MXU weights; slot scales are
    # applied in f32 after the dot, as in the transposed scores
    # (``tm``: keys widened to bf16, ``tm8``: keys as fp8, mixed dot).
    token_scores: int = 0
    # The maxima of a body's last scored chunk are taken in the next grid
    # step's body (its scores wait in VMEM), where the lane maxima overlap
    # that body's matmuls instead of draining after the last one; the
    # scores stay resident in VMEM for the whole call.
    defer: bool = False
    # Token-major transposed tiles: each page's maxima by one cross-lane max
    # per score vreg, selected into the group's 128-lane output block
    # (`_fold_maxima_lanes`) instead of `_maxima_t`'s relayout.
    lanes: bool = False
    # One kernel body for all ring slots (the slot a traced index), as K20's
    # "ds" for the prefill tiles: a third of the bodies, so wider groups
    # (`pages`) stay below the code size the grid steps keep resident.
    dyn_slot: bool = False
    # The ahead group's descriptors spread over all of a body's chunks
    # instead of its first `_DMA_ISSUE_CHUNKS`.
    spread: bool = False
    # Pages per grid step of the decode tiles (0: the caller's), where it
    # divides the block-table row (the score width stays the same).
    pages: int = 0
    # Decode-sized steps score every request in the decode tiles: no large
    # class, so no conditional around it in every indexer layer. A request
    # of more than `block_q` rows (a prefill chunk) takes several tiles,
    # scored with the decode tiles' queries rather than the large tiles'.
    one_class: bool = False
    # With `defer`: the output in VMEM memory space, written in place, rather
    # than a resident pipelined block (two buffers and a copy-out at the
    # end), so `defer` holds up to `_VMEM_OUT_MAX_BYTES` of output.
    vmem_out: bool = False
    # Bodies that score up to half a group specialised on whether the ahead
    # group's live pages fit in half a group: if so they start only that
    # half's copies (each copy's scalar work bounds such bodies, whether its
    # page is live or not). The twins are `ds` bodies; without `ds` only
    # step 0's copies change.
    half: bool = False
    # Bodies specialised on the ahead group's live chunks too (the same
    # counts as the scored ones): a body issues the ahead group's page
    # copies only up to that count's pages, those below the previous count
    # unpredicated, instead of a predicated descriptor for every page of
    # the group (~4 scalar bundles each: 256-page groups of ~100 live pages
    # at DCP 8 spent most of a body issuing descriptors that never run).
    # 1 ("nb"): the ahead group's count as at most / more than half the
    # group's chunks, for bodies scoring at most half (the larger bodies are
    # bound on their pushes); 2 ("nball"): every count, for every body.
    # With ``ds`` only; with ``half`` too, these bodies replace `half`'s
    # (which keeps its step-0 issue).
    next_bodies: int = 0
    # "cs<digits>": the scored-chunk counts that get a body (the group's
    # chunk count is added), e.g. "cs3468" for 3/4/6/8 of 8 chunks, in place
    # of `even_counts` / `every_count`: each body costs code (the kernel's
    # time follows its code size: every count, 12 bodies with "nb", cost
    # ~4% at 4 live chunks vs 6 bodies), so pick the counts the served
    # contexts need (DCP 8: 90-136 pages per rank of 256).
    count_set: tuple = ()
    # Two work items per grid step ("pair<digits>", "pair" = "pair4"; with
    # defer, vout, nb, ds, lanes): two items of at most J live chunks, J a
    # digit (and a body count), run the J-chunk body as one straight-line
    # region, both page waits first; other steps run each item's own body in
    # a loop. The queries are one VMEM block, and the ring has 5 slots (3
    # work items ahead).
    pair: tuple = ()
    # "pairt<N>": `pair` only on steps of at least N query rows (the rows
    # `pmin` counts); smaller steps keep the one-item program.
    pair_min_rows: int = 0
    # ``unpair``: with `lanes` and without `defer`, each folded page scored
    # against the unpaired query tile (`_chunk_lanes_unpaired`), no zero half
    # in the contraction; same products and f32 sums.
    unpair: bool = False
    # ``pmin<N>``: calls of fewer than N query rows keep the caller's group
    # width instead of `pages` (few requests: the bigger groups' DMA fill and
    # predicated descriptor slots are not amortized).
    pages_min_rows: int = 0
    # ``pp<N>``: the ahead group's descriptors issued N per page pair (at
    # least enough that the body's chunks issue the whole group) instead of
    # over the first `issue_chunks` chunks (0: off).
    per_pair: int = 0
    # Score the decode tiles as one stream of 32-page chunks over all
    # requests, this many chunks per grid step (`_kernel_v3_flat`; 0: off),
    # when the class has at least `flat_min_rows` query rows (tokens x
    # folded index heads). Not with `quad`, `tail` or `tm`/`tm8`.
    flat: int = 0
    flat_min_rows: int = 0
    # Classes of at most this many query rows walk 4 chunks per grid step
    # instead of `flat` (0: off).
    flat4_max_rows: int = 0
    # Classes of at least this many query rows walk 16 chunks per grid step
    # instead of `flat` (0: off).
    flat16_min_rows: int = 0
    # ``picks<N>`` (``picks``: N = 1): the flat stream picks the decode
    # candidates from its VMEM scores (`_kernel_v3_flat_picks`) in steps of
    # at least N query rows, when the caller gives it their pick
    # (`FlatPicks`), instead of a separate call reading the scores back
    # (0: off). Its per-step picks pay off over many blocks and steps.
    picks_min_rows: int = 0
    # ``nopicks<N>``: not in steps of exactly N query rows (repeatable).
    picks_skip_rows: tuple = ()


_DECODE_OPT_LOGGED = False


class PrefillOpt(NamedTuple):
    """`indexer_prefill_opt` for the token-major-reduced
    (`_chunk_maxima`, prefill) tiles of kernel v3."""

    # One page per MXU row against the unpaired query (`_chunk_maxima_unpaired`).
    unpair: bool = False
    # Pages per dot (0: `_v3_chunk`'s default).
    chunk: int = 0
    # Query tiles of one request scored per grid step on the fp8 tiles of
    # folded 4-bit pages (0: `_FP8_TILES_PER_STEP`).
    tiles: int = 0
    # A body per count of scored chunks (not powers of two only) on every
    # prefill tile, not the fp8 ones only: a group's last chunks past the
    # request's pages are not scored; only the all-chunks body keeps its
    # full-group copy variant (`_kernel_v3` full_last_only).
    every: bool = False
    # Each tile scores only the pages its last query row sees. Always on for
    # the DCP prefill tiles here (`_class_scores` visible_lens); accepted
    # for the stack14 spelling, no effect.
    causal: bool = False


_PREFILL_OPT_LOGGED = False


def prefill_opt() -> PrefillOpt:
    """Parse `indexer_prefill_opt` (read through the plan, at
    trace time): ``unpair``, ``chunk<N>`` (N in 2, 4, ..., 64), ``tiles<N>``
    (N in 1, 2, 4), ``every``, ``causal``, separated by commas or ``+``."""
    global _PREFILL_OPT_LOGGED

    spec = model_plan.value("indexer_prefill_opt")
    opt = PrefillOpt()
    for item in filter(None, (x.strip() for x in spec.replace("+", ",").split(","))):
        if item == "unpair":
            opt = opt._replace(unpair=True)
        elif item.startswith("chunk") and item[5:] in ("2", "4", "8", "16", "32", "64"):
            opt = opt._replace(chunk=int(item[5:]))
        elif item.startswith("tiles") and item[5:] in ("1", "2", "4"):
            opt = opt._replace(tiles=int(item[5:]))
        elif item in ("every", "causal"):
            opt = opt._replace(**{item: True})
        else:
            raise ValueError(
                f"indexer_prefill_opt: unknown item {item!r} in {spec!r}"
            )
    if spec and not _PREFILL_OPT_LOGGED:
        _PREFILL_OPT_LOGGED = True
        logger.info(
            "indexer_prefill_opt=%s on: MSA indexer prefill tiles run "
            "unpair=%s chunk=%d tiles=%d every=%s causal=%s.",
            spec,
            opt.unpair,
            opt.chunk,
            opt.tiles,
            opt.every,
            opt.causal,
        )
    return opt


# indexer_k20 items (unpaired and fp8 prefill tiles of kernel v3, all
# bitwise): "ds" = one kernel body for all ring slots (traced slot index)
# instead of one per slot; "fb" = bodies specialised on a full ahead group,
# which start its page copies without a per-page predicate. "fb" alone
# doubles the per-slot bodies and fell off an instruction-overlay cliff
# (~5x slower); with "ds" the body count stays below it.
_K20_ITEMS = ("ds", "fb")
_K20_LOGGED = False


def k20_opt() -> tuple[str, ...]:
    """Parse `indexer_k20` (through envs, at trace time)."""
    global _K20_LOGGED

    spec = model_plan.value("indexer_k20")
    items = tuple(filter(None, (x.strip() for x in spec.replace("+", ",").split(","))))
    for item in items:
        if item not in _K20_ITEMS:
            raise ValueError(f"indexer_k20: unknown item {item!r} in {spec!r}")
    if items and not _K20_LOGGED:
        _K20_LOGGED = True
        logger.info("indexer_k20=%s on: MSA indexer prefill tiles.", spec)
    return items


# indexer_decode_k21 items. "cw": decode batches over a wide
# table in transposed row blocks pick their candidates' scan width
# (`msa_dcp.local_candidates`); same picks bit for bit.
_K21_ITEMS = ("cw",)
_K21_LOGGED = False


def decode_k21() -> frozenset:
    """Parse `indexer_decode_k21` (read through envs, at trace
    time): ``+``- or comma-separated items of `_K21_ITEMS`."""
    global _K21_LOGGED

    spec = model_plan.value("indexer_decode_k21")
    items = frozenset(
        filter(None, (x.strip() for x in spec.replace("+", ",").split(",")))
    )
    for item in items:
        if item not in _K21_ITEMS:
            raise ValueError(
                f"indexer_decode_k21: unknown item {item!r} in {spec!r}"
            )
    if spec and not _K21_LOGGED:
        _K21_LOGGED = True
        logger.info("indexer_decode_k21=%s on: %s", spec, sorted(items))
    return items


def decode_opt() -> DecodeOpt:
    """Parse `indexer_decode_opt` (read through envs, at trace
    time): comma- or ``+``-separated items, one per `DecodeOpt` field."""
    global _DECODE_OPT_LOGGED

    spec = model_plan.value("indexer_decode_opt")
    opt = DecodeOpt()
    # "+" separates items too: EXTRA_SERVER_ENV-style lists split on commas.
    for item in filter(None, (x.strip() for x in spec.replace("+", ",").split(","))):
        if item == "issue":
            opt = opt._replace(issue=True)
        elif item == "quad":
            opt = opt._replace(quad=True)
        elif item == "noclamp":
            opt = opt._replace(noclamp=True)
        elif item == "full":
            opt = opt._replace(full=True)
        elif item == "counts":
            opt = opt._replace(every_count=True)
        elif item == "even":
            opt = opt._replace(even_counts=True)
        elif item == "oneclass":
            opt = opt._replace(one_class=True)
        elif item == "vout":
            opt = opt._replace(vmem_out=True)
        elif item == "half":
            opt = opt._replace(half=True)
        elif item.startswith("cs") and item[2:].isdigit():
            opt = opt._replace(count_set=tuple(sorted({int(c) for c in item[2:]})))
        elif item.startswith("pairt") and item[5:].isdigit():
            opt = opt._replace(pair_min_rows=int(item[5:]))
        elif item.startswith("pair") and (item[4:].isdigit() or item == "pair"):
            opt = opt._replace(pair=tuple(sorted({int(c) for c in item[4:] or "4"})))
        elif item in ("nb", "nball"):
            opt = opt._replace(next_bodies=1 if item == "nb" else 2)
        elif item == "defer":
            opt = opt._replace(defer=True)
        elif item == "lanes":
            opt = opt._replace(lanes=True)
        elif item == "ds":
            opt = opt._replace(dyn_slot=True)
        elif item == "spread":
            opt = opt._replace(spread=True)
        elif item == "unpair":
            opt = opt._replace(unpair=True)
        elif item.startswith("flat") and item[4:] in ("4", "8", "16"):
            opt = opt._replace(flat=int(item[4:]))
        elif item.startswith("flatmin") and item[7:].isdigit():
            opt = opt._replace(flat_min_rows=int(item[7:]))
        elif item.startswith("flat4max") and item[8:].isdigit():
            opt = opt._replace(flat4_max_rows=int(item[8:]))
        elif item.startswith("flat16min") and item[9:].isdigit():
            opt = opt._replace(flat16_min_rows=int(item[9:]))
        elif item.startswith("nopicks") and item[7:].isdigit():
            opt = opt._replace(picks_skip_rows=(*opt.picks_skip_rows, int(item[7:])))
        elif item.startswith("picks") and (item[5:].isdigit() or item == "picks"):
            opt = opt._replace(picks_min_rows=int(item[5:] or 1))
        elif item.startswith("pages") and item[5:] in ("128", "256", "512"):
            opt = opt._replace(pages=int(item[5:]))
        elif item.startswith("pmin") and item[4:].isdigit():
            opt = opt._replace(pages_min_rows=int(item[4:]))
        elif item.startswith("pp") and item[2:].isdigit() and int(item[2:]) >= 1:
            opt = opt._replace(per_pair=int(item[2:]))
        elif item in ("tm", "tm8"):
            opt = opt._replace(token_scores=16 if item == "tm" else 8)
        elif item.startswith("tail") and item[4:] in ("4", "8", "16"):
            opt = opt._replace(tail=int(item[4:]))
        elif item.startswith("slots") and item[5:].isdigit() and int(item[5:]) >= 2:
            opt = opt._replace(slots=int(item[5:]))
        else:
            raise ValueError(
                f"indexer_decode_opt: unknown item {item!r} in {spec!r}"
            )
    if spec and not _DECODE_OPT_LOGGED:
        _DECODE_OPT_LOGGED = True
        logger.info(
            "indexer_decode_opt=%s on: MSA indexer decode tiles run "
            "issue=%s slots=%d quad=%s noclamp=%s full=%s tail=%d counts=%s tm=%d "
            "defer=%s lanes=%s ds=%s spread=%s pages=%d even=%s oneclass=%s vout=%s "
            "half=%s unpair=%s pmin=%d pp=%d nb=%d cs=%s pair=%s pairt=%d "
            "flat=%d flatmin=%d flat4max=%d flat16min=%d picks=%d nopicks=%s.",
            spec,
            opt.issue,
            opt.slots,
            opt.quad,
            opt.noclamp,
            opt.full,
            opt.tail,
            opt.every_count,
            opt.token_scores,
            opt.defer,
            opt.lanes,
            opt.dyn_slot,
            opt.spread,
            opt.pages,
            opt.even_counts,
            opt.one_class,
            opt.vmem_out,
            opt.half,
            opt.unpair,
            opt.pages_min_rows,
            opt.per_pair,
            opt.next_bodies,
            opt.count_set,
            opt.pair,
            opt.pair_min_rows,
            opt.flat,
            opt.flat_min_rows,
            opt.flat4_max_rows,
            opt.flat16_min_rows,
            opt.picks_min_rows,
            opt.picks_skip_rows,
        )
    return opt


# Folded 4-bit and fp8 tiles of up to this many rows score transposed
# (`_chunk_maxima_t`, maxima across lanes); larger ones score token-major
# (maxima across sublanes), a folded page with its slot scales folded into
# the keys.
_TRANSPOSED_MAX_ROWS = 64
# Largest decode output `DecodeOpt.defer` keeps resident in VMEM: the 48-
# to 160-row buckets' padded tiles at max_num_seqs 32 and 1M tokens (DCP2:
# f32[528 .. 640, 4096], 8.6 .. 10.5 MB). Its VMEM limit is two outputs +
# the page ring + 16 MiB (~42 MiB here, of tpu7x's 64 MiB per core). The
# DCP4 two-head buckets' 12-13 MB outputs measured slower resident on tpu7x.
_DEFER_MAX_OUT_BYTES = 10 << 20
# `DecodeOpt.vmem_out` keeps `defer` up to this output: one copy, in place
# (DCP 8 decode buckets of up to 512 tokens: f32[<= 4608, 1024], <= 18.9 MB).
_VMEM_OUT_MAX_BYTES = 24 << 20


def _scores_transposed(block_q: int, rows_per_page: int, dtype) -> bool:
    """Whether `_kernel_v3` scores `block_q`-row tiles of these pages with
    `_chunk_maxima_t`."""
    fp8 = dtype == jnp.float8_e4m3fn and FP8_MXU_KEYS
    folded = msa_fp4.scales_in_page(rows_per_page, dtype)
    return (folded or fp8) and block_q <= _TRANSPOSED_MAX_ROWS


def _paired_query(q: jax.Array) -> jax.Array:
    """``[Bq, D]`` -> ``[[q, 0], [0, q]]`` of ``[2 Bq, 2 D]``."""
    zeros = jnp.zeros_like(q)
    return jnp.concatenate(
        [
            jnp.concatenate([q, zeros], axis=1),
            jnp.concatenate([zeros, q], axis=1),
        ],
        axis=0,
    )


def _chunk_maxima(q_pair, page_keys, num_pages, scale_cols=None) -> jax.Array:
    """``[num_pages, Bq]`` block maxima of `num_pages` pages against a query
    tile given as `_paired_query`.

    Pages ``j`` and ``h + j`` (``h = num_pages / 2``) share one MXU row,
    ``[k_j | k_h+j] @ q_pair^T``: both are scored with one contraction of
    ``2 D``, the MXU depth at D = 128. `page_keys(j)` is page ``j``'s
    ``[S, D]`` keys. `scale_cols`
    (``[S, num_pages]`` f32, unscaled 4-bit keys) scales each key's score
    after the dot.
    """
    half = num_pages // 2
    block_q = q_pair.shape[0] // 2
    keys = [
        jnp.concatenate([page_keys(j), page_keys(half + j)], axis=1)
        for j in range(half)
    ]
    page_size = keys[0].shape[0]
    s = jax.lax.dot_general(
        jnp.concatenate(keys, axis=0),
        q_pair,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [half * S, 2 Bq]
    if scale_cols is not None:
        left, right = (
            jnp.concatenate([scale_cols[:, p : p + 1] for p in pages], axis=0)
            for pages in (range(half), range(half, num_pages))
        )  # [half * S, 1] each: page j's and page half + j's token scales
        col = jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = s * jnp.where(col < block_q, left, right)
    m = jnp.max(s.reshape(half, page_size, 2 * block_q), axis=1)
    return jnp.concatenate([m[:, :block_q], m[:, block_q:]], axis=0)


def _split_query(q: jax.Array) -> jax.Array:
    """f32 ``[Bq, D]`` -> fp8 ``[Bq, 2 D]``: ``[hi, lo]`` with ``hi + lo ~ q``."""
    hi = q.astype(jnp.float8_e4m3fn)
    lo = (q - hi.astype(jnp.float32)).astype(jnp.float8_e4m3fn)
    return jnp.concatenate([hi, lo], axis=1)


def _fp8_query(q: jax.Array) -> tuple[jax.Array, jax.Array]:
    """f32 ``[Bq, D]`` -> (`_split_query` of each row scaled to `_FP8_Q_MAX`,
    the ``[Bq, 1]`` row scales that undo it)."""
    amax = jnp.max(jnp.abs(q), axis=1, keepdims=True)  # [Bq, 1]
    amax = jnp.where(amax > 0, amax, 1.0)
    return _split_query(q * (_FP8_Q_MAX / amax)), amax * (1.0 / _FP8_Q_MAX)


def _fp8_query_t(q: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`_fp8_query` of ``[Bq, D]`` rows, transposed: fp8 ``[2 D, Bq]``
    (``[hi; lo]``) and the ``[1, Bq]`` row scales, the same values. With the
    rows on lanes, each row's amax is a max down sublanes and its scale one
    reciprocal per 128 rows; row-major, the amax is a cross-lane max and the
    reciprocal runs once per 8 rows (AOT, 2048 rows: 1036 -> 657 bundles
    with `_kernel_v3_tiles`' 128-row blocks)."""
    qt = q.T.astype(jnp.float32)  # [D, Bq]
    amax = jnp.max(jnp.abs(qt), axis=0, keepdims=True)  # [1, Bq]
    amax = jnp.where(amax > 0, amax, 1.0)
    x = qt * (_FP8_Q_MAX / amax)
    hi = x.astype(jnp.float8_e4m3fn)
    lo = (x - hi.astype(jnp.float32)).astype(jnp.float8_e4m3fn)
    return jnp.concatenate([hi, lo], axis=0), amax * (1.0 / _FP8_Q_MAX)


def _chunk_maxima_split(
    q_split, page_keys, num_pages, scale_cols=None, scale_bcast=None, q_t=False
) -> jax.Array:
    """`_chunk_maxima` for a query tile given as `_split_query`: one page per
    MXU row, ``[k_j | k_j] @ [hi | lo]^T`` (fp8 keys), a contraction of ``2 D``
    and ``Bq`` result columns per page, as paired pages have. `scale_cols`
    (``[S, num_pages]`` f32, unscaled 4-bit keys) scales each key's score
    after the dot, one page's rows at a time: one multiply over the whole
    product made Mosaic store and reload it before the maxima.

    The scaling and the page maxima run on packed bf16 (two values per 32-bit
    lane): each popped f32 score is rounded to bf16 and multiplied by its
    slot's scale rounded to bf16, so a page maximum carries three bf16
    roundings (2^-8 relative each), well under the 4-bit keys' own
    quantization error. `ClassScores.score_bits` (the candidate picks' f32
    keys) relies on these maxima being bf16 values. `scale_bcast`
    (``[num_pages, S, 128]`` bf16) holds the scales already broadcast
    across lanes, in place of `scale_cols`. `q_t`: the tile is given
    transposed, ``[2 D, Bq]`` (`_fp8_query_t`).
    """
    keys = [page_keys(j) for j in range(num_pages)]
    page_size = keys[0].shape[0]
    block_q = q_split.shape[1] if q_t else q_split.shape[0]
    s = jax.lax.dot_general(
        jnp.concatenate([jnp.concatenate([k, k], axis=1) for k in keys], axis=0),
        q_split,
        (((1,), (0 if q_t else 1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [num_pages * S, Bq]
    if scale_cols is None and scale_bcast is None:
        return jnp.max(s.reshape(num_pages, page_size, block_q), axis=1)
    if scale_bcast is not None:
        # Page j's slot scales already broadcast across 128 lanes in VMEM
        # ([num_pages, S, 128] bf16), repeated over the lane blocks.
        reps = block_q // scale_bcast.shape[-1]
        scaled = [
            s[j * page_size : (j + 1) * page_size].astype(jnp.bfloat16)
            * jnp.concatenate([scale_bcast[j]] * reps, axis=1)
            for j in range(num_pages)
        ]
    else:
        scales = scale_cols.astype(jnp.bfloat16)
        scaled = [
            s[j * page_size : (j + 1) * page_size].astype(jnp.bfloat16)
            * scales[:, j : j + 1]
            for j in range(num_pages)
        ]
    if num_pages % _SUBLANES or page_size % _BF16_SUBLANES:
        return jnp.concatenate(
            [jnp.max(x, axis=0, keepdims=True).astype(jnp.float32) for x in scaled],
            axis=0,
        )
    # Each page's rows folded to one packed bf16 vreg row block, widened to
    # f32 and its two halves folded, then eight pages' blocks reduced together
    # across sublanes (`_sublane_maxima`).
    parts = []
    for x in scaled:
        folded = jnp.max(
            x.reshape(page_size // _BF16_SUBLANES, _BF16_SUBLANES, x.shape[1]), axis=0
        ).astype(jnp.float32)
        parts.append(jnp.maximum(folded[:_SUBLANES], folded[_SUBLANES:]))
    return jnp.concatenate(
        [
            _sublane_maxima(parts[g : g + _SUBLANES])
            for g in range(0, num_pages, _SUBLANES)
        ],
        axis=0,
    )


_SUBLANES = 8
# Rows of one packed bf16 vreg.
_BF16_SUBLANES = 16


def _sublane_maxima(parts: list[jax.Array]) -> jax.Array:
    """Eight ``[8, N]`` blocks -> ``[8, N]`` whose row ``i`` is the max over
    the rows of ``parts[i]``: three rounds that each halve every block's rows
    and pack two blocks into one (a select, a sublane roll and a max per
    pair), in place of a sublane reduction per block and a select per row."""
    row = jax.lax.broadcasted_iota(jnp.int32, parts[0].shape, 0)
    for half in (4, 2, 1):
        first = (row // half) % 2 == 0
        packed = []
        for i in range(len(parts) // 2):
            a, b = parts[i], parts[i + len(parts) // 2]
            keep = jnp.where(first, a, b)
            other = jnp.where(first, b, a)
            # Row r of `keep` meets the row `half` away in its own block.
            moved = jnp.where(
                first,
                pltpu.roll(other, _SUBLANES - half, 0),
                pltpu.roll(other, half, 0),
            )
            packed.append(jnp.maximum(keep, moved))
        parts = packed
    return parts[0]


def _chunk_maxima_unpaired(q, page_keys, num_pages, scale_cols=None) -> jax.Array:
    """`_chunk_maxima` with one page per MXU row: ``[k_0; ...; k_n] @ q^T``,
    a contraction of ``D`` against the unpaired ``[Bq, D]`` query tile.

    The paired form streams every key row twice as deep (``2 D``, half of it
    against zeros) through every ``2 Bq`` result column: its matmul pushes per
    page are twice these. The products and their f32 sums are the same.
    """
    keys = [page_keys(j) for j in range(num_pages)]
    page_size = keys[0].shape[0]
    s = jax.lax.dot_general(
        jnp.concatenate(keys, axis=0),
        q,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [num_pages * S, Bq]
    if scale_cols is not None:
        s = s * jnp.concatenate(
            [scale_cols[:, p : p + 1] for p in range(num_pages)], axis=0
        )
    return jnp.max(s.reshape(num_pages, page_size, q.shape[0]), axis=1)


# Keys enter the MXU as fp8 in the transposed path: fp8 caches as stored and
# 4-bit keys converted exactly (|k| <= 8), half the bytes of bf16 keys per
# transposed weight push, and no fp8 -> bf16 unpack (AOT, 128 pages at 8 rows:
# fp8 2,171 -> 819 bundles, 4-bit 1,323 -> 1,008). Products and their f32
# sums are those of bf16 keys.
FP8_MXU_KEYS = True


def _transposed_keys(buf, p, live, dtype, folded, masked):
    """Page `p` of `buf` as ``[S, D]`` MXU keys: 4-bit keys unscaled, fp8 keys
    of a page past the request's end (`masked`) zeroed, as stale VMEM may hold
    NaN, which would reach the paired page's scores through the zero half of
    the paired query."""
    rows = buf.shape[1]
    key_dtype = jnp.float8_e4m3fn if FP8_MXU_KEYS else jnp.bfloat16
    if folded:
        k = pltpu.bitcast(buf[p, : rows - 1], jnp.int4)
    else:
        w = buf[p]
        k = pltpu.bitcast(jnp.where(p < live, w, 0) if masked else w, dtype)
    return k if k.dtype == key_dtype else k.astype(key_dtype)


def _chunk_maxima_t(
    q_pair,
    buf,
    first,
    chunk,
    live,
    issue,
    *,
    dtype,
    folded,
    reduce=True,
    lanes_acc=None,
    lane_base=0,
    paired=True,
) -> jax.Array:
    """``[Bq, chunk]`` block maxima of the pages ``buf[first : first + chunk]``
    with the scores computed transposed, ``[2 Bq, tokens]``: the MXU result
    is ``2 Bq`` rows rather than ``chunk * S / 2``. A folded 4-bit page's
    per-token scales are a lane vector (the page's last word row), applied by
    a sublane broadcast. `issue(j)` runs among the keys of page pair ``j``.
    With `paired` False, `q_pair` is the plain ``[Bq, D]`` tile and folded
    pages are scored into `lanes_acc` by `_chunk_lanes_unpaired`.
    """
    rows = buf.shape[1]
    half = chunk // 2
    if not paired:
        return _chunk_lanes_unpaired(
            q_pair, buf, first, chunk, issue, lanes_acc, lane_base, dtype
        )
    block_q = q_pair.shape[0] // 2
    keys, scale_rows = [], [[], []]
    for j in range(half):
        issue(j)
        pair = []
        for side, p in enumerate((first + j, first + half + j)):
            # Only the right page of a pair can be past the end while its
            # partner is not.
            pair.append(_transposed_keys(buf, p, live, dtype, folded, side == 1))
            if folded:
                s = pltpu.bitcast(buf[p, rows - 1 :], jnp.float32)  # [1, S]
                # Stale VMEM past the request's end, unwritten slots: scale 0.
                if lanes_acc is not None:
                    # A page past the request's end only reaches its own
                    # (never read) maxima: its int4 keys are finite, so the
                    # zero half of q_pair keeps its partner's scores exact.
                    scale_rows[side].append(jnp.where(jnp.isfinite(s), s, 0.0))
                else:
                    scale_rows[side].append(
                        jnp.where(jnp.isfinite(s) & (p < live), s, 0.0)
                    )
        keys.append(jnp.concatenate(pair, axis=1))
    page_size = keys[0].shape[0]
    s = jax.lax.dot_general(
        q_pair,
        jnp.concatenate(keys, axis=0),
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [2 Bq, half * S]
    if folded:
        left, right = (jnp.concatenate(r, axis=1) for r in scale_rows)
        if lanes_acc is not None:
            # Rows < Bq hold the left pages' scores: whole vregs (Bq % 8 == 0).
            s = jnp.concatenate([s[:block_q] * left, s[block_q:] * right], axis=0)
        else:
            row = jax.lax.broadcasted_iota(jnp.int32, s.shape, 0)
            s = s * jnp.where(row < block_q, left, right)
    if not reduce:
        return s
    if lanes_acc is not None:
        return _fold_maxima_lanes(lanes_acc, s, half, page_size, base=lane_base)
    return _maxima_t(s, half, page_size)


def _chunk_lanes_unpaired(q, buf, first, chunk, issue, acc, lane_base, dtype):
    """`_chunk_maxima_t` of folded pages against the unpaired ``[Bq, D]``
    query: ``q @ [k_0 | ... | k_n]^T``, a contraction of ``D`` with each
    page's keys as their own MXU columns, rather than two pages per row
    against the paired query, half of whose contraction is zeros (the same
    products and f32 sums). Each page's maxima go into lane ``lane_base + p``
    of `acc` (`_fold_maxima_lanes`)."""
    rows = buf.shape[1]
    keys, scales = [], []
    for p in range(chunk):
        if p % 2 == 0:
            issue(p // 2)
        keys.append(_transposed_keys(buf, first + p, None, dtype, True, False))
        s = pltpu.bitcast(buf[first + p, rows - 1 :], jnp.float32)  # [1, S]
        # Stale VMEM past the request's end, unwritten slots: scale 0.
        scales.append(jnp.where(jnp.isfinite(s), s, 0.0))
    page_size = keys[0].shape[0]
    s = jax.lax.dot_general(
        q,
        jnp.concatenate(keys, axis=0),
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [Bq, chunk * S]
    s = s * jnp.concatenate(scales, axis=1)
    lane = jax.lax.broadcasted_iota(jnp.int32, acc.shape, 1)
    for p in range(chunk):
        col = jnp.max(s[:, p * page_size : (p + 1) * page_size], axis=1, keepdims=True)
        acc = jnp.where(lane == lane_base + p, col, acc)
    return acc


def _maxima_t(s, half, page_size) -> jax.Array:
    """`_chunk_maxima_t`'s ``[2 Bq, half * S]`` scores -> ``[Bq, 2 half]``."""
    block_q = s.shape[0] // 2
    m = jnp.max(s.reshape(2 * block_q, half, page_size), axis=2)  # [2 Bq, half]
    return jnp.concatenate([m[:block_q], m[block_q:]], axis=1)


def _fold_maxima_lanes(acc, s, half, page_size, base=0, mod=None) -> jax.Array:
    """`_maxima_t` without its relayout: each page's ``[Bq, S]`` score block
    is reduced across its lanes (one cross-lane max per vreg) and the column
    is selected into lane ``base + p`` of `acc` (``[Bq, W]``; with `mod`,
    every lane ``l`` with ``l % mod == base + p``). `_maxima_t`'s reshape
    to ``[2 Bq, half, S]`` transposes rows and pages through sublane
    shuffles (~5 per page) and moves the maxima from sublanes to lanes."""
    block_q = s.shape[0] // 2
    lane = jax.lax.broadcasted_iota(jnp.int32, acc.shape, 1)
    if mod is not None:
        lane = lane % mod
    for j in range(half):
        for side in range(2):
            v = s[
                side * block_q : (side + 1) * block_q,
                j * page_size : (j + 1) * page_size,
            ]
            col = jnp.max(v, axis=1, keepdims=True)  # [Bq, 1]
            acc = jnp.where(lane == base + side * half + j, col, acc)
    return acc


def _block_diag_query(q: jax.Array, n: int) -> jax.Array:
    """``[Bq, D]`` -> block-diagonal ``[n Bq, n D]`` (n copies of q)."""
    zeros = jnp.zeros_like(q)
    return jnp.concatenate(
        [
            jnp.concatenate([q if i == k else zeros for k in range(n)], axis=1)
            for i in range(n)
        ],
        axis=0,
    )


def _chunk_maxima_t4(q_quad, buf, first, chunk, live, issue) -> jax.Array:
    """`_chunk_maxima_t` for folded 4-bit pages and fp8 queries with four
    pages per MXU row: pages ``first + i * chunk / 4 + j`` (i = 0..3) share
    row ``j``, ``[k_0 | k_1 | k_2 | k_3] @ q_quad^T`` with a contraction of
    ``4 D``. int4 keys are exact in fp8; past-the-end pages get scale 0."""
    rows = buf.shape[1]
    quarter = chunk // 4
    block_q = q_quad.shape[0] // 4
    keys, scale_rows = [], [[], [], [], []]
    for j in range(quarter):
        issue(2 * j)
        issue(2 * j + 1)
        parts = []
        for side in range(4):
            p = first + side * quarter + j
            parts.append(
                pltpu.bitcast(buf[p, : rows - 1], jnp.int4).astype(jnp.float8_e4m3fn)
            )
            s = pltpu.bitcast(buf[p, rows - 1 :], jnp.float32)  # [1, S]
            scale_rows[side].append(jnp.where(jnp.isfinite(s) & (p < live), s, 0.0))
        keys.append(jnp.concatenate(parts, axis=1))
    page_size = keys[0].shape[0]
    s = jax.lax.dot_general(
        q_quad,
        jnp.concatenate(keys, axis=0),
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [4 Bq, quarter * S]
    sc = [jnp.concatenate(r, axis=1) for r in scale_rows]  # [1, quarter * S] each
    row = jax.lax.broadcasted_iota(jnp.int32, s.shape, 0)
    scale = jnp.where(
        row < block_q,
        sc[0],
        jnp.where(row < 2 * block_q, sc[1], jnp.where(row < 3 * block_q, sc[2], sc[3])),
    )
    s = s * scale
    m = jnp.max(s.reshape(4 * block_q, quarter, page_size), axis=2)  # [4 Bq, quarter]
    return jnp.concatenate(
        [m[i * block_q : (i + 1) * block_q] for i in range(4)], axis=1
    )


def _f32_exponent(x: jax.Array) -> jax.Array:
    """Biased exponent field of f32 `x` (int32)."""
    return (jax.lax.bitcast_convert_type(x, jnp.int32) >> 23) & 0xFF


def _pow2(biased: jax.Array) -> jax.Array:
    """The f32 power of two of biased exponent `biased` (1..254)."""
    return jax.lax.bitcast_convert_type(biased << 23, jnp.float32)


def _fp8_query_rows(q: jax.Array) -> tuple[jax.Array, jax.Array]:
    """indexer_fp8_scores: ``[Bq, D]`` queries -> (e4m3 ``q * 2^(7 - E)``,
    ``[8, Bq]`` f32 row scales ``2^(E - 7)`` in every sublane), ``E`` the
    exponent of the row's absolute max: every scaled query is below 256 (e4m3
    max 448) and the scales are exact. The lane-major scales come from one
    MXU pass against a one-hot row (powers of two are exact in bf16), not a
    relayout."""
    q = q.astype(jnp.float32)
    amax = jnp.max(jnp.abs(q), axis=1, keepdims=True)  # [Bq, 1]
    e = jnp.clip(_f32_exponent(amax), 8, 254)
    q8 = (q * _pow2(261 - e)).astype(jnp.float8_e4m3fn)
    down = jnp.broadcast_to(_pow2(e - 7), q.shape).astype(jnp.bfloat16)
    lane = jax.lax.broadcasted_iota(jnp.int32, (8, q.shape[1]), 1)
    one_hot = (lane == 0).astype(jnp.bfloat16)
    rs = jax.lax.dot_general(
        one_hot, down, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )  # [8, Bq]
    return q8, rs


def _v3_chunk(
    pages_per_step: int, block_q: int, page_size: int, max_chunk: int = 0
) -> int:
    """Pages per dot of `_kernel_v3`: the f32 ``[chunk / 2 * S, 2 Bq]``
    product within twice `_MAX_SCORE_ELEMS` (`max_chunk`: a fixed chunk,
    `PrefillOpt.chunk`)."""
    if max_chunk:
        return min(max_chunk, pages_per_step)
    chunk = min(_PAGES_PER_CHUNK, pages_per_step)
    while chunk > 2 and chunk * page_size * block_q > 2 * _MAX_SCORE_ELEMS:
        chunk //= 2
    return chunk


def _kernel_v3(
    # Scalar prefetch
    work_ref,  # [groups] tile << _TILE_SHIFT | page group within the request
    tile_seq_ref,  # [tiles] request of each tile
    block_tables_ref,  # [max_num_seqs * pages_per_seq]
    seq_pages_ref,  # [max_num_seqs] pages of each request ([tiles] per tile)
    # In
    q_ref,  # [Bq, D]
    cache_ref,  # [pages, S / p, p, D] index cache, left in HBM
    # Out
    o_ref,  # [G, Bq], or [Bq, G] if `transposed`
    # Scratch
    buf,  # [R, G, S / p, D] ring of R groups of pages, as 32-bit words
    sems,  # DMA semaphores [R], one per ring slot
    *defer_refs,  # with `defer`: pending scores [2 Bq, chunk / 2 * S], SMEM [2]
    defer=False,
    transposed=False,
    fp8_q=False,
    fast_issue=False,
    quad=False,
    noclamp=False,
    full_bodies=False,
    tail=0,
    every_count=False,
    even_counts=False,
    token_scores=0,
    lane_maxima=False,
    unpaired=False,
    max_chunk=0,
    dyn_slot=False,
    issue_chunks=_DMA_ISSUE_CHUNKS,
    issue_per_pair=0,
    pages_per_tile=False,
    max_num_seqs=0,
    prologue=None,
    row_scale_ref=None,
    lead_only=None,
    lead_only_rows=0,
    scale_bcast_ref=None,
    half_issue=False,
    initial_pages=None,
    after_initial=None,
    next_bodies=0,
    count_set=(),
    pair_items=0,
    pair_block_q=0,
    ring_ahead=0,
    pair_joint=(),
    q_heads=0,
    full_last_only=False,
    tile_pages_at=0,
    prescaled=False,
    fp8_scores=0,
):
    """`_kernel_v2` with the pages fetched by a hand-written DMA ring of
    `_RING_SLOTS` groups: one scalar address per page and no copy for pages
    past the request's end (their scores are never read). A step issues the
    group `_RING_SLOTS - 1` steps ahead: with one group ahead, each step
    waited out its pages' DMA latency (~1.3 us per step at 64 or 128 pages,
    bench j-9956cd34).

    Each ring slot has straight-line bodies (static buffers, so the
    scheduler sees the ahead group's copies do not touch the pages being
    scored), and the ahead group's descriptors are issued among this
    group's matmuls. A wait between chunks would drain the MXU pipeline, so
    all of the group's pages are waited for first.

    A folded 4-bit page (`msa_fp4.scales_in_page`) is ``S / 8`` word rows of
    int4 keys and one row of f32 slot scales (`_chunk_maxima_t`).

    `pages_per_tile`: `seq_pages_ref` holds each tile's pages (fewer than its
    request's when its rows see fewer, `_class_scores`' `visible_lens`), and
    `max_num_seqs` sizes the block-table rows.

    `row_scale_ref` (fp8 queries): `q_ref` already holds `_fp8_query_t`'s
    split rows ``[2 D, Bq]`` and this ref their scales ``[1, Bq]``. `prologue` runs
    in every step after step 0 issues its first page copies. `lead_only`
    (with `row_scale_ref` and `dyn_slot`, a traced bool): a full group's
    scores are needed for the first `lead_only_rows` query rows only.

    `scale_bcast_ref` (``[2, chunk, S, 128]`` bf16, fp8 queries on folded
    pages): each step's first chunk scales its scores by its pages' slot
    scales already broadcast across lanes there. The previous step waits for
    this step's pages and broadcasts them under its own matmuls; broadcast at
    the body start, they held up the first chunk's maxima, whose popped
    scores spilled meanwhile.

    `initial_pages` (SMEM ``[(R - 1) * pages_per_step]``): the page ids of the
    first ``R - 1`` work items, which step 0 copies from it instead of from
    `block_tables_ref`; `after_initial()` runs once those copies are issued.

    `tile_pages_at` (indexer_tile_clip): ``seq_pages_ref[tile_pages_at +
    tile]`` are the pages a tile scores (its last row's visible pages), not
    its request's ``seq_pages_ref[seq]``; ``tile_pages_at`` is the number of
    request entries before them.

    `prescaled` (indexer_prescaled_keys): `cache_ref` is ``[N, S, D]`` bf16
    keys already scaled (`_prescale_kernel`), each request's pages
    contiguous from entry ``block_tables_ref[seq]`` (its offset) in whole
    `pages_per_step` groups, so a group is one copy and its keys are read
    as they are.

    `fp8_scores` (indexer_fp8_scores, with `prescaled`): `cache_ref` is
    ``[N, S / 4 + 1, D]`` words, a page's e4m3 keys and one row of f32
    scales (`_prescale_kernel`); the tile's queries are rounded to e4m3 once
    per tile, at its first group, with a power-of-two scale per row
    (`_fp8_query_rows`), into the last two scratch refs (``[Bq, D]`` e4m3,
    ``[8, Bq]`` f32 row scales). The dot is e4m3 x e4m3 with f32 sums; mode
    1 keys are the exact int4 values and the f32 slot scales multiply the
    products before the page max, mode 2 keys are the scaled keys over a
    power-of-two page scale that multiplies the page maxima.
    """
    if fp8_scores:
        q8_ref, rs_ref = defer_refs[-2:]
        defer_refs = defer_refs[:-2]
    slots, pages_per_step, rows, head_dim = buf.shape
    # Groups issued ahead (`ring_ahead`: fewer than the ring's slots - 1, so
    # the two work items of a `pair_items` step issue into other slots than
    # the two they score).
    ahead = ring_ahead or slots - 1
    # q_heads: q_ref is one request's tokens x (head, dim), scored as the
    # head-major folded rows, and o_ref the [heads, tokens, pages] block.
    block_q = pair_block_q or q_ref.shape[0 if row_scale_ref is None else 1] * max(
        q_heads, 1
    )
    assert not pair_items or (
        row_scale_ref is None and scale_bcast_ref is None and prologue is None
    ), "pair_items: the decode tiles' bf16 queries only"

    def q_load(v=None):
        if pair_items:
            # The whole query rows in VMEM: work item v's tile's rows.
            row = tile_seq_ref[work_ref[v] >> _TILE_SHIFT] >> _ROW_SHIFT
            return q_ref[pl.ds(pl.multiple_of(row, _ROW_ALIGN), block_q), :]
        q = q_ref[...]
        if not q_heads:
            return q
        d = q.shape[1] // q_heads
        return jnp.concatenate(
            [q[:, h * d : (h + 1) * d] for h in range(q_heads)], axis=0
        )

    if prescaled:
        folded = False
        page_size = (rows - 1) * 4 if fp8_scores else rows
    else:
        folded = msa_fp4.scales_in_page(rows, cache_ref.dtype)
        page_size = _page_tokens(rows, cache_ref.dtype)
    chunk = _v3_chunk(pages_per_step, block_q, page_size, max_chunk)
    num_keys = page_table_lib.num_keys(block_tables_ref)
    pages_per_seq = num_keys // (
        max_num_seqs or tile_pages_at or seq_pages_ref.shape[0]
    )
    step, num_steps = pl.program_id(0), pl.num_programs(0)
    # The pages as 32-bit words: a dense VMEM layout, so each key vreg is one
    # load (a packed [S / p, p, D] page tiles VMEM in (p, D) tiles).
    if not prescaled:
        words = cache_ref.bitcast(jnp.uint32).reshape(
            cache_ref.shape[0], rows, head_dim
        )

    def group(w):
        """(first block-table entry, live pages) of work item `w`."""
        entry = work_ref[w]
        tile = entry >> _TILE_SHIFT
        seq = tile_seq_ref[tile] & _SEQ_MASK
        first = (entry & _GROUP_MASK) * pages_per_step
        if pages_per_tile:
            pages = seq_pages_ref[tile]
        elif tile_pages_at:
            pages = seq_pages_ref[tile_pages_at + tile]
        else:
            pages = seq_pages_ref[seq]
        if prescaled:
            return block_tables_ref[seq] + first, jnp.maximum(pages - first, 1)
        return seq * pages_per_seq + first, jnp.maximum(pages - first, 1)

    # A group's pages in one half of a packed table: one half test per group.
    run_safe = page_table_lib.run_safe(block_tables_ref, pages_per_seq, pages_per_step)

    def page(base, g, run=None):
        if run_safe:
            if run is None:
                run = page_table_lib.run_start(block_tables_ref, base)
            return page_table_lib.load_run(block_tables_ref, run, g)
        return page_table_lib.load(block_tables_ref, base + g)

    def copy(base, g, slot, run=None, index=None):
        if index is None and pages_per_seq % pages_per_step and not noclamp:
            # Keep the last group's block-table reads in its request's row.
            first = base % pages_per_seq
            col = jnp.minimum(first + g, pages_per_seq - 1) - first
            index = page_table_lib.load(block_tables_ref, base + col)
        elif index is None:
            index = page(base, g, run)
        return pltpu.make_async_copy(
            words.at[index],
            buf.at[slot, g],
            sems.at[slot],
        )

    def group_copy(base, slot):
        """`prescaled`: a group's pages, one copy."""
        return pltpu.make_async_copy(
            cache_ref.at[pl.ds(base, pages_per_step)], buf.at[slot], sems.at[slot]
        )

    def wait_pages(live, slot):
        """Wait for the slot's `live` page copies: the slot's semaphore counts
        their bytes, so one wait per set bit of `live` waits for them all
        (a wait per page cost two serial bundles each)."""
        if prescaled:
            group_copy(0, slot).wait()
            return
        live = jnp.minimum(live, pages_per_step)
        if fast_issue:
            full = live >= pages_per_step
            pl.when(full)(fake_copy(pages_per_step, slot).wait)
        n = 1
        while n <= pages_per_step:
            cond = (live & n) != 0
            if fast_issue:
                cond = cond & jnp.logical_not(full)
            pl.when(cond)(fake_copy(n, slot).wait)
            n *= 2

    def fake_copy(n, slot):
        """A descriptor of `n` pages' bytes on the slot's semaphore, to wait on."""
        return pltpu.make_async_copy(
            words.at[pl.ds(0, n)], buf.at[slot, pl.ds(0, n)], sems.at[slot]
        )

    def start(base, live, pages, slot, full=False, initial=None):
        """Start the copies of a group's `pages` that are below its `live`
        pages, alternate pages on the second DMA queue (priority 1). With
        `full` (static) every page is live: no predicates. `initial`: the
        group's first page's offset in `initial_pages`, which holds its ids.
        `prescaled`: the whole group in one copy, started with its first
        page."""
        if prescaled:
            if 0 in pages:
                pl.when(live > 0)(lambda: group_copy(base, slot).start())
            return
        if initial is not None:
            for g in pages:
                index = initial_pages[initial + g]
                pl.when(g < live)(
                    functools.partial(
                        copy(base, g, slot, index=index).start, priority=g % 2
                    )
                )
            return
        # The group's table run, set up once for all its page reads.
        run = page_table_lib.run_start(block_tables_ref, base) if run_safe else None
        if full:
            for g in pages:
                copy(base, g, slot, run).start(priority=g % 2)
            return
        if fast_issue:
            full = live >= pages_per_step

            @pl.when(full)
            def _():
                # A full group: every page is below the request's last page,
                # inside its block-table row.
                for g in pages:
                    pltpu.make_async_copy(
                        words.at[page(base, g, run)],
                        buf.at[slot, g],
                        sems.at[slot],
                    ).start(priority=g % 2)

            for g in pages:
                pl.when((g < live) & jnp.logical_not(full))(
                    functools.partial(copy(base, g, slot, run).start, priority=g % 2)
                )
            return
        for g in pages:
            pl.when(g < live)(
                functools.partial(copy(base, g, slot, run).start, priority=g % 2)
            )

    # With `pair_items` (two work items per grid step) the work list is
    # followed by the number of work items.
    num_items = jnp.maximum(work_ref[pair_items], 1) if pair_items else num_steps

    def ahead_group(k):
        """(first entry, live pages) of work item `k`; none past the list."""
        k_base, k_live = group(jnp.minimum(k, num_items - 1))
        return k_base, jnp.where(k < num_items, k_live, 0)

    def chunk_scale_cols(slot, first, live, keep=True):
        """Pages ``[first, first + chunk)``'s slot scales ``[S, chunk]`` f32;
        stale VMEM past the request's end and unwritten slots get scale 0."""
        scale_rows = jnp.concatenate(
            [
                pltpu.bitcast(buf[slot, first + j, rows - 1 :], jnp.float32)
                for j in range(chunk)
            ],
            axis=0,
        )  # [chunk, S]
        page = first + jax.lax.broadcasted_iota(jnp.int32, scale_rows.shape, 0)
        keep = jnp.isfinite(scale_rows) & (page < live) & keep
        return jnp.where(keep, scale_rows, 0.0).T

    def prep_scales(slot, live, par, after=None):
        """The slot's first chunk's scales broadcast across 128 lanes into
        `scale_bcast_ref[par]` (its pages waited for). `after` (a chunk's
        maxima): an always-true mask computed from them orders the
        broadcasts after that chunk, off the body's first matmuls."""
        keep = True
        if after is not None:
            keep = (pltpu.bitcast(after[:, :128], jnp.int32) | 1) != 0
        cols = chunk_scale_cols(slot, 0, live, keep).astype(jnp.bfloat16)
        for j in range(chunk):
            scale_bcast_ref[par, j] = jnp.broadcast_to(
                cols[:, j : j + 1], scale_bcast_ref.shape[2:]
            )

    @pl.when(step == 0)
    def _():
        for k in range(ahead):
            k_base, k_live = ahead_group(k)
            initial = None if initial_pages is None else k * pages_per_step
            if pair_items:
                # The groups' pages a chunk at a time, only up to their live
                # chunks (three groups of mostly dead predicated descriptors
                # cost ~0.5 us per call).
                for c in range(0, pages_per_step, chunk):
                    pl.when(k_live > c)(
                        functools.partial(
                            start,
                            k_base,
                            k_live,
                            range(c, c + chunk),
                            k,
                            initial=initial,
                        )
                    )
                continue
            if not half_issue:
                start(k_base, k_live, range(pages_per_step), k, initial=initial)
                continue
            # Nothing past the grid, and a half group's copies when that
            # holds its live pages (this issue is not under any matmuls).
            half = pages_per_step // 2
            for lo, hi in ((0, half), (half, pages_per_step)):
                pl.when(k_live > lo)(
                    functools.partial(
                        start, k_base, k_live, range(lo, hi), k, initial=initial
                    )
                )
        if after_initial is not None:
            after_initial()
        if scale_bcast_ref is not None:
            wait_pages(group(0)[1], 0)
            prep_scales(0, group(0)[1], 0)
        if defer:
            entry0 = work_ref[0]
            defer_refs[0][...] = jnp.zeros(defer_refs[0].shape, jnp.float32)
            defer_refs[1][0] = (entry0 >> _TILE_SHIFT) * block_q
            defer_refs[1][1] = (entry0 & _GROUP_MASK) * pages_per_step
            defer_refs[1][2] = 0

    if prologue is not None:
        prologue()
    num_chunks = pages_per_step // chunk
    if defer:
        pend_ref, pend_pos = defer_refs

    def flush_pending():
        """Write the pending chunk's maxima into its 128-lane group block
        (a dynamic lane offset must be a multiple of 128): read, select the
        chunk's lanes, write back."""
        width = min(128, pages_per_step)
        if lane_maxima:
            # The chunk's maxima at every chunk position of the 128-lane block.
            m = _fold_maxima_lanes(
                jnp.zeros((block_q, width), jnp.float32),
                pend_ref[...],
                chunk // 2,
                page_size,
                mod=chunk,
            )
        else:
            m = _maxima_t(pend_ref[...], chunk // 2, page_size)  # [Bq, chunk]
            m = jnp.concatenate([m] * (width // chunk), axis=1) if width > chunk else m
        rows_ = pl.ds(pl.multiple_of(pend_pos[0], _ROW_ALIGN), block_q)
        lanes = pl.ds(pl.multiple_of(pend_pos[1] + 0, width), width)
        lane = jax.lax.broadcasted_iota(jnp.int32, m.shape, 1)
        hit = lane // chunk == pend_pos[2] % (width // chunk)
        # The chunk's 128-lane block within the group.
        blk = pend_pos[2] // (width // chunk)
        lanes = pl.ds(pl.multiple_of(pend_pos[1] + blk * width, width), width)
        o_ref[rows_, lanes] = jnp.where(hit, m, o_ref[rows_, lanes])

    # One straight-line body per slot and count of scored chunks, so that a
    # chunk's matmuls overlap the previous chunk's maxima.
    counts = sorted({num_chunks} | {2**k for k in range(1, 8) if 2**k < num_chunks})
    if every_count:
        counts = list(range(1, num_chunks + 1))
    elif even_counts:
        counts = sorted({num_chunks} | set(range(2, num_chunks, 2)))
    if count_set:
        counts = sorted({num_chunks} | {c for c in count_set if 0 < c < num_chunks})

    def make_item(v):
        """Work item `v`: its `body(slot, scored, next_full, ...)`,
        `dispatch()` (runs the body its live and ahead chunk counts pick),
        live pages and ring slot."""
        base, live = group(v)
        next_base, next_live = ahead_group(v + ahead)

        def start_ahead(pages, slot, next_full):
            """`start` the ahead group's `pages`; `next_full` is a bool
            (`start`'s `full`) or, with `next_bodies`, the static ``(lo, hi)``
            page bounds of the ahead group's chunk count: pages below ``lo`` are
            live (unpredicated), pages from ``hi`` on are not (not issued)."""
            if not isinstance(next_full, tuple):
                start(next_base, next_live, pages, slot, next_full)
                return
            lo, hi = next_full
            sure = [g for g in pages if g < lo]
            maybe = [g for g in pages if lo <= g < hi]
            if sure:
                start(next_base, next_live, sure, slot, True)
            if maybe:
                start(next_base, next_live, maybe, slot)

        if defer:
            # o_ref holds the whole [tiles * Bq, pages] output.
            entry = work_ref[v]
            row0 = pl.multiple_of((entry >> _TILE_SHIFT) * block_q, _ROW_ALIGN)
            col0 = pl.multiple_of(
                (entry & _GROUP_MASK) * pages_per_step, pages_per_step
            )
        fp8_row_scale = None
        if fp8_scores:

            @pl.when((work_ref[v] & _GROUP_MASK) == 0)
            def _():
                q8, rs = _fp8_query_rows(q_load(v))
                q8_ref[...] = q8
                rs_ref[...] = rs

            q_pair = q8_ref[...]  # [Bq, D] e4m3
            row_scale = None
            fp8_row_scale = rs_ref[0:1, :]  # [1, Bq]
        elif quad:
            q = q_load(v).astype(jnp.float32)
            amax = jnp.max(jnp.abs(q), axis=1, keepdims=True)  # [Bq, 1]
            amax = jnp.where(amax > 0, amax, 1.0)
            q_pair = _block_diag_query(
                (q * (_FP8_Q_MAX / amax)).astype(jnp.float8_e4m3fn), 4
            )
            row_scale = amax * (1.0 / _FP8_Q_MAX)  # [Bq, 1]
        elif row_scale_ref is not None:
            # q_ref holds the split query rows, read where each chunk's dot uses
            # them; row_scale_ref their [1, Bq] scales.
            assert fp8_q and not transposed, "split query rows: fp8 row-major tiles"
            q_pair, row_scale = None, None
        elif fp8_q:
            q_pair, row_scale = _fp8_query(q_load(v).astype(jnp.float32))  # [Bq, 2 D]
        elif unpaired:
            q_pair = q_load(v).astype(jnp.bfloat16)  # [Bq, D]
            row_scale = None
        else:
            q_pair = _paired_query(q_load(v).astype(jnp.bfloat16))
            row_scale = None
        # The ahead group's descriptors, spread over the first `issue_chunks`
        # chunks' page pairs (in one chunk they crowd its scalar slots; with
        # per-slot 128-page bodies, all chunks issued late, benches j-9956cd34 /
        # j-2e0b290e; `DecodeOpt.spread` issues over all of them).
        n_issue = min(issue_chunks, num_chunks)
        per_pair = -(-pages_per_step // (n_issue * (chunk // 2)))
        if issue_per_pair:
            # At least enough per pair that every chunk's pairs issue the group.
            per_pair = max(
                issue_per_pair, -(-pages_per_step // (num_chunks * (chunk // 2)))
            )

        def score_chunk(
            slot,
            first,
            share,
            next_full=False,
            size=None,
            pair_off=0,
            deferred=False,
            acc=None,
            lead_rows=0,
            bcast=None,
        ):
            """Score pages ``[first, first + size)`` (default a chunk), issuing
            the ahead group's descriptors `share` among the first page pairs of
            the chunk (`start`); `pair_off` is the first page pair's index in
            the chunk when a chunk runs as several smaller dots. `lead_rows`
            (split query rows in `q_ref`): score only the first rows."""
            size = chunk if size is None else size

            def issue(j):
                j += pair_off
                if j < chunk // 2:
                    start_ahead(
                        share[j * per_pair : (j + 1) * per_pair],
                        (slot + ahead) % slots,
                        next_full,
                    )

            if quad:
                m = _chunk_maxima_t4(q_pair, buf.at[slot], first, chunk, live, issue)
                m = m * row_scale
                if transposed:
                    o_ref[:, pl.ds(first, chunk)] = m
                else:
                    o_ref[pl.ds(first, chunk), :] = m.T
                return
            if not token_scores and _scores_transposed(block_q, rows, cache_ref.dtype):
                m = _chunk_maxima_t(
                    q_pair,
                    buf.at[slot],
                    first,
                    size,
                    live,
                    issue,
                    dtype=cache_ref.dtype,
                    folded=folded,
                    reduce=not deferred,
                    lanes_acc=None if deferred else acc,
                    lane_base=first,
                    paired=not unpaired,
                )  # [Bq, size]
                if acc is not None and not deferred:
                    return m  # the group's [Bq, pages_per_step] block so far
                if deferred:
                    pend_ref[...] = m
                    pend_pos[0] = row0
                    pend_pos[1] = col0
                    pend_pos[2] = first // chunk
                    return
                if defer:
                    return m  # the body writes the group's block
                if row_scale is not None:
                    m = m * row_scale
                if transposed:
                    o_ref[:, pl.ds(first, size)] = m
                else:
                    o_ref[pl.ds(first, size), :] = m.T
                return
            assert size == chunk, "split chunks need transposed scores"

            fp8_cols = page_scale = None
            if fp8_scores:
                # The pages' f32 scale rows: mode 1 slot scales (as columns of
                # one transpose), mode 2 the page scale in every lane.
                fp8_rows = jnp.concatenate(
                    [
                        pltpu.bitcast(buf[slot, first + j, rows - 1 :], jnp.float32)
                        for j in range(chunk)
                    ],
                    axis=0,
                )  # [chunk, S]
                if fp8_scores == 1:
                    fp8_cols = fp8_rows.T  # [S, chunk]
                else:
                    page_scale = fp8_rows[:, 0:1]  # [chunk, 1]
            if folded and bcast is None:
                # Each page's slot scales as a column of one transpose for the
                # chunk.
                scale_cols = chunk_scale_cols(slot, first, live)  # [S, chunk]
                if not fp8_q and not token_scores:
                    scale_cols = scale_cols.astype(jnp.bfloat16)

            def page_keys(j):
                issue(j)
                if fp8_scores:
                    return pltpu.bitcast(
                        buf[slot, first + j, : rows - 1], jnp.float8_e4m3fn
                    )  # [S, D]
                if prescaled:
                    return buf[slot, first + j]
                if folded:
                    k = pltpu.bitcast(buf[slot, first + j, : rows - 1], jnp.int4)
                    if (
                        fp8_q or token_scores == 8
                    ):  # exact (|k| <= 8); scaled after the dot
                        return k.astype(jnp.float8_e4m3fn)
                    if token_scores:  # exact; scaled after the dot
                        return k.astype(jnp.bfloat16)
                    return k.astype(jnp.bfloat16) * scale_cols[:, j : j + 1]
                # A page past the request's end was never copied: its stale words
                # may be NaN or inf, which would reach its pair's score through
                # the zero half of q_pair.
                w = jnp.where(first + j < live, buf[slot, first + j], 0)
                k = pltpu.bitcast(w, cache_ref.dtype)
                return k if fp8_q else k.astype(jnp.bfloat16)

            if fp8_q:
                maxima = _chunk_maxima_split
            else:
                maxima = _chunk_maxima_unpaired if unpaired else _chunk_maxima
            cols = pl.ds(0, lead_rows or block_q)
            if bcast is not None:
                m = maxima(
                    q_ref[:, cols], page_keys, chunk, scale_bcast=bcast, q_t=True
                )
            elif row_scale_ref is not None:
                m = maxima(
                    q_ref[:, cols],
                    page_keys,
                    chunk,
                    scale_cols if folded else None,
                    q_t=True,
                )
            else:
                m = maxima(
                    q_pair,
                    page_keys,
                    chunk,
                    fp8_cols
                    if fp8_scores
                    else scale_cols if folded and (fp8_q or token_scores) else None,
                )
            if page_scale is not None:
                m = m * page_scale
            if fp8_row_scale is not None:
                m = m * fp8_row_scale
            if row_scale_ref is not None:
                m = m * row_scale_ref[:, cols]
            elif row_scale is not None:
                m = m * row_scale.T
            if transposed:
                o_ref[:, pl.ds(first, chunk)] = m.T
            else:
                o_ref[pl.ds(first, chunk), cols] = m
                return m

        share = per_pair * (chunk // 2)
        tail_split = (
            0 < tail < chunk
            and chunk % tail == 0
            and not quad
            and not token_scores
            and _scores_transposed(block_q, rows, cache_ref.dtype)
        )

        def body(
            slot, scored, next_full=False, lead_rows=0, issued=pages_per_step, wait=True
        ):
            """Score the group's first `scored` chunks; the rest are past the
            request's last page (their scores are never read) and only issue
            their share of the ahead group's descriptors (of its first `issued`
            pages). `lead_rows`: score only the first query rows (`score_chunk`)."""
            if scale_bcast_ref is None:
                if wait:
                    wait_pages(live, slot)
            else:
                # This step's pages were waited for a step ago; the next step's,
                # issued a step ago, are waited for here so that its first
                # chunk's scales are broadcast under this step's matmuls.
                next1_slot = (v + 1) % slots
                next1_live = ahead_group(v + 1)[1]
                wait_pages(next1_live, next1_slot)
            done = []
            gate_m = None
            acc = (
                jnp.zeros((block_q, pages_per_step), jnp.float32)
                if lane_maxima
                else None
            )
            if defer:
                # The previous step's last chunk (a dummy at step 0: chunk 0's
                # own maxima overwrite it below).
                flush_pending()
            for c in range(num_chunks):
                pages = range(min(c * share, issued), min((c + 1) * share, issued))
                if defer and c == scored - 1 and c > 0:
                    score_chunk(slot, c * chunk, pages, next_full, deferred=True)
                elif c < scored - 1 or (c == scored - 1 and not tail_split):
                    m = score_chunk(
                        slot,
                        c * chunk,
                        pages,
                        next_full,
                        acc=acc,
                        lead_rows=lead_rows,
                        bcast=(
                            scale_bcast_ref.at[v % 2]
                            if scale_bcast_ref is not None and c == 0
                            else None
                        ),
                    )
                    if lane_maxima:
                        acc = m
                    elif defer:
                        done.append(m)
                    if c == min(1, scored - 1):
                        gate_m = m
                elif c == scored - 1:
                    # The last scored chunk as `tail`-page dots: the maxima
                    # still to do after its last matmul are one small dot's.
                    for off in range(0, chunk, tail):
                        score_chunk(
                            slot,
                            c * chunk + off,
                            pages,
                            next_full,
                            size=tail,
                            pair_off=off // 2,
                        )
                else:
                    start_ahead(pages, (slot + ahead) % slots, next_full)
            if lane_maxima:
                # Lanes of chunks past the request's end (never read) and of the
                # deferred chunk (filled in by the next step's flush) stay zero.
                if defer:
                    o_ref[pl.ds(row0, block_q), pl.ds(col0, pages_per_step)] = acc
                else:
                    o_ref[...] = acc.reshape(o_ref.shape) if q_heads else acc
            elif defer:
                # Chunks scored here (the deferred one and those past the
                # request's end are filled in later / never read).
                blk = (
                    jnp.concatenate(
                        done
                        + [
                            jnp.zeros(
                                (block_q, pages_per_step - len(done) * chunk),
                                jnp.float32,
                            )
                        ],
                        axis=1,
                    )
                    if len(done) * chunk < pages_per_step
                    else jnp.concatenate(done, axis=1)
                )
                o_ref[pl.ds(row0, block_q), pl.ds(col0, pages_per_step)] = blk
            if scale_bcast_ref is not None:
                # (Past the grid: no pages, the broadcast is never read.)
                prep_scales(next1_slot, next1_live, (v + 1) % 2, after=gate_m)

        live_chunks = jnp.minimum(-(-live // chunk), num_chunks)
        next_is_full = next_live >= pages_per_step

        def dispatch():
            if dyn_slot:
                # One body for all ring slots (the slot a traced index): per-slot
                # bodies x counts (x full) grow the kernel's code past the
                # instruction overlays the grid steps can keep resident.
                slot = v % slots
                next_half = next_live <= pages_per_step // 2
                next_chunks = jnp.minimum(-(-next_live // chunk), num_chunks)
                for i, n in enumerate(counts):
                    lo = counts[i - 1] if i else 0
                    cond = (live_chunks > lo) & (live_chunks <= n)
                    if lead_only is not None and n == num_chunks:
                        # Full groups of a lead tile with no follower tile score
                        # only its rows (one extra body, for the most common count).
                        pl.when(cond & lead_only)(
                            functools.partial(body, slot, n, lead_rows=lead_only_rows)
                        )
                        cond = cond & jnp.logical_not(lead_only)
                    if next_bodies:
                        half = num_chunks // 2
                        next_counts = counts if next_bodies == 2 else [half, num_chunks]
                        if next_bodies == 1 and n > half:
                            next_counts = [num_chunks]
                        for k, m in enumerate(next_counts):
                            m_lo = next_counts[k - 1] if k else 0
                            # Past the grid next_live is 0: the first count's body.
                            ncond = next_chunks <= m
                            if k:
                                ncond = ncond & (next_chunks > m_lo)
                            pl.when(cond & ncond)(
                                functools.partial(
                                    body, slot, n, (m_lo * chunk, m * chunk)
                                )
                            )
                        continue
                    # Only bodies that score up to half a group: the copies' scalar
                    # work bounds them, the MXU the longer ones.
                    if (
                        half_issue
                        and not full_bodies
                        and n * chunk <= pages_per_step // 2
                    ):
                        half = functools.partial(
                            body, slot, n, issued=pages_per_step // 2
                        )
                        pl.when(cond & next_half)(half)
                        pl.when(cond & jnp.logical_not(next_half))(
                            functools.partial(body, slot, n)
                        )
                        continue
                    # full_last_only (PrefillOpt.every): only the all-chunks body
                    # has a full-group copy variant (the common case mid-request); a
                    # body per partial count x 2 grew the kernel past what its grid
                    # steps keep resident.
                    if not full_bodies or (full_last_only and n != num_chunks):
                        pl.when(cond)(functools.partial(body, slot, n))
                        continue
                    pl.when(cond & next_is_full)(functools.partial(body, slot, n, True))
                    pl.when(cond & jnp.logical_not(next_is_full))(
                        functools.partial(body, slot, n)
                    )
                return
            for slot in range(slots):
                for i, n in enumerate(counts):
                    lo = counts[i - 1] if i else 0
                    cond = (v % slots == slot) & (live_chunks > lo) & (live_chunks <= n)
                    if not full_bodies:
                        pl.when(cond)(functools.partial(body, slot, n))
                        continue
                    pl.when(cond & next_is_full)(functools.partial(body, slot, n, True))
                    pl.when(cond & jnp.logical_not(next_is_full))(
                        functools.partial(body, slot, n)
                    )

        return body, dispatch, live, v % slots

    if not pair_items:
        make_item(step)[1]()
        if defer:
            pl.when(step == num_steps - 1)(flush_pending)
        return
    # Pairs: grid step `step` runs work items 2 step and 2 step + 1. When
    # both have at most J chunks live for a joint count J of `pair_joint`
    # (the smallest that fits, with the groups they issue ahead within the
    # J body's bounds), the two J-chunk bodies run as one straight-line
    # region: both items' page waits first, then the two bodies back to
    # back, so that the second's pushes can start under the first's last
    # maxima. Otherwise each item's own dispatch, in a loop. With
    # `_PAIR_AHEAD` items ahead, the second item's pages were started by the
    # first item of the previous step (`_PAIR_RING_SLOTS`).
    first_item = 2 * step
    n_here = jnp.minimum(num_items - first_item, 2)
    joints = [n for n in pair_joint if n in counts] if next_bodies and dyn_slot else []
    joint = None
    if joints:
        half = num_chunks // 2

        def chunks(k):
            return jnp.minimum(-(-ahead_group(k)[1] // chunk), num_chunks)

        most = jnp.maximum(chunks(first_item), chunks(first_item + 1))
        most_ahead = jnp.maximum(
            chunks(first_item + ahead), chunks(first_item + 1 + ahead)
        )
        taken = n_here < 2
        for n in joints:
            # The bounds of `dispatch`'s n-chunk body for an ahead group of
            # its first next count.
            bound = half if n <= half else num_chunks
            if next_bodies == 2:
                bound = counts[0]
            fits = jnp.logical_not(taken) & (most <= n) & (most_ahead <= bound)
            taken = taken | fits

            def joint_body(n=n, bound=bound):
                body_a, _, live_a, slot_a = make_item(first_item)
                body_b, _, live_b, slot_b = make_item(first_item + 1)
                wait_pages(live_a, slot_a)
                wait_pages(live_b, slot_b)
                body_a(slot_a, n, (0, bound * chunk), wait=False)
                body_b(slot_b, n, (0, bound * chunk), wait=False)

            pl.when(fits)(joint_body)
        joint = taken & (n_here == 2)

    def one(i, carry):
        make_item(first_item + i)[1]()
        return carry

    def each():
        jax.lax.fori_loop(0, n_here, one, 0)

    if joint is None:
        each()
    else:
        pl.when(jnp.logical_not(joint))(each)
    if defer:
        pl.when(step == num_steps - 1)(flush_pending)


# Query tiles per grid step of the fp8 tiles of folded 4-bit pages (prefill):
# each step's straight-line body pays its MXU fill and the query split once
# for this many tiles' rows. VMEM grows with it (the query block, the staged
# scores and, with a fixed `chunk<N>`, each dot's product).
_FP8_TILES_PER_STEP = 2


def _kernel_v3_tiles(
    # Scalar prefetch
    work_ref,  # [groups] lead tile << _TILE_SHIFT | page group within the request
    tile_seq_ref,  # [tiles] query row << _ROW_SHIFT | request of each tile
    block_tables_ref,  # [max_num_seqs * pages_per_seq]
    seq_pages_ref,  # as `_kernel_v3`'s; per tile: the pages of the lead tile's group
    tile_count_ref,  # [tiles] tiles of the request from each lead tile on (<= tiles)
    q_slot_ref,  # [groups] query buffer of each work item (flips with the lead tile)
    # In
    q_hbm,  # [T, D] the token-ordered query rows, in HBM
    cache_ref,  # [pages, S / p, p, D] index cache, left in HBM
    # Out
    o_hbm,  # [P, max_tiles * Bq] in HBM
    # Scratch
    buf,
    sems,
    obuf,  # [2, G, tiles * Bq] the step's scores, double-buffered
    osems,  # DMA semaphores [2] of the score copies
    q_buf,  # [2, 2 tiles * Bq, D] query rows of the lead tile, double-buffered
    q_sems,  # DMA semaphores [2] of the query copies
    q_split,  # [2 D, tiles * Bq] fp8 the lead tile's split query rows
    q_scale,  # [1, tiles * Bq] f32 their row scales
    scale_bcast,  # [2, chunk, S, 128] bf16 the first chunk's broadcast slot scales
    *,
    tiles,
    **options,
):
    """`_kernel_v3` scoring up to `tiles` consecutive query tiles of one
    request in each grid step, as one tile of `tiles` times the rows. Each of
    the request's tiles is copied to its own columns of the output, so the
    scores are laid out as `tiles` single-tile steps lay them out; rows past
    the request's last tile are scored and not written.

    The lead tile's query rows are copied from HBM while the previous lead
    tile's steps run. A copy that would pass the last row reads the last
    ``tiles * Bq`` rows instead, and the step's rows start inside it; the
    rows past the last one read the buffers' zero second halves. The rows
    are split into fp8 terms once per lead tile, at its first step, for all
    of its page groups' steps. A lead tile without followers (the request's
    last, of an odd count) scores its full page groups with its rows only."""
    step, num_steps = pl.program_id(0), pl.num_programs(0)
    pages_per_step = buf.shape[1]
    rows = q_buf.shape[1] // 2
    tile_q = rows // tiles
    parity = step % 2

    def q_rows(s):
        """(first row copied, offset of the step's rows in the copy)."""
        lead = work_ref[s] >> _TILE_SHIFT
        row0 = tile_seq_ref[lead] >> _ROW_SHIFT
        src = jnp.minimum(row0, q_hbm.shape[0] - rows)
        align = _row_align(q_hbm.dtype)
        return pl.multiple_of(src, align), pl.multiple_of(row0 - src, align)

    def q_copy(s):
        slot = q_slot_ref[s]
        return pltpu.make_async_copy(
            q_hbm.at[pl.ds(q_rows(s)[0], rows)],
            q_buf.at[slot, pl.ds(0, rows)],
            q_sems.at[slot],
        )

    @pl.when(step == 0)
    def _():
        q_copy(0).start()
        q_buf[:, rows:, :] = jnp.zeros((2, rows, q_buf.shape[2]), q_buf.dtype)

    slot = q_slot_ref[step]
    prev = q_slot_ref[jnp.maximum(step - 1, 0)]
    nxt = jnp.minimum(step + 1, num_steps - 1)
    pl.when((step + 1 < num_steps) & (q_slot_ref[nxt] != slot))(
        lambda: q_copy(nxt).start()
    )

    def split_rows():
        # At a lead tile's first step, behind step 0's first page copies.
        @pl.when((step == 0) | (slot != prev))
        def _():
            q_copy(step).wait()
            off = q_rows(step)[1]
            for i in range(0, rows, _SPLIT_ROWS):
                split, scale = _fp8_query_t(q_buf[slot, pl.ds(off + i, _SPLIT_ROWS)])
                q_split[:, i : i + _SPLIT_ROWS] = split
                q_scale[:, i : i + _SPLIT_ROWS] = scale

    def copies(s, par):
        entry = work_ref[s]
        lead = entry >> _TILE_SHIFT
        row0 = pl.multiple_of((entry & _GROUP_MASK) * pages_per_step, pages_per_step)
        return tile_count_ref[lead], [
            pltpu.make_async_copy(
                obuf.at[par, :, pl.ds(i * tile_q, tile_q)],
                o_hbm.at[
                    pl.ds(row0, pages_per_step),
                    pl.ds(pl.multiple_of((lead + i) * tile_q, tile_q), tile_q),
                ],
                osems.at[par],
            )
            for i in range(tiles)
        ]

    def wait(s, par):
        count, cps = copies(s, par)
        for i, c in enumerate(cps):
            pl.when(i < count)(c.wait)

    # This buffer's copies, started two steps ago, before it is overwritten.
    pl.when(step >= 2)(functools.partial(wait, step - 2, parity))
    _kernel_v3(
        work_ref,
        tile_seq_ref,
        block_tables_ref,
        seq_pages_ref,
        q_split,
        cache_ref,
        obuf.at[parity],
        buf,
        sems,
        row_scale_ref=q_scale,
        prologue=split_rows,
        lead_only=tile_count_ref[work_ref[step] >> _TILE_SHIFT] == 1,
        lead_only_rows=tile_q,
        scale_bcast_ref=scale_bcast,
        **options,
    )
    count, cps = copies(step, parity)
    for i, c in enumerate(cps):
        pl.when(i < count)(c.start)

    @pl.when(step == num_steps - 1)
    def _():
        wait(step, parity)
        pl.when(step >= 1)(functools.partial(wait, step - 1, 1 - parity))


# Query rows `_kernel_v3_tiles` splits at a time: one block's transposed
# rows fit the vregs.
_SPLIT_ROWS = 128


def fp8_tiles_per_step(
    index_cache: jax.Array,
    block_q: int,
    fp8_q: bool,
    num_rows: int,
    q_dtype=jnp.bfloat16,
) -> int:
    """Query tiles per grid step of `_class_scores`' large (prefill) class:
    `_kernel_v3_tiles` scores fp8 queries against folded 4-bit pages, else 1.
    At most the tiles `num_rows` query rows fill, so a step of few rows does
    not score a group's worth. `_kernel_v3_tiles` copies `q_dtype` rows in
    whole packed tiles (`_row_align`): tiles and the step's rows must be,
    and splits them in `_SPLIT_ROWS`-row blocks: tiles must be whole blocks."""
    if not (
        fp8_q
        and index_cache.dtype == jnp.uint8
        and msa_fp4.scales_in_page(index_cache.shape[1], index_cache.dtype)
        and not _scores_transposed(block_q, index_cache.shape[1], index_cache.dtype)
    ):
        return 1
    if (
        num_rows % _row_align(q_dtype)
        or block_q % _row_align(q_dtype)
        or block_q % _SPLIT_ROWS
    ):
        return 1
    tiles = prefill_opt().tiles or _FP8_TILES_PER_STEP
    while tiles > 1 and tiles * block_q > num_rows:
        tiles //= 2
    return tiles


# HBM -> SMEM copies of the block table move whole 512-byte rows.
_TABLE_RUN_WORDS = 128


def table_runs_fit(table: jax.Array, pages_per_seq: int, pages_per_step: int) -> bool:
    """Whether every page group's table entries lie in its aligned
    `_TABLE_RUN_WORDS`-word run(s) (`_kernel_v3_table_runs`): groups that
    tile the rows and the aligned runs, whole runs in the table, and (packed
    tables) groups that stay in one half."""
    n = _TABLE_RUN_WORDS
    return (
        pages_per_seq % pages_per_step == 0
        and (n % pages_per_step == 0 or pages_per_step % n == 0)
        and table.shape[0] % n == 0
        and page_table_lib.run_safe(table, pages_per_seq, pages_per_step)
    )


def _kernel_v3_table_runs(
    # Scalar prefetch
    work_ref,
    tile_seq_ref,
    seq_pages_ref,
    first_pages_ref,  # [(R - 1) * pages_per_step] the first work items' pages
    # In
    q_ref,
    cache_ref,
    table_hbm,  # [max_num_seqs * pages_per_seq] block table, left in HBM
    # Out
    o_ref,
    # Scratch
    buf,
    sems,
    table_ref,  # SMEM, the table's layout: only the runs read are filled
    table_sems,  # DMA [2]: the first `slots` work items' runs, the rest
    *defer_refs,
    **kwargs,
):
    """`_kernel_v3` with only the block-table runs its work items read
    copied into SMEM, at their own offsets, instead of the whole table as a
    scalar prefetch (512 KiB at 32 requests x 1M tokens, ~7 us per call
    before the first page copy). A work item's run is the aligned
    `_TABLE_RUN_WORDS` words holding its group's entries (`table_runs_fit`).
    Step 0 starts the first work items' page copies from `first_pages_ref`
    (`first_group_pages`), then every work item's run, and waits for the
    runs its own copies read; step 1 waits for the rest."""
    slots, pages_per_step = buf.shape[:2]
    step, num_steps = pl.program_id(0), pl.num_programs(0)
    pages_per_seq = page_table_lib.num_keys(table_ref) // seq_pages_ref.shape[0]
    run = -(-pages_per_step // _TABLE_RUN_WORDS) * _TABLE_RUN_WORDS
    # Work items (two per grid step with `pair_items`, their count after the
    # list): step 0 waits for the runs of the first `ahead` + (items a step).
    pair_items = kwargs.get("pair_items", 0)
    if pair_items:
        num_items = jnp.maximum(work_ref[pair_items], 1)
        first = jnp.minimum(num_items, kwargs["ring_ahead"] + 2)
    else:
        num_items = num_steps
        first = jnp.minimum(num_steps, slots)

    def copy(w, sem):
        entry = work_ref[w]
        seq = tile_seq_ref[entry >> _TILE_SHIFT] & _SEQ_MASK
        key = seq * pages_per_seq + (entry & _GROUP_MASK) * pages_per_step
        n = _TABLE_RUN_WORDS
        word = pl.multiple_of(page_table_lib.run_start(table_ref, key)[0] // n * n, n)
        return pltpu.make_async_copy(
            table_hbm.at[pl.ds(word, run)], table_ref.at[pl.ds(word, run)], sem
        )

    def wait(count, sem):
        def body(_, carry):
            copy(0, sem).wait()
            return carry

        jax.lax.fori_loop(0, count, body, 0)

    def load_runs():
        def start(w, carry):
            copy(w, table_sems.at[jnp.where(w < first, 0, 1)]).start()
            return carry

        jax.lax.fori_loop(0, num_items, start, 0)
        wait(first, table_sems.at[0])

    @pl.when(step == 1)
    def _():
        wait(num_items - first, table_sems.at[1])

    _kernel_v3(
        work_ref,
        tile_seq_ref,
        table_ref,
        seq_pages_ref,
        q_ref,
        cache_ref,
        o_ref,
        buf,
        sems,
        *defer_refs,
        initial_pages=first_pages_ref,
        after_initial=load_runs,
        **kwargs,
    )


def first_group_pages(
    block_tables: jax.Array,
    work: jax.Array,
    tile_info: jax.Array,
    *,
    pages_per_seq: int,
    pages_per_step: int,
    count: int,
) -> jax.Array:
    """The page ids of work items ``0 .. count - 1`` (``[count *
    pages_per_step]``), for `_kernel_v3_table_runs` to start their copies
    before its table runs land. Each item's pages are one slice of its
    request's table row (`table_runs_fit`: groups tile the rows); items past
    the work list read pages that are never copied."""
    flat = block_tables.reshape(-1)
    parts = []
    for k in range(count):
        entry = work[min(k, work.shape[0] - 1)]
        seq = lookup(tile_info, entry >> _TILE_SHIFT) & _SEQ_MASK
        first = seq * pages_per_seq + (entry & _GROUP_MASK) * pages_per_step
        parts.append(jax.lax.dynamic_slice(flat, (first,), (pages_per_step,)))
    return jnp.concatenate(parts).astype(jnp.int32)


def _prescale_kernel(
    # Scalar prefetch
    blk_seq_ref,  # [blocks] request of each group of prescaled pages
    seq_off_ref,  # [max_num_seqs] first prescaled page of each request
    block_tables_ref,  # [max_num_seqs * pages_per_seq]
    seq_pages_ref,  # [max_num_seqs] pages of each request
    # In
    cache_ref,  # [pages, S / 8 + 1, 4, D] folded 4-bit index cache, in HBM
    # Out
    o_ref,  # [pages_per_step, S, D] bf16 scaled keys
    # Scratch
    buf,  # [2, pages_per_step, S / 8 + 1, D] uint32
    sems,  # DMA [2]
    *,
    fp8_scores=0,
):
    """indexer_prescaled_keys: one group of a request's index pages as the
    bf16 keys `_kernel_v3` scores a folded 4-bit page with, ``int4 key x
    bf16(slot scale, non-finite read as 0)`` (`score_chunk`'s expression:
    the exact product rounded once to bf16, the same bits). Pages past the
    request's end are zeros. The next group's copies run under this one's
    conversion.

    `fp8_scores` (indexer_fp8_scores): ``o_ref [pages_per_step, S / 4 + 1,
    D]`` uint32, a page's e4m3 keys as words and one row of f32 scales
    (non-finite slot scales read as 0). Mode 1: the exact int4 keys and the
    slot scales. Mode 2: ``e4m3(int4 key x slot scale / c)`` with the page
    scale ``c = 2^(E - 4)`` (``E`` the exponent of the page's largest slot
    scale, so every key is below 256) in every lane of the row."""
    slots, pages_per_step, rows, head_dim = buf.shape
    b, num_blocks = pl.program_id(0), pl.num_programs(0)
    num_keys = page_table_lib.num_keys(block_tables_ref)
    pages_per_seq = num_keys // seq_pages_ref.shape[0]
    words = cache_ref.bitcast(jnp.uint32).reshape(cache_ref.shape[0], rows, head_dim)

    def info(i):
        seq = blk_seq_ref[i]
        first = i * pages_per_step - seq_off_ref[seq]
        live = jnp.clip(seq_pages_ref[seq] - first, 0, pages_per_step)
        return seq * pages_per_seq + first, first, live

    def start(i, slot):
        key, first, live = info(i)
        for g in range(pages_per_step):
            # The block-table read stays in the request's row.
            col = jnp.minimum(first + g, pages_per_seq - 1) - first
            index = page_table_lib.load(block_tables_ref, key + col)
            pl.when(g < live)(
                functools.partial(
                    pltpu.make_async_copy(
                        words.at[index], buf.at[slot, g], sems.at[slot]
                    ).start,
                    priority=g % 2,
                )
            )

    @pl.when(b == 0)
    def _():
        start(0, 0)

    @pl.when(b + 1 < num_blocks)
    def _():
        start(b + 1, (b + 1) % slots)

    slot = b % slots
    live = info(b)[2]
    n = 1
    while n <= pages_per_step:
        pl.when((live & n) != 0)(
            pltpu.make_async_copy(
                words.at[pl.ds(0, n)], buf.at[slot, pl.ds(0, n)], sems.at[slot]
            ).wait
        )
        n *= 2
    for j in range(pages_per_step):
        w = buf[slot, j]  # [S / 8 + 1, D]
        if fp8_scores:
            _prescale_fp8_page(o_ref, j, w, j < live, fp8_scores)
            continue
        keys = pltpu.bitcast(w[: rows - 1], jnp.int4).astype(jnp.bfloat16)
        scale = pltpu.bitcast(w[rows - 1 :], jnp.float32)  # [1, S]
        col = jnp.where(jnp.isfinite(scale), scale, 0.0).T.astype(jnp.bfloat16)
        o_ref[j] = jnp.where(j < live, keys * col, jnp.zeros_like(keys))


def _prescale_fp8_page(o_ref, j, w, live, mode):
    """`_prescale_kernel`'s indexer_fp8_scores page `j` from its folded
    words `w` (``live``: else zeros)."""
    rows = w.shape[0]
    k4 = pltpu.bitcast(w[: rows - 1], jnp.int4)  # [S, D]
    scale = pltpu.bitcast(w[rows - 1 :], jnp.float32)  # [1, S]
    scale = jnp.where(jnp.isfinite(scale) & live, scale, 0.0)
    if mode == 1:
        keys = k4.astype(jnp.float8_e4m3fn)
        row = scale
    else:
        e = jnp.clip(_f32_exponent(jnp.max(scale, axis=1, keepdims=True)), 5, 254)
        col = scale.T * _pow2(258 - e)  # [S, 1] slot scales / c
        keys = (k4.astype(jnp.float32) * col).astype(jnp.float8_e4m3fn)
        row = jnp.broadcast_to(_pow2(e - 4), scale.shape)
    o_ref[j, : rows * 2 - 2] = pltpu.bitcast(keys, jnp.uint32)
    o_ref[j, rows * 2 - 2 :] = pltpu.bitcast(row, jnp.uint32)


def _prescale_pages(
    index_cache, table, seq_pages, seq_off, region_ends, *, pages_per_step, cap,
    interpret, fp8_scores=0,
):  # fmt: skip
    """`_prescale_kernel` over the class's requests: ``[cap, S, D]`` bf16
    (`fp8_scores`: ``[cap, S / 4 + 1, D]`` uint32 words), request ``s``'s
    page ``p`` at entry ``seq_off[s] + p`` (rows past the requests' groups
    unset)."""
    _, rows, _, head_dim = index_cache.shape
    page_size = _page_tokens(rows, index_cache.dtype)
    out_rows, out_dtype = page_size, jnp.bfloat16
    if fp8_scores:
        out_rows, out_dtype = page_size // 4 + 1, jnp.uint32
    max_num_seqs = seq_pages.shape[0]
    num_blocks = cap // pages_per_step
    blk = jnp.arange(num_blocks, dtype=jnp.int32)
    blk_seq = jnp.minimum(
        jnp.searchsorted(
            region_ends // pages_per_step, blk, side="right", method="compare_all"
        ).astype(jnp.int32),
        max_num_seqs - 1,
    )
    return pl.pallas_call(
        functools.partial(_prescale_kernel, fp8_scores=fp8_scores),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(jnp.clip(region_ends[-1] // pages_per_step, 1, num_blocks),),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(
                (pages_per_step, out_rows, head_dim), lambda b, *_: (b, 0, 0)
            ),
            scratch_shapes=[
                pltpu.VMEM((2, pages_per_step, rows, head_dim), jnp.uint32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((cap, out_rows, head_dim), out_dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), disable_bounds_checks=True
        ),
        interpret=interpret,
        name="minimax_m3_msa_prescale_keys",
    )(blk_seq, seq_off, table, seq_pages, index_cache)


class FusedPicks(NamedTuple):
    """indexer_fused_picks: the large class's picks taken in the scoring
    kernel at the end of each tile (`_kernel_v3_picks`), from its VMEM
    scores, by `msa_dcp.pick_rows_t`."""

    # (tile_seq, tile_row0, block_q) -> [tiles, block_q] int32 position of
    # each tile row (rows outside the tile's request clip to its tokens).
    positions: Callable
    # num_cols -> (pick_rows_t bound to its options, its column step)
    make_pick: Callable
    block_size: int
    dcp: int
    topk: int
    rank: jax.Array  # int32 scalar
    # Columns of the VMEM tile block (`fused_pages`); the caller keeps
    # requests of more pages on the unfused path.
    max_pages: int


def _kernel_v3_picks(
    # Scalar prefetch
    work_ref,
    tile_seq_ref,
    block_tables_ref,
    seq_pages_ref,
    pick_ref,  # [1 + tiles]: rank, then each tile's pick width
    # In
    q_ref,
    pos_ref,  # [1, Bq] the tile rows' positions
    cache_ref,
    # Out
    score_out_ref,  # [topk, Bq]
    block_out_ref,  # [topk, Bq]
    # Scratch
    buf,
    sems,
    tile_ref,  # [P, Bq] f32: the current tile's scores
    *,
    pick,
    block_size,
    **kwargs,
):
    """`_kernel_v3` with each group's maxima kept in the tile's VMEM block
    (`tile_ref`) instead of written to HBM, and at the tile's last group its
    rows' picks (`msa_dcp.pick_rows_t`, the same code and column order as
    `local_candidates`' transposed picks: the same bits). The work list is
    tile-major, so a tile's groups are consecutive grid steps; its picks run
    while the next groups' page copies are in flight. Columns a group did
    not score (past the tile's pages) are past every row's visible blocks,
    which the picks mask before reading."""
    pages_per_step = buf.shape[1]
    step, num_steps = pl.program_id(0), pl.num_programs(0)
    entry = work_ref[step]
    tile = entry >> _TILE_SHIFT
    first = pl.multiple_of((entry & _GROUP_MASK) * pages_per_step, pages_per_step)
    _kernel_v3(
        work_ref,
        tile_seq_ref,
        block_tables_ref,
        seq_pages_ref,
        q_ref,
        cache_ref,
        tile_ref.at[pl.ds(first, pages_per_step)],
        buf,
        sems,
        **kwargs,
    )
    next_tile = work_ref[jnp.minimum(step + 1, num_steps - 1)] >> _TILE_SHIFT

    @pl.when((step == num_steps - 1) | (next_tile != tile))
    def _():
        pick(
            tile_ref,
            tile_ref,
            pos_ref[...] // block_size + 1,
            pick_ref[1 + tile],
            pick_ref[0],
            score_out_ref,
            block_out_ref,
        )


# Pages per chunk of `_kernel_v3_flat`: one paired transposed dot.
_FLAT_CHUNK = 32
# Largest f32 query block `_kernel_v3_flat` keeps whole in VMEM (a decode
# step's at most 64 requests x 8 tokens x 4 index heads: ~1 MiB).
_FLAT_MAX_Q_BYTES = 4 << 20


def _kernel_v3_flat(
    # Scalar prefetch
    work_ref,  # [items] tile << _TILE_SHIFT | page group within the request
    tile_seq_ref,  # [tiles] query row << _ROW_SHIFT | request of each tile
    seq_pages_ref,  # [max_num_seqs] pages of each request
    counts_ref,  # [4] work items, chunks, (item, chunk) of chunk `R - 1` steps in
    first_pages_ref,  # [(R - 1) * step pages] page ids of the first steps' chunks
    # In
    q_ref,  # [rows, D] f32 query rows, whole in VMEM
    cache_ref,  # [pages, S / p, p, D] index cache, left in HBM
    table_hbm,  # [max_num_seqs * pages_per_seq] block table, left in HBM
    # Out
    o_ref,  # [tiles * Bq, P] scores, whole in VMEM
    # Scratch
    buf,  # [R, step pages, S / p, D] ring of pages as 32-bit words
    sems,  # DMA [R]: one per ring slot
    table_ref,  # SMEM, the table's layout: only the work items' runs are filled
    table_sems,  # DMA [1]
    walk_ref,  # SMEM [4]: (item, chunk) of the next scored chunk, of the next copied
    *,
    block_q,
    group,
    after_wait=None,
):
    """`_kernel_v3_table_runs`' lane maxima of the decode tiles as one stream
    of `_FLAT_CHUNK`-page chunks over all work items, a fixed number per
    grid step, instead of one grid step per work item: every step runs the
    same straight-line body, and a request's chunks end at its last live
    chunk rather than at an even chunk count.

    Work item `w` has ``ceil(live / _FLAT_CHUNK)`` chunks. Each step scores
    its chunks against their own requests' query rows and copies every page
    of the chunks ``R - 1`` steps ahead: a page past its request's live
    pages copies some page (one page read by all of them serialized their
    copies) and its maxima land in columns past the request's pages, never
    read; the last step's chunks past the last chunk repeat that chunk
    (the same values in the same place). The live pages' maxima are
    `_kernel_v3`'s, bit for bit. `after_wait(item)`, if given, runs in each
    step's body once its pages have landed, with the step's first item: the
    tiles before that item's are scored."""
    slots, step_pages, rows, head_dim = buf.shape
    ahead = slots - 1
    cps = step_pages // _FLAT_CHUNK
    folded = msa_fp4.scales_in_page(rows, cache_ref.dtype)
    page_size = _page_tokens(rows, cache_ref.dtype)
    pages_per_seq = page_table_lib.num_keys(table_ref) // seq_pages_ref.shape[0]
    step, num_steps = pl.program_id(0), pl.num_programs(0)
    num_chunks = counts_ref[1]
    num_pages = cache_ref.shape[0]
    words = cache_ref.bitcast(jnp.uint32).reshape(num_pages, rows, head_dim)
    run_words = -(-group // _TABLE_RUN_WORDS) * _TABLE_RUN_WORDS
    slot = step % slots

    def item(w):
        """(tile, first block-table entry, first column, live pages) of item `w`."""
        entry = work_ref[w]
        tile = entry >> _TILE_SHIFT
        seq = tile_seq_ref[tile] & _SEQ_MASK
        first = (entry & _GROUP_MASK) * group
        live = jnp.clip(seq_pages_ref[seq] - first, 1, group)
        return tile, seq * pages_per_seq + first, first, live

    def advance(w, k, idx):
        """The (item, chunk) after chunk `idx` = (`w`, `k`); the last stays."""
        live = item(w)[3]
        more = (k + 1) * _FLAT_CHUNK < live
        last = idx + 1 >= num_chunks
        # (`where(last | more, ...)` instead measured +7% per call, T=128..512.)
        return (
            jnp.where(last, w, jnp.where(more, w, w + 1)),
            jnp.where(last, k, jnp.where(more, k + 1, 0)),
        )

    def chunk_copy(w, k, dst_slot, pos):
        """Page `g`'s copy descriptor of chunk (`w`, `k`) into ring slot
        `dst_slot` at chunk position `pos`."""
        _, base, _, live = item(w)
        chunk_live = live - k * _FLAT_CHUNK
        chunk_base = base + k * _FLAT_CHUNK

        def copy(g):
            # (A dead page's table entry, read and dropped, is in its run.)
            page = jnp.where(
                g < chunk_live,
                page_table_lib.load(table_ref, chunk_base + g),
                min(pos * _FLAT_CHUNK + g, num_pages - 1),
            )
            return pltpu.make_async_copy(
                words.at[page],
                buf.at[dst_slot, pos * _FLAT_CHUNK + g],
                sems.at[dst_slot],
            )

        return copy

    def run_copy(w):
        _, key, _, _ = item(w)
        n = _TABLE_RUN_WORDS
        word = pl.multiple_of(page_table_lib.run_start(table_ref, key)[0] // n * n, n)
        return pltpu.make_async_copy(
            table_hbm.at[pl.ds(word, run_words)],
            table_ref.at[pl.ds(word, run_words)],
            table_sems.at[0],
        )

    def wait(pages, sem):
        pltpu.make_async_copy(
            words.at[pl.ds(0, pages)], buf.at[slot, pl.ds(0, pages)], sems.at[sem]
        ).wait()

    @pl.when(step == 0)
    def _():
        def start_run(w, carry):
            run_copy(w).start()
            return carry

        def wait_run(_, carry):
            run_copy(0).wait()
            return carry

        num_items = counts_ref[0]
        jax.lax.fori_loop(0, num_items, start_run, 0)
        # The first steps' pages from `first_pages_ref` while the runs land,
        # in loops: straight-line, their descriptors were a third of the code.
        for s in range(ahead):

            def first_copies(i, carry, s=s):
                for e in range(2):
                    p = 2 * i + e
                    pltpu.make_async_copy(
                        words.at[first_pages_ref[s * step_pages + p]],
                        buf.at[s, p],
                        sems.at[s],
                    ).start(priority=e)
                return carry

            @pl.when(num_steps > s)
            def _(f=first_copies):
                jax.lax.fori_loop(0, step_pages // 2, f, 0, unroll=8)

        jax.lax.fori_loop(0, num_items, wait_run, 0)
        walk_ref[0] = 0
        walk_ref[1] = 0
        walk_ref[2] = counts_ref[2]
        walk_ref[3] = counts_ref[3]

    next_slot = (step + ahead) % slots
    issue_on = step + ahead < num_steps

    def run():
        """The step's chunks, after all of its pages (a wait between chunks
        drains the MXU; step 0's copies start before the runs land)."""
        wait(step_pages, slot)
        w, k = walk_ref[0], walk_ref[1]
        nw, nk = walk_ref[2], walk_ref[3]
        if after_wait is not None:
            # In the chunks' basic block (after the wait), so its work
            # overlaps their matmuls.
            after_wait(w)
        lane = jax.lax.broadcasted_iota(jnp.int32, (block_q, 128), 1)
        for pos in range(cps):
            tile, _, first, _ = item(w)
            copy = chunk_copy(nw, nk, next_slot, pos)

            def issue(j, copy=copy):
                for g in (2 * j, 2 * j + 1):
                    pl.when(issue_on)(functools.partial(copy(g).start, priority=g % 2))

            q_row = pl.multiple_of(tile_seq_ref[tile] >> _ROW_SHIFT, _ROW_ALIGN)
            q_pair = _paired_query(q_ref[pl.ds(q_row, block_q), :].astype(jnp.bfloat16))
            acc = jnp.zeros((block_q, 128), jnp.float32)
            s = _chunk_maxima_t(
                q_pair,
                buf.at[slot],
                pos * _FLAT_CHUNK,
                _FLAT_CHUNK,
                _FLAT_CHUNK,
                issue,
                dtype=cache_ref.dtype,
                folded=folded,
                reduce=False,
                lanes_acc=acc,
            )
            # The chunk's maxima at each chunk position of its 128-lane block.
            m = _fold_maxima_lanes(acc, s, _FLAT_CHUNK // 2, page_size, mod=_FLAT_CHUNK)
            col = first + k * _FLAT_CHUNK
            out_rows = pl.ds(pl.multiple_of(tile * block_q, _ROW_ALIGN), block_q)
            out_lanes = pl.ds(pl.multiple_of(col // 128 * 128, 128), 128)
            hit = lane // _FLAT_CHUNK == (col % 128) // _FLAT_CHUNK
            o_ref[out_rows, out_lanes] = jnp.where(hit, m, o_ref[out_rows, out_lanes])
            idx = step * cps + pos
            w, k = advance(w, k, idx)
            nw, nk = advance(nw, nk, idx + ahead * cps)
        walk_ref[0] = w
        walk_ref[1] = k
        walk_ref[2] = nw
        walk_ref[3] = nk

    run()


class FlatPicks(NamedTuple):
    """``DecodeOpt.picks_min_rows``: the decode tiles' candidates picked by
    `_kernel_v3_flat_picks` from its VMEM scores, in blocks of
    `rows_per_block` score rows (built by `msa_dcp._tile_candidates`, the
    kernel side `msa_dcp._flat_block_picks`)."""

    # (tile_seq, tile_row0, num_tiles, block_q) -> (each score row's
    # position [tiles * block_q] int32, [2] int32: the rank, the blocks to
    # pick)
    rows: Callable
    # Kernel side: (scores_ref, pos_ref, out_ref, rows_ref, rank, block,
    # chunks) picks a block's rows from the first `chunks` (an int, or
    # traced) chunks of `scores_ref` into `out_ref`.
    pick: Callable
    rows_per_block: int
    # Score rows per row of the picks' ``[rows / rows_per_out, out_cols]``
    # f32 output.
    rows_per_out: int
    out_cols: int


# Score chunks `_kernel_v3_flat_picks` picks a block from in a step's body;
# a block of more is picked after the last step.
_FLAT_PICK_CHUNKS = 2


def _kernel_v3_flat_picks(
    # Scalar prefetch
    work_ref,
    tile_seq_ref,
    seq_pages_ref,
    counts_ref,  # `_kernel_v3_flat`'s [4], then the rank and the blocks to pick
    first_pages_ref,
    # In
    q_ref,
    cache_ref,
    table_hbm,
    pos_ref,  # [1, rows] each score row's position
    # Out
    picks_ref,
    # Scratch
    o_ref,  # [tiles * Bq, P] scores, whole in VMEM
    buf,
    sems,
    table_ref,
    table_sems,
    walk_ref,
    picked_ref,  # SMEM [1]: blocks picked so far
    rows_ref,  # VMEM [rows_per_block, 128] f32, `pick`'s staging
    *,
    block_q,
    group,
    pick,
    rows_per_block,
):
    """`_kernel_v3_flat` with the candidates picked from its VMEM scores as
    their tiles complete: each step's body (where its pages have landed)
    picks the next block of `rows_per_block` score rows over its first
    `_FLAT_PICK_CHUNKS` chunks, its work beside the step's matmuls, and
    counts it picked once every tile of the block was scored in earlier
    steps (before, the same rows are picked again later). After the last
    step the blocks left, and those whose rows see more chunks, are picked
    over all of their chunks. The picks are `pick`'s of the finished
    scores: the same bits as picking them in a separate call."""
    step, num_steps = pl.program_id(0), pl.num_programs(0)
    tiles_per_block = rows_per_block // block_q
    num_blocks = o_ref.shape[0] // rows_per_block
    chunks = min(_FLAT_PICK_CHUNKS, o_ref.shape[1] // 128)
    rank, live_blocks = counts_ref[4], counts_ref[5]

    def chunks_of(b):
        """Block `b`'s 128-column chunks: its tiles' requests' most pages
        (a row sees at most its request's pages; a tile past the live ones
        names some request)."""
        n = 1
        for t in range(tiles_per_block):
            seq = tile_seq_ref[b * tiles_per_block + t] & _SEQ_MASK
            n = jnp.maximum(n, (seq_pages_ref[seq] + 127) // 128)
        return n

    @pl.when(step == 0)
    def _():
        picked_ref[0] = 0

    def pick_next(item):
        b = picked_ref[0]
        scored = (work_ref[item] >> _TILE_SHIFT) // tiles_per_block
        block = jnp.minimum(b, num_blocks - 1)
        pick(o_ref, pos_ref, picks_ref, rows_ref, rank, block, chunks)
        picked_ref[0] = b + ((b < scored) & (b < live_blocks)).astype(jnp.int32)

    _kernel_v3_flat(
        work_ref,
        tile_seq_ref,
        seq_pages_ref,
        counts_ref,
        first_pages_ref,
        q_ref,
        cache_ref,
        table_hbm,
        o_ref,
        buf,
        sems,
        table_ref,
        table_sems,
        walk_ref,
        block_q=block_q,
        group=group,
        after_wait=pick_next,
    )

    @pl.when(step == num_steps - 1)
    def _():
        picked = picked_ref[0]

        def tail(b, carry):
            n = chunks_of(b)

            @pl.when((b >= picked) | (n > chunks))
            def _():
                pick(o_ref, pos_ref, picks_ref, rows_ref, rank, b, n)

            return carry

        jax.lax.fori_loop(0, live_blocks, tail, 0)


def flat_first_pages(
    block_tables: jax.Array,
    work: jax.Array,
    tile_info: jax.Array,
    tile_pages: jax.Array,
    num_items: jax.Array,
    num_chunks: jax.Array,
    *,
    pages_per_seq: int,
    group: int,
    steps: int,
    step_pages: int,
    num_pages: int,
) -> tuple[jax.Array, jax.Array]:
    """`_kernel_v3_flat`'s `first_pages_ref` (the page ids of its first
    `steps` steps' chunks, ``[steps * step_pages]``, as the kernel copies
    them) and its `counts_ref`."""
    n = steps * step_pages // _FLAT_CHUNK
    w = jnp.arange(work.shape[0], dtype=jnp.int32)
    entry_tile = work >> _TILE_SHIFT
    first = (work & _GROUP_MASK) * group
    live = jnp.clip(lookup(tile_pages, entry_tile) - first, 1, group)
    chunks = jnp.where(w < num_items, -(-live // _FLAT_CHUNK), 0)
    start = jnp.cumsum(chunks) - chunks
    base = (lookup(tile_info, entry_tile) & _SEQ_MASK) * pages_per_seq + first

    def at(c):
        """(item, chunk within it) of stream chunks `c`; the last past it."""
        c = jnp.clip(c, 0, jnp.maximum(num_chunks - 1, 0))
        item = jnp.sum((start[None, :] <= c[:, None]) & (w < num_items)[None, :], 1)
        item = jnp.maximum(item - 1, 0)
        return item, c - lookup(start, item)

    item, k = at(jnp.arange(n, dtype=jnp.int32))
    col = k[:, None] * _FLAT_CHUNK + jnp.arange(_FLAT_CHUNK, dtype=jnp.int32)
    item_live = lookup(live, item)[:, None]
    pages = block_tables.reshape(-1)[
        lookup(base, item)[:, None] + jnp.minimum(col, item_live - 1)
    ]
    dead = jnp.minimum(
        jnp.arange(n * _FLAT_CHUNK, dtype=jnp.int32).reshape(n, -1) % step_pages,
        num_pages - 1,
    )
    pages = jnp.where(col < item_live, pages, dead).reshape(steps, step_pages)
    ahead_item, ahead_chunk = at(jnp.array([n], jnp.int32))
    counts = jnp.stack([num_items, num_chunks, ahead_item[0], ahead_chunk[0]])
    return pages.reshape(-1).astype(jnp.int32), counts.astype(jnp.int32)


_KERNELS = {"v1": _kernel_v1, "v2": _kernel_v2}


def lookup(table: jax.Array, index: jax.Array) -> jax.Array:
    """``table[index]`` for a small per-request table and in-range `index`
    (an out-of-range one reads 0), by a one-hot over its entries: XLA lowers
    a gather from a small table to a compare chain over one scalar operand
    per entry, ~0.6 us each (a [T] lookup into 64 requests' table: ~72 us,
    c64 decode twin j-0a66fa2e)."""
    onehot = index[..., None] == jnp.arange(table.shape[0], dtype=index.dtype)
    if table.dtype == jnp.bool_:
        return jnp.any(onehot & table, axis=-1)
    return jnp.sum(jnp.where(onehot, table, 0), axis=-1, dtype=table.dtype)


def _row_align(dtype) -> int:
    """Rows a tile start is a multiple of when the kernel reads `dtype`
    query rows in place: whole (packed) sublane tiles."""
    return _ROW_ALIGN * max(1, 4 // jnp.dtype(dtype).itemsize)


def _tiles(
    cu_q_lens: jax.Array,
    seq_in_class: jax.Array,
    block_q: int,
    max_tiles: int,
    row_align: int = _ROW_ALIGN,
):
    """Query tiles of one tile class.

    A request's tiles start at its first token rounded down to a multiple of
    `row_align` (the kernel reads query rows at aligned element offsets), so
    a tile may begin with up to `row_align - 1` rows of the previous request
    and end with rows of the next; those rows' scores are never read.
    """
    max_num_seqs = cu_q_lens.shape[0] - 1
    start = (cu_q_lens[:-1] // row_align) * row_align
    q_lens = jnp.where(seq_in_class, cu_q_lens[1:] - start, 0)
    tiles_per_seq = -(-q_lens // block_q)
    tile_ends = jnp.cumsum(tiles_per_seq)
    tile = jnp.arange(max_tiles, dtype=jnp.int32)
    tile_seq = jnp.minimum(
        jnp.searchsorted(tile_ends, tile, side="right", method="compare_all").astype(
            jnp.int32
        ),
        max_num_seqs - 1,
    )
    first_tile = tile_ends - tiles_per_seq
    tile_row0 = (
        lookup(start, tile_seq) + (tile - lookup(first_tile, tile_seq)) * block_q
    )
    return tile_seq, tile_row0, first_tile, start, tile_ends[-1]


class ClassScores(NamedTuple):
    """One tile class's scores (`_class_scores`) and where its rows sit."""

    scores: jax.Array  # [P, tiles * Bq], or [tiles * Bq, P] if token-major
    col: jax.Array  # [T] each query row's column
    tile_seq: jax.Array  # [tiles] request of each tile
    tile_row0: jax.Array  # [tiles] query row of each tile's first column
    num_tiles: jax.Array  # tiles in use
    first_tile: jax.Array  # [max_num_seqs] each request's first tile
    tile_start: jax.Array  # [max_num_seqs] query row of its first tile
    # Significant bits of every score of a row, up to a positive factor of
    # the row, where fewer than f32's (the fp8 prefill tiles' bf16 maxima
    # scaled per row, `_chunk_maxima_split`); None otherwise.
    score_bits: int | None = None
    # indexer_fused_picks: ([topk, tiles * Bq] scores, blocks); flat picks
    # (`FlatPicks`): the picks' [rows / rows_per_out, out_cols] f32 output.
    # scores is None with either.
    picks: tuple | jax.Array | None = None


# Significant bits of a bf16 value.
_BF16_SIGNIFICANT_BITS = 8


def _class_scores(
    index_q,
    index_cache,
    seq_lens,
    block_tables,
    cu_q_lens,
    seq_in_class,
    *,
    block_q,
    max_tiles,
    pages_per_step,
    kernel,
    interpret,
    token_major=False,
    scale_cache=None,
    scale_row=None,
    q_pad=None,
    fp8_q=False,
    visible_lens=None,
    tiles_per_step=1,
    q_rows=None,
    q_heads=None,
    tile_lens=None,
    prescaled=0,
    fused_picks=None,
    fp8_scores=0,
    flat_picks=None,
):
    """Transposed scores ``[P, tiles * block_q]`` of one tile class, and the
    column of each token (`ClassScores`); `token_major` (kernel v3) returns
    them as ``[tiles * block_q, P]`` instead, so a token's scores are one row.
    The query rows are padded by ``q_pad >= block_q`` rows (default
    `block_q`): classes sharing it share one padded copy. `q_rows`: those
    f32 rows, already built with at least that padding (``index_q`` then
    gives only its shape).

    `visible_lens(seq, row)` (kernel v3, transposed scores): the length, in
    `seq_lens`' units, that row ``row`` (counted from request ``seq``'s first
    query row) sees. Each tile then scores only the pages its last row sees;
    the pages past them hold no scores, as pages past a row's own page hold
    scores it must not see either way.

    `tiles_per_step` (`fp8_tiles_per_step`): consecutive tiles of a request
    are scored together by `_kernel_v3_tiles`, each group of them over the
    pages its last tile scores.

    `q_heads` (``[T, H, D]``, decode steps whose requests all have
    ``block_q / H`` tokens, tile ``s`` = request ``s``): the kernel reads
    each tile's queries from it and writes ``scores [H, T, P]`` in (head,
    token) order; `index_q` / `cu_q_lens` stay the folded rows.

    Prefill (`score_levers_supported`) tiles only, all the same bits:
    `tile_lens` (indexer_tile_clip): ``(tile_seq, tile_row0, block_q) ->
    [tiles]`` a length (`seq_lens`' unit) whose pages are all a tile's rows
    see; its work list and kernel stop there instead of at its request's
    pages. `prescaled` (indexer_prescaled_keys, N > 0): the class's requests'
    pages are scaled to bf16 keys once (`_prescale_pages`, N block-table rows
    of them) and the kernel reads those; steps whose class holds more fall
    back. `fused_picks` (`FusedPicks`, indexer_fused_picks): the kernel picks
    each tile's candidates from its VMEM scores; ``scores`` is then None and
    ``picks`` the ``[topk, tiles * block_q]`` (scores, blocks).
    `fp8_scores` (indexer_fp8_scores 1 / 2, with `prescaled`): the prescaled
    keys are e4m3 and the unfused kernel scores e4m3 x e4m3
    (`_kernel_v3`); not bitwise. `flat_picks` (`FlatPicks`, token-major
    decode tiles): where they score as one flat stream, the kernel picks
    their candidates too; ``scores`` is then None and ``picks`` the picks'
    output. Elsewhere it is unused (``picks`` None)."""
    num_tokens, _, head_dim = index_q.shape
    _, rows_per_page, packing, _ = index_cache.shape
    page_size = _page_tokens(rows_per_page, index_cache.dtype)
    fp4 = scale_row is not None
    score_bits = None
    if fp4 and kernel == "v1":
        raise NotImplementedError("4-bit index caches need kernel v2 or v3")
    max_num_seqs = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // max_num_seqs
    num_groups_per_seq = -(-pages_per_seq // pages_per_step)
    # The kernels' SMEM table (16-bit with pt16).
    table = page_table_lib.prefetch(block_tables, index_cache.shape[0])
    padded_pages = num_groups_per_seq * pages_per_step

    # Several tiles per step read the queries in place, in their own dtype.
    row_align = _row_align(index_q.dtype) if tiles_per_step > 1 else _ROW_ALIGN
    tile_seq, tile_row0, first_tile, tile_start, num_tiles = _tiles(
        cu_q_lens, seq_in_class, block_q, max_tiles, row_align
    )
    # The kernel reads each tile's query rows straight from the token-ordered
    # queries at an element offset (a gather of [tiles * block_q, D] cost
    # ~0.5 ms per layer on an 8K prefill, twin j-52e2df18). Rows past a
    # request's end read the next request's queries; their columns are never
    # gathered back. f32 so that any row offset is a whole 32-bit row (the
    # multi-tile kernel copies its rows itself, `_kernel_v3_tiles`).
    if max_num_seqs > _SEQ_MASK + 1:
        raise NotImplementedError(
            f"at most {_SEQ_MASK + 1} requests, got {max_num_seqs}"
        )
    q_pad = block_q if q_pad is None else q_pad
    if q_heads is not None:
        heads = q_heads.shape[1]
        q_rows = q_heads.reshape(q_heads.shape[0], -1).astype(jnp.float32)
    elif q_rows is None:
        q_rows = jnp.pad(index_q[:, 0].astype(jnp.float32), ((0, q_pad), (0, 0)))
    elif q_rows.shape[0] < num_tokens + q_pad:
        q_rows = jnp.pad(q_rows, ((0, num_tokens + q_pad - q_rows.shape[0]), (0, 0)))
    tile_info = (
        jnp.clip(tile_row0, 0, num_tokens // row_align * row_align) << _ROW_SHIFT
    ) | tile_seq

    # Work list: every page group of every tile's request (that its rows see).
    seq_pages = -(-seq_lens // page_size)
    tile_pages = lookup(seq_pages, tile_seq)
    pages_per_tile = visible_lens is not None and kernel == "v3" and not token_major
    if pages_per_tile:
        q_start = lookup(cu_q_lens[:-1], tile_seq)
        q_end = lookup(cu_q_lens[1:], tile_seq)
        last_row = jnp.minimum(tile_row0 + block_q, q_end) - 1 - q_start
        tile_pages = jnp.minimum(
            tile_pages, -(-visible_lens(tile_seq, last_row) // page_size)
        )
    if tile_lens is not None:
        # Rows of a tile see at most its last row's pages.
        tile_pages = jnp.minimum(
            tile_pages, -(-tile_lens(tile_seq, tile_row0, block_q) // page_size)
        )
    in_use = jnp.arange(max_tiles) < num_tiles
    tile_count = None
    if tiles_per_step > 1:
        # Work only for each group's lead tile, over its last tile's pages.
        tile = jnp.arange(max_tiles, dtype=jnp.int32)
        tile_end = jnp.concatenate([first_tile[1:], num_tiles[None]])
        lead = (tile - lookup(first_tile, tile_seq)) % tiles_per_step == 0
        last = jnp.minimum(tile + tiles_per_step - 1, lookup(tile_end, tile_seq) - 1)
        tile_count = jnp.where(lead, last - tile + 1, 0)
        tile_pages = lookup(tile_pages, last)
        in_use = in_use & lead
    groups_per_tile = jnp.where(
        in_use,
        jnp.maximum(-(-tile_pages // pages_per_step), 1),
        0,
    )
    group_ends = jnp.cumsum(groups_per_tile)
    w = jnp.arange(max_tiles * num_groups_per_seq, dtype=jnp.int32)
    work_tile = jnp.minimum(
        jnp.searchsorted(group_ends, w, side="right", method="compare_all").astype(
            jnp.int32
        ),
        max_tiles - 1,
    )
    # A one-hot lookup: gathers from these max_tiles-entry tables lowered to
    # compare/select chains over max_tiles HBM scalar operands each, ~0.6 us
    # per operand (20 us for this fusion in the decode twin, j-b312f26a).
    in_tile = work_tile[:, None] == jnp.arange(max_tiles, dtype=jnp.int32)[None, :]
    work_group = w - jnp.sum(
        jnp.where(in_tile, (group_ends - groups_per_tile)[None, :], 0), axis=1
    )
    work = (work_tile << _TILE_SHIFT) | jnp.clip(work_group, 0, _GROUP_MASK)
    q_slot = None
    if tiles_per_step > 1:
        # Each work item's query buffer in `_kernel_v3_tiles`: lead tiles
        # alternate between two.
        lead_slot = (jnp.cumsum(in_use.astype(jnp.int32)) - 1) % 2
        q_slot = jnp.sum(jnp.where(in_tile, lead_slot[None, :], 0), axis=1)

    def page_block(g):
        def index_map(w, work, tile_info, block_tables, *_):
            entry = work[w]
            seq = tile_info[entry >> _TILE_SHIFT] & _SEQ_MASK
            col = jnp.minimum(
                (entry & _GROUP_MASK) * pages_per_step + g, pages_per_seq - 1
            )
            page = page_table_lib.load(block_tables, seq * pages_per_seq + col)
            return (page, 0, 0, 0)

        return pl.BlockSpec((1, rows_per_page, packing, head_dim), index_map)

    def scale_block(g):
        page_map = page_block(g).index_map
        return pl.BlockSpec(
            (1, scale_cache.shape[1], msa_fp4.SCALE_LANES),
            lambda *args: page_map(*args)[:3],
        )

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        # One step even with no tile in the class; its scores are never read.
        grid=(jnp.maximum(group_ends[-1], 1),),
        in_specs=[
            pl.BlockSpec(
                (pl.Element(block_q), pl.Element(head_dim)),
                lambda w, work, tile_info, *_: (
                    pl.multiple_of(
                        tile_info[work[w] >> _TILE_SHIFT] >> _ROW_SHIFT, _ROW_ALIGN
                    ),
                    0,
                ),
            ),
            *(page_block(g) for g in range(pages_per_step)),
            *(scale_block(g) for g in range(pages_per_step) if fp4),
        ],
        out_specs=pl.BlockSpec(
            (pages_per_step, block_q),
            lambda w, work, *_: (work[w] & _GROUP_MASK, work[w] >> _TILE_SHIFT),
        ),
    )
    out_shape = jax.ShapeDtypeStruct((padded_pages, max_tiles * block_q), jnp.float32)
    out_specs = grid_spec.out_specs
    if token_major:
        if kernel != "v3":
            raise NotImplementedError(
                f"token-major scores need kernel v3, got {kernel}"
            )
        out_shape = jax.ShapeDtypeStruct(out_shape.shape[::-1], jnp.float32)
        out_specs = pl.BlockSpec(
            (block_q, pages_per_step),
            lambda w, work, *_: (work[w] >> _TILE_SHIFT, work[w] & _GROUP_MASK),
        )
        if q_heads is not None:
            out_shape = jax.ShapeDtypeStruct(
                (heads, q_heads.shape[0], out_shape.shape[1]), jnp.float32
            )
            out_specs = pl.BlockSpec(
                (heads, block_q // heads, pages_per_step),
                lambda w, work, *_: (0, work[w] >> _TILE_SHIFT, work[w] & _GROUP_MASK),
            )
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",), disable_bounds_checks=kernel == "v3"
    )
    if kernel == "v3":
        if fp4:
            raise NotImplementedError(
                "kernel v3 reads 4-bit pages with folded scales only"
            )
        popt = PrefillOpt()
        # fp8 x fp8 only for fp8 / 4-bit pages (keys exact in fp8), on the
        # token-major-reduced (prefill) tiles.
        v3_fp8_q = False
        if not token_major and not _scores_transposed(
            block_q, rows_per_page, index_cache.dtype
        ):
            popt = prefill_opt()
            v3_fp8_q = fp8_q and index_cache.dtype in (jnp.float8_e4m3fn, jnp.uint8)
            if v3_fp8_q:
                popt = popt._replace(unpair=False)
        chunk = _v3_chunk(pages_per_step, block_q, page_size, popt.chunk)
        if pages_per_step % chunk or chunk % 2:
            raise NotImplementedError(
                f"kernel v3 pairs pages in chunks of up to {_PAGES_PER_CHUNK}: "
                f"pages_per_step must be an even divisor or a multiple of it, "
                f"got {pages_per_step}"
            )
        dopt = DecodeOpt()
        folded = msa_fp4.scales_in_page(rows_per_page, index_cache.dtype)
        if v3_fp8_q and folded:
            # Folded pages' maxima are scaled and folded in bf16, then
            # multiplied by the row's query scale.
            score_bits = _BF16_SIGNIFICANT_BITS
        if folded and _scores_transposed(block_q, rows_per_page, index_cache.dtype):
            dopt = decode_opt()
            if dopt.quad and chunk % 4:
                dopt = dopt._replace(quad=False)
            if q_heads is not None:
                if (
                    not dopt.lanes
                    or dopt.tail
                    or dopt.quad
                    or dopt.token_scores
                    or fp8_q
                ):
                    raise NotImplementedError("q_heads needs DecodeOpt lanes")
                dopt = dopt._replace(defer=False)
            # The resident output must fit VMEM next to the ring.
            if dopt.defer and (
                not token_major
                or dopt.quad
                or dopt.tail
                or dopt.token_scores
                or out_shape.shape[0] * out_shape.shape[1] * 4
                > (_VMEM_OUT_MAX_BYTES if dopt.vmem_out else _DEFER_MAX_OUT_BYTES)
            ):
                dopt = dopt._replace(defer=False)
        levers = tile_lens is not None or prescaled or fused_picks is not None
        if levers and (
            token_major
            or not popt.unpair
            or not folded
            or v3_fp8_q
            or q_heads is not None
        ):
            raise NotImplementedError(
                "indexer_tile_clip / indexer_prescaled_keys / indexer_fused_picks "
                "need the unpaired folded 4-bit prefill tiles"
            )
        # K20 levers on the unpaired and the fp8 prefill tiles (default
        # DecodeOpt there).
        k20 = k20_opt() if popt.unpair or v3_fp8_q else ()
        if "fb" in k20 and tiles_per_step == 1:
            # (Multi-tile bodies are several times longer: twice as many
            # of them would leave the instruction overlays resident.)
            dopt = dopt._replace(full=True)
        if v3_fp8_q:
            # The fp8 prefill tiles' per-token scale and page max over each
            # chunk's product bind the vector slots; the LP list scheduler
            # packs them with fewer spills (same instructions, same outputs).
            params = pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=True,
                flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
            )
        # `DecodeOpt.pair` on the decode tiles' lane-maxima kernel.
        pair = bool(
            dopt.pair
            and num_tokens >= dopt.pair_min_rows
            and dopt.defer
            and dopt.vmem_out
            and dopt.next_bodies
            and (dopt.dyn_slot or "ds" in k20)
            and dopt.lanes
            and token_major
            and tiles_per_step == 1
            and q_heads is None
            and not (dopt.tail or dopt.quad or dopt.token_scores or v3_fp8_q)
        )
        if pair:
            dopt = dopt._replace(slots=_PAIR_RING_SLOTS)
        defer_scratch = []
        if dopt.defer:
            defer_scratch = [
                pltpu.VMEM((2 * block_q, chunk // 2 * page_size), jnp.float32),
                pltpu.SMEM((3,), jnp.int32),
            ]
            ring = dopt.slots * pages_per_step * rows_per_page * head_dim * 4
            if dopt.vmem_out:
                out_specs = pl.BlockSpec(memory_space=pltpu.VMEM)
                resident = 0
            else:
                out_specs = pl.BlockSpec(out_shape.shape, lambda w, *_: (0, 0))
                # Two output buffers.
                resident = 2 * out_shape.shape[0] * out_shape.shape[1] * 4
            # The page ring, the pending scores, margin.
            params = pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=True,
                vmem_limit_bytes=resident
                + ring
                + (q_rows.size * 4 if pair else 0)
                + (16 << 20),
            )
        lane_maxima = (
            dopt.lanes
            and token_major
            and not (dopt.tail or dopt.quad or dopt.token_scores)
        )
        v3_options = dict(
            transposed=token_major,
            fp8_q=v3_fp8_q,
            fast_issue=dopt.issue,
            quad=dopt.quad,
            noclamp=dopt.noclamp,
            full_bodies=dopt.full,
            half_issue=dopt.half,
            tail=dopt.tail,
            # fp8 prefill tiles: a body per scored chunk count, so a group's
            # last chunks past its live pages are not scored.
            every_count=dopt.every_count or v3_fp8_q or popt.every,
            even_counts=dopt.even_counts,
            token_scores=dopt.token_scores,
            defer=dopt.defer,
            lane_maxima=lane_maxima,
            # `DecodeOpt.unpair`: folded lane tiles reduce every chunk.
            unpaired=popt.unpair
            or (dopt.unpair and lane_maxima and folded and not dopt.defer),
            max_chunk=popt.chunk,
            dyn_slot="ds" in k20 or dopt.dyn_slot,
            # The multi-tile fp8 prefill bodies' first chunks are short of
            # scalar slots for both their matmuls and all of the ahead group's
            # descriptors (AOT, 4-chunk body: 9555 -> 9377 bundles spread over
            # all chunks).
            issue_chunks=(
                pages_per_step // chunk
                if dopt.spread or tiles_per_step > 1
                else _DMA_ISSUE_CHUNKS
            ),
            issue_per_pair=dopt.per_pair,
            next_bodies=dopt.next_bodies,
            count_set=dopt.count_set,
            pair_joint=dopt.pair,
            q_heads=0 if q_heads is None else heads,
            pages_per_tile=pages_per_tile,
            max_num_seqs=max_num_seqs,
        )
        if popt.every:
            # Only when on: the default kernel's options stay as they were.
            v3_options["full_last_only"] = True
        ring_scratch = [
            pltpu.VMEM(
                (dopt.slots, pages_per_step, rows_per_page, head_dim), jnp.uint32
            ),
            pltpu.SemaphoreType.DMA((dopt.slots,)),
        ]
        q_spec = grid_spec.in_specs[0]
        grid = grid_spec.grid
        first_work = work
        flat_picked = False
        if pair:
            # Two work items per grid step; the item count after the list.
            v3_options.update(
                pair_items=work.shape[0],
                pair_block_q=block_q,
                ring_ahead=_PAIR_AHEAD,
            )
            grid = (jnp.maximum(jnp.right_shift(group_ends[-1] + 1, 1), 1),)
            work = jnp.concatenate([work, group_ends[-1:].astype(work.dtype)])
            q_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
        if q_heads is not None and not v3_options["lane_maxima"]:
            raise NotImplementedError("q_heads needs the folded decode tiles' lanes")
        if q_heads is not None:
            q_spec = pl.BlockSpec(
                (block_q // heads, q_rows.shape[1]),
                lambda w, work, tile_info, *_: (work[w] >> _TILE_SHIFT, 0),
            )
        if tiles_per_step > 1:
            if token_major or not v3_fp8_q or not folded:
                raise NotImplementedError(
                    "several tiles per step need the fp8 prefill tiles of folded pages"
                )
            kernel_fn = functools.partial(
                _kernel_v3_tiles, tiles=tiles_per_step, **v3_options
            )
            num_prefetch, in_specs = 6, [pl.BlockSpec(memory_space=pl.ANY)]
            out_specs = pl.BlockSpec(memory_space=pl.ANY)
            q_tokens = index_q[:, 0]
            ring_scratch += [
                pltpu.VMEM((2, pages_per_step, tiles_per_step * block_q), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.VMEM((2, 2 * tiles_per_step * block_q, head_dim), q_tokens.dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.VMEM((2 * head_dim, tiles_per_step * block_q), jnp.float8_e4m3fn),
                pltpu.VMEM((1, tiles_per_step * block_q), jnp.float32),
                pltpu.VMEM((2, chunk, page_size, 128), jnp.bfloat16),
            ]
            pages = tile_pages if pages_per_tile else seq_pages
            operands = (
                work,
                tile_info,
                table,
                pages,
                tile_count,
                q_slot,
                q_tokens,
                index_cache,
            )
            # The query rows stay in HBM, in their own dtype: the padded f32
            # copy and XLA staging it into VMEM cost ~17 us per 8K-token
            # layer (j-b32b5f2c), where the kernel copies only its tiles.
            q_spec = pl.BlockSpec(memory_space=pltpu.HBM)
        elif (
            token_major
            and dopt.flat
            and not (dopt.quad or dopt.tail or dopt.token_scores)
            # Not with the pair / q_heads programs (their work list and query
            # block differ).
            and not pair
            and q_heads is None
            and num_tokens >= dopt.flat_min_rows
            and q_rows.size * 4 <= _FLAT_MAX_Q_BYTES
            and folded
            and _scores_transposed(block_q, rows_per_page, index_cache.dtype)
            and table_runs_fit(table, pages_per_seq, pages_per_step)
            and out_shape.shape[0] * out_shape.shape[1] * 4 <= _VMEM_OUT_MAX_BYTES
        ):
            # Every decode tile's pages as one chunk stream (`_kernel_v3_flat`).
            flat_chunks = 4 if num_tokens <= dopt.flat4_max_rows else dopt.flat
            if 0 < dopt.flat16_min_rows <= num_tokens:
                flat_chunks = 16
            step_pages = flat_chunks * _FLAT_CHUNK
            num_chunks = jnp.sum(
                jnp.where(in_use, -(-jnp.maximum(tile_pages, 1) // _FLAT_CHUNK), 0)
            )
            first_pages, counts = flat_first_pages(
                block_tables,
                work,
                tile_info,
                tile_pages,
                group_ends[-1],
                num_chunks,
                pages_per_seq=pages_per_seq,
                group=pages_per_step,
                steps=dopt.slots - 1,
                step_pages=step_pages,
                num_pages=index_cache.shape[0],
            )
            kernel_fn = functools.partial(
                _kernel_v3_flat, block_q=block_q, group=pages_per_step
            )
            num_prefetch, in_specs = 5, [pl.BlockSpec(memory_space=pl.ANY)] * 2
            q_spec = out_specs = pl.BlockSpec(memory_space=pltpu.VMEM)
            ring_scratch = [
                pltpu.VMEM(
                    (dopt.slots, step_pages, rows_per_page, head_dim), jnp.uint32
                ),
                pltpu.SemaphoreType.DMA((dopt.slots,)),
                pltpu.SMEM(table.shape, table.dtype),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SMEM((4,), jnp.int32),
            ]
            defer_scratch = []
            ring = dopt.slots * step_pages * rows_per_page * head_dim * 4
            params = pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=True,
                vmem_limit_bytes=ring + (16 << 20),
            )
            grid = (jnp.maximum(-(-num_chunks // flat_chunks), 1),)
            operands = (
                work,
                tile_info,
                seq_pages,
                counts,
                first_pages,
                q_rows,
                index_cache,
                table,
            )
            flat_picked = flat_picks is not None
            if flat_picked:
                per_block = flat_picks.rows_per_block
                rows, cols = out_shape.shape
                if rows % per_block or per_block % block_q or cols % 128:
                    raise ValueError(
                        f"flat picks need whole {per_block}-row blocks of "
                        f"{block_q}-row tiles and 128-column chunks, got "
                        f"{rows} x {cols} scores"
                    )
                row_pos, info = flat_picks.rows(
                    tile_seq, tile_row0, num_tiles, block_q
                )
                kernel_fn = functools.partial(
                    _kernel_v3_flat_picks,
                    block_q=block_q,
                    group=pages_per_step,
                    pick=flat_picks.pick,
                    rows_per_block=per_block,
                )
                in_specs = [*in_specs, pl.BlockSpec(memory_space=pltpu.VMEM)]
                # The scores stay in VMEM scratch; the picks are the output.
                scores_bytes = out_shape.shape[0] * out_shape.shape[1] * 4
                ring_scratch = [
                    pltpu.VMEM(out_shape.shape, jnp.float32),
                    *ring_scratch,
                    pltpu.SMEM((1,), jnp.int32),
                    pltpu.VMEM((per_block, 128), jnp.float32),
                ]
                out_rows = out_shape.shape[0] // flat_picks.rows_per_out
                out_shape = jax.ShapeDtypeStruct(
                    (out_rows, flat_picks.out_cols), jnp.float32
                )
                # The rank and the blocks to pick after the flat counts.
                counts = jnp.concatenate([counts, info])
                operands = (*operands[:3], counts, *operands[4:], row_pos[None])
                params = pltpu.CompilerParams(
                    dimension_semantics=("arbitrary",),
                    disable_bounds_checks=True,
                    vmem_limit_bytes=ring + scores_bytes + (16 << 20),
                )
        # Decode tiles copy their table runs; prefill tiles (many work items
        # per run: groups of 32-64 pages, several tiles per request) and
        # tables the runs do not fit scalar-prefetch the whole table.
        elif token_major and table_runs_fit(table, pages_per_seq, pages_per_step):
            kernel_fn = functools.partial(_kernel_v3_table_runs, **v3_options)
            num_prefetch, in_specs = 4, [pl.BlockSpec(memory_space=pl.ANY)] * 2
            ring_scratch += [
                pltpu.SMEM(table.shape, table.dtype),
                pltpu.SemaphoreType.DMA((2,)),
            ]
            first_pages = first_group_pages(
                block_tables,
                first_work,
                tile_info,
                pages_per_seq=pages_per_seq,
                pages_per_step=pages_per_step,
                count=_PAIR_AHEAD if pair else dopt.slots - 1,
            )
            operands = (
                work,
                tile_info,
                seq_pages,
                first_pages,
                q_rows,
                index_cache,
                table,
            )
        elif levers:
            scores_t, picks = _prefill_levers(
                v3_options,
                work=work,
                tile_info=tile_info,
                table=table,
                seq_pages=seq_pages,
                tile_pages=tile_pages if tile_lens is not None else None,
                q_rows=q_rows,
                index_cache=index_cache,
                q_spec=q_spec,
                out_specs=out_specs,
                out_shape=out_shape,
                grid=grid,
                slots=dopt.slots,
                chunk=chunk,
                seq_in_class=seq_in_class,
                tile_seq=tile_seq,
                tile_row0=tile_row0,
                block_q=block_q,
                max_tiles=max_tiles,
                pages_per_step=pages_per_step,
                padded_pages=padded_pages,
                prescaled=prescaled,
                fused_picks=fused_picks,
                fp8_scores=fp8_scores,
                interpret=interpret,
            )
            return _class_result(
                scores_t, picks, cu_q_lens, num_tokens, max_num_seqs, block_q,
                max_tiles, tile_seq, tile_row0, num_tiles, first_tile, tile_start,
                score_bits,
            )  # fmt: skip
        else:
            kernel_fn = functools.partial(_kernel_v3, **v3_options)
            num_prefetch, in_specs = 4, [pl.BlockSpec(memory_space=pl.ANY)]
            pages = tile_pages if pages_per_tile else seq_pages
            operands = (work, tile_info, table, pages, q_rows, index_cache)
        scores_t = pl.pallas_call(
            kernel_fn,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=num_prefetch,
                grid=grid,
                in_specs=[q_spec, *in_specs],
                out_specs=out_specs,
                scratch_shapes=[*ring_scratch, *defer_scratch],
            ),
            out_shape=out_shape,
            compiler_params=params,
            interpret=interpret,
            cost_estimate=cost_hint.estimate("scores", num_tokens),
            name="minimax_m3_msa_block_scores",
        )(*operands)
        if flat_picked:
            return _class_result(
                None, scores_t, cu_q_lens, num_tokens, max_num_seqs, block_q,
                max_tiles, tile_seq, tile_row0, num_tiles, first_tile, tile_start,
            )  # fmt: skip
    else:
        kernel_fn = _KERNELS[kernel]
        if fp4:
            kernel_fn = functools.partial(kernel_fn, scale_row=scale_row)
        scores_t = pl.pallas_call(
            kernel_fn,
            grid_spec=grid_spec,
            out_shape=out_shape,
            compiler_params=params,
            interpret=interpret,
            cost_estimate=cost_hint.estimate("scores", num_tokens),
            name="minimax_m3_msa_block_scores",
        )(
            work,
            tile_info,
            table,
            q_rows,
            *([index_cache] * pages_per_step),
            *([scale_cache] * (pages_per_step if fp4 else 0)),
        )

    return _class_result(
        scores_t, None, cu_q_lens, num_tokens, max_num_seqs, block_q, max_tiles,
        tile_seq, tile_row0, num_tiles, first_tile, tile_start, score_bits,
    )  # fmt: skip


def _class_result(
    scores_t, picks, cu_q_lens, num_tokens, max_num_seqs, block_q, max_tiles,
    tile_seq, tile_row0, num_tiles, first_tile, tile_start, score_bits=None,
):  # fmt: skip
    """`ClassScores` of a scored class."""
    # Back to token order: token t of request r sits in r's tiles at its offset.
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    seq = jnp.minimum(
        jnp.searchsorted(cu_q_lens[1:], tok, side="right", method="compare_all").astype(
            jnp.int32
        ),
        max_num_seqs - 1,
    )
    offset = tok - lookup(tile_start, seq)
    col = (lookup(first_tile, seq) + offset // block_q) * block_q + offset % block_q
    col = jnp.clip(col, 0, max_tiles * block_q - 1)
    return ClassScores(
        scores_t,
        col,
        tile_seq,
        tile_row0,
        num_tiles,
        first_tile,
        tile_start,
        score_bits,
        picks,
    )


def score_levers_supported(index_cache: jax.Array, block_q: int) -> bool:
    """Whether the large class's `block_q`-row tiles over this cache take
    indexer_tile_clip / indexer_prescaled_keys / indexer_fused_picks: kernel
    v3's unpaired token-major-reduced tiles of folded 4-bit pages (read at
    trace time)."""
    return (
        DEFAULT_LARGE_KERNEL == "v3"
        and msa_fp4.scales_in_page(index_cache.shape[1], index_cache.dtype)
        and not _scores_transposed(block_q, index_cache.shape[1], index_cache.dtype)
        and prefill_opt().unpair
        and not fp8_queries_enabled()
    )


# Largest VMEM block of a tile's scores indexer_fused_picks keeps (a 2048-row
# tile over 1024 pages, 131K tokens of a rank's context): steps with a
# request of more pages pick from HBM as before.
FUSED_PICKS_MAX_BYTES = 8 << 20


def fused_pages(padded_pages: int, block_q: int, pages_per_step: int) -> int:
    """Columns of indexer_fused_picks' VMEM tile block: the table's pages
    up to `FUSED_PICKS_MAX_BYTES`, in whole groups (0: none fit)."""
    cap = FUSED_PICKS_MAX_BYTES // (block_q * 4) // pages_per_step * pages_per_step
    return min(padded_pages, cap)
# VMEM limit of the prefill lever kernels: their buffers + this, at most
# _LEVER_VMEM_MAX.
_LEVER_VMEM_MARGIN = 8 << 20
_LEVER_VMEM_MAX = 56 << 20


def _prefill_levers(
    v3_options,
    *,
    work,
    tile_info,
    table,
    seq_pages,
    tile_pages,
    q_rows,
    index_cache,
    q_spec,
    out_specs,
    out_shape,
    grid,
    slots,
    chunk,
    seq_in_class,
    tile_seq,
    tile_row0,
    block_q,
    max_tiles,
    pages_per_step,
    padded_pages,
    prescaled,
    fused_picks,
    interpret,
    fp8_scores=0,
):
    """The large class's kernel v3 call with indexer_tile_clip
    (`tile_pages`), indexer_prescaled_keys and indexer_fused_picks:
    ``(scores or None, picks or None)``. `fp8_scores` (indexer_fp8_scores):
    the prescaled unfused calls score e4m3 keys (fused calls keep bf16)."""
    if fused_picks is not None:
        fp8_scores = 0
    _, rows_per_page, _, head_dim = index_cache.shape
    page_size = _page_tokens(rows_per_page, index_cache.dtype)
    max_num_seqs = seq_pages.shape[0]
    pages = seq_pages
    options = dict(v3_options)
    if tile_pages is not None:
        pages = jnp.concatenate([seq_pages, tile_pages.astype(seq_pages.dtype)])
        options["tile_pages_at"] = max_num_seqs
    pick_meta = pos = None
    extra_scratch, extra_bytes = [], 0
    if fused_picks is not None:
        cols = fused_picks.max_pages
        pick, step = fused_picks.make_pick(cols)
        pos = fused_picks.positions(tile_seq, tile_row0, block_q)  # [tiles, Bq]
        # Each tile's pick width (`local_candidates`): the fewest whole steps
        # holding every block its rows see.
        last_block = jnp.max(pos, axis=1) // fused_picks.block_size
        needed = -(-(last_block + 1) // fused_picks.dcp)
        widths = jnp.minimum(-(-needed // step) * step, cols)
        pick_meta = jnp.concatenate(
            [
                jnp.reshape(fused_picks.rank, (1,)).astype(jnp.int32),
                widths.astype(jnp.int32),
            ]
        )
        pos = pos.reshape(1, -1).astype(jnp.int32)
        extra_scratch = [pltpu.VMEM((cols, block_q), jnp.float32)]
        extra_bytes = cols * block_q * 4 + 4 * fused_picks.topk * block_q * 4

    def call(
        keys, key_table, key_page_bytes, key_dtype, key_rows, is_prescaled, fp8=0
    ):
        ring = pltpu.VMEM((slots, pages_per_step, key_rows, head_dim), key_dtype)
        fp8_scratch = []
        if fp8:
            fp8_scratch = [
                pltpu.VMEM((block_q, head_dim), jnp.float8_e4m3fn),
                pltpu.VMEM((8, block_q), jnp.float32),
            ]
        vmem = (
            slots * pages_per_step * key_page_bytes
            + 2 * block_q * head_dim * 4
            + 2 * pages_per_step * block_q * 4
            + 2 * chunk * page_size * block_q * 4
            + extra_bytes
            + (block_q * head_dim + 8 * block_q * 4 if fp8 else 0)
            + _LEVER_VMEM_MARGIN
        )
        params = pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            vmem_limit_bytes=min(vmem, _LEVER_VMEM_MAX)
            if is_prescaled or fused_picks is not None
            else None,
        )
        opts = dict(options, prescaled=is_prescaled)
        if fp8:
            opts["fp8_scores"] = fp8
        any_spec = pl.BlockSpec(memory_space=pl.ANY)
        scratch = [
            ring, pltpu.SemaphoreType.DMA((slots,)), *extra_scratch, *fp8_scratch
        ]  # fmt: skip
        if fused_picks is None:
            return pl.pallas_call(
                functools.partial(_kernel_v3, **opts),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=4,
                    grid=grid,
                    in_specs=[q_spec, any_spec],
                    out_specs=out_specs,
                    scratch_shapes=scratch,
                ),
                out_shape=out_shape,
                compiler_params=params,
                interpret=interpret,
                name="minimax_m3_msa_block_scores",
            )(work, tile_info, key_table, pages, q_rows, keys), None
        topk = fused_picks.topk
        tile_spec = pl.BlockSpec(
            (topk, block_q), lambda w, work, *_: (0, work[w] >> _TILE_SHIFT)
        )
        picks = pl.pallas_call(
            functools.partial(
                _kernel_v3_picks, pick=pick, block_size=fused_picks.block_size, **opts
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=5,
                grid=grid,
                in_specs=[
                    q_spec,
                    pl.BlockSpec(
                        (1, block_q), lambda w, work, *_: (0, work[w] >> _TILE_SHIFT)
                    ),
                    any_spec,
                ],
                out_specs=[tile_spec, tile_spec],
                scratch_shapes=scratch,
            ),
            out_shape=[
                jax.ShapeDtypeStruct((topk, max_tiles * block_q), jnp.float32),
                jax.ShapeDtypeStruct((topk, max_tiles * block_q), jnp.int32),
            ],
            compiler_params=params,
            interpret=interpret,
            name="minimax_m3_msa_block_scores_picks",
        )(work, tile_info, key_table, pages, pick_meta, q_rows, pos, keys)
        return None, tuple(picks)

    def unpacked():
        return call(
            index_cache, table, rows_per_page * head_dim * 4, jnp.uint32,
            rows_per_page, False,
        )  # fmt: skip

    if not prescaled:
        return unpacked()
    # Each request's pages in whole groups, from its offset.
    region = jnp.where(
        seq_in_class, -(-seq_pages // pages_per_step) * pages_per_step, 0
    ).astype(jnp.int32)
    region_ends = jnp.cumsum(region)
    seq_off = region_ends - region
    cap = prescaled * padded_pages

    def scaled():
        keys = _prescale_pages(
            index_cache,
            table,
            seq_pages,
            seq_off,
            region_ends,
            pages_per_step=pages_per_step,
            cap=cap,
            interpret=interpret,
            fp8_scores=fp8_scores,
        )
        if fp8_scores:
            key_rows = page_size // 4 + 1
            return call(
                keys, seq_off, key_rows * head_dim * 4, jnp.uint32, key_rows, True,
                fp8_scores,
            )  # fmt: skip
        page_bytes = page_size * head_dim * 2
        return call(keys, seq_off, page_bytes, jnp.bfloat16, page_size, True)

    return jax.lax.cond(region_ends[-1] <= cap, scaled, unpacked)


def heads_layout_supported(index_cache: jax.Array) -> bool:
    """Whether `block_scores(q_heads=...)` takes this cache under the
    decode options (folded 4-bit or fp8 pages scored transposed, lane
    maxima, bf16 queries)."""
    dopt = decode_opt()
    return (
        msa_fp4.scales_in_page(index_cache.shape[1], index_cache.dtype)
        and _scores_transposed(16, index_cache.shape[1], index_cache.dtype)
        and dopt.lanes
        and not (dopt.tail or dopt.quad or dopt.token_scores)
    )


class _ClassPlan(NamedTuple):
    """`block_scores`' two tile classes. `small()` / `large()` score them
    (`ClassScores` each); `token_major` is the small class's layout."""

    small: Callable
    large: Callable
    small_block_q: int
    large_block_q: int
    large_pages: int
    max_large: int
    is_large: jax.Array
    token_major: bool
    large_pages_per_step: int = DEFAULT_PAGES_PER_STEP


# indexer_col_lookup: the one-hot is [rows, rows]; past this
# many folded rows the gather stays.
_COL_LOOKUP_MAX_ROWS = 1024


def is_prefill_step(
    num_tokens: int, max_num_seqs: int, decode_rows: int | None = None
) -> bool:
    """More rows than a batch of decode requests: `block_scores` scores both
    tile classes unconditionally. `decode_rows`: the most rows of a decode
    request, when the caller knows it (else a small tile's worth); a step past
    that bound may still have no large request, which the unconditional form
    scores correctly, with an empty large class."""
    rows = _SMALL_TILE_Q if decode_rows is None else min(decode_rows, _SMALL_TILE_Q)
    return num_tokens > max_num_seqs * rows


# kv4_indexer_large_block_q above this steps down to it on shorter steps.
_KV4_STEP_DOWN_ROWS = 2048


def kv4_large_block_q(index_cache: jax.Array, num_rows: int, default: int) -> int:
    """The large class's tile rows: `kv4_indexer_large_block_q`
    for a 4-bit index cache with folded scales (kernel v3, keys scaled to
    bf16 per tile) on a step of at least twice that many query rows (read
    when traced, through `envs`), halved while above `_KV4_STEP_DOWN_ROWS`
    on shorter steps, else `default`."""

    setting = wide = model_plan.value("kv4_indexer_large_block_q")
    folded = msa_fp4.scales_in_page(index_cache.shape[1], index_cache.dtype)
    # Tiles wider than _KV4_STEP_DOWN_ROWS halve on steps too short for them.
    while wide > _KV4_STEP_DOWN_ROWS and num_rows < 2 * wide:
        wide //= 2
    if not wide or not folded or num_rows < 2 * wide:
        return default
    if wide % _ROW_ALIGN or wide <= _TRANSPOSED_MAX_ROWS:
        # Tiles of up to _TRANSPOSED_MAX_ROWS rows score transposed, scaling
        # f32 scores instead of bf16 keys: other bits.
        raise ValueError(
            f"kv4_indexer_large_block_q={wide}: want a multiple "
            f"of {_ROW_ALIGN} above {_TRANSPOSED_MAX_ROWS}"
        )
    if wide not in _KV4_LARGE_LOGGED:
        _KV4_LARGE_LOGGED.add(wide)
        logger.info(
            "kv4_indexer_large_block_q=%d: 4-bit MSA indexer prefill "
            "tiles of %d query rows.",
            setting,
            wide,
        )
    return wide


_KV4_LARGE_LOGGED: set[int] = set()


@functools.cache
def _log_pages_fallback(wide: int, pages_per_seq: int, pages: int) -> None:
    logger.warning(
        "indexer_decode_opt pages%d: %d pages per block-table row "
        "is not a multiple; the decode tiles keep %d-page groups.",
        wide,
        pages_per_seq,
        pages,
    )


def class_plan(
    index_q: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    num_seqs: jax.Array,
    *,
    block_q: int = DEFAULT_BLOCK_Q,
    large_block_q: int = DEFAULT_LARGE_BLOCK_Q,
    pages_per_step: int = DEFAULT_PAGES_PER_STEP,
    small_pages_per_step: int = DEFAULT_SMALL_PAGES_PER_STEP,
    kernel: str = DEFAULT_KERNEL,
    large_kernel: str = DEFAULT_LARGE_KERNEL,
    scale_cache: jax.Array | None = None,
    scale_row: int | None = None,
    transposed_tile_q: int = _SMALL_TILE_Q_TRANSPOSED,
    interpret: bool = False,
    fp8_q: bool = False,
    small_spare_tiles: int = 0,
    small_rows_multiple: int = 1,
    shared_q_pad: bool = True,
    visible_lens: Callable | None = None,
    one_class: bool = False,
    small_q_rows: jax.Array | None = None,
) -> _ClassPlan:
    """`block_scores`' tile classes, unscored (arguments as `block_scores`).
    The small class's score rows hold at least `small_spare_tiles` tiles past
    the most it can use, rounded up to a multiple of `small_rows_multiple`
    rows (rows nothing writes). `shared_q_pad=False`: each class pads its own
    copy of the queries by its own tile rows, for a caller that scores the
    large class only conditionally. `visible_lens`: the large class's tiles
    score only the pages their rows see (`_class_scores`). `one_class`
    (`DecodeOpt.one_class`, a decode-sized step): every request in the small
    class, ``max_large`` 0. `small_q_rows`: the small class's padded f32
    query rows, already built (`_class_scores`' `q_rows`; with
    ``shared_q_pad=False``)."""
    num_tokens, num_heads, _ = index_q.shape
    if num_heads != 1:
        raise NotImplementedError(
            f"MSA indexer scores one index head per rank, got {num_heads}."
        )
    if msa_fp4.is_fp4(index_cache) and msa_fp4.scales_in_page(
        index_cache.shape[1], index_cache.dtype
    ):
        scale_cache = scale_row = None  # the pages carry their own scales
    elif msa_fp4.is_fp4(index_cache):
        if scale_cache is None or scale_row is None:
            raise ValueError("a 4-bit index cache needs scale_cache and scale_row")
        if isinstance(scale_cache, msa_fp4.SharedScales):
            raise NotImplementedError(
                "shared scale pages need index pages with folded scales"
            )
    else:
        check_page_dtype(index_cache.shape[2], index_cache.dtype)
        scale_row = None
    large_block_q = kv4_large_block_q(index_cache, num_tokens, large_block_q)
    large_tiles_per_step = (
        fp8_tiles_per_step(index_cache, large_block_q, fp8_q, num_tokens, index_q.dtype)
        if large_kernel == "v3"
        else 1
    )
    large_row_align = (
        _row_align(index_q.dtype) if large_tiles_per_step > 1 else _ROW_ALIGN
    )
    max_num_seqs = seq_lens.shape[0]
    seq_ids = jnp.arange(max_num_seqs, dtype=jnp.int32)
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    active = seq_ids < num_seqs
    is_large = jnp.zeros_like(active) if one_class else active & (q_lens > block_q)
    score = functools.partial(
        _class_scores,
        index_q,
        index_cache,
        seq_lens,
        block_tables,
        cu_q_lens,
        interpret=interpret,
        scale_cache=scale_cache,
        scale_row=scale_row,
        # One padded f32 copy of the queries for both classes (~32 us per
        # layer each at DCP 8, c64 twin j-0a66fa2e); the multi-tile large
        # class reads them in place.
        q_pad=max(block_q, large_block_q if large_tiles_per_step == 1 else 0)
        if shared_q_pad
        else None,
    )
    # Large requests have more than block_q tokens each.
    max_large = 0 if one_class else min(max_num_seqs, num_tokens // (block_q + 1))
    # Kernel v3 reads 4-bit pages with folded scales only.
    unfolded_fp4 = scale_row is not None
    small_kernel = "v2" if kernel == "v3" and unfolded_fp4 else kernel
    large_kernel = "v2" if large_kernel == "v3" and unfolded_fp4 else large_kernel
    # Token-major scores make the gather back to token order a row gather; a
    # column gather first relayouts the whole padded [P, tiles * block_q] f32
    # block (36 us per layer in the c48 decode twin, j-a281ffb0). Needs
    # lane-aligned [tile, pages_per_step] blocks.
    token_major = small_kernel == "v3" and small_pages_per_step % 128 == 0
    # Token-major tiles of up to _SMALL_TILE_Q rows: decode requests have 8
    # (MTP) to 32 (folded index heads) rows, and a tile of up to 64 rows costs
    # the same as one of 8 (paired scores are 2 x tile lanes). A request of up
    # to block_q rows takes several tiles; none holds more than the batch.
    transposed = scale_row is None and _scores_transposed(
        1, index_cache.shape[1], index_cache.dtype
    )
    tile = (
        min(
            block_q,
            transposed_tile_q if transposed else _SMALL_TILE_Q,
            -(-num_tokens // _ROW_ALIGN) * _ROW_ALIGN,
        )
        if token_major
        else block_q
    )
    pages_per_seq = block_tables.shape[0] // max_num_seqs
    if (
        token_major
        and msa_fp4.scales_in_page(index_cache.shape[1], index_cache.dtype)
        and _scores_transposed(tile, index_cache.shape[1], index_cache.dtype)
    ):
        # The decode tiles' own group width (`DecodeOpt.pages`).
        dopt = decode_opt()
        wide = dopt.pages if num_tokens >= dopt.pages_min_rows else 0
        if wide and pages_per_seq % wide == 0:
            small_pages_per_step = wide
        elif wide:
            _log_pages_fallback(wide, pages_per_seq, small_pages_per_step)
    # Aligned tile starts add up to _ROW_ALIGN - 1 rows per request.
    max_rows = num_tokens if one_class else block_q
    tiles_per_request = -(-(max_rows + _ROW_ALIGN - 1) // tile)
    small_tiles = (
        min(
            tiles_per_request * max_num_seqs,
            (num_tokens + (_ROW_ALIGN - 1) * max_num_seqs) // tile + max_num_seqs,
        )
        + small_spare_tiles
    )
    tiles_multiple = small_rows_multiple // math.gcd(small_rows_multiple, tile)
    if small_q_rows is not None and shared_q_pad:
        raise ValueError("prebuilt small-class query rows need shared_q_pad=False")
    small = functools.partial(
        score,
        active & ~is_large,
        q_rows=small_q_rows,
        block_q=tile,
        max_tiles=-(-small_tiles // tiles_multiple) * tiles_multiple,
        pages_per_step=small_pages_per_step,
        kernel=small_kernel,
        token_major=token_major,
    )
    large = functools.partial(
        score,
        is_large,
        block_q=large_block_q,
        # +1 per request for the partial last tile, plus the rows each
        # aligned start adds.
        max_tiles=num_tokens // large_block_q
        + max_large
        + -(-(large_row_align - 1) * max_large // large_block_q)
        + 1,
        pages_per_step=pages_per_step,
        kernel=large_kernel,
        # fp8 queries on the prefill tiles only: the decode tiles are bound by
        # the key stream into the MXU, not its rate, and gain nothing.
        fp8_q=fp8_q,
        visible_lens=visible_lens,
        tiles_per_step=large_tiles_per_step,
    )
    return _ClassPlan(
        small=small,
        large=large,
        small_block_q=tile,
        large_block_q=large_block_q,
        large_pages=-(-pages_per_seq // pages_per_step) * pages_per_step,
        max_large=max_large,
        is_large=is_large,
        token_major=token_major,
        large_pages_per_step=pages_per_step,
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "block_q",
        "large_block_q",
        "pages_per_step",
        "small_pages_per_step",
        "kernel",
        "large_kernel",
        "scale_row",
        "transposed_tile_q",
        "interpret",
        "fp8_q",
        "col_lookup",
    ),
)
def block_scores(
    index_q: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    num_seqs: jax.Array,
    *,
    block_q: int = DEFAULT_BLOCK_Q,
    large_block_q: int = DEFAULT_LARGE_BLOCK_Q,
    pages_per_step: int = DEFAULT_PAGES_PER_STEP,
    small_pages_per_step: int = DEFAULT_SMALL_PAGES_PER_STEP,
    kernel: str = DEFAULT_KERNEL,
    large_kernel: str = DEFAULT_LARGE_KERNEL,
    scale_cache: jax.Array | None = None,
    scale_row: int | None = None,
    transposed_tile_q: int = _SMALL_TILE_Q_TRANSPOSED,
    interpret: bool = False,
    fp8_q: bool | None = None,
    row_order: jax.Array | None = None,
    col_lookup: bool = False,
    q_heads: jax.Array | None = None,
) -> jax.Array:
    """Block-max index scores ``[T, 1, P]`` (``P`` padded to the page group).

    `row_order` (int ``[N]``): return rows ``row_order`` of that result,
    ``[N, 1, P]``, from the same single gather that lays the kernel's tiles
    out (the caller's own row gather would be a second pass over the scores).

    Requests of at most `block_q` query tokens (decode, short chunks) are
    scored in `block_q`-row tiles; longer prefill chunks in `large_block_q`-row
    tiles, so a request's index keys are read once per large tile rather than
    once per `block_q` rows. A decode-sized step with `DecodeOpt.one_class`
    scores every request in `block_q`-row tiles.

    Args:
      index_q: ``[T, 1, D]`` index queries (one index head per rank).
      index_cache: ``[pages, S / p, p, D]`` key-only cache (bf16 or fp8).
      seq_lens, block_tables, cu_q_lens, num_seqs: ragged batch metadata.
      kernel: ``"v2"`` (bitcast unpack, query latched across pages), ``"v3"``
        (v2 with a hand-written DMA ring for the pages) or the original
        ``"v1"``, kept as the reference arm for benchmarks. A 4-bit cache
        without folded scales runs v2 where v3 is asked for.
      large_kernel: the same choice (and fallback) for the `large_block_q` tiles.
      pages_per_step / small_pages_per_step: pages per grid step of the large
        and the block_q tile classes.
      scale_cache, scale_row: for a 4-bit (uint8) index cache without folded
        scales (`msa_fp4.scales_in_page`),
        the ``[pages, 8, 128]`` f32 scale cache and the row of the index-key
        scales. `index_q` must then be rotated (`msa_fp4.rotate_queries`).
      fp8_q: kernel v3 scores fp8 / 4-bit pages with fp8 queries
        (`INDEXER_V2_SLOT`); None reads the env at trace time.
      col_lookup: on decode steps, compose ``small_col[row_order]`` by a
        one-hot `lookup` ahead of the large/small conditional instead of a
        gather inside it (indexer_col_lookup); same indices.
      q_heads: ``[T, H, D]`` (`_class_scores`): the small class's
        scores ``[H, T, P]`` straight from the kernel, for a decode step
        whose requests all have one tile of rows (the caller checks).
    Pages past a token's own page hold scores of keys it must not see, and
    pages past its request's last page are not written; callers mask both.
    """
    num_tokens = index_q.shape[0]
    max_num_seqs = seq_lens.shape[0]
    prefill = is_prefill_step(num_tokens, max_num_seqs)
    plan = class_plan(
        index_q,
        index_cache,
        seq_lens,
        block_tables,
        cu_q_lens,
        num_seqs,
        block_q=block_q,
        large_block_q=large_block_q,
        pages_per_step=pages_per_step,
        small_pages_per_step=small_pages_per_step,
        kernel=kernel,
        large_kernel=large_kernel,
        scale_cache=scale_cache,
        scale_row=scale_row,
        transposed_tile_q=transposed_tile_q,
        interpret=interpret,
        fp8_q=fp8_queries_enabled() if fp8_q is None else fp8_q,
        one_class=not prefill and decode_opt().one_class,
    )
    max_large, is_large, token_major = plan.max_large, plan.is_large, plan.token_major
    if q_heads is not None:
        small = plan.small(q_heads=q_heads).scores  # [H, T, P]
        pages = max(small.shape[2], plan.large_pages)
        return jnp.pad(small, ((0, 0), (0, 0), (0, pages - small.shape[2])))
    small, small_col, *_ = plan.small()
    # The classes may pad pages to different group multiples; pad to the wider.
    pages = max(small.shape[1 if token_major else 0], plan.large_pages)

    small_col_rows = None
    if (
        col_lookup
        and row_order is not None
        and not prefill
        and row_order.shape[0] <= _COL_LOOKUP_MAX_ROWS
    ):
        # Metadata only (the same for every layer of the step): a one-hot over
        # the small table, outside the conditional, rather than a gather the
        # conditional's branch offloads to the SparseCore and waits for.
        small_col_rows = lookup(small_col, row_order.astype(small_col.dtype))

    def small_only():
        if small_col_rows is not None:
            col = small_col_rows
        else:
            col = small_col if row_order is None else small_col[row_order]
        rows = small[col] if token_major else small[:, col].T
        return jnp.pad(rows, ((0, 0), (0, pages - rows.shape[1])))

    if max_large == 0:
        return small_only()[:, None, :]

    def with_large():
        large, large_col, *_ = plan.large()
        small_t = small.T if token_major else small
        tok = jnp.arange(num_tokens, dtype=jnp.int32)
        seq = jnp.minimum(
            jnp.searchsorted(
                cu_q_lens[1:], tok, side="right", method="compare_all"
            ).astype(jnp.int32),
            max_num_seqs - 1,
        )
        # One gather over both classes' columns (XLA fuses the concatenate
        # into it) instead of a transposing gather per class and a select.
        col = jnp.where(lookup(is_large, seq), small_t.shape[1] + large_col, small_col)
        if row_order is not None:
            col = col[row_order]
        small_t, large = (
            jnp.pad(x, ((0, pages - x.shape[0]), (0, 0))) for x in (small_t, large)
        )
        return jnp.concatenate([small_t, large], axis=1)[:, col].T

    if prefill:
        # More rows than a batch of decode requests: a prefill step. A
        # conditional would wait for the gather (offloaded to the SparseCore)
        # and its neighbours' collectives at its end (c4 mixed twin +50 us
        # per layer, j-08c5e333).
        return with_large()[:, None, :]
    # Decode steps have no large request: skip its kernel call and gather.
    return jax.lax.cond(jnp.any(is_large), with_large, small_only)[:, None, :]
