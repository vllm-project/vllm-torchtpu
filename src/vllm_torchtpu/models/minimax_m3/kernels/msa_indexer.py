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

import contextlib
import functools
import math
import os
import threading
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import stacked as stacked_ops
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib
from vllm_torchtpu.models.minimax_m3.kernels.packed_page import (
    check_page_dtype,
    unpack_page,
)

DEFAULT_BLOCK_Q = 128
DEFAULT_LARGE_BLOCK_Q = 512
# TPU_MINIMAX_M3_INDEXER_LARGE_PAGES_PER_STEP: pages per grid step of the
# large (prefill) class, a multiple of 32 (default 32). Wider steps amortize
# the per-step cost over more pages; the scores are bit-identical (each page
# maximum is one dot, whatever the grid).
LARGE_PAGES_PER_STEP_ENV = "TPU_MINIMAX_M3_INDEXER_LARGE_PAGES_PER_STEP"
DEFAULT_PAGES_PER_STEP = int(os.environ.get(LARGE_PAGES_PER_STEP_ENV, "32"))
if DEFAULT_PAGES_PER_STEP <= 0 or DEFAULT_PAGES_PER_STEP % 32:
    raise ValueError(
        f"{LARGE_PAGES_PER_STEP_ENV} must be a positive multiple of 32, got "
        f"{DEFAULT_PAGES_PER_STEP}"
    )
# The block_q class (decode, MTP verify) runs the v3 DMA ring; 128 pages per
# step keep more bytes in flight (j-dba77583: 32 req x 8 tokens at 128K,
# 1.95 -> 1.66 ms). The large prefill class keeps DEFAULT_PAGES_PER_STEP.
# TPU_MINIMAX_M3_INDEXER_SMALL_PAGES_PER_STEP (default 128): the block_q class's pages per step, a multiple of 32.
# A work item costs a fixed ~1.3 us (its 128 predicated page-copy descriptors, q tile, flush, output block) whatever
# its live pages; c32 split decode scores <= 64 pages per request part, so 128-page groups are mostly empty there.
# Bit-identical scores (each page maximum is one dot).
SMALL_PAGES_PER_STEP_ENV = "TPU_MINIMAX_M3_INDEXER_SMALL_PAGES_PER_STEP"
DEFAULT_SMALL_PAGES_PER_STEP = int(os.environ.get(SMALL_PAGES_PER_STEP_ENV, "128"))
if DEFAULT_SMALL_PAGES_PER_STEP <= 0 or DEFAULT_SMALL_PAGES_PER_STEP % 32:
    raise ValueError(
        f"{SMALL_PAGES_PER_STEP_ENV} must be a positive multiple of 32, got {DEFAULT_SMALL_PAGES_PER_STEP}"
    )
DEFAULT_KERNEL = "v3"


class _IdxScopes:
    """MKB_IDX_SCOPES=1 (profiling only): consecutive named scopes over the v3 decode body's pieces (mk_s06*_; trace
    regions under --xla_enable_custom_call_region_trace). Same code otherwise."""

    def __init__(self):
        self.on, self.cur = os.environ.get("MKB_IDX_SCOPES", "") == "1", None

    def enter(self, name):
        self.close()
        if self.on:
            self.cur = jax.named_scope(name)
            self.cur.__enter__()

    def close(self):
        if self.cur is not None:
            self.cur.__exit__(None, None, None)
            self.cur = None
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

# TPU_MINIMAX_M3_INDEXER_V2=1: kernel v3 scores with fp8 queries as well as
# fp8 keys, so the MXU runs fp8 x fp8 (twice the bf16 rate) instead of
# widening the keys to bf16. Each query row is scaled so its largest |q| is
# _FP8_Q_MAX before the cast, and its maxima are scaled back: a positive
# per-row scale keeps the order of the row's page scores, and the scaled-back
# scores stay comparable across rows and heads (`merge_head_candidates`).
# Not bit-identical to the bf16 queries: the query rounds to 3 mantissa bits.
INDEXER_V2_ENV = "TPU_MINIMAX_M3_INDEXER_V2"
_FP8_Q_MAX = 256.0


def fp8_queries_enabled() -> bool:
    return os.environ.get(INDEXER_V2_ENV, "0") == "1"


if DEFAULT_PAGES_PER_STEP != 32:
    logger.info(
        "%s=%d: MSA indexer prefill tiles score %d pages per grid step.",
        LARGE_PAGES_PER_STEP_ENV,
        DEFAULT_PAGES_PER_STEP,
        DEFAULT_PAGES_PER_STEP,
    )

if fp8_queries_enabled():
    logger.info(
        "%s=1: MSA indexer prefill block scores use fp8 queries (fp8 x fp8 MXU).",
        INDEXER_V2_ENV,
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
# `_kernel_v3` issues the ahead group's descriptors during its first chunks.
_DMA_ISSUE_CHUNKS = 2
# Page groups in `_kernel_v3`'s DMA ring.
_RING_SLOTS = 3


class DecodeOpt(NamedTuple):
    """`TPU_MINIMAX_M3_INDEXER_DECODE_OPT` for the transposed (decode) class."""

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
    # "pages<N>@<R>": `pages` for plans of exactly R query rows only, as
    # ((R, N), ...); other plans keep `pages`. R is the row count `class_plan`
    # sees: tokens x the index heads folded into the queries (the c32 split
    # plan folds its 4 lanes' heads: a T64 step is R = 256).
    pages_at: tuple = ()
    # Decode-sized steps score every request in the decode tiles: no large
    # class, so no conditional around it in every indexer layer. A request
    # of more than `block_q` rows (a prefill chunk) takes several tiles,
    # scored with the decode tiles' queries rather than the large tiles'.
    one_class: bool = False
    # With `one_class`: `msa_dcp.split_candidates` picks each decode tile
    # row's candidates where the tiles left its scores and moves only the
    # picks to head-major token order, not every score row.
    tile_picks: bool = False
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
    # Score the decode tiles as one stream of 32-page chunks over all
    # requests, this many chunks per grid step (`_kernel_v3_flat`; 0: off),
    # on decode-sized steps (`is_prefill_step` false) of at least
    # `flat_min_rows` query rows (tokens x folded index heads). Not with
    # `quad`, `tail` or `tm`/`tm8`.
    flat: int = 0
    flat_min_rows: int = 0
    # Classes of at most this many query rows walk 4 chunks per grid step
    # instead of `flat` (0: off).
    flat4_max_rows: int = 0
    # Classes of at least this many query rows walk 16 chunks per grid step
    # instead of `flat` (0: off).
    flat16_min_rows: int = 0

    def pages_for(self, num_tokens: int) -> int:
        return dict(self.pages_at).get(num_tokens, self.pages)


_DECODE_OPT_LOGGED = False


class PrefillOpt(NamedTuple):
    """`TPU_MINIMAX_M3_INDEXER_PREFILL_OPT` for the token-major-reduced
    (`_chunk_maxima`, prefill) tiles of kernel v3."""

    # One page per MXU row against the unpaired query (`_chunk_maxima_unpaired`).
    unpair: bool = False
    # Pages per dot (0: `_v3_chunk`'s default).
    chunk: int = 0
    # fp8 hi + lo queries on the BslOpt super-tiles of folded 4-bit pages
    # (`_chunk_maxima_hl`), for callers that take `ClassScores.row_scale`
    # (`msa_dcp._class_candidates`). Needs "unpair", TPU_MINIMAX_M3_INDEXER_BSL
    # st<N> and no TPU_MINIMAX_M3_INDEXER_FUSED_PICKS; inert otherwise. Not
    # bit-identical to the bf16 queries.
    fp8hl: bool = False


_PREFILL_OPT_LOGGED = False


def prefill_opt() -> PrefillOpt:
    """Parse `TPU_MINIMAX_M3_INDEXER_PREFILL_OPT` (read through envs, at
    trace time): ``unpair``, ``chunk<N>`` (N in 2, 4, ..., 64), ``fp8hl``,
    separated by commas or ``+``."""
    global _PREFILL_OPT_LOGGED
    from vllm_torchtpu import envs

    spec = envs.TPU_MINIMAX_M3_INDEXER_PREFILL_OPT
    opt = PrefillOpt()
    for item in filter(None, (x.strip() for x in spec.replace("+", ",").split(","))):
        if item == "unpair":
            opt = opt._replace(unpair=True)
        elif item == "fp8hl":
            opt = opt._replace(fp8hl=True)
        elif item.startswith("chunk") and item[5:] in ("2", "4", "8", "16", "32", "64"):
            opt = opt._replace(chunk=int(item[5:]))
        else:
            raise ValueError(
                f"TPU_MINIMAX_M3_INDEXER_PREFILL_OPT: unknown item {item!r} in {spec!r}"
            )
    if spec and not _PREFILL_OPT_LOGGED:
        _PREFILL_OPT_LOGGED = True
        logger.info(
            "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT=%s on: MSA indexer prefill tiles run "
            "unpair=%s chunk=%d fp8hl=%s.",
            spec,
            opt.unpair,
            opt.chunk,
            opt.fp8hl,
        )
    return opt


# TPU_MINIMAX_M3_INDEXER_K20 items (unpaired prefill tiles of kernel v3, all
# bitwise): "ds" = one kernel body for all ring slots (traced slot index)
# instead of one per slot; "fb" = bodies specialised on a full ahead group,
# which start its page copies without a per-page predicate. "fb" alone
# doubles the per-slot bodies and fell off an instruction-overlay cliff
# (~5x slower); with "ds" the body count stays below it.
_K20_ITEMS = ("ds", "fb")
_K20_LOGGED = False


def k20_opt() -> tuple[str, ...]:
    """Parse `TPU_MINIMAX_M3_INDEXER_K20` (through envs, at trace time)."""
    global _K20_LOGGED
    from vllm_torchtpu import envs

    spec = envs.TPU_MINIMAX_M3_INDEXER_K20
    items = tuple(filter(None, (x.strip() for x in spec.replace("+", ",").split(","))))
    for item in items:
        if item not in _K20_ITEMS:
            raise ValueError(f"TPU_MINIMAX_M3_INDEXER_K20: unknown item {item!r} in {spec!r}")
    if items and not _K20_LOGGED:
        _K20_LOGGED = True
        logger.info("TPU_MINIMAX_M3_INDEXER_K20=%s on: MSA indexer prefill tiles.", spec)
    return items


# TPU_MINIMAX_M3_INDEXER_BSL items (unpaired prefill tiles of kernel v3, read
# only with TPU_MINIMAX_M3_INDEXER_PREFILL_OPT "unpair"). "st<N>" (2 <= N <=
# 8): super-tiles. A grid step fetches its page group once and scores it
# against up to N consecutive block_q-row tiles of one request in a loop; each
# tile's scores are the same dots as without it (bitwise) and are copied out
# to the tile's own columns, so the output layout (and all glue) is unchanged.
# The page copies per score drop N-fold. "probe_nowait" / "probe_noout"
# (timing probes with "st", wrong scores): no page copies / no output copies.
_BSL_PROBES = ("probe_nowait", "probe_noout")
_BSL_LOGGED = False


def _bsl_super_n() -> int:
    """The BslOpt super-tile size if the unpaired prefill tiles may use it."""
    from vllm_torchtpu import envs

    if not envs.TPU_MINIMAX_M3_INDEXER_BSL or not prefill_opt().unpair:
        return 0
    return bsl_opt().super_n


class BslOpt(NamedTuple):
    super_n: int = 0
    probes: tuple[str, ...] = ()


def bsl_opt() -> BslOpt:
    """Parse `TPU_MINIMAX_M3_INDEXER_BSL` (through envs, at trace time)."""
    global _BSL_LOGGED
    from vllm_torchtpu import envs

    spec = envs.TPU_MINIMAX_M3_INDEXER_BSL
    super_n, probes = 0, []
    for item in filter(None, (x.strip() for x in spec.replace("+", ",").split(","))):
        n = item[2:] if item.startswith("st") else ""
        if n.isdigit() and 2 <= int(n) <= 8:
            super_n = int(n)
        elif item in _BSL_PROBES:
            probes.append(item)
        else:
            raise ValueError(f"TPU_MINIMAX_M3_INDEXER_BSL: unknown item {item!r} in {spec!r}")
    if probes and not super_n:
        raise ValueError(f"TPU_MINIMAX_M3_INDEXER_BSL: probes need st<N>, got {spec!r}")
    if spec and not _BSL_LOGGED:
        _BSL_LOGGED = True
        logger.info("TPU_MINIMAX_M3_INDEXER_BSL=%s on: MSA indexer prefill super-tiles.", spec)
    return BslOpt(super_n, tuple(probes))


# TPU_MINIMAX_M3_INDEXER_DECODE_K21 items. "cw": decode batches over a wide
# table in transposed row blocks pick their candidates' scan width
# (`msa_dcp.local_candidates`); same picks bit for bit.
_K21_ITEMS = ("cw",)
_K21_LOGGED = False


def decode_k21() -> frozenset:
    """Parse `TPU_MINIMAX_M3_INDEXER_DECODE_K21` (read through envs, at trace
    time): ``+``- or comma-separated items of `_K21_ITEMS`."""
    global _K21_LOGGED
    from vllm_torchtpu import envs

    spec = envs.TPU_MINIMAX_M3_INDEXER_DECODE_K21
    items = frozenset(
        filter(None, (x.strip() for x in spec.replace("+", ",").split(",")))
    )
    for item in items:
        if item not in _K21_ITEMS:
            raise ValueError(
                f"TPU_MINIMAX_M3_INDEXER_DECODE_K21: unknown item {item!r} in {spec!r}"
            )
    if spec and not _K21_LOGGED:
        _K21_LOGGED = True
        logger.info("TPU_MINIMAX_M3_INDEXER_DECODE_K21=%s on: %s", spec, sorted(items))
    return items


# opt_scope(spec): the decode options a trace on this thread takes instead of TPU_MINIMAX_M3_INDEXER_DECODE_OPT (as
# msa_dcp_fused.opt_scope).
_OPT_TLS = threading.local()


@contextlib.contextmanager
def opt_scope(spec: str | None):
    prev = getattr(_OPT_TLS, "spec", None)
    _OPT_TLS.spec = spec
    try:
        yield
    finally:
        _OPT_TLS.spec = prev


def decode_opt() -> DecodeOpt:
    """Parse `TPU_MINIMAX_M3_INDEXER_DECODE_OPT` (read through envs, at trace
    time): comma- or ``+``-separated items, one per `DecodeOpt` field."""
    global _DECODE_OPT_LOGGED
    from vllm_torchtpu import envs

    spec = getattr(_OPT_TLS, "spec", None)
    if spec is None:
        spec = envs.TPU_MINIMAX_M3_INDEXER_DECODE_OPT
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
        elif item == "tilepicks":
            opt = opt._replace(tile_picks=True)
        elif item == "vout":
            opt = opt._replace(vmem_out=True)
        elif item == "half":
            opt = opt._replace(half=True)
        elif item == "defer":
            opt = opt._replace(defer=True)
        elif item == "lanes":
            opt = opt._replace(lanes=True)
        elif item == "ds":
            opt = opt._replace(dyn_slot=True)
        elif item == "spread":
            opt = opt._replace(spread=True)
        elif item.startswith("flat") and item[4:] in ("4", "8", "16"):
            opt = opt._replace(flat=int(item[4:]))
        elif item.startswith("flatmin") and item[7:].isdigit():
            opt = opt._replace(flat_min_rows=int(item[7:]))
        elif item.startswith("flat4max") and item[8:].isdigit():
            opt = opt._replace(flat4_max_rows=int(item[8:]))
        elif item.startswith("flat16min") and item[9:].isdigit():
            opt = opt._replace(flat16_min_rows=int(item[9:]))
        elif item.startswith("pages") and item[5:] in ("128", "256", "512"):
            opt = opt._replace(pages=int(item[5:]))
        elif (
            item.startswith("pages")
            and item[5:].partition("@")[0] in ("128", "256", "512")
            and item.partition("@")[2].isdigit()
            and int(item.partition("@")[2]) > 0
        ):
            n, _, rows = item[5:].partition("@")
            opt = opt._replace(pages_at=opt.pages_at + ((int(rows), int(n)),))
        elif item in ("tm", "tm8"):
            opt = opt._replace(token_scores=16 if item == "tm" else 8)
        elif item.startswith("tail") and item[4:] in ("4", "8", "16"):
            opt = opt._replace(tail=int(item[4:]))
        elif item.startswith("slots") and item[5:].isdigit() and int(item[5:]) >= 2:
            opt = opt._replace(slots=int(item[5:]))
        else:
            raise ValueError(
                f"TPU_MINIMAX_M3_INDEXER_DECODE_OPT: unknown item {item!r} in {spec!r}"
            )
    if opt.tile_picks and not opt.one_class:
        raise ValueError(
            f"TPU_MINIMAX_M3_INDEXER_DECODE_OPT: tilepicks needs oneclass, got {spec!r}"
        )
    if spec and not _DECODE_OPT_LOGGED:
        _DECODE_OPT_LOGGED = True
        logger.info(
            "TPU_MINIMAX_M3_INDEXER_DECODE_OPT=%s on: MSA indexer decode tiles run "
            "issue=%s slots=%d quad=%s noclamp=%s full=%s tail=%d counts=%s tm=%d "
            "defer=%s lanes=%s ds=%s spread=%s pages=%d (by query rows %s) even=%s "
            "oneclass=%s tilepicks=%s vout=%s half=%s flat=%d flatmin=%d flat4max=%d "
            "flat16min=%d.",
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
            dict(opt.pages_at),
            opt.even_counts,
            opt.one_class,
            opt.tile_picks,
            opt.vmem_out,
            opt.half,
            opt.flat,
            opt.flat_min_rows,
            opt.flat4_max_rows,
            opt.flat16_min_rows,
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

# TPU_MINIMAX_M3_INDEXER_DECODE_TIGHT (read from os.environ when traced; empty
# = off, the served graph unchanged): "+"- or ","-separated items
#   defer<MiB>  `DecodeOpt.defer` keeps decode outputs of up to this many MiB
#               resident (instead of `_DEFER_MAX_OUT_BYTES`); the VMEM limit
#               grows with the output (two outputs + ring + 16 MiB). A max is
#               order-free: the same scores.
#   rows<N>     caller guarantee: on a step of at most max_num_seqs * N rows
#               (`is_prefill_step(T, S, N)` false) every request has at most N
#               query rows (MTP decode: N = 1 + K). The small class then needs
#               at most ceil((N + 7) / tile) tiles per request (8-row tiles,
#               N = 8: 2 S tiles, 512 rows at S = 32, instead of T / 8 + 60:
#               the T192+ buckets' 10.5-11.5 MiB outputs that drop `defer`),
#               and has no large request (N <= block_q): no conditional and no
#               large-class call (its 120 MiB temp at T > 128). The same scores
#               while the guarantee holds; a step that breaks it is wrong.
DECODE_TIGHT_ENV = "TPU_MINIMAX_M3_INDEXER_DECODE_TIGHT"


class DecodeTight(NamedTuple):
    defer_bytes: int = _DEFER_MAX_OUT_BYTES
    rows: int = 0


def decode_tight() -> DecodeTight:
    """Parse `TPU_MINIMAX_M3_INDEXER_DECODE_TIGHT` (os.environ, at trace time)."""
    spec = os.environ.get(DECODE_TIGHT_ENV, "")
    out = DecodeTight()
    for item in filter(None, (x.strip() for x in spec.replace("+", ",").split(","))):
        if item.startswith("defer") and item[5:].isdigit() and int(item[5:]) > 0:
            out = out._replace(defer_bytes=int(item[5:]) << 20)
        elif item.startswith("rows") and item[4:].isdigit() and int(item[4:]) > 0:
            out = out._replace(rows=int(item[4:]))
        else:
            raise ValueError(f"{DECODE_TIGHT_ENV}: unknown item {item!r} in {spec!r}")
    return out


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
    ``2 D``, the MXU depth at D = 128. `page_keys(j)` is page ``j``'s bf16
    ``[S, D]`` keys (or fp8 keys with an fp8 `q_pair`). `scale_cols`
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


def _split_query(q: jax.Array) -> jax.Array:
    """f32 ``[Bq, D]`` rows (scaled by `_scaled_rows`) -> fp8 ``[Bq, 2 D]``:
    ``[hi, lo]``, ``hi + lo`` holding ~8 significant bits of each value."""
    hi = q.astype(jnp.float8_e4m3fn)
    lo = (q - hi.astype(jnp.float32)).astype(jnp.float8_e4m3fn)
    return jnp.concatenate([hi, lo], axis=1)


def _scaled_rows(q: jax.Array) -> tuple[jax.Array, jax.Array]:
    """f32 ``[R, D]`` -> (each row scaled so its largest |q| is `_FP8_Q_MAX`,
    the ``[R]`` positive factors that undo it)."""
    amax = jnp.max(jnp.abs(q), axis=1)
    amax = jnp.where(amax > 0, amax, 1.0)
    return q * (_FP8_Q_MAX / amax)[:, None], amax * (1.0 / _FP8_Q_MAX)


def _chunk_maxima_hl(q_split, page_keys, num_pages, scale_cols) -> jax.Array:
    """`_chunk_maxima_unpaired` for a `_split_query` tile and exact fp8 keys:
    one page per MXU row, ``[k_j | k_j] @ [hi | lo]^T``, so the 2 D contraction
    fills the MXU depth that a D-deep bf16 dot leaves empty, at the fp8 rate:
    half the matmul pushes per page. The key scales (`scale_cols`
    ``[S, num_pages]`` f32) multiply the scores after the dot, before each
    page's max."""
    keys = [page_keys(j) for j in range(num_pages)]
    page_size = keys[0].shape[0]
    s = jax.lax.dot_general(
        jnp.concatenate([jnp.concatenate([k, k], axis=1) for k in keys], axis=0),
        q_split,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # [num_pages * S, Bq]
    scales = scale_cols.T.reshape(num_pages, page_size, 1)
    return jnp.max(s.reshape(num_pages, page_size, s.shape[1]) * scales, axis=1)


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
) -> jax.Array:
    """``[Bq, chunk]`` block maxima of the pages ``buf[first : first + chunk]``
    with the scores computed transposed, ``[2 Bq, tokens]``: the MXU result
    is ``2 Bq`` rows rather than ``chunk * S / 2``. A folded 4-bit page's
    per-token scales are a lane vector (the page's last word row), applied by
    a sublane broadcast. `issue(j)` runs among the keys of page pair ``j``.
    """
    rows = buf.shape[1]
    half = chunk // 2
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
    seq_pages_ref,  # [max_num_seqs] pages of each request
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
    step=None,
    num_steps=None,
    mode="grid",
    issue_chunks=_DMA_ISSUE_CHUNKS,
    q_heads=0,
    super_n=0,
    num_seqs=0,
    bsl_probes=(),
    picks=None,
    tile_pages_at=0,
    split_q=False,
    loop_prologue=False,
    half_issue=False,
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

    `step` / `num_steps` (traced scalars) replace the grid position for a
    caller that loops over the work items itself (`mkb.indexer_loop`);
    `mode` then runs one part of a grid step: ``"prologue"`` the step-0 block
    alone, ``"step"`` a step without it and without the last step's flush,
    ``"flush"`` that flush alone. ``"grid"`` (default) is the whole step.

    `split_q` (PrefillOpt fp8hl, BslOpt super-tiles, folded pages): the query
    rows arrive scaled (`_scaled_rows`) and score as fp8 hi + lo
    (`_chunk_maxima_hl`); the maxima stay in those rows' scale.

    `loop_prologue`: the step-0 block issues the first groups' copies in a
    loop up to each group's live pages (the same copies on the same queues)
    instead of `pages_per_step` unrolled predicated ones.
    """
    slots, pages_per_step, rows, head_dim = buf.shape
    ahead = slots - 1
    # q_heads: q_ref is one request's tokens x (head, dim), scored as the
    # head-major folded rows, and o_ref the [heads, tokens, pages] block.
    block_q = q_ref.shape[0] * max(q_heads, 1)

    def q_load():
        q = q_ref[...]
        if not q_heads:
            return q
        d = q.shape[1] // q_heads
        return jnp.concatenate(
            [q[:, h * d : (h + 1) * d] for h in range(q_heads)], axis=0
        )

    folded = msa_fp4.scales_in_page(rows, cache_ref.dtype)
    page_size = _page_tokens(rows, cache_ref.dtype)
    chunk = _v3_chunk(pages_per_step, block_q, page_size, max_chunk)
    num_keys = page_table_lib.num_keys(block_tables_ref)
    # With `super_n`, seq_pages_ref is [num_seqs] pages of each request, then
    # each super-tile's tile0 << 8 | live tiles (BslOpt).
    pages_per_seq = num_keys // (num_seqs or seq_pages_ref.shape[0])
    if step is None:
        step, num_steps = pl.program_id(0), pl.num_programs(0)
    if super_n:
        # q_ref holds super_n tiles' rows: score one block_q tile at a time.
        block_q = q_ref.shape[0] // super_n
    nowait = "probe_nowait" in bsl_probes
    # The pages as 32-bit words: a dense VMEM layout, so each key vreg is one
    # load (a packed [S / p, p, D] page tiles VMEM in (p, D) tiles).
    words = cache_ref.bitcast(jnp.uint32).reshape(cache_ref.shape[0], rows, head_dim)

    def group(w):
        """(first block-table entry, live pages) of work item `w`."""
        entry = work_ref[w]
        seq = tile_seq_ref[entry >> _TILE_SHIFT] & _SEQ_MASK
        first = (entry & _GROUP_MASK) * pages_per_step
        pages = seq_pages_ref[seq]
        if tile_pages_at:
            # TPU_MINIMAX_M3_INDEXER_CAUSAL_CLAMP: the work item's tile (or
            # super-tile) bound, at most its request's pages.
            pages = seq_pages_ref[tile_pages_at + (entry >> _TILE_SHIFT)]
        return seq * pages_per_seq + first, jnp.maximum(pages - first, 1)

    # A group's pages in one half of a packed table: one half test per group.
    run_safe = page_table_lib.run_safe(block_tables_ref, pages_per_seq, pages_per_step)

    def page(base, g, run=None):
        if run_safe:
            if run is None:
                run = page_table_lib.run_start(block_tables_ref, base)
            return page_table_lib.load_run(block_tables_ref, run, g)
        return page_table_lib.load(block_tables_ref, base + g)

    def copy(base, g, slot, run=None):
        if pages_per_seq % pages_per_step and not noclamp:
            # Keep the last group's block-table reads in its request's row.
            first = base % pages_per_seq
            col = jnp.minimum(first + g, pages_per_seq - 1) - first
            index = page_table_lib.load(block_tables_ref, base + col)
        else:
            index = page(base, g, run)
        return pltpu.make_async_copy(
            words.at[index],
            buf.at[slot, g],
            sems.at[slot],
        )

    def wait_pages(live, slot):
        """Wait for the slot's `live` page copies: the slot's semaphore counts
        their bytes, so one wait per set bit of `live` waits for them all
        (a wait per page cost two serial bundles each)."""
        if nowait:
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

    def start(base, live, pages, slot, full=False):
        """Start the copies of a group's `pages` that are below its `live`
        pages, alternate pages on the second DMA queue (priority 1). With
        `full` (static) every page is live: no predicates."""
        if nowait:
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

    def ahead_group(k):
        """(first entry, live pages) of work item `k`; none past the grid."""
        k_base, k_live = group(jnp.minimum(k, num_steps - 1))
        return k_base, jnp.where(k < num_steps, k_live, 0)

    def start_looped(base, live, slot, unroll=8):
        """`start` of all of a group's live pages, `unroll` a loop step (their
        address chains overlap; alternate pages on each DMA queue, as `start`)."""
        run = page_table_lib.run_start(block_tables_ref, base) if run_safe else None

        def pages(i, carry):
            for j in range(unroll):
                g = unroll * i + j
                pl.when(g < live)(
                    functools.partial(copy(base, g, slot, run).start, priority=j % 2)
                )
            return carry

        n = jnp.minimum(live, pages_per_step)
        jax.lax.fori_loop(0, (n + unroll - 1) // unroll, pages, 0)

    def first_step():
        for k in range(ahead):
            k_base, k_live = ahead_group(k)
            if loop_prologue and not nowait:
                start_looped(k_base, k_live, k)
            elif not half_issue:
                start(k_base, k_live, range(pages_per_step), k)
            else:
                # Nothing past the grid, and a half group's copies when that
                # holds its live pages (this issue is not under any matmuls).
                half = pages_per_step // 2
                for lo, hi in ((0, half), (half, pages_per_step)):
                    pl.when(k_live > lo)(
                        functools.partial(start, k_base, k_live, range(lo, hi), k)
                    )
        if defer:
            entry0 = work_ref[0]
            defer_refs[0][...] = jnp.zeros(defer_refs[0].shape, jnp.float32)
            defer_refs[1][0] = (entry0 >> _TILE_SHIFT) * block_q
            defer_refs[1][1] = (entry0 & _GROUP_MASK) * pages_per_step
            defer_refs[1][2] = 0

    if mode == "prologue":
        first_step()
        return
    if mode == "grid":
        pl.when(step == 0)(first_step)

    _isc = _IdxScopes()
    _isc.enter("mk_s06p_pre")
    base, live = group(step)
    next_base, next_live = ahead_group(step + ahead)
    if defer:
        # o_ref holds the whole [tiles * Bq, pages] output.
        pend_ref, pend_pos = defer_refs
        entry = work_ref[step]
        row0 = pl.multiple_of((entry >> _TILE_SHIFT) * block_q, _ROW_ALIGN)
        col0 = pl.multiple_of((entry & _GROUP_MASK) * pages_per_step, pages_per_step)
    _isc.enter("mk_s06q_q")
    if quad:
        q = q_load().astype(jnp.float32)
        amax = jnp.max(jnp.abs(q), axis=1, keepdims=True)  # [Bq, 1]
        amax = jnp.where(amax > 0, amax, 1.0)
        q_pair = _block_diag_query(
            (q * (_FP8_Q_MAX / amax)).astype(jnp.float8_e4m3fn), 4
        )
        row_scale = amax * (1.0 / _FP8_Q_MAX)  # [Bq, 1]
    elif fp8_q:
        q = q_load().astype(jnp.float32)
        amax = jnp.max(jnp.abs(q), axis=1, keepdims=True)  # [Bq, 1]
        amax = jnp.where(amax > 0, amax, 1.0)
        q_pair = _paired_query((q * (_FP8_Q_MAX / amax)).astype(jnp.float8_e4m3fn))
        row_scale = amax * (1.0 / _FP8_Q_MAX)  # [Bq, 1]
    elif unpaired:
        q_pair = q_load().astype(jnp.bfloat16)  # [Bq, D]
        row_scale = None
    else:
        q_pair = _paired_query(q_load().astype(jnp.bfloat16))
        row_scale = None
    _isc.close()
    num_chunks = pages_per_step // chunk
    # The ahead group's descriptors, spread over the first `issue_chunks`
    # chunks' page pairs (in one chunk they crowd its scalar slots; with
    # per-slot 128-page bodies, all chunks issued late, benches j-9956cd34 /
    # j-2e0b290e; `DecodeOpt.spread` issues over all of them).
    issue_chunks = min(issue_chunks, num_chunks)
    per_pair = -(-pages_per_step // (issue_chunks * (chunk // 2)))

    def score_chunk(
        slot,
        first,
        share,
        next_full=False,
        size=None,
        pair_off=0,
        deferred=False,
        acc=None,
        q_sub=None,
        out_at=None,
        issue_when=None,
    ):
        """Score pages ``[first, first + size)`` (default a chunk), issuing
        the ahead group's descriptors `share` among the first page pairs of
        the chunk (`start`); `pair_off` is the first page pair's index in
        the chunk when a chunk runs as several smaller dots."""
        size = chunk if size is None else size

        def issue(j):
            j += pair_off
            if j < chunk // 2:
                go = functools.partial(
                    start,
                    next_base,
                    next_live,
                    share[j * per_pair : (j + 1) * per_pair],
                    (slot + ahead) % slots,
                    next_full,
                )
                if issue_when is None:
                    go()
                else:
                    pl.when(issue_when)(go)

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

        if folded:
            # Each page's slot scales as a column of one transpose for the
            # chunk; stale VMEM past the request's end and unwritten slots
            # get scale 0.
            scale_rows = jnp.concatenate(
                [
                    pltpu.bitcast(buf[slot, first + j, rows - 1 :], jnp.float32)
                    for j in range(chunk)
                ],
                axis=0,
            )  # [chunk, S]
            page = first + jax.lax.broadcasted_iota(jnp.int32, scale_rows.shape, 0)
            scale_cols = jnp.where(
                jnp.isfinite(scale_rows) & (page < live), scale_rows, 0.0
            ).T  # [S, chunk]
            if not fp8_q and not token_scores and not split_q:
                scale_cols = scale_cols.astype(jnp.bfloat16)

        def page_keys(j):
            issue(j)
            if folded:
                k = pltpu.bitcast(buf[slot, first + j, : rows - 1], jnp.int4)
                if fp8_q or token_scores == 8 or split_q:
                    # exact (|k| <= 8); scaled after the dot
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

        if split_q:
            m = _chunk_maxima_hl(q_sub, page_keys, chunk, scale_cols)
        else:
            m = (_chunk_maxima_unpaired if unpaired else _chunk_maxima)(
                q_pair if q_sub is None else q_sub,
                page_keys,
                chunk,
                scale_cols if folded and (fp8_q or token_scores) else None,
            )
        if row_scale is not None:
            m = m * row_scale.T
        if out_at is not None:
            obuf_ref = defer_refs[0]
            obuf_ref[out_at[0], out_at[1], pl.ds(first, chunk), :] = m
        elif transposed:
            o_ref[:, pl.ds(first, chunk)] = m.T
        else:
            o_ref[pl.ds(first, chunk), :] = m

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

    if mode == "flush":
        if defer:
            flush_pending()
        return
    share = per_pair * (chunk // 2)
    if super_n:
        obuf, osem, ocnt = defer_refs
        sinfo = seq_pages_ref[num_seqs + (work_ref[step] >> _TILE_SHIFT)]
        n_sub, tile0 = sinfo & 0xFF, sinfo >> 8
        orow = pl.multiple_of((work_ref[step] & _GROUP_MASK) * pages_per_step, 8)
        oslot = step % 2
        noout = "probe_noout" in bsl_probes

        def out_copy(s, r, col):
            return pltpu.make_async_copy(
                obuf.at[s, r],
                o_ref.at[pl.ds(orow, pages_per_step), pl.ds(col, block_q)],
                osem.at[s],
            )

        def out_wait(s):
            # The slot's copies from two steps back (one block's bytes each).
            if noout:
                return
            for i in range(super_n):
                pl.when(i < ocnt[s])(out_copy(s, 0, 0).wait)

        @pl.when(step == 0)
        def _():
            ocnt[0] = 0
            ocnt[1] = 0

    if picks is not None:
        insert_tile, picks_tail = _fused_picks_steps(
            picks,
            work_ref=work_ref,
            obuf=obuf,
            step=step,
            num_steps=num_steps,
            oslot=oslot,
            orow=orow,
            n_sub=n_sub,
            tile0=tile0,
            super_n=super_n,
            block_q=block_q,
            pages_per_step=pages_per_step,
        )

    def super_body(slot, scored, next_full):
        """BslOpt super-tiles: the group's pages, fetched once, scored against
        each of the step's `n_sub` tiles in turn (the same dots as one tile per
        step), each tile's [pages_per_step, block_q] maxima copied to its own
        output columns."""
        out_wait(oslot)

        def sub_tile(r, carry):
            @pl.when(r < n_sub)
            def _():
                if picks is not None:
                    # The previous sub-tile's scores into its slot lists
                    # (this step's previous tile, or at r = 0 the previous
                    # group's last one): independent of this tile's dots, so
                    # the VALU work fills their idle slots. Ahead of the dots
                    # in program order (they rewrite obuf).
                    first_group = (work_ref[step] & _GROUP_MASK) == 0
                    insert_tile(
                        jnp.where(r > 0, oslot, 1 - oslot),
                        jnp.where(r > 0, r - 1, n_sub - 1),
                        jnp.where(r > 0, orow, orow - pages_per_step),
                        (r > 0) | jnp.logical_not(first_group),
                    )
                row = pl.multiple_of(r * block_q, _ROW_ALIGN)
                q_r = q_ref[pl.ds(row, block_q), :]
                q_r = _split_query(q_r) if split_q else q_r.astype(jnp.bfloat16)
                for c in range(num_chunks):
                    pages = range(
                        min(c * share, pages_per_step),
                        min((c + 1) * share, pages_per_step),
                    )
                    if c < scored:
                        score_chunk(
                            slot, c * chunk, pages, next_full,
                            q_sub=q_r, out_at=(oslot, r), issue_when=r == 0,
                        )  # fmt: skip
                    else:
                        pl.when(r == 0)(
                            functools.partial(
                                start, next_base, next_live, pages,
                                (slot + ahead) % slots, next_full,
                            )
                        )  # fmt: skip
                if not noout:
                    out_copy(oslot, r, (tile0 + r) * block_q).start()

            return carry

        jax.lax.fori_loop(0, super_n, sub_tile, 0)
        ocnt[oslot] = n_sub

        @pl.when(step == num_steps - 1)
        def _():
            out_wait(0)
            out_wait(1)

    tail_split = (
        0 < tail < chunk
        and chunk % tail == 0
        and not quad
        and not token_scores
        and _scores_transposed(block_q, rows, cache_ref.dtype)
    )

    def body(slot, scored, next_full=False, issued=pages_per_step):
        """Score the group's first `scored` chunks; the rest are past the
        request's last page (their scores are never read) and only issue
        their share of the ahead group's descriptors (of its first `issued`
        pages)."""
        _isc.enter("mk_s06w_wait")
        wait_pages(live, slot)
        _isc.close()
        if super_n:
            super_body(slot, scored, next_full)
            return
        done = []
        acc = jnp.zeros((block_q, pages_per_step), jnp.float32) if lane_maxima else None
        if defer:
            # The previous step's last chunk (a dummy at step 0: chunk 0's
            # own maxima overwrite it below).
            _isc.enter("mk_s06f_flush")
            flush_pending()
        _isc.enter("mk_s06c_chunks")
        for c in range(num_chunks):
            pages = range(min(c * share, issued), min((c + 1) * share, issued))
            if defer and c == scored - 1 and c > 0:
                score_chunk(slot, c * chunk, pages, next_full, deferred=True)
            elif c < scored - 1 or (c == scored - 1 and not tail_split):
                m = score_chunk(slot, c * chunk, pages, next_full, acc=acc)
                if lane_maxima:
                    acc = m
                elif defer:
                    done.append(m)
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
                start(next_base, next_live, pages, (slot + ahead) % slots, next_full)
        _isc.enter("mk_s06o_out")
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
            blk = jnp.concatenate(
                done
                + [jnp.zeros((block_q, pages_per_step - len(done) * chunk), jnp.float32)],
                axis=1,
            ) if len(done) * chunk < pages_per_step else jnp.concatenate(done, axis=1)
            o_ref[pl.ds(row0, block_q), pl.ds(col0, pages_per_step)] = blk

    _body = body

    def body(*a, **k):  # closes the body's last scope
        _body(*a, **k)
        _isc.close()

    # One straight-line body per slot and count of scored chunks, so that a
    # chunk's matmuls overlap the previous chunk's maxima.
    counts = sorted({num_chunks} | {2**k for k in range(1, 8) if 2**k < num_chunks})
    if every_count:
        counts = list(range(1, num_chunks + 1))
    elif even_counts:
        counts = sorted({num_chunks} | set(range(2, num_chunks, 2)))
    live_chunks = jnp.minimum(-(-live // chunk), num_chunks)
    next_is_full = next_live >= pages_per_step
    if dyn_slot:
        # One body for all ring slots (the slot a traced index): per-slot
        # bodies x counts (x full) grow the kernel's code past the
        # instruction overlays the grid steps can keep resident.
        slot = step % slots
        next_half = next_live <= pages_per_step // 2
        for i, n in enumerate(counts):
            lo = counts[i - 1] if i else 0
            cond = (live_chunks > lo) & (live_chunks <= n)
            # Only bodies that score up to half a group: the copies' scalar
            # work bounds them, the MXU the longer ones.
            if half_issue and not full_bodies and n * chunk <= pages_per_step // 2:
                half = functools.partial(body, slot, n, issued=pages_per_step // 2)
                pl.when(cond & next_half)(half)
                pl.when(cond & jnp.logical_not(next_half))(
                    functools.partial(body, slot, n)
                )
                continue
            if not full_bodies:
                pl.when(cond)(functools.partial(body, slot, n))
                continue
            pl.when(cond & next_is_full)(functools.partial(body, slot, n, True))
            pl.when(cond & jnp.logical_not(next_is_full))(
                functools.partial(body, slot, n)
            )
        if defer and mode == "grid":
            pl.when(step == num_steps - 1)(flush_pending)
        if picks is not None:
            picks_tail()
        return
    for slot in range(slots):
        for i, n in enumerate(counts):
            lo = counts[i - 1] if i else 0
            cond = (step % slots == slot) & (live_chunks > lo) & (live_chunks <= n)
            if not full_bodies:
                pl.when(cond)(functools.partial(body, slot, n))
                continue
            pl.when(cond & next_is_full)(functools.partial(body, slot, n, True))
            pl.when(cond & jnp.logical_not(next_is_full))(
                functools.partial(body, slot, n)
            )
    if defer and mode == "grid":
        pl.when(step == num_steps - 1)(flush_pending)
    if picks is not None:
        picks_tail()


class FusedPicks(NamedTuple):
    """TPU_MINIMAX_M3_INDEXER_FUSED_PICKS: what `_class_scores` needs to run
    `msa_dcp.prefill_slot_candidates`' first pass in the large class's super-
    tile kernel. `pos_fn(tile_seq, tile_row0)` gives each class column's
    query position ``[max_tiles * block_q]`` (as `msa_dcp._class_candidates`
    does); the rest are `prefill_slot_candidates`' arguments."""

    pos_fn: Callable
    rank: jax.Array
    block_size: int
    topk: int
    init_blocks: int
    local_blocks: int
    dcp: int
    depth: int


class _PickRefs(NamedTuple):
    """`_kernel_v3`'s refs for `FusedPicks` (static options alongside)."""

    pos_ref: object  # [1, super_n * Bq] s32 positions of the super-tile's rows
    rank_ref: object  # SMEM [1]
    ps_ref: object  # HBM [topk, tiles * Bq] f32 picked scores
    pb_ref: object  # HBM [2 * topk, tiles * Bq] s32 picked blocks; row topk: done
    lv: object  # [super_n, depth, 32, Bq] f32 slot lists, scores
    lc: object  # [super_n, depth, 32, Bq] s32 slot lists, columns
    qs: object  # [super_n, topk, Bq] f32 picks staged for the copy out
    qb: object  # [super_n, 2 * topk, Bq] s32
    psem: object  # DMA [2]
    pcnt: object  # SMEM [1] pick copies in flight per semaphore
    block_size: int
    topk: int
    init_blocks: int
    local_blocks: int
    dcp: int
    depth: int


def _fused_picks_steps(
    pk, *, work_ref, obuf, step, num_steps, oslot, orow, n_sub, tile0, super_n,
    block_q, pages_per_step,
):  # fmt: skip
    """`_kernel_v3`'s FusedPicks pieces: ``insert_tile(s, t, col0, valid)``
    (sub-tile `t`'s ``obuf[s, t]`` scores of columns ``col0 + [0,
    pages_per_step)``, masked as `_prefill_slot_kernel.first_pass` masks
    them, into its slot lists; a no-op unless `valid`) and `picks_tail` (at
    a super-tile's last page group: the last sub-tile's insert, then
    `_prefill_slot_kernel.emit`'s first pass per 128-row block, copied out
    with a done flag per row; the lists reset for the next super-tile).

    Each column slot (column mod 32) gets its columns in increasing order,
    as in `_prefill_slot_kernel` (groups in page order, a group's two
    32-page halves in order), so the lists and picks are the same bits."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

    nslots, lanes = msa_dcp._SLOTS, msa_dcp._SLOT_ROWS
    depth, topk = pk.depth, pk.topk
    lane_blocks = block_q // lanes
    halves = pages_per_step // nslots
    neg = msa_dcp._NEG_INF
    no_col = msa_dcp._NO_COLUMN
    rank = pk.rank_ref[0]
    sub = 8  # slots per vreg
    iota = jax.lax.broadcasted_iota(jnp.int32, (sub, lanes), 0)
    mask = functools.partial(
        msa_dcp.slot_mask,
        dcp=pk.dcp,
        init_blocks=pk.init_blocks,
        local_blocks=pk.local_blocks,
    )

    def insert_tile(s, t, col0, valid):
        # One vreg of 8 slots x 128 rows at a time: the lists' 2 x depth
        # vregs stay in registers across the group's halves.
        for lb in range(lane_blocks):
            ln = pl.ds(lb * lanes, lanes)
            at = pl.multiple_of(t * block_q + lb * lanes, lanes)
            nv = pk.pos_ref[:, pl.ds(at, lanes)] // pk.block_size + 1
            for sb in range(nslots // sub):
                rows = pl.ds(sb * sub, sub)
                lists = (
                    tuple(pk.lv[t, lv, rows, ln] for lv in range(depth)),
                    tuple(pk.lc[t, lv, rows, ln] for lv in range(depth)),
                )
                for h in range(halves):
                    p0 = h * nslots + sb * sub
                    x = obuf[s, t, pl.ds(p0, sub), ln]
                    col = iota + (col0 + p0)
                    x = jnp.where(valid, mask(x, col, nv, rank), neg)
                    lists = msa_dcp.slot_insert(lists, x, col)
                for lv in range(depth):
                    pk.lv[t, lv, rows, ln] = lists[0][lv]
                    pk.lc[t, lv, rows, ln] = lists[1][lv]

    def reset(t, ln):
        for lv in range(depth):
            pk.lv[t, lv, :, ln] = jnp.full((nslots, lanes), neg, jnp.float32)
            pk.lc[t, lv, :, ln] = jnp.full((nslots, lanes), no_col, jnp.int32)

    @pl.when(step == 0)
    def _():
        pk.pcnt[0] = 0
        for t in range(super_n):
            for lb in range(lane_blocks):
                reset(t, pl.ds(lb * lanes, lanes))

    def pick_copy(t, which):
        src = (pk.qs, pk.qb)[which]
        dst = (pk.ps_ref, pk.pb_ref)[which]
        return pltpu.make_async_copy(
            src.at[t],
            dst.at[pl.ds(0, dst.shape[0]), pl.ds((tile0 + t) * block_q, block_q)],
            pk.psem.at[which],
        )

    def wait_picks():
        for t in range(super_n):
            for which in range(2):
                pl.when(t < pk.pcnt[0])(pick_copy(0, which).wait)

    out_row = jax.lax.broadcasted_iota(jnp.int32, (topk, lanes), 0)
    pick = functools.partial(
        msa_dcp.slot_pick, topk=topk, dcp=pk.dcp, rank=rank, out_row=out_row
    )
    # Two 128-row blocks' dependent pick chains interleaved, as
    # `_prefill_slot_kernel` (pair 2).
    ilp = 2 if lane_blocks % 2 == 0 else 1
    per_tile = lane_blocks // ilp

    def emit(i, carry):
        t = i // per_tile
        blocks = []
        for h in range(ilp):
            lb = (i % per_tile) * ilp + h
            blocks.append(pl.ds(pl.multiple_of(lb * lanes, lanes), lanes))
        carries = []
        for ln in blocks:
            vals = tuple(pk.lv[t, lv, :, ln] for lv in range(depth))
            cols = tuple(pk.lc[t, lv, :, ln] for lv in range(depth))
            done = jnp.zeros((1, lanes), jnp.int32) > 0
            carries.append(
                (
                    vals,
                    cols,
                    vals[depth - 1] > neg,
                    jnp.zeros((nslots, lanes), jnp.int32),
                    jnp.full((topk, lanes), neg, jnp.float32),
                    jnp.full((topk, lanes), -1, jnp.int32),
                    jnp.zeros((1, lanes), jnp.int32),
                    ~done,
                    done,
                    jnp.full((1, lanes), neg, jnp.float32),
                    jnp.zeros((1, lanes), jnp.int32),
                )
            )
        for _ in range(topk):
            carries = [pick(c) for c in carries]
        for c, ln in zip(carries, blocks):
            out_s, out_b, done = c[4], c[5], c[8]
            pk.qs[t, :, ln] = out_s
            pk.qb[t, :topk, ln] = out_b
            pk.qb[t, topk : topk + 1, ln] = done.astype(jnp.int32)
            reset(t, ln)
        return carry

    entry = work_ref[step]
    nxt = work_ref[jnp.minimum(step + 1, num_steps - 1)]
    last_group = (step == num_steps - 1) | (
        (nxt >> _TILE_SHIFT) != (entry >> _TILE_SHIFT)
    )

    def picks_tail():
        @pl.when(last_group & (n_sub > 0))
        def _():
            insert_tile(oslot, n_sub - 1, orow, True)
            wait_picks()  # the previous super-tile's copies out of qs / qb
            jax.lax.fori_loop(0, n_sub * per_tile, emit, 0)
            for t in range(super_n):

                @pl.when(t < n_sub)
                def _():
                    pick_copy(t, 0).start()
                    pick_copy(t, 1).start()

            pk.pcnt[0] = n_sub

        pl.when(step == num_steps - 1)(wait_picks)

    return insert_tile, picks_tail


def _kernel_v3_picks(
    work_ref, tile_seq_ref, block_tables_ref, seq_pages_ref,
    q_ref, cache_ref, pos_ref, rank_ref,
    o_ref, ps_ref, pb_ref,
    buf, sems, obuf, osem, ocnt, lv, lc, qs, qb, psem, pcnt,
    *, pick_opts, **options,
):  # fmt: skip
    """`_kernel_v3` (BslOpt super-tiles) with `FusedPicks`: also the class
    scores' first slot-list pass and its picks (`_fused_picks_steps`)."""
    refs = _PickRefs(
        pos_ref, rank_ref, ps_ref, pb_ref, lv, lc, qs, qb, psem, pcnt, **pick_opts
    )
    _kernel_v3(
        work_ref, tile_seq_ref, block_tables_ref, seq_pages_ref, q_ref, cache_ref,
        o_ref, buf, sems, obuf, osem, ocnt, picks=refs, **options,
    )  # fmt: skip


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
    step=None,
    num_steps=None,
    mode="grid",
    **kwargs,
):
    """`_kernel_v3` with only the block-table runs its work items read
    copied into SMEM, at their own offsets, instead of the whole table as a
    scalar prefetch (512 KiB at 32 requests x 1M tokens, ~7 us per call
    before the first page copy). A work item's run is the aligned
    `_TABLE_RUN_WORDS` words holding its group's entries (`table_runs_fit`).
    Step 0 starts every work item's run and waits for the ones its own copies
    read; step 1 waits for the rest. `step` / `num_steps` / `mode`: as
    `_kernel_v3`'s (a caller's own loop over the work items)."""
    slots, pages_per_step = buf.shape[:2]
    if step is None:
        step, num_steps = pl.program_id(0), pl.num_programs(0)
    pages_per_seq = page_table_lib.num_keys(table_ref) // seq_pages_ref.shape[0]
    run = -(-pages_per_step // _TABLE_RUN_WORDS) * _TABLE_RUN_WORDS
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

    def first_step():
        def start(w, carry):
            copy(w, table_sems.at[jnp.where(w < first, 0, 1)]).start()
            return carry

        jax.lax.fori_loop(0, num_steps, start, 0)
        wait(first, table_sems.at[0])

    def second_step():
        wait(num_steps - first, table_sems.at[1])

    if mode == "prologue_a":  # split prologue (gridless MKB loop), part A: only start every table-run copy
        jax.lax.fori_loop(0, num_steps, lambda w, c: (copy(w, table_sems.at[jnp.where(w < first, 0, 1)]).start(), c)[1],
                          0)
        return
    if mode == "prologue_b":  # part B: wait the first runs, then the v3 prologue (the first page groups' copies)
        wait(first, table_sems.at[0])
        mode = "prologue"
    elif mode == "prologue":
        first_step()
    elif mode == "grid":
        pl.when(step == 0)(first_step)
    if mode in ("grid", "step"):
        pl.when(step == 1)(second_step)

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
        **(dict(step=step, num_steps=num_steps, mode=mode) if mode != "grid" else {}),
        **kwargs,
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
    counts_ref,  # [2] work items, chunks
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
    table_sems,  # DMA [2]: the first steps' items' runs, the rest
    walk_ref,  # SMEM [4]: (item, chunk) of the next scored chunk, of the next copied
    *,
    block_q,
    group,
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
    `_kernel_v3`'s, bit for bit."""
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
                jnp.minimum(pos * _FLAT_CHUNK + g, num_pages - 1),
            )
            return pltpu.make_async_copy(
                words.at[page],
                buf.at[dst_slot, pos * _FLAT_CHUNK + g],
                sems.at[dst_slot],
            )

        return copy

    def run_copy(w, sem=0):
        _, key, _, _ = item(w)
        n = _TABLE_RUN_WORDS
        word = pl.multiple_of(page_table_lib.run_start(table_ref, key)[0] // n * n, n)
        return pltpu.make_async_copy(
            table_hbm.at[pl.ds(word, run_words)],
            table_ref.at[pl.ds(word, run_words)],
            table_sems.at[sem],
        )

    def wait(pages, sem):
        pltpu.make_async_copy(
            words.at[pl.ds(0, pages)], buf.at[slot, pl.ds(0, pages)], sems.at[sem]
        ).wait()

    @pl.when(step == 0)
    def _():
        # The first `R - 1` steps' chunks end at (nw, nk) (the walk reads no
        # table): their items' runs land first, the rest under their copies.
        zero = jnp.int32(0)
        nw, nk = jax.lax.fori_loop(
            0, ahead * cps, lambda c, wk: advance(*wk, c), (zero, zero)
        )
        # At least item 0's run: an empty class's one step still copies
        # item 0's pages (`work` is padded), so its table entries must land.
        num_items = jnp.maximum(counts_ref[0], 1)
        first_items = jnp.minimum(nw + 1, num_items)

        def start_run(w, carry):
            run_copy(w, jnp.where(w < first_items, 0, 1)).start()
            return carry

        def wait_run(sem):
            def body(_, carry):
                run_copy(0, sem).wait()
                return carry

            return body

        jax.lax.fori_loop(0, num_items, start_run, 0)
        jax.lax.fori_loop(0, first_items, wait_run(0), 0)

        def first_chunk(c, carry):
            """Chunk `c` (= (`w`, `k`)) of the first `R - 1` steps: its copies."""
            w, k = carry
            s, pos = c // cps, c % cps

            @pl.when(s < num_steps)
            def _():
                copy = chunk_copy(w, k, s, pos)
                for g in range(_FLAT_CHUNK):
                    copy(g).start(priority=g % 2)

            return advance(w, k, c)

        jax.lax.fori_loop(0, ahead * cps, first_chunk, (zero, zero))
        jax.lax.fori_loop(0, num_items - first_items, wait_run(1), 0)
        walk_ref[0] = 0
        walk_ref[1] = 0
        walk_ref[2] = nw
        walk_ref[3] = nk

    next_slot = (step + ahead) % slots
    issue_on = step + ahead < num_steps

    def run():
        """The step's chunks, after all of its pages (a wait between chunks
        drains the MXU)."""
        wait(step_pages, slot)
        w, k = walk_ref[0], walk_ref[1]
        nw, nk = walk_ref[2], walk_ref[3]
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


def _tiles(cu_q_lens: jax.Array, seq_in_class: jax.Array, block_q: int, max_tiles: int):
    """Query tiles of one tile class.

    A request's tiles start at its first token rounded down to a multiple of
    `_ROW_ALIGN` (the kernel reads query rows at aligned element offsets), so
    a tile may begin with up to `_ROW_ALIGN - 1` rows of the previous request
    and end with rows of the next; those rows' scores are never read.
    """
    max_num_seqs = cu_q_lens.shape[0] - 1
    start = (cu_q_lens[:-1] // _ROW_ALIGN) * _ROW_ALIGN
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
    # FusedPicks: (picked scores [topk, tiles * Bq] f32, picked blocks
    # [2 * topk, tiles * Bq] s32, row topk 1 where the row was done in the
    # first pass), for `msa_dcp.prefill_fused_fallback`; None if not fused.
    picks: tuple | None = None
    # PrefillOpt fp8hl: [T] positive factor of each query row's scores (the
    # scores are of rows scaled by `_scaled_rows`); None if unscaled.
    row_scale: jax.Array | None = None


class IndexerPlan(NamedTuple):
    """`_class_scores(plan_only=True)`: the scalar operands of the decode
    (table-runs) indexer and the score row of each token, the same for every
    layer of a step (`mkb.prologue`)."""

    work: jax.Array  # [max_tiles * groups per request] (tile << 16) | group
    tile_info: jax.Array  # [max_tiles] (row0 << 10) | request
    seq_pages: jax.Array  # [max_num_seqs] pages of each request
    nwork: jax.Array  # [1] work items (the served grid size, >= 1)
    table: jax.Array  # the kernels' flat table (`page_table.prefetch`)
    col: jax.Array  # [T] each token's row of the [max_tiles * block_q, P] scores
    # The served call's static configuration, for a caller that runs
    # `mkb.indexer_loop.block_scores_loop_body` itself; None unless the class
    # is scored by the table-runs decode tiles (kernel v3, token-major).
    v3_options: tuple | None = None  # sorted (name, value) items of the body's options
    block_q: int | None = None  # tile rows
    pages_per_step: int | None = None  # pages per work item
    slots: int | None = None  # page groups in the DMA ring
    max_tiles: int | None = None  # scores rows = max_tiles * block_q
    q_pad: int | None = None  # query rows = T + q_pad
    pages_per_seq: int | None = None  # block-table row width

    def v3_kwargs(self) -> dict:
        """`v3_options` as the body's keyword arguments."""
        return dict(self.v3_options)


def _token_cols(cu_q_lens, tile_start, first_tile, num_tokens, block_q, max_tiles):
    """Back to token order: token t of request r sits in r's tiles at its offset."""
    max_num_seqs = cu_q_lens.shape[0] - 1
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    seq = jnp.minimum(
        jnp.searchsorted(cu_q_lens[1:], tok, side="right", method="compare_all").astype(
            jnp.int32
        ),
        max_num_seqs - 1,
    )
    offset = tok - lookup(tile_start, seq)
    col = (lookup(first_tile, seq) + offset // block_q) * block_q + offset % block_q
    return jnp.clip(col, 0, max_tiles * block_q - 1)


class CausalPages(NamedTuple):
    """What the prefill tiles need to skip the pages past their last token
    (TPU_MINIMAX_M3_INDEXER_CAUSAL_CLAMP): the requests' full lengths
    (`seq_lens` [max_num_seqs], all ranks' tokens), this rank's DCP `rank`
    (its local page ``j`` holds block ``j * dcp + rank``), the DCP width, the
    KV block size, and the index heads folded into each request's rows
    (``heads * q_len`` rows, head-major, as `msa.fold_index_heads`)."""

    seq_lens: jax.Array
    rank: jax.Array | int
    dcp: int = 1
    block_size: int = 128
    heads: int = 1


def causal_clamp_enabled() -> bool:
    from vllm_torchtpu import envs

    return bool(envs.TPU_MINIMAX_M3_INDEXER_CAUSAL_CLAMP)


def tile_visible_pages(
    causal: CausalPages,
    cu_q_lens: jax.Array,
    tile_seq: jax.Array,
    tile_row0: jax.Array,
    block_q: int,
) -> jax.Array:
    """``[tiles]`` local pages a tile's rows may see: the pages up to the
    block of its latest query position. A tile whose rows span two folded
    heads sees up to its request's last token."""
    per_tile = functools.partial(lookup, index=tile_seq)
    start, end = per_tile(cu_q_lens[:-1]), per_tile(cu_q_lens[1:])
    q_tok = jnp.maximum((end - start) // causal.heads, 1)
    first = jnp.maximum(tile_row0 - start, 0)
    last = jnp.maximum(jnp.minimum(tile_row0 + block_q, end) - 1 - start, 0)
    latest = jnp.where(first // q_tok == last // q_tok, last % q_tok, q_tok - 1)
    pos = per_tile(causal.seq_lens) - q_tok + latest
    block = jnp.maximum(pos, 0) // causal.block_size
    rank = jnp.asarray(causal.rank, jnp.int32).reshape(-1)[0]
    return jnp.where(block >= rank, (block - rank) // causal.dcp + 1, 0).astype(
        jnp.int32
    )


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
    loop=False,
    plan_only=False,
    q_heads=None,
    picks: FusedPicks | None = None,
    layer=None,
    causal=None,
    fp8hl=False,
):
    """Transposed scores ``[P, tiles * block_q]`` of one tile class, and the
    column of each token (`ClassScores`); `token_major` (kernel v3) returns
    them as ``[tiles * block_q, P]`` instead, so a token's scores are one row.
    The query rows are padded by ``q_pad >= block_q`` rows (default
    `block_q`): classes sharing it share one padded copy. `loop`: score the
    table-runs decode tiles with the gridless body (`mkb.indexer_loop`, the
    same bits; tests and the megakernel). `plan_only`: return the
    layer-invariant plan (`IndexerPlan`) without scoring (`mkb.prologue`),
    with the served call's static configuration for table-runs decode tiles.

    `q_heads` (``[T, H, D]``, decode steps whose requests all have
    ``block_q / H`` tokens, tile ``s`` = request ``s``): the kernel reads
    each tile's queries from it and writes ``scores [H, T, P]`` in (head,
    token) order; `index_q` / `cu_q_lens` stay the folded rows.

    `layer` (`kernels.stacked`, kernel v3): `index_cache` is an ``[L, ...]``
    stack read at row `layer` in place (may be traced).

    `fp8hl`: the caller takes scores in each query row's own scale
    (`ClassScores.row_scale`), so PrefillOpt fp8hl may apply."""
    num_tokens, _, head_dim = index_q.shape
    index_stack = index_cache
    if layer is not None:  # shapes below are a layer's
        if index_cache.ndim != 5:
            raise ValueError(f"layer=: index cache stack [L, pages, rows, 4, D], got {index_cache.shape}")
        index_cache = stacked_ops.layer_view(index_cache)
    _, rows_per_page, packing, _ = index_cache.shape
    page_size = _page_tokens(rows_per_page, index_cache.dtype)
    fp4 = scale_row is not None
    if fp4 and kernel == "v1":
        raise NotImplementedError("4-bit index caches need kernel v2 or v3")
    max_num_seqs = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // max_num_seqs
    num_groups_per_seq = -(-pages_per_seq // pages_per_step)
    # The kernels' SMEM table (16-bit with TPU_MINIMAX_M3_PT16).
    table = page_table_lib.prefetch(block_tables, index_cache.shape[0])
    padded_pages = num_groups_per_seq * pages_per_step

    tile_seq, tile_row0, first_tile, tile_start, num_tiles = _tiles(
        cu_q_lens, seq_in_class, block_q, max_tiles
    )
    # The kernel reads each tile's query rows straight from the token-ordered
    # queries at an element offset (a gather of [tiles * block_q, D] cost
    # ~0.5 ms per layer on an 8K prefill, twin j-52e2df18). Rows past a
    # request's end read the next request's queries; their columns are never
    # gathered back. f32 so that any row offset is a whole 32-bit row.
    if max_num_seqs > _SEQ_MASK + 1:
        raise NotImplementedError(
            f"at most {_SEQ_MASK + 1} requests, got {max_num_seqs}"
        )
    q_pad = block_q if q_pad is None else q_pad
    if q_heads is not None:
        heads = q_heads.shape[1]
        q_rows = q_heads.reshape(q_heads.shape[0], -1).astype(jnp.float32)
    else:
        q_rows = jnp.pad(index_q[:, 0].astype(jnp.float32), ((0, q_pad), (0, 0)))
    tile_info = (
        jnp.clip(tile_row0, 0, num_tokens // _ROW_ALIGN * _ROW_ALIGN) << _ROW_SHIFT
    ) | tile_seq

    # Work list: every page group of every tile's request.
    seq_pages = -(-seq_lens // page_size)
    tile_pages = lookup(seq_pages, tile_seq)
    # TPU_MINIMAX_M3_INDEXER_CAUSAL_CLAMP: a prefill tile (kernel v3,
    # page-major scores) scores only up to its latest token's page; the
    # pages past it are masked by the pickers like those past the request.
    clamp = (
        causal is not None
        and causal_clamp_enabled()
        and kernel == "v3"
        and not token_major
        and q_heads is None
    )
    if clamp:
        tile_pages = jnp.minimum(
            tile_pages,
            tile_visible_pages(causal, cu_q_lens, tile_seq, tile_row0, block_q),
        )
    groups_per_tile = jnp.where(
        jnp.arange(max_tiles) < num_tiles,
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
    if plan_only:
        plan = IndexerPlan(
            work, tile_info, seq_pages, jnp.maximum(group_ends[-1:], 1).astype(jnp.int32), table,
            _token_cols(cu_q_lens, tile_start, first_tile, num_tokens, block_q, max_tiles),
        )
        # The static configuration is the table-runs decode tiles' (below).
        if kernel != "v3" or not token_major or q_heads is not None or picks is not None:
            return plan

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
        v3_fp8_q = fp8_q and index_cache.dtype in (jnp.float8_e4m3fn, jnp.uint8)
        if not token_major and not _scores_transposed(
            block_q, rows_per_page, index_cache.dtype
        ):
            popt = prefill_opt()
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
                > (_VMEM_OUT_MAX_BYTES if dopt.vmem_out else decode_tight().defer_bytes)
            ):
                dopt = dopt._replace(defer=False)
        # K20 levers on the unpaired prefill tiles (default DecodeOpt there).
        k20 = k20_opt() if popt.unpair else ()
        if "fb" in k20:
            dopt = dopt._replace(full=True)
        bsl = bsl_opt() if popt.unpair and not token_major and not v3_fp8_q else BslOpt()
        super_n = bsl.super_n
        split_q = bool(fp8hl and popt.fp8hl and super_n and folded and picks is None)
        row_scale = None
        if split_q:
            q_rows, row_scale = _scaled_rows(q_rows)
            row_scale = row_scale[:num_tokens]
        if super_n and q_rows.shape[0] - num_tokens < super_n * block_q:
            raise ValueError(
                f"TPU_MINIMAX_M3_INDEXER_BSL st{super_n}: queries padded by "
                f"{q_rows.shape[0] - num_tokens} rows, need {super_n * block_q}"
            )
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
                vmem_limit_bytes=resident + ring + (16 << 20),
            )
        v3_options = dict(
            transposed=token_major,
            # fp8 x fp8 only for fp8 / 4-bit pages (keys exact in fp8).
            fp8_q=fp8_q and index_cache.dtype in (jnp.float8_e4m3fn, jnp.uint8),
            fast_issue=dopt.issue,
            quad=dopt.quad,
            noclamp=dopt.noclamp,
            full_bodies=dopt.full,
            half_issue=dopt.half,
            tail=dopt.tail,
            every_count=dopt.every_count,
            even_counts=dopt.even_counts,
            token_scores=dopt.token_scores,
            defer=dopt.defer,
            lane_maxima=dopt.lanes
            and token_major
            and not (dopt.tail or dopt.quad or dopt.token_scores or fp8_q),
            unpaired=popt.unpair,
            max_chunk=popt.chunk,
            dyn_slot="ds" in k20 or dopt.dyn_slot,
            issue_chunks=pages_per_step // chunk if dopt.spread else _DMA_ISSUE_CHUNKS,
            q_heads=0 if q_heads is None else heads,
        )
        if split_q:
            v3_options.update(split_q=True)
        q_spec = grid_spec.in_specs[0]
        v3_grid = grid_spec.grid
        v3_work, v3_tile_info, v3_seq_pages = work, tile_info, seq_pages
        super_scratch = []
        if super_n:
            # Super-tiles: runs of up to super_n consecutive tiles of one
            # request; the work list walks their page groups.
            start_row = (cu_q_lens[:-1] // _ROW_ALIGN) * _ROW_ALIGN
            tps = -(-jnp.where(seq_in_class, cu_q_lens[1:] - start_row, 0) // block_q)
            sps = -(-tps // super_n)
            sup_ends = jnp.cumsum(sps)
            sup = jnp.arange(max_tiles, dtype=jnp.int32)
            sup_seq = jnp.minimum(
                jnp.searchsorted(sup_ends, sup, side="right", method="compare_all").astype(
                    jnp.int32
                ),
                max_num_seqs - 1,
            )
            k = sup - lookup(sup_ends - sps, sup_seq)
            n_sub = jnp.clip(lookup(tps, sup_seq) - k * super_n, 0, super_n)
            n_sub = jnp.where(sup < sup_ends[-1], n_sub, 0)
            tile0 = jnp.clip(lookup(first_tile, sup_seq) + k * super_n, 0, max_tiles - 1)
            sup_row0 = lookup(tile_row0, tile0)
            v3_tile_info = (
                jnp.clip(sup_row0, 0, num_tokens // _ROW_ALIGN * _ROW_ALIGN) << _ROW_SHIFT
            ) | sup_seq
            sup_pages = lookup(seq_pages, sup_seq)
            if clamp:
                # A super-tile scores up to its last live tile's pages.
                sup_pages = jnp.minimum(
                    sup_pages,
                    lookup(tile_pages, jnp.clip(tile0 + n_sub - 1, 0, max_tiles - 1)),
                )
            gps = jnp.where(
                sup < sup_ends[-1],
                jnp.maximum(-(-sup_pages // pages_per_step), 1),
                0,
            )
            g_ends = jnp.cumsum(gps)
            w_sup = jnp.minimum(
                jnp.searchsorted(g_ends, w, side="right", method="compare_all").astype(
                    jnp.int32
                ),
                max_tiles - 1,
            )
            in_sup = w_sup[:, None] == sup[None, :]
            w_group = w - jnp.sum(jnp.where(in_sup, (g_ends - gps)[None, :], 0), axis=1)
            v3_work = (w_sup << _TILE_SHIFT) | jnp.clip(w_group, 0, _GROUP_MASK)
            v3_seq_pages = jnp.concatenate(
                [seq_pages.astype(jnp.int32), (tile0 << 8) | n_sub]
            )
            if clamp:
                v3_seq_pages = jnp.concatenate([v3_seq_pages, sup_pages.astype(jnp.int32)])
            v3_grid = (jnp.maximum(g_ends[-1], 1),)
            q_spec = pl.BlockSpec(
                (pl.Element(super_n * block_q), pl.Element(head_dim)),
                lambda w, work, tile_info, *_: (
                    pl.multiple_of(
                        tile_info[work[w] >> _TILE_SHIFT] >> _ROW_SHIFT, _ROW_ALIGN
                    ),
                    0,
                ),
            )
            out_specs = pl.BlockSpec(memory_space=pl.ANY)
            super_scratch = [
                pltpu.VMEM((2, super_n, pages_per_step, block_q), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SMEM((2,), jnp.int32),
            ]
            v3_options.update(
                super_n=super_n, num_seqs=max_num_seqs, bsl_probes=bsl.probes
            )
        fused = None
        if picks is not None and fused_picks_fit(
            picks, super_n, q_heads, block_q, pages_per_step, page_size
        ):
            fused = picks
        if clamp:
            if not super_n:
                v3_seq_pages = jnp.concatenate(
                    [seq_pages.astype(jnp.int32), tile_pages.astype(jnp.int32)]
                )
            # Each work item's own page bound sits past the per-request
            # counts (and the super-tiles' entries).
            v3_options.update(
                num_seqs=max_num_seqs,
                tile_pages_at=max_num_seqs + (max_tiles if super_n else 0),
            )
        if q_heads is not None and not v3_options["lane_maxima"]:
            raise NotImplementedError("q_heads needs the folded decode tiles' lanes")
        if q_heads is not None:
            q_spec = pl.BlockSpec(
                (block_q // heads, q_rows.shape[1]),
                lambda w, work, tile_info, *_: (work[w] >> _TILE_SHIFT, 0),
            )
        ring_scratch = [
            pltpu.VMEM(
                (dopt.slots, pages_per_step, rows_per_page, head_dim), jnp.uint32
            ),
            pltpu.SemaphoreType.DMA((dopt.slots,)),
        ]
        if (
            token_major
            and dopt.flat
            and q_heads is None
            and layer is None
            and picks is None
            and not (loop or plan_only)
            and not (dopt.quad or dopt.tail or dopt.token_scores)
            and not is_prefill_step(num_tokens, max_num_seqs)
            and num_tokens >= dopt.flat_min_rows
            and (num_tokens + block_q) * head_dim * 4 <= _FLAT_MAX_Q_BYTES
            and folded
            and _scores_transposed(block_q, rows_per_page, index_cache.dtype)
            and table_runs_fit(table, pages_per_seq, pages_per_step)
            and out_shape.shape[0] * out_shape.shape[1] * 4 <= _VMEM_OUT_MAX_BYTES
        ):
            # Every decode tile's pages as one chunk stream (`_kernel_v3_flat`).
            # The kernel holds the query rows whole in VMEM: only the rows a
            # tile reads (the BSL super-tile padding is the prefill tiles').
            q_rows = q_rows[: num_tokens + block_q]
            flat_chunks = 4 if num_tokens <= dopt.flat4_max_rows else dopt.flat
            if 0 < dopt.flat16_min_rows <= num_tokens:
                flat_chunks = 16
            step_pages = flat_chunks * _FLAT_CHUNK
            in_use = jnp.arange(max_tiles) < num_tiles
            num_chunks = jnp.sum(
                jnp.where(in_use, -(-jnp.maximum(tile_pages, 1) // _FLAT_CHUNK), 0)
            )
            counts = jnp.stack([group_ends[-1], num_chunks]).astype(jnp.int32)
            kernel_fn = functools.partial(
                _kernel_v3_flat, block_q=block_q, group=pages_per_step
            )
            num_prefetch, in_specs = 4, [pl.BlockSpec(memory_space=pl.ANY)] * 2
            q_spec = out_specs = pl.BlockSpec(memory_space=pltpu.VMEM)
            ring_scratch = [
                pltpu.VMEM(
                    (dopt.slots, step_pages, rows_per_page, head_dim), jnp.uint32
                ),
                pltpu.SemaphoreType.DMA((dopt.slots,)),
                pltpu.SMEM(table.shape, table.dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SMEM((4,), jnp.int32),
            ]
            defer_scratch = []
            ring = dopt.slots * step_pages * rows_per_page * head_dim * 4
            params = pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=True,
                vmem_limit_bytes=ring + (16 << 20),
            )
            v3_grid = (jnp.maximum(-(-num_chunks // flat_chunks), 1),)
            operands = (
                work,
                tile_info,
                seq_pages,
                counts,
                q_rows,
                index_cache,
                table,
            )
        # Decode tiles copy their table runs; prefill tiles (many work items
        # per run: groups of 32-64 pages, several tiles per request) and
        # tables the runs do not fit scalar-prefetch the whole table.
        elif token_major and table_runs_fit(table, pages_per_seq, pages_per_step):
            kernel_fn = functools.partial(_kernel_v3_table_runs, **v3_options)
            num_prefetch, in_specs = 3, [pl.BlockSpec(memory_space=pl.ANY)] * 2
            ring_scratch += [
                pltpu.SMEM(table.shape, table.dtype),
                pltpu.SemaphoreType.DMA((2,)),
            ]
            operands = (work, tile_info, seq_pages, q_rows, index_stack, table)
            if plan_only:
                return plan._replace(
                    v3_options=tuple(sorted(v3_options.items())),
                    block_q=block_q,
                    pages_per_step=pages_per_step,
                    slots=dopt.slots,
                    max_tiles=max_tiles,
                    q_pad=q_pad,
                    pages_per_seq=pages_per_seq,
                )
            if loop:
                from vllm_torchtpu.kernels.experimental.mkb import indexer_loop

                nwork = jnp.maximum(group_ends[-1:], 1).astype(jnp.int32)
                scores_t = indexer_loop.block_scores_loop_call(
                    work, tile_info, seq_pages, nwork, q_rows, index_stack, table,
                    max_tiles=max_tiles, pages_per_seq=pages_per_seq, block_q=block_q,
                    pages_per_step=pages_per_step, slots=dopt.slots,
                    interpret=interpret, layer=layer, **v3_options,
                )
        elif plan_only:
            return plan
        elif loop:
            raise NotImplementedError("loop: table-runs decode tiles only")
        else:
            kernel_fn = functools.partial(_kernel_v3, **v3_options)
            num_prefetch, in_specs = 4, [pl.BlockSpec(memory_space=pl.ANY)]
            operands = (v3_work, v3_tile_info, table, v3_seq_pages, q_rows, index_stack)
        call = pl.pallas_call
        pick_scratch, pick_shapes = [], []
        if fused is not None:
            # FusedPicks: each column's position (padded for the last
            # super-tile's block) and the rank in; picks out (HBM, copied
            # per sub-tile at its super-tile's last group).
            from vllm_torchtpu.kernels import tight_vmem

            col_pos = fused.pos_fn(tile_seq, tile_row0).astype(jnp.int32)
            col_pos = jnp.pad(col_pos, (0, super_n * block_q))[None]
            topk, depth = fused.topk, fused.depth
            kernel_fn = functools.partial(
                _kernel_v3_picks,
                pick_opts=dict(
                    block_size=fused.block_size,
                    topk=topk,
                    init_blocks=fused.init_blocks,
                    local_blocks=fused.local_blocks,
                    dcp=fused.dcp,
                    depth=depth,
                ),
                **v3_options,
            )
            in_specs = [
                *in_specs,
                pl.BlockSpec(
                    (pl.Element(1), pl.Element(super_n * block_q)),
                    lambda w, work, tile_info, table, seq_pages, *_: (
                        0,
                        (seq_pages[max_num_seqs + (work[w] >> _TILE_SHIFT)] >> 8)
                        * block_q,
                    ),
                ),
                pl.BlockSpec(memory_space=pltpu.SMEM),
            ]
            operands = (
                *operands,
                col_pos,
                jnp.asarray(fused.rank, jnp.int32).reshape(1),
            )
            num_cols = max_tiles * block_q
            pick_shapes = [
                jax.ShapeDtypeStruct((topk, num_cols), jnp.float32),
                jax.ShapeDtypeStruct((2 * topk, num_cols), jnp.int32),
            ]
            out_specs = [out_specs, out_specs, out_specs]
            out_shape = [out_shape, *pick_shapes]
            pick_scratch = [
                pltpu.VMEM((super_n, depth, 32, block_q), jnp.float32),
                pltpu.VMEM((super_n, depth, 32, block_q), jnp.int32),
                pltpu.VMEM((super_n, topk, block_q), jnp.float32),
                pltpu.VMEM((super_n, 2 * topk, block_q), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SMEM((1,), jnp.int32),
            ]
            # The slot lists (6 MiB at st4, depth 6, 1024 rows) beside the
            # ring, obuf and q blocks: past the default scoped limit.
            # tight_vmem (TPU_TIGHT_VMEM=1) shrinks it where it compiles.
            params = pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=True,
                vmem_limit_bytes=_FUSED_PICKS_VMEM_BYTES,
            )
            call = tight_vmem.pallas_call
            logger.warning_once(
                "[fused-picks] on: st%d block_q=%d pages_per_step=%d depth=%d "
                "topk=%d dcp=%d cols=%d pages=%d",
                super_n,
                block_q,
                pages_per_step,
                depth,
                topk,
                fused.dcp,
                num_cols,
                padded_pages,
            )
        if layer is not None and not loop:
            # refs after the scalar prefetch: q rows, index cache (, table / picks
            # operands); the layer is the last scalar.
            kernel_fn = stacked_ops.layer_kernel(kernel_fn, num_prefetch, (1,))
            operands = (
                *operands[:num_prefetch], stacked_ops.layer_index(layer), *operands[num_prefetch:]
            )
            num_prefetch += 1
        result = None if loop else call(
            kernel_fn,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=num_prefetch,
                grid=v3_grid,
                in_specs=[q_spec, *in_specs],
                out_specs=out_specs,
                scratch_shapes=[
                    *ring_scratch, *defer_scratch, *super_scratch, *pick_scratch
                ],
            ),
            out_shape=out_shape,
            compiler_params=params,
            interpret=interpret,
            name="minimax_m3_msa_block_scores",
        )(*operands)
        if loop:
            fused_out = None
        elif fused is not None:
            scores_t, *fused_out = result
            fused_out = tuple(fused_out)
        else:
            scores_t, fused_out = result, None
    else:
        if layer is not None:
            raise NotImplementedError(f"layer=: kernel v3 only, got {kernel}")
        kernel_fn = _KERNELS[kernel]
        if fp4:
            kernel_fn = functools.partial(kernel_fn, scale_row=scale_row)
        scores_t = pl.pallas_call(
            kernel_fn,
            grid_spec=grid_spec,
            out_shape=out_shape,
            compiler_params=params,
            interpret=interpret,
            name="minimax_m3_msa_block_scores",
        )(
            work,
            tile_info,
            table,
            q_rows,
            *([index_cache] * pages_per_step),
            *([scale_cache] * (pages_per_step if fp4 else 0)),
        )

    col = _token_cols(cu_q_lens, tile_start, first_tile, num_tokens, block_q, max_tiles)
    return ClassScores(
        scores_t, col, tile_seq, tile_row0, num_tiles, first_tile, tile_start,
        fused_out if kernel == "v3" else None,
        row_scale if kernel == "v3" else None,
    )  # fmt: skip


# FusedPicks: the block-scores kernel's VMEM limit with the slot lists.
_FUSED_PICKS_VMEM_BYTES = 48 << 20


def fused_picks_fit(
    picks: FusedPicks, super_n, q_heads, block_q, pages_per_step, page_size
) -> bool:
    """Whether `_class_scores` fuses `picks` into the large class's kernel:
    BslOpt super-tiles (transposed, unpaired), 32-page column slots per
    group half, 128-row lane blocks, a page per block, and the picks
    `msa_dcp.prefill_slot_candidates` takes."""
    return (
        super_n > 0
        and q_heads is None
        and picks.depth > 0
        and 0 < picks.topk <= 128
        and picks.topk % 8 == 0
        and block_q % 128 == 0
        and pages_per_step % 32 == 0
        and page_size == picks.block_size
        and not bsl_opt().probes
    )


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


# TPU_MINIMAX_M3_INDEXER_COL_LOOKUP: the one-hot is [rows, rows]; past this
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


def kv4_large_block_q(index_cache: jax.Array, num_rows: int, default: int) -> int:
    """The large class's tile rows: `TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q`
    for a 4-bit index cache with folded scales (kernel v3, keys scaled to
    bf16 per tile) on a step of at least twice that many query rows (read
    when traced, through `envs`), else `default`."""
    from vllm_torchtpu import envs

    wide = envs.TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q
    folded = msa_fp4.scales_in_page(index_cache.shape[1], index_cache.dtype)
    if not wide or not folded or num_rows < 2 * wide:
        return default
    if wide % _ROW_ALIGN or wide <= _TRANSPOSED_MAX_ROWS:
        # Tiles of up to _TRANSPOSED_MAX_ROWS rows score transposed, scaling
        # f32 scores instead of bf16 keys: other bits.
        raise ValueError(
            f"TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q={wide}: want a multiple "
            f"of {_ROW_ALIGN} above {_TRANSPOSED_MAX_ROWS}"
        )
    global _KV4_LARGE_LOGGED
    if not _KV4_LARGE_LOGGED:
        _KV4_LARGE_LOGGED = True
        logger.info(
            "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q=%d: 4-bit MSA indexer prefill "
            "tiles of %d query rows.",
            wide,
            wide,
        )
    return wide


_KV4_LARGE_LOGGED = False


@functools.cache
def _log_pages_fallback(wide: int, pages_per_seq: int, pages: int) -> None:
    logger.warning(
        "TPU_MINIMAX_M3_INDEXER_DECODE_OPT pages%d: %d pages per block-table row "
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
    layer: jax.Array | int | None = None,
    one_class: bool = False,
    small_spare_tiles: int = 0,
    small_rows_multiple: int = 1,
    q_pad: int | None = None,
) -> _ClassPlan:
    """`block_scores`' tile classes, unscored (arguments as `block_scores`).
    `one_class` (`DecodeOpt.one_class`, a decode-sized step): every request
    in the small class, ``max_large`` 0. The small class's score rows hold at
    least `small_spare_tiles` tiles past the most it can use, rounded up to a
    multiple of `small_rows_multiple` rows (rows nothing writes). `q_pad`:
    the query rows' padding (default: one copy padded for both classes)."""
    num_tokens, num_heads, _ = index_q.shape
    index_stack = index_cache
    if layer is not None:  # checks on a layer's shape; the classes read the stack
        index_cache = stacked_ops.layer_view(index_cache)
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
    max_num_seqs = seq_lens.shape[0]
    seq_ids = jnp.arange(max_num_seqs, dtype=jnp.int32)
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    active = seq_ids < num_seqs
    is_large = jnp.zeros_like(active) if one_class else active & (q_lens > block_q)
    score = functools.partial(
        _class_scores,
        index_q,
        index_stack,
        seq_lens,
        block_tables,
        cu_q_lens,
        interpret=interpret,
        scale_cache=scale_cache,
        scale_row=scale_row,
        # One padded f32 copy of the queries for both classes (~32 us per
        # layer each at DCP 8, c64 twin j-0a66fa2e).
        q_pad=(
            max(block_q, large_block_q * max(_bsl_super_n(), 1))
            if q_pad is None
            else q_pad
        ),
        **({} if layer is None else {"layer": layer}),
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
        wide = decode_opt().pages_for(num_tokens)
        if wide and pages_per_seq % wide == 0:
            small_pages_per_step = wide
        elif wide:
            _log_pages_fallback(wide, pages_per_seq, small_pages_per_step)
    # Aligned tile starts add up to _ROW_ALIGN - 1 rows per request.
    max_rows = num_tokens if one_class else block_q
    tiles_per_request = -(-(max_rows + _ROW_ALIGN - 1) // tile)
    small_max_tiles = min(
        tiles_per_request * max_num_seqs,
        (num_tokens + (_ROW_ALIGN - 1) * max_num_seqs) // tile + max_num_seqs,
    )
    tight_rows = decode_tight().rows
    if (
        tight_rows
        and tight_rows <= block_q
        and not is_prefill_step(num_tokens, max_num_seqs, tight_rows)
    ):
        # DECODE_TIGHT rows<N>: requests of at most N rows, none large.
        small_max_tiles = min(
            small_max_tiles, -(-(tight_rows + _ROW_ALIGN - 1) // tile) * max_num_seqs
        )
        max_large = 0
    small_max_tiles += small_spare_tiles
    tiles_multiple = small_rows_multiple // math.gcd(small_rows_multiple, tile)
    small_max_tiles = -(-small_max_tiles // tiles_multiple) * tiles_multiple
    small = functools.partial(
        score,
        active & ~is_large,
        block_q=tile,
        max_tiles=small_max_tiles,
        pages_per_step=small_pages_per_step,
        kernel=small_kernel,
        token_major=token_major,
    )
    large = functools.partial(
        score,
        is_large,
        block_q=large_block_q,
        # +1 per request for the partial last tile, plus the up-to-7 rows
        # each aligned start adds.
        max_tiles=num_tokens // large_block_q
        + max_large
        + -(-(_ROW_ALIGN - 1) * max_large // large_block_q)
        + 1,
        pages_per_step=pages_per_step,
        kernel=large_kernel,
        # fp8 queries on the prefill tiles only: the decode tiles are bound by
        # the key stream into the MXU, not its rate, and gain nothing.
        fp8_q=fp8_q,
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
        "loop",
        "post",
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
    loop: bool = False,
    layer: jax.Array | int | None = None,
    post: Callable[..., jax.Array] | None = None,
    post_args: tuple = (),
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
        (`INDEXER_V2_ENV`); None reads the env at trace time.
      col_lookup: on decode steps, compose ``small_col[row_order]`` by a
        one-hot `lookup` ahead of the large/small conditional instead of a
        gather inside it (TPU_MINIMAX_M3_INDEXER_COL_LOOKUP); same indices.
      q_heads: ``[T, H, D]`` (`_class_scores`): the small class's
        scores ``[H, T, P]`` straight from the kernel, for a decode step
        whose requests all have one tile of rows (the caller checks).
      loop: score the small class with the gridless decode indexer
        (`_class_scores(loop=True)`, `mkb.indexer_loop`): the same bits.
      layer: `index_cache` is an ``[L, ...]`` layer stack read at row `layer`
        in place (`kernels.stacked`; kernel v3; may be traced).
      post: returns ``post(scores, *post_args)`` instead of the scores,
        applied inside each branch of the decode large/small conditional, so
        the scores never leave it (KV_STACK: the split candidates kernel;
        under the stacks XLA bounced the conditional's f32 output VMEM -> HBM
        -> VMEM before the candidates call, +2.9 us per layer at T128). Same
        values.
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
        **({} if layer is None else {"layer": layer}),
        one_class=not prefill and decode_opt().one_class,
    )
    max_large, is_large, token_major = plan.max_large, plan.is_large, plan.token_major
    if post is None:
        post = _identity
    else:
        post = functools.partial(_apply, post, post_args)
    if q_heads is not None:
        if loop:
            raise NotImplementedError("loop: folded query rows only (no q_heads)")
        small = plan.small(q_heads=q_heads).scores  # [H, T, P]
        pages = max(small.shape[2], plan.large_pages)
        return post(jnp.pad(small, ((0, 0), (0, 0), (0, pages - small.shape[2]))))
    small, small_col, *_ = plan.small(loop=True) if loop else plan.small()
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
        if layer is not None and max_large:
            # KV_STACK: the row order and its one-hot after the small class's
            # kernel. Under the stacks XLA computed their [H, T] pieces before
            # the cache write, put them in HBM and prefetched them back for the
            # large/small conditional (~6 us of HBM-resident iota / broadcast
            # per layer, T128 mb); same values. Without the conditional
            # (max_large 0) the barrier only splits fusions.
            small, small_col, row_order = jax.lax.optimization_barrier(
                (small, small_col, row_order)
            )
        small_col_rows = lookup(small_col, row_order.astype(small_col.dtype))

    def small_only():
        if small_col_rows is not None:
            col = small_col_rows
        else:
            col = small_col if row_order is None else small_col[row_order]
        rows = small[col] if token_major else small[:, col].T
        return jnp.pad(rows, ((0, 0), (0, pages - rows.shape[1])))

    if max_large == 0:
        return post(small_only()[:, None, :])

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
        return post(with_large()[:, None, :])
    # Decode steps have no large request: skip its kernel call and gather.
    if post is _identity:
        return jax.lax.cond(jnp.any(is_large), with_large, small_only)[:, None, :]
    return jax.lax.cond(
        jnp.any(is_large),
        lambda: post(with_large()[:, None, :]),
        lambda: post(small_only()[:, None, :]),
    )


def _identity(x):
    return x


def _apply(fn, args, x):
    return fn(x, *args)
