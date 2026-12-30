# Copyright 2026 Google LLC
# Copyright contributors to the vLLM project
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
"""Fused persistent TensorCore + SparseCore FP8 dense indexer on TPU v7x.

Runs a persistent TensorCore FP8 paged MQA scorer concurrently with a
persistent SparseCore block top-k & optional score/candidate publisher over a
bounded shared HBM ring (``<= 512 MiB``). Self-contained so the default
non-fused ``dense_logits_v2`` / ``block_topk`` / ``publication`` paths remain
untouched.

Selection & tie-breaking contract:
- Scores are compared in total FP32 bit order (``_ordered_bits``; ``-inf`` is
  excluded and ``-0.0 < +0.0``).
- Every visible key strictly above the ``k``-th largest score is selected.
- Ties at the exact ``k``-th score keep the **lowest visible token IDs** (both
  across pages/blocks and within a block).
- Selected token IDs are emitted in **strictly ascending order**, padded with
  ``-1`` when a row has fewer than ``k`` visible keys.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from functools import partial, reduce
from itertools import accumulate
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
from jax.experimental.xla_metadata import set_xla_metadata

from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import BITS_NEG_INF
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streaming_topk import (
    FP32_BITS,
    FP32_SIGN_BIT,
    ORDERED_NEG_INF,
    _ordered_bits,
)
from vllm_torchtpu.kernels.scheduling_groups import reserve_scheduling_group_ids

from .fp8 import common, tuned
from .fp8.cache import PAGE_RECORDS, PAGE_ROWS, PackedFP8Layout
from .fp8.tuned import PACKED_FP8_MQA_CONFIG
from .gvr_sparsecore_topk import (
    _DMA_BANKS as _GVR_DMA_BANKS,
)
from .gvr_sparsecore_topk import (
    _F32_SIGN_BIT as _GVR_F32_SIGN_BIT,
)
from .gvr_sparsecore_topk import (
    _HBM_ALIGN as _GVR_HBM_ALIGN,
)
from .gvr_sparsecore_topk import (
    _ORDERED_FINITE_MIN as _GVR_ORDERED_FINITE_MIN,
)
from .gvr_sparsecore_topk import (
    _ORDERED_NAN as _GVR_ORDERED_NAN,
)
from .gvr_sparsecore_topk import (
    _ORDERED_NEG_INF as _GVR_ORDERED_NEG_INF,
)
from .gvr_sparsecore_topk import (
    _ORDERED_POS_INF as _GVR_ORDERED_POS_INF,
)
from .gvr_sparsecore_topk import (
    _PILOT_MAX_STRATA as _GVR_PILOT_MAX_STRATA,
)
from .gvr_sparsecore_topk import (
    _PILOT_MIN_STRATA as _GVR_PILOT_MIN_STRATA,
)
from .gvr_sparsecore_topk import (
    _PILOT_SLICE as _GVR_PILOT_SLICE,
)
from .gvr_sparsecore_topk import (
    _POS_ZERO_ORDERED as _GVR_POS_ZERO_ORDERED,
)
from .gvr_sparsecore_topk import (
    _RADIX_BINS as _GVR_RADIX_BINS,
)
from .gvr_sparsecore_topk import (
    _SC_LANES as _GVR_SC_LANES,
)
from .gvr_sparsecore_topk import (
    _SHORT_KEY_TILE as _GVR_SHORT_KEY_TILE,
)
from .gvr_sparsecore_topk import (
    _VMEM_BUDGET_DENOMINATOR as _GVR_VMEM_DEN,
)
from .gvr_sparsecore_topk import (
    _VMEM_BUDGET_NUMERATOR as _GVR_VMEM_NUM,
)
from .gvr_sparsecore_topk import (
    _WIDE_CAPACITY as _GVR_WIDE_CAPACITY,
)
from .gvr_sparsecore_topk import (
    _WIDE_KEY_TILE as _GVR_WIDE_KEY_TILE,
)
from .gvr_sparsecore_topk import (
    _cdiv as _gvr_cdiv,
)
from .gvr_sparsecore_topk import (
    _row_tile_counts as _gvr_row_tile_counts,
)
from .gvr_sparsecore_topk import (
    _SCRadix256,
)
from .gvr_sparsecore_topk import (
    _Selection as _GvrSelection,
)

# Valid SparseCore ring consumer selectors.
_VALID_SC_CONSUMERS = frozenset({"auto", "gvr", "block"})
# GVR-V2 SC consumer beats block_topk_fused across all Prefill and DCP=2 Decode
# widths (90K..1M, T=48/160) with 100% bit-exact parity.
_GVR_DEFAULT_FOR_RETURN_SCORES = True

# Limit the shared live score buffer to 512 MiB (128M FP32 elements).
FUSED_SCORE_ELEMENTS = 1 << 27
# Default MXU issue depth for the fused TC scorer, matching PACKED_FP8_MQA_CONFIG.
_FUSED_DEFAULT_ISSUE_DEPTH = PACKED_FP8_MQA_CONFIG.issue_depth
# Cap wrapped rings at 8 SparseCore waves so TC stays ahead of SC within the
# 512 MiB transient HBM budget.
_MAX_RING_WAVES = 8
# 2048 keys (256 blocks at bm=8) keeps 256-512 DMAs in flight per subcore
# while shrinking the ping-pong fetch buffer to 16 KiB.
_FETCH_BATCH_TARGET_KEYS = 2048
# Must exceed any possible wave count so the TensorCore min-ack check passes
# once a SparseCore subcore finishes its rows.
_ACK_DONE_SENTINEL = 0x3FFFFFFF
_POLL_DELAY_NS = 500
_POLL_MAX_REPS = 4

# Score the outer K fragments first and combine leftover rows of the inner pair.
_OUTER, _INNER = (0, 3), (1, 2)
_GROUP = len(_OUTER) + len(_INNER)
# Groups batched per shared-LHS wave when a 3-dot plan has distinct outer/inner LHS.
_PLAN_BATCH_GROUPS = 2
# Fine fragment windows (1K, 4K, 8K keys) for short tiles and coarse tails.
_FINE_WINDOW_SIZES = (_GROUP, 16, 32)
# Max remainder appended after a coarse window before snapping to the next coarse.
_COARSE_TAIL_CAP = 32
# Pages scanned per scalar bitmask check when a tile contains an invalid (-1) hole.
_INVALID_SCAN_CHUNK = 8

# 11-11-10 radix over 32-bit ordered FP32 keys: 3 passes max (often 2, since
# top 22 bits cover sign + full 8-bit exponent + 13 mantissa bits) in 8 KiB.
_BLOCK_RADIX_PASSES = ((21, 11), (10, 11), (0, 10))
_BLOCK_RADIX_TOP_SHIFT, _BLOCK_RADIX_TOP_BITS = _BLOCK_RADIX_PASSES[0]
_BLOCK_RADIX_BUCKETS = 1 << max(bits for _, bits in _BLOCK_RADIX_PASSES)
assert sum(bits for _, bits in _BLOCK_RADIX_PASSES) == FP32_BITS

_VMEM, _SMEM, _DMA = pltpu.VMEM, pltpu.SMEM, pltpu.SemaphoreType.DMA
_ds, _dma, _acopy = pl.ds, pltpu.make_async_copy, pltpu.async_copy
_i32, _f32 = jnp.int32, jnp.float32


# ---------------------------------------------------------------------------
# Self-contained fused helpers (radix, paired reduction, maxima, DMA)
# ---------------------------------------------------------------------------


class _FusedRadix:
    """11-11-10 radix selection over ordered FP32 key bits staged in VMEM.

    Refines the quota-th largest key in at most 3 passes, then emits winners in
    candidate order so ties keep the lowest IDs and output IDs are ascending.
    """

    def __init__(self, histogram, lanes):
        self.histogram, self.lanes = histogram, lanes
        self.lane_ids = jnp.arange(lanes, dtype=jnp.int32)
        self.zero_vec = jnp.zeros(lanes, jnp.int32)

    def positions(self, i):
        return i * self.lanes + self.lane_ids

    def clear(self, size=_BLOCK_RADIX_BUCKETS):
        @plsc.parallel_loop(0, size, self.lanes, unroll=8)
        def _clear(i):
            self.histogram[pl.ds(i, self.lanes)] = self.zero_vec

    def add(self, bits):
        """Count the top 11 bits of the keys above -inf."""
        digits = (bits >> _BLOCK_RADIX_TOP_SHIFT).astype(jnp.int32)
        counts, last = plsc.scan_count(digits, mask=bits > ORDERED_NEG_INF)
        plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

    def stage_chunks(self, dest, start_chunk, chunks, values, unroll=8):
        """Stage ordered bits starting at `start_chunk` and accumulate counts."""

        @plsc.parallel_loop(0, chunks, unroll=unroll)
        def _stage(i):
            bits = _ordered_bits(values(i))
            dest[pl.ds((start_chunk + i) * self.lanes, self.lanes)] = bits.view(
                dest.dtype
            )
            self.add(bits)

    def prepare(self, dest, chunks, values, unroll=8):
        """Stage ordered bits and seed their top-digit histogram."""
        self.clear(1 << _BLOCK_RADIX_TOP_BITS)
        self.stage_chunks(dest, 0, chunks, values, unroll=unroll)

    def pivot(self, quota, size=_BLOCK_RADIX_BUCKETS, known_total=None):
        """The bucket holding the quota-th largest counted key."""
        histogram, lanes, zero_vec = self.histogram, self.lanes, self.zero_vec
        if known_total is None:

            @plsc.parallel_loop(0, size, lanes, carry=zero_vec, unroll=8)
            def sum_vec(i, acc):
                return acc + histogram[pl.ds(i, lanes)]

            total_vec = jnp.broadcast_to(plsc.cumsum(sum_vec)[-1], (lanes,))
            total = total_vec[0]
        else:
            total = known_total
            total_vec = jnp.full(lanes, total, jnp.int32)

        target_vec = total_vec - jnp.full(lanes, quota, jnp.int32)

        @plsc.parallel_loop(
            0, size, lanes, carry=(zero_vec, zero_vec, zero_vec), unroll=8
        )
        def coarse(i, state):
            running, chunk_idx, prev_run = state
            counts = histogram[pl.ds(i, lanes)]
            chunk_sum = jnp.broadcast_to(plsc.cumsum(counts)[-1], (lanes,))
            next_run = running + chunk_sum
            below = next_run <= target_vec
            chunk_idx = chunk_idx + below.astype(jnp.int32)
            prev_run = jnp.where(below, next_run, prev_run)
            return next_run, chunk_idx, prev_run

        _, chunk_idx_vec, prev_run_vec = coarse
        c_idx = jnp.minimum(chunk_idx_vec[0], size // lanes - 1)
        win = histogram[pl.ds(c_idx * lanes, lanes)]
        cum = prev_run_vec + plsc.cumsum(win)
        lane_off = plsc.all_reduce_population_count(cum <= target_vec)[0]
        b_lane = jnp.minimum(lane_off, lanes - 1)
        bucket = c_idx * lanes + b_lane
        is_b = self.lane_ids == b_lane
        count = plsc.cumsum(jnp.where(is_b, win, 0))[-1]
        cumulative = plsc.cumsum(jnp.where(is_b, cum, 0))[-1]
        return bucket, quota - (total - cumulative), total, count

    def threshold(self, values, chunks, quota):
        """The quota-th largest key; the top digit's histogram is filled."""
        lanes = self.lanes
        prefix, remaining, total, count = self.pivot(
            jnp.int32(quota), 1 << _BLOCK_RADIX_TOP_BITS
        )
        keep_all = total <= quota
        done = keep_all | (remaining == count)
        remaining_bits = jnp.int32(_BLOCK_RADIX_TOP_SHIFT)
        for shift, width in _BLOCK_RADIX_PASSES[1:]:
            nbuckets = 1 << width
            mask = nbuckets - 1

            def run_pass(state, shift=shift, width=width, nbuckets=nbuckets, mask=mask):
                pfx, rem, _, cnt = state
                self.clear(nbuckets)

                @plsc.parallel_loop(0, chunks, unroll=8)
                def _refine(i):
                    bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
                    match = (bits >> (shift + width)) == pfx.astype(jnp.uint32)
                    digits = ((bits >> shift) & mask if shift else bits & mask).astype(
                        jnp.int32
                    )
                    counts, last = plsc.scan_count(digits, mask=match)
                    plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

                bucket, next_rem, _, next_cnt = self.pivot(
                    rem, nbuckets, known_total=cnt
                )
                return (pfx << width) | bucket, next_rem, jnp.int32(shift), next_cnt

            prefix, remaining, remaining_bits, count = jax.lax.cond(
                done,
                lambda s: s,
                run_pass,
                (prefix, remaining, remaining_bits, count),
            )
            done |= remaining == count
        lower = prefix.astype(jnp.uint32) << remaining_bits.astype(jnp.uint32)
        floor = jnp.uint32(ORDERED_NEG_INF + 1)
        gate = jnp.where(keep_all, floor, jnp.maximum(lower, floor))
        return total, lower, gate, remaining, done

    def select(
        self,
        values,
        chunks,
        destination,
        ids=None,
        *,
        preserve_histogram=False,
        saved_histogram=None,
    ):
        quota = destination.shape[0]
        top_buckets = 1 << _BLOCK_RADIX_TOP_BITS
        if saved_histogram is not None:

            @plsc.parallel_loop(0, top_buckets, self.lanes, unroll=8)
            def _save(i):
                saved_histogram[pl.ds(i, self.lanes)] = self.histogram[
                    pl.ds(i, self.lanes)
                ]

        offsets = (
            range(0, top_buckets, self.lanes)
            if (preserve_histogram and saved_histogram is None)
            else ()
        )
        counts = [self.histogram[pl.ds(i, self.lanes)] for i in offsets]
        cutoff = self.threshold(values, chunks, quota)
        if saved_histogram is not None:

            @plsc.parallel_loop(0, top_buckets, self.lanes, unroll=8)
            def _restore(i):
                self.histogram[pl.ds(i, self.lanes)] = saved_histogram[
                    pl.ds(i, self.lanes)
                ]

        for i, count in zip(offsets, counts):
            self.histogram[pl.ds(i, self.lanes)] = count
        self.emit(values, chunks, quota, cutoff, destination, ids)
        return jnp.minimum(cutoff[0], quota)

    def emit(
        self, values, chunks, quota, selection, destination, ids=None, score_dst=None
    ):
        """Write `ids(i)` (default: positions) of the selected keys, -1 after."""
        lanes, ids = self.lanes, ids or self.positions
        total, lower, gate, remaining, done = selection

        @plsc.parallel_loop(
            jnp.minimum(total // lanes * lanes, quota), quota, lanes, unroll=4
        )
        def _initialize(i):
            destination[pl.ds(i, lanes)] = jnp.full(lanes, -1, jnp.int32)
            if score_dst is not None:
                score_dst[pl.ds(i, lanes)] = jnp.full(lanes, BITS_NEG_INF, jnp.int32)

        def store(i, count, selected):
            ranks = plsc.cumsum(selected.astype(jnp.int32))
            plsc.store_scatter(destination, [count + ranks - 1], ids(i), mask=selected)
            if score_dst is not None:
                bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
                sign = jnp.uint32(FP32_SIGN_BIT)
                raw = jnp.where((bits & sign) != 0, bits ^ sign, ~bits)
                plsc.store_scatter(
                    score_dst, [count + ranks - 1], raw.view(jnp.int32), mask=selected
                )
            return count + plsc.all_reduce_population_count(selected)

        @plsc.parallel_loop(
            0, jnp.where(done, chunks, 0), carry=self.zero_vec, unroll=8
        )
        def _emit_whole(i, count):
            bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            return store(i, count, bits >= gate)

        @plsc.parallel_loop(
            0,
            jnp.where(done, 0, chunks),
            carry=(self.zero_vec, self.zero_vec),
            unroll=4,
        )
        def _emit_ranked(i, state):
            count, ties = state
            bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            equal = bits == lower
            ranks = plsc.cumsum(equal.astype(jnp.int32)) + ties
            selected = (bits > lower) | (equal & (ranks <= remaining))
            return store(i, count, selected), ties + plsc.all_reduce_population_count(
                equal
            )


def _paired_order(rows, heads, *, features=False, sublanes=None, width=None):
    order = rows.reshape(-1, 2, heads // 2, rows.shape[-1]).transpose(2, 1, 0, 3)
    val = order.reshape(rows.shape).astype(rows.dtype if features else jnp.bfloat16)
    if not features and sublanes is not None and width is not None:
        vec = 2 * sublanes
        val = jnp.broadcast_to(
            val.reshape(-1, vec, 1), (val.shape[0] // vec, vec, width)
        )
    return val


def _paired_operands(x, plan, heads, *, features=False, sublanes=None, width=None):
    pad = x.shape[-1] if features else 0
    low = jnp.pad(x, ((0, 0), (0, pad)))
    high = jnp.pad(x, ((0, 0), (pad, 0)))
    cache = {}
    out = []
    for _, left, right in plan:
        key = (left, right.start, right.stop)
        if key not in cache:
            start, end = right.start * heads, right.stop * heads
            rows = jnp.concatenate((low[: left * heads], high[start:end]))
            cache[key] = _paired_order(
                rows, heads, features=features, sublanes=sublanes, width=width
            )
        out.append(cache[key])
    return tuple(out)


def _paired_scores(products, weights, heads, sublanes):
    """Reduce two sublane vectors at a time, then fold each query's partial sums."""
    p = products.reshape(-1, 2 * sublanes, products.shape[-1])
    w = (
        weights
        if weights.shape == p.shape
        else jnp.broadcast_to(weights.reshape(*p.shape[:2], 1), p.shape)
    )
    total = reduce(jnp.add, p.astype(jnp.float32) * w.astype(jnp.float32))
    rows = products.shape[0] // heads
    if rows < sublanes:
        summed = total[:sublanes] + total[sublanes:]
        for bit in reversed(range((sublanes // rows).bit_length() - 1)):
            summed = summed + pltpu.roll(summed, rows << bit, axis=0)
        return summed[:rows]
    return reduce(jnp.add, jnp.split(total, total.shape[0] // rows))


def _dma_rows_bulk(
    src,
    dst,
    sem,
    count,
    wait=False,
    src_start=0,
    dst_start=0,
    size=None,
    block_rows=0,
):
    cols = slice(None) if size is None else pl.ds(0, size)
    if (
        block_rows
        and not sem.shape
        and src.ndim == 2
        and src_start == 0
        and src.shape[0] == block_rows
        and dst.shape[0] >= block_rows
    ):
        aligned = ((dst_start % block_rows) == 0) & (count == block_rows)

        def bulk():
            source = src.at[pl.ds(0, block_rows), cols]
            target = dst.at[
                pl.ds(pl.multiple_of(dst_start, block_rows), block_rows), cols
            ]
            dma = pltpu.make_async_copy(source, target, sem)
            (dma.wait if wait else dma.start)()

        def single():
            common._dma_rows(
                src,
                dst,
                sem,
                count,
                wait=wait,
                src_start=src_start,
                dst_start=dst_start,
                size=size,
            )

        lax.cond(aligned, bulk, single)
        return
    common._dma_rows(
        src,
        dst,
        sem,
        count,
        wait=wait,
        src_start=src_start,
        dst_start=dst_start,
        size=size,
    )


def _lane_grid(rows: int) -> jax.Array:
    return jnp.broadcast_to(jnp.arange(PAGE_RECORDS), (rows, PAGE_RECORDS))


def _gather_lanes(values, indices):
    dnums = lax.GatherDimensionNumbers(
        (), (1,), (1,), operand_batching_dims=(0,), start_indices_batching_dims=(0,)
    )
    return lax.gather(
        values,
        indices[..., None],
        dnums,
        (1, 1),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _stage_merge(pairs, even, idx):
    stays = [jnp.where(even, a, b) for a, b in pairs]
    perms = [_gather_lanes(jnp.where(even, b, a), idx) for a, b in pairs]
    return [jnp.maximum(s, p) for s, p in zip(stays, perms, strict=True)]


def _store_maxima(k, slot, page, step):
    blk, lanes = k.block, _lane_grid(k.q_tile)

    def merge(p, size):
        if size == 1:
            return k.scores[slot, :, pl.ds(p * PAGE_RECORDS, PAGE_RECORDS)]
        h = size // 2
        return _stage_merge(
            [(merge(p, h), merge(p + h, h))], (lanes & h) == 0, lanes ^ h
        )[0]

    vals = merge(page, step)
    for bit in range(step.bit_length() - 1, blk.bit_length() - 1):
        vals = jnp.maximum(vals, pltpu.roll(vals, 1 << bit, axis=1))
    cnt = PAGE_RECORDS // blk
    ends = lanes % cnt * blk + blk - step + lanes // cnt % step
    mask = lanes // (step * cnt) == page % blk // step
    dst = k.maxima.at[slot, :, pl.ds(page // blk * PAGE_RECORDS, PAGE_RECORDS)]
    pltpu.store(dst, _gather_lanes(vals, ends), mask=mask)


def _reduce_maxima_block8(parts, lanes):
    """Reduce 8 score pages (1024 keys) in stage-batched 4->2->2 XLU order."""
    cnt = PAGE_RECORDS // 8
    idx_x = (lanes % cnt) * 8 + (lanes // cnt)
    r1 = _stage_merge(
        [(parts[i], parts[i + 1]) for i in range(0, 8, 2)], (lanes & 1) == 0, lanes ^ 1
    )
    r2 = _stage_merge([(r1[0], r1[1]), (r1[2], r1[3])], (lanes & 2) == 0, lanes ^ 2)
    even4 = (lanes & 4) == 0
    return jnp.maximum(
        _gather_lanes(jnp.where(even4, r2[0], r2[1]), idx_x),
        _gather_lanes(jnp.where(even4, r2[1], r2[0]), idx_x ^ 4),
    )


def _detect_resident(
    offsets, lengths, begin, end, q_tile, num_reqs=None, min_active_len=0
):
    """Return True when any request has active queries beyond its first group."""

    def _has_multi_group(r, found):
        lo = jnp.clip(offsets[r], begin, end)
        hi = jnp.clip(offsets[r + 1], begin, end)
        start = jnp.where(
            (hi - lo > q_tile) & jnp.logical_not(found),
            lo + q_tile,
            hi,
        )
        return lax.fori_loop(
            start, hi, lambda i, ok: ok | (lengths[i] > min_active_len), found
        )

    limit = offsets.shape[0] - 1 if num_reqs is None else num_reqs
    return lax.fori_loop(0, limit, _has_multi_group, jnp.bool_(False))


def _fused_key_tile(width: int, page_size: int, cap: int, info: pltpu.TpuInfo) -> int:
    """Align TPU v7 key tiles to 4-fragment groups (1024 keys) for fused scoring."""
    granularity = _GROUP * info.mxu_column_size
    alignment = math.lcm(page_size, granularity)
    page_rows = (PAGE_ROWS * page_size + PAGE_RECORDS - 1) // PAGE_RECORDS
    cap = cap * PAGE_ROWS * page_size // (PAGE_RECORDS * page_rows)
    capped = max(alignment, cap // alignment * alignment)
    tiles = max(1, (width + capped - 1) // capped)
    per_tile = (width + tiles - 1) // tiles
    return max(alignment, (per_tile + alignment - 1) // alignment * alignment)


def _sc_push_dma(src, dst, sem):
    """Create a SparseCore VMEM->HBM push-stream DMA tracked via source semaphore."""
    # SparseCore push streams ignore destination semaphores; tracking completion
    # via `src_sem` ensures `wait()` blocks until VMEM reads finish (wait_read)
    # and HBM writes land (wait_write) before VMEM reuse or kernel exit.
    return _dma(src, dst, None, src_sem=sem)


def _sc_push_acopy(src, dst, sem):
    """Start a SparseCore VMEM->HBM push-stream DMA tracked via source semaphore."""
    cp = _sc_push_dma(src, dst, sem)
    cp.start()
    return cp


class _ScPlan(NamedTuple):
    bw: int
    blocks: int
    flim: int
    fblk: int
    resident: bool
    buffers: int
    bkeys: int
    fetched_words: int
    saved_hist_words: int
    keys_words: int
    limit_words: int
    fixed_words: int


class _GvrScPlan(NamedTuple):
    use_wide: bool
    key_tile: int
    full_hbm_tiles: int
    rem_hbm: int
    capacity: int
    compact_watermark: int
    out_stride: int
    limit_words: int
    explicit_vmem_bytes: int


class _Plan(NamedTuple):
    info: pltpu.TpuInfo
    sc_cores: int
    sc_subcores: int
    sc_lanes: int
    sc_vmem_bytes: int
    tile: int
    key_tile: int
    plan: list[Any]
    capacity: int
    stride: int
    ring_rows: int
    wrap: bool
    given: bool
    sel_block: int
    max_block: int
    sp: _ScPlan | None
    gvr_sp: _GvrScPlan | None = None


def _v(n: int, dt=_i32):
    return _VMEM((n,), dt)


def _s(n: int):
    return _SMEM((n,), _i32)


def _align(n: Any, a: int) -> Any:
    return pl.cdiv(n, a) * a


def _pad_1d(x: jax.Array, align: int, fill: int = 0) -> jax.Array:
    n = x.shape[0]
    padded = _align(max(n, 1), align)
    return x if padded == n else jnp.pad(x, (0, padded - n), constant_values=fill)


def _default_blocks(k: int, lanes: int) -> int:
    return _align(k + 1, lanes)


def _chunk_size(width: int) -> int:
    return math.gcd(width, 8192)


def _poll_until(read_fn, target, init_reps, *, strict: bool = False):
    """Read-first exponential backoff poll (0.5 -> 2 us) until condition holds."""
    cond = (lambda s: s[0] <= target) if strict else (lambda s: s[0] < target)

    def step(s):
        pl.loop(0, s[1])(lambda _: pl.delay(_POLL_DELAY_NS))
        return read_fn(), jnp.minimum(s[1] * 2, _POLL_MAX_REPS)

    return lax.while_loop(cond, step, (read_fn(), init_reps))[0]


def _sc_plan(
    info: pltpu.TpuInfo,
    rows: int,
    width: int,
    k: int,
    bsz: int,
    mblk: int | None,
    pub_fine: int,
    publish: int = 0,
    wrap: bool = False,
    return_scores: bool = False,
) -> _ScPlan | None:
    """Plan SparseCore VMEM layout for resident, given-maxima, or folded selection."""
    sc = info.sparse_core
    if sc is None or min(rows, bsz, k) < 1 or k >= width or min(publish, pub_fine) < 0:
        return None
    lanes, align = sc.num_lanes, info.num_lanes
    if lanes % bsz or width % align or k % align or publish % lanes or pub_fine % lanes:
        return None
    bw = _align(pl.cdiv(width, bsz), align)
    flim = _default_blocks(k, lanes)
    blocks, fblk, chunk = flim, bsz, _chunk_size(width)
    if mblk is not None:
        fold = bsz // mblk
        if bsz % mblk or fold & (fold - 1):
            return None
        if fold > 1:
            if fold * _chunk_size(bw) > 2 * chunk:
                return None
            if pub_fine:
                if fold > mblk:
                    return None
                blocks, fblk = max(pub_fine, flim), mblk
    if blocks * fblk >= width:
        return None
    cands, fine = flim * fblk, fblk != bsz
    unit = math.lcm(align, lanes * fblk)
    bkeys = min(_align(cands, unit), max(unit, _FETCH_BATCH_TARGET_KEYS // unit * unit))
    fetched = max(2 * bkeys, blocks * (bsz // fblk) if fine else 0)
    saved = _BLOCK_RADIX_BUCKETS if publish else lanes
    pub_k = _align(blocks, align) + publish if fine and 0 < publish < flim else publish
    use_compact_res = not publish and not fine and bsz > 1
    cands_pad = cands + lanes if use_compact_res else cands
    kwords, lwords = max(blocks, cands_pad, pub_k), _align(rows, align)
    ctrl = 2 * align if wrap else align
    out_score_words = k if return_scores else lanes
    fixed = (
        _BLOCK_RADIX_BUCKETS
        + saved
        + blocks
        + kwords
        + k
        + out_score_words
        + lwords
        + ctrl
    )
    for res in (True, False) if mblk is None else (False,):
        if not res and chunk % (lanes * bsz):
            continue
        res_fw = cands_pad if (res and use_compact_res) else lanes
        for bufs in (2, 1):
            swords = bufs * width + res_fw if res else 2 * chunk + fetched
            if 4 * (fixed + bufs * bw + swords) <= sc.vmem_capacity_bytes:
                fw = res_fw if res else fetched
                a = (bw, blocks, flim, fblk, res, bufs)
                return _ScPlan(*a, bkeys, fw, saved, kwords, lwords, fixed)
    return None


def _gvr_sc_plan(
    info: pltpu.TpuInfo,
    rows: int,
    width: int,
    k: int,
    wrap: bool = False,
    *,
    return_scores: bool = False,
) -> _GvrScPlan | None:
    """Plan SparseCore VMEM layout for the GVR-V2 self-tightening ring consumer."""
    sc = info.sparse_core
    if sc is None or sc.num_lanes != _GVR_SC_LANES:
        return None
    align = info.num_lanes
    if align != _GVR_HBM_ALIGN or min(rows, k) < 1 or k >= width:
        return None
    if width % align or k % align:
        return None
    use_wide = width > _GVR_WIDE_CAPACITY
    if use_wide:
        key_tile = min(width, _GVR_WIDE_KEY_TILE)
        capacity = _GVR_WIDE_CAPACITY
        compact_watermark = capacity - key_tile
        # In-flight compaction keeps cnt <= k <= compact_watermark before each
        # tile so cnt + key_tile <= capacity is guaranteed with zero overflow.
        if k > compact_watermark:
            return None
    else:
        key_tile = min(width, _GVR_SHORT_KEY_TILE)
        capacity = max(_align(width, _GVR_SC_LANES), _GVR_SC_LANES)
        compact_watermark = capacity
    full_hbm_tiles = width // key_tile
    rem_hbm = width - full_hbm_tiles * key_tile
    out_stride = _align(k + _GVR_SC_LANES, align)
    limit_words = _align(rows, align)
    ctrl_words = 2 * align if wrap else align
    words = (
        _GVR_DMA_BANKS * key_tile
        + (capacity + _GVR_SC_LANES)
        + _GVR_RADIX_BINS
        + 2 * out_stride
        + (2 * out_stride if return_scores else 0)
        + ((capacity + _GVR_SC_LANES) + out_stride if use_wide else 0)
        + limit_words
        + ctrl_words
    )
    vmem_bytes = 4 * words
    max_bytes = (sc.vmem_capacity_bytes * _GVR_VMEM_NUM) // _GVR_VMEM_DEN
    if vmem_bytes > max_bytes:
        return None
    return _GvrScPlan(
        use_wide=use_wide,
        key_tile=key_tile,
        full_hbm_tiles=full_hbm_tiles,
        rem_hbm=rem_hbm,
        capacity=capacity,
        compact_watermark=compact_watermark,
        out_stride=out_stride,
        limit_words=limit_words,
        explicit_vmem_bytes=vmem_bytes,
    )


def _ring_geometry(
    tokens: int, capacity: int, sc_num_cores: int, sc_num_subcores: int
) -> tuple[int, int, bool]:
    """Return ``(stride, ring_rows, use_ring_wrap)`` bounded by 512 MiB."""
    stride = sc_num_cores * sc_num_subcores
    if tokens * capacity <= FUSED_SCORE_ELEMENTS:
        return stride, tokens, False
    max_rows = (FUSED_SCORE_ELEMENTS // capacity) // stride * stride
    if max_rows < 2 * stride:
        return 0, 0, False
    return stride, min(max_rows, _MAX_RING_WAVES * stride), True


def _selection_and_ring_plan(
    tokens: int,
    width: int,
    topk: int,
    maxima_block: int,
    publish: int,
    query_size: int,
    layout: PackedFP8Layout,
    *,
    return_scores: bool = False,
    sc_consumer: str = "auto",
) -> _Plan | None:
    """Validate fused TC+SC support and compute shared ring & kernel geometry."""
    if sc_consumer not in _VALID_SC_CONSUMERS:
        raise ValueError(
            f"Unknown sc_consumer {sc_consumer!r}; expected one of "
            f"{sorted(_VALID_SC_CONSUMERS)}."
        )
    if jax.default_backend() != "tpu":
        return None
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if info.generation != 7 or sc is None or min(tokens, width) < 1:
        return None
    if layout.page_size % PAGE_RECORDS or maxima_block < 0:
        return None

    tile = tuned.paged_mqa_query_tile(query_size, 32)
    tile += int(tile > 1 and tile % 2)
    kt = _fused_key_tile(width, layout.page_size, PACKED_FP8_MQA_CONFIG.key_tile, info)
    mxu, sub = info.mxu_column_size, info.num_sublanes
    slots, ok, inner = mxu // 32, (mxu, sub) == (256, 8), max(0, 2 * tile - mxu // 32)
    aligned = kt % (_GROUP * mxu) == 0
    plan: list[Any] = []
    if ok and aligned and (tile == 1 or tile % 2 == 0) and 2 * inner <= slots:
        pairs = zip(_OUTER, _INNER)
        plan = [(p, tile, slice(inner, tile)) for p in pairs]
        if inner:
            plan.append((_INNER, inner, slice(0, inner)))
    if not (plan or (ok and aligned and tile == slots)):
        return None

    cap = _align(width, kt)
    stride, ring, wrap = _ring_geometry(tokens, cap, sc.num_cores, sc.num_subcores)
    if ring == 0:
        return None

    want_gvr = sc_consumer == "gvr" or (
        sc_consumer == "auto"
        and publish == 0
        and (not return_scores or _GVR_DEFAULT_FOR_RETURN_SCORES)
    )
    if want_gvr and publish == 0:
        gvr_sp = _gvr_sc_plan(
            info, tokens, cap, topk, wrap, return_scores=return_scores
        )
        if gvr_sp is not None:
            return _Plan(
                info=info,
                sc_cores=sc.num_cores,
                sc_subcores=sc.num_subcores,
                sc_lanes=sc.num_lanes,
                sc_vmem_bytes=sc.vmem_capacity_bytes,
                tile=tile,
                key_tile=kt,
                plan=plan,
                capacity=cap,
                stride=stride,
                ring_rows=ring,
                wrap=wrap,
                given=False,
                sel_block=0,
                max_block=0,
                sp=None,
                gvr_sp=gvr_sp,
            )
    if sc_consumer == "gvr":
        return None

    if (
        maxima_block < 1
        or (maxima_block & (maxima_block - 1))
        or PAGE_RECORDS % maxima_block
    ):
        return None

    def try_plan(bsz, mblk, pf):
        return _sc_plan(
            info,
            tokens,
            cap,
            topk,
            bsz,
            mblk,
            pf,
            publish,
            wrap,
            return_scores=return_scores,
        )

    res = try_plan(maxima_block, None, 0)
    if res is not None and res.resident:
        sp, sblk, given = res, maxima_block, False
    else:
        sp, sblk, given = None, 0, True
        for sz in (maxima_block, 2 * maxima_block):
            cand = try_plan(sz, maxima_block, publish)
            if cand is not None:
                sp, sblk = cand, sz
                break
        if sp is None or kt % (maxima_block * info.num_lanes) != 0:
            return None
    return _Plan(
        info=info,
        sc_cores=sc.num_cores,
        sc_subcores=sc.num_subcores,
        sc_lanes=sc.num_lanes,
        sc_vmem_bytes=sc.vmem_capacity_bytes,
        tile=tile,
        key_tile=kt,
        plan=plan,
        capacity=cap,
        stride=stride,
        ring_rows=ring,
        wrap=wrap,
        given=given,
        sel_block=sblk,
        max_block=maxima_block,
        sp=sp,
        gvr_sp=None,
    )


def is_supported(
    tokens: int,
    width: int,
    topk: int,
    maxima_block: int,
    publish: int,
    query_size: int,
    layout: PackedFP8Layout,
    *,
    return_scores: bool = False,
    sc_consumer: str = "auto",
) -> bool:
    """Return True when fused persistent TC+SC scoring and top-k is supported."""
    return (
        _selection_and_ring_plan(
            tokens,
            width,
            topk,
            maxima_block,
            publish,
            query_size,
            layout,
            return_scores=return_scores,
            sc_consumer=sc_consumer,
        )
        is not None
    )


def can_skip_short_rows(topk: int, maxima_block: int, publish: int) -> bool:
    """Return True when short rows (length <= topk) fit within published blocks."""
    return not publish or pl.cdiv(topk, maxima_block) <= publish


# ---------------------------------------------------------------------------
# TensorCore persistent scorer (self-contained)
# ---------------------------------------------------------------------------


class _FusedDenseKernel:
    """Persistent packed FP8 scorer writing into a shared HBM ring for SparseCore."""

    def __init__(self, smem, inputs, refs, meta, ready, ack):
        (
            tiling,
            p,
            layout,
            block,
            row_shift,
            tokens,
            num_reqs,
            skip_short,
            ue8m0_scale,
        ) = meta
        self.config, self.layout, self.block = tiling, layout, block
        self.plan, self.trim, self.ue8m0_scale = p.plan, True, ue8m0_scale
        self.resident: bool | jax.Array = False
        self.q, weights, raw_pool, self.table = inputs
        self.pool = tuple(
            bank.bitcast(jnp.int32).reshape(
                bank.shape[0] * layout.page_rows, PAGE_RECORDS
            )
            if bank.ndim == 4
            else bank
            for bank in raw_pool
        )
        self.out, *extra, (buffers, semaphores) = refs
        self.queries, keys, self.scores = buffers[:3]
        self.counts, self.pages = buffers[3:5]
        self.read_sem, self.write_sem, self.q_sem, self.page_sem = semaphores[:4]
        buf_idx, sem_idx = 5, 4
        if block:
            self.maxima, self.maxima_out, self.maxima_sem = (
                buffers[buf_idx],
                extra[0],
                semaphores[sem_idx],
            )
            buf_idx += 1
            sem_idx += 1
        if self.plan:
            self.sanitize_buf = buffers[buf_idx]
            self.sanitize_sem = semaphores[sem_idx]
        else:
            self.sanitize_buf = None
            self.sanitize_sem = None
        self.weights = pltpu.annotate(weights, no_store=True)
        self.keys = pltpu.annotate(keys, no_store=True)
        self.tokens, self.heads, self.dim = self.q.shape
        self.lengths = smem[1]
        self.valid_pages, self.row_shift = smem[3], row_shift
        self.q_tile, self.key_tile = tiling.query_tile, tiling.key_tile
        self.page_count = self.table.shape[-1]
        self.score_cols = self.table.shape[1] * self.key_tile
        self.tiles = self.table.shape[1]
        self.mxu_size, self.sublanes = p.info.mxu_column_size, p.info.num_sublanes
        self.fragments = self.key_tile // self.mxu_size
        self.parts, self.lanes = layout.page_size // PAGE_RECORDS, p.info.num_lanes
        self.tile_pages = self.key_tile // layout.page_size
        self.frag_parts = self.mxu_size // PAGE_RECORDS
        self.group_parts = _GROUP * self.frag_parts
        self.transfers = [(self.scores, self.out, self.write_sem)]
        if block:
            self.transfers.append((self.maxima, self.maxima_out, self.maxima_sem))
        self.issue_step = tuned.PACKED_FP8_DENSE_SHORT_KEY_TILE // self.mxu_size

        self.num_reqs, self.ring_rows, self.stride = num_reqs, p.ring_rows, p.stride
        self.ring_waves, self.wrap = p.ring_rows // p.stride, p.wrap
        self.skip_short = skip_short
        self.rdy_h, self.rdy_s, self.rdy_sem = ready
        self.ack_h, self.ack_v, self.ack_sem = ack
        self.begin, self.end = _i32(0), _i32(tokens)
        self.query_bounds = smem[0], self.q_tile, self.end

    def page_record(self, i, slot):
        return self.pages[slot * self.page_count + i]

    def copy_queries(self, query, slot, wait=False):
        dst = self.queries.at[pl.ds(slot * self.q_tile, self.q_tile)]
        clear = not wait and query.count < self.q_tile
        pl.when(clear)(lambda: dst.set(jnp.zeros(dst.shape, dst.dtype)))
        src = self.q.at[pl.ds(query.start, query.count)]
        dst = self.queries.at[pl.ds(slot * self.q_tile, query.count)]
        dma = pltpu.make_async_copy(src, dst, self.q_sem.at[slot])
        pl.when(query.count > 0)(dma.wait if wait else dma.start)

    def output_width(self, buf, fragments):
        keys = fragments * self.mxu_size
        if buf is self.scores:
            return keys
        return pl.cdiv(pl.cdiv(keys, self.block), self.lanes) * self.lanes

    def wait_slot(self, slot, rows):
        """Wait once for every row that signalled the shared output slot."""
        count = self.counts[4 + slot]
        for buf, _, writes in self.transfers:
            width = self.output_width(buf, count)
            ref = buf.at[slot, pl.ds(0, rows), pl.ds(0, width)]
            pl.when(rows > 0)(pltpu.make_async_copy(ref, ref, writes.at[slot]).wait)

    def load_pages(self, first, count, page_slot, slot, limit=None):
        rows = self.layout.page_rows
        for delta in range(count):
            i = first + delta
            record = self.page_record(i, page_slot)
            mask = 0x7FFFFFFF & -(1 << self.row_shift)
            address = lax.shift_right_logical(record & mask, jnp.int32(self.row_shift))
            high = (record < 0).astype(jnp.int32)
            size = rows if limit is None else jnp.where(i < limit, rows, 1)
            banks = [bank.at[pl.ds(address, size)] for bank in self.pool]
            dst = self.keys.at[slot, pl.ds(i * rows, size)]
            src = banks[0] if len(banks) == 1 else pl.select_ref(high, *banks)
            pltpu.make_async_copy(src, dst, self.read_sem.at[slot]).start()

    def wait_keys(self, slot, pages, extra_rows=0):
        src = self.keys.at[slot, pl.ds(0, pages * self.layout.page_rows + extra_rows)]
        pltpu.make_async_copy(src, src, self.read_sem.at[slot]).wait()

    def row_length(self, row):
        raw = self.lengths[row]
        return jnp.where(raw <= self.skip_short, 0, raw) if self.skip_short > 0 else raw

    def rows(self, query):
        for i in range(self.q_tile):
            row = jnp.minimum(query.start + i, self.tokens - 1)
            yield row, jnp.where(i < query.count, self.row_length(row), 0)

    def limit(self, query):
        length = reduce(jnp.maximum, (n for _, n in self.rows(query)), jnp.int32(0))
        return jnp.minimum(length, self.score_cols)

    def next_query(self, query):
        offsets, tile_size, end = self.query_bounds
        start = query.start + query.count
        req = lax.while_loop(
            lambda r: (r < self.num_reqs - 1) & (start >= offsets[r + 1]),
            lambda r: r + 1,
            query.page_row,
        )
        cnt = jnp.minimum(tile_size, jnp.minimum(offsets[req + 1], end) - start)
        return common.QueryTile(start, cnt, req)

    def drain_q_slot(self, q_slot):
        for s in (2 * q_slot, 2 * q_slot + 1):
            self.wait_slot(s, self.counts[s])
            self.counts[s] = _i32(0)

    def publish_ready(self, ready_count, inflight, *, wait: bool = False):
        cp = _dma(self.rdy_s, self.rdy_h, self.rdy_sem)
        pl.when(inflight)(cp.wait)
        self.rdy_s[0] = ready_count
        cp.start()
        if wait:
            cp.wait()
        return jnp.bool_(not wait)

    def wait_ring_space(self, query, prev_q, ready_in, min_ack):
        if not self.wrap:
            return ready_in, min_ack
        assert (
            self.ack_h is not None
            and self.ack_v is not None
            and self.ack_sem is not None
        )
        need = ((query.start + query.count - 1) // self.stride) - self.ring_waves + 1

        def do_wait(state):
            inflight, _ = state

            def read_ack():
                _acopy(self.ack_h, self.ack_v, self.ack_sem).wait()
                return jnp.min(self.ack_v[:, 0])

            # Check ack before draining the previous query slot so non-wrapping
            # waves stay overlapped; if behind, flush ready first to avoid deadlock.
            first = read_ack()

            def drain_and_poll(cur):
                self.drain_q_slot(prev_q)
                cur = self.publish_ready(query.start, cur, wait=True)
                return cur, _poll_until(read_ack, need, _i32(1))

            return lax.cond(
                first >= need, lambda c: (c, first), drain_and_poll, inflight
            )

        return lax.cond(
            (query.count > 0) & (need > min_ack),
            do_wait,
            lambda s: s,
            (ready_in, min_ack),
        )

    def run(self):
        z = _i32(0)
        q0 = self.next_query(common.QueryTile(self.begin, z, z))
        q1 = self.next_query(q0)
        groups = (q0, q1, self.next_query(q1))
        for s in range(self.counts.shape[0]):
            self.counts[s] = z
        if self.sanitize_buf is not None:
            sb = self.sanitize_buf
            sb[0] = jnp.zeros(sb.shape[1:], sb.dtype)
        if self.tiles == 1:
            dargs = (
                self.query_bounds[0],
                self.lengths,
                self.begin,
                self.end,
                self.q_tile,
            )
            self.resident = _detect_resident(
                *dargs, num_reqs=self.num_reqs, min_active_len=self.skip_short
            )
        self.copy_queries(q0, 0)
        state = (*groups, tuple(map(self.limit, groups)), z, z, z, jnp.bool_(False), z)
        final = lax.while_loop(
            lambda s: s[0].start < self.end,
            lambda s: _FusedQueryBlock(self, s[:-2]).run_fused(s[-2], s[-1]),
            state,
        )
        pl.loop(0, 4)(lambda s: self.wait_slot(s, self.counts[s]))
        self.publish_ready(self.end, final[-2], wait=True)


class _FusedQueryBlock(common.DenseQueryBlock):
    """Score each tile with unmasked coarse+fine windows, VMEM fixups, and ring sync."""

    def __init__(self, kernel: _FusedDenseKernel, state):
        *groups, limits = state[:-3]
        self.groups = (*groups, kernel.next_query(groups[-1]))
        self.limits = (*limits, kernel.limit(self.groups[-1]))
        self.ends = tuple(accumulate(pl.cdiv(n, kernel.key_tile) for n in self.limits))
        self.tile_count, _, self.total_tiles, self.table_tiles = self.ends
        super().__init__(kernel, state)

    @property
    def _fk(self) -> _FusedDenseKernel:
        return cast(_FusedDenseKernel, self.k)

    def key_slot(self, tile):
        k = self._fk
        slot = (self.tile_base + tile) % k.keys.shape[0]
        return jnp.where(k.resident, 0, slot) if k.tiles == 1 else slot

    def prefetch_slot(self, tile):
        return (self.tile_base + tile + 2) % self._fk.keys.shape[0]

    def owner(self, future):
        """Request row, local tile, and number of live pages for a future transfer."""
        rows = (q.page_row for q in self.groups)
        choices = tuple(zip(rows, (0, *self.ends), self.limits))
        owner = choices[-1]
        for end, choice in zip(self.ends[-2::-1], choices[-2::-1]):
            owner = jax.tree.map(partial(jnp.where, future < end), choice, owner)
        row, start, limit = owner
        tile = future - start
        return (
            row,
            tile,
            pl.cdiv(self.live_keys(tile, limit), self._fk.layout.page_size),
        )

    def live_keys(self, tile, limit):
        return jnp.clip(limit - tile * self._fk.key_tile, 0, self._fk.key_tile)

    def prefill(self, tile, pages, first=0, *, wait=True):
        k = self._fk
        if wait:
            self.load_table(tile, wait=True)
        page_slot, slot = self.page_slot(tile), self.key_slot(tile)
        load = partial(k.load_pages, page_slot=page_slot, slot=slot)
        lanes = k.sublanes
        chunks = jnp.maximum(0, pages - first) // lanes
        lax.fori_loop(0, chunks, lambda i, _: load(first + i * lanes, lanes), None)
        lax.fori_loop(first + chunks * lanes, pages, lambda i, _: load(i, 1), None)
        if k.tiles == 1:
            pl.when(k.resident & (pages > first))(
                partial(k.wait_keys, slot, pages - first)
            )

    def key_rows(self, tile, part, field, count):
        """In a page of P parts, row field * P + part starts a strided field load."""
        k = self._fk
        page, part = divmod(self.part + part, k.parts)
        start = self.key_row + (page * k.layout.page_rows + field * k.parts + part)
        return k.keys[self.key_slot(tile), pl.ds(start, count, k.parts)]

    def _for_each_invalid_page(self, tile, first_invalid, pages, action):
        """Invoke `action(p)` for invalid (-1) pages in [first_invalid, pages)."""
        k, p_slot = self._fk, self.page_slot(tile)
        chunk = _INVALID_SCAN_CHUNK
        span = jnp.maximum(0, pages - first_invalid)
        n_chunks = span // chunk
        tail_start = first_invalid + n_chunks * chunk

        @pl.loop(0, n_chunks)
        def scan_chunk(c):
            base = first_invalid + c * chunk
            recs = [k.page_record(base + i, p_slot) for i in range(chunk)]
            all_valid = (reduce(lax.bitwise_and, recs) & 2) != 0

            @pl.when(jnp.logical_not(all_valid))
            def handle_chunk():
                for i in range(chunk):
                    p = base + i
                    pl.when((recs[i] & 2) == 0)(partial(action, p))

        @pl.loop(tail_start, pages)
        def scan_tail(p):
            pl.when((k.page_record(p, p_slot) & 2) == 0)(partial(action, p))

    def sanitize_keys(self, tile, pages, first_invalid):
        """Zero invalid, partial-tail, and last-group unread keys via DMA.

        Packed 3-dot plans pair two fragments along the contracting dimension, so
        an FP8 NaN in an invalid or past-live key would poison its visible partner.
        Using VMEM-to-VMEM DMAs keeps `k.keys` store-free (`no_store=True`).
        """
        k = self._fk
        if not k.plan:
            return
        assert k.sanitize_buf is not None and k.sanitize_sem is not None
        slot = self.key_slot(tile)
        page_rows = k.layout.page_rows
        key_rows = (PAGE_ROWS - 1) * k.parts
        zero_ref = k.sanitize_buf.at[0]
        sem = k.sanitize_sem.at[0]

        def zero_page_at(p):
            dst = k.keys.at[slot, pl.ds(p * page_rows, key_rows)]
            dma = pltpu.make_async_copy(zero_ref, dst, sem)
            dma.start()
            dma.wait()

        pl.when(first_invalid < pages)(
            partial(
                self._for_each_invalid_page, tile, first_invalid, pages, zero_page_at
            )
        )

        tail = self.live % k.layout.page_size

        @pl.when(tail > 0)
        def zero_partial_page():
            p_last = self.live // k.layout.page_size
            part_id = (jnp.arange(key_rows) % k.parts)[:, None]
            valid = part_id * PAGE_RECORDS + jnp.arange(PAGE_RECORDS)[None, :] < tail
            dst = k.keys.at[slot, pl.ds(p_last * page_rows, key_rows)]
            scratch = k.sanitize_buf.at[1]
            scratch.set(jnp.where(valid, dst[...], 0))
            dma = pltpu.make_async_copy(scratch, dst, sem)
            dma.start()
            dma.wait()

        group_keys = _GROUP * k.mxu_size
        group_end_pages = pl.cdiv(self.live, group_keys) * (
            group_keys // k.layout.page_size
        )

        @pl.loop(pages, group_end_pages)
        def zero_group_tail(p):
            zero_page_at(p)

    def _recompute_maxima_group(self, slot, first_part):
        k = self._fk
        if k.block == 8 and k.group_parts == 8:
            parts = tuple(
                k.scores[slot, :, pl.ds((first_part + i) * PAGE_RECORDS, PAGE_RECORDS)]
                for i in range(8)
            )
            dst = k.maxima.at[
                slot, :, pl.ds(first_part // 8 * PAGE_RECORDS, PAGE_RECORDS)
            ]
            dst[...] = _reduce_maxima_block8(parts, _lane_grid(k.q_tile))
        else:
            step = min(k.block, k.group_parts, 4)
            for i in range(0, k.group_parts, step):
                _store_maxima(k, slot, first_part + i, step)

    def _on_store_complete(self, slot, first):
        if self._fk.block:
            gp = self._fk.group_parts
            self._recompute_maxima_group(
                slot, self.column // PAGE_RECORDS + first // gp * gp
            )

    def _on_mask_invalid_page(self, output, base):
        k = self._fk
        if k.block:
            fg = (base // k.group_parts) * k.group_parts
            for off in range(0, max(k.parts, k.group_parts), k.group_parts):
                self._recompute_maxima_group(output, fg + off)

    def _on_mask_tail_group(self, output, g, base, masked):
        k = self._fk
        if k.block:
            if k.block == 8 and k.group_parts == 8:
                k.maxima[output, :, pl.ds(g * PAGE_RECORDS, PAGE_RECORDS)] = (
                    _reduce_maxima_block8(masked, _lane_grid(k.q_tile))
                )
            else:
                self._recompute_maxima_group(output, base)

    def mask_outputs(self, tile, pages, count, first_invalid):
        """Apply -inf masks for invalid pages and per-row tails in VMEM post-pass."""
        k, output = self._fk, self.output_slot(tile)
        neg_inf = jnp.full((k.q_tile, PAGE_RECORDS), -jnp.inf, jnp.float32)

        def mask_invalid_page(p):
            base = p * k.parts
            for h in range(k.parts):
                col = (base + h) * PAGE_RECORDS
                k.scores[output, :, pl.ds(col, PAGE_RECORDS)] = neg_inf
            self._on_mask_invalid_page(output, base)

        pl.when(first_invalid < pages)(
            partial(
                self._for_each_invalid_page,
                tile,
                first_invalid,
                pages,
                mask_invalid_page,
            )
        )

        tile_remaining = self.remaining - tile * k.key_tile
        min_live_tile = jnp.clip(self.min_live - tile * k.key_tile, 0, k.key_tile)
        start_grp = min_live_tile // (k.group_parts * PAGE_RECORDS)
        end_grp = pl.cdiv(count * k.frag_parts, k.group_parts)

        @pl.loop(start_grp, end_grp)
        def mask_tail_group(g):
            base = g * k.group_parts
            masked = []
            for i in range(k.group_parts):
                col = (base + i) * PAGE_RECORDS
                ref = k.scores.at[output, :, pl.ds(col, PAGE_RECORDS)]
                val = jnp.where(tile_remaining > col, ref[...], -jnp.inf)
                ref.set(val)
                if k.block:
                    masked.append(val)
            self._on_mask_tail_group(output, g, base, masked)

    def qk(self, tile, group, which):
        k = self._fk

        def part(i):
            return pltpu.bitcast(self.key_rows(tile, i, 0, PAGE_ROWS - 1), k.q.dtype)

        def rhs(fragment):
            return jnp.concatenate(
                [part(fragment * k.frag_parts + i) for i in range(k.frag_parts)], axis=1
            )

        if k.plan:
            lhs = self.lhs[which]
            keys = jnp.concatenate([rhs(_GROUP * group + i) for i in k.plan[which][0]])
        else:
            lhs, keys = self.lhs, rhs(group)
        logits = lax.dot(cast(jax.Array, lhs), keys, preferred_element_type=jnp.float32)
        return jnp.maximum(logits.astype(jnp.bfloat16), jnp.bfloat16(0))

    def store(self, tile, fragment, values, row=0, complete=False, prescaled=False):
        k, slot = self._fk, self.output_slot(tile)
        window = pl.ds(row, values.shape[0])
        if not prescaled and self.weight_scale is not None:
            values = values * self.weight_scale[window]
        parts = jnp.split(values, k.frag_parts, axis=1)
        first = fragment * k.frag_parts
        for local_page, part in enumerate(parts, first):
            raw_scale = self.key_rows(tile, local_page, PAGE_ROWS - 1, 1)
            scale = (
                pltpu.bitcast((raw_scale & 0xFF) << 23, jnp.float32)
                if k.ue8m0_scale
                else raw_scale.view(jnp.float32)
            )
            column = local_page * PAGE_RECORDS
            k.scores[slot, window, pl.ds(self.column + column, PAGE_RECORDS)] = (
                part * scale
            )
        if k.block and complete:
            self._on_store_complete(slot, first)

    def emit(self, tile, count, start=0, *, prefetch=False):
        k, pending = self._fk, {}
        depth = k.config.issue_depth
        self.column = start * k.mxu_size
        self.page, part = divmod(self.column // PAGE_RECORDS, k.parts)
        self.part = part if k.layout.page_size > k.mxu_size else 0
        self.key_row = self.page * k.layout.page_rows
        store = partial(self.store, tile)

        schedule: list[tuple[int, int, bool]] | None
        if k.plan:
            num_groups = count // _GROUP
            sched: list[tuple[int, int, bool]] = []
            if len(k.plan) == 3:
                for g0 in range(0, num_groups, _PLAN_BATCH_GROUPS):
                    g1 = min(g0 + _PLAN_BATCH_GROUPS, num_groups)
                    for g in range(g0, g1):
                        sched.append((g, 0, False))
                        sched.append((g, 1, False))
                    for g in range(g0, g1):
                        sched.append((g, 2, True))
            else:
                last = len(k.plan) - 1
                for g in range(num_groups):
                    for which in range(len(k.plan)):
                        sched.append((g, which, which == last))
            schedule = sched
            tasks = len(sched)
        else:
            schedule = None
            tasks = count

        def page(i):
            return pl.cdiv((i * count // tasks) * k.mxu_size, k.layout.page_size)

        hold_inner_tails = bool(k.plan) and len(k.plan) == 3
        inner_tails: dict[tuple[int, int], jax.Array] = {}

        for stage in range(tasks + depth):
            if prefetch and stage < tasks:
                first = page(stage)
                dma = self.future_table, self.prefetch_slot(tile), self.dma_pages
                k.load_pages(first, page(stage + 1) - first, *dma)
            if stage < tasks:
                if schedule is not None:
                    g, which, _ = schedule[stage]
                    pending[stage] = self.qk(tile, g, which)
                else:
                    pending[stage] = self.qk(tile, stage, 0)
            done = stage - depth
            if done < 0:
                continue
            logits = pending.pop(done)
            if schedule is not None:
                group, dot, is_complete = schedule[done]
                (a, b), left, right = k.plan[dot]
                scores = _paired_scores(logits, self.weights[dot], k.heads, k.sublanes)
                base = _GROUP * group
                if hold_inner_tails:
                    assert self.weight_scale is not None
                    if dot < 2:
                        store(base + a, scores[:left])
                        inner_tails[(group, dot)] = (
                            scores[left:] * self.weight_scale[right]
                        )
                    else:
                        f1 = jnp.concatenate(
                            [
                                scores[:left] * self.weight_scale[:left],
                                inner_tails.pop((group, 0)),
                            ],
                            axis=0,
                        )
                        f2 = jnp.concatenate(
                            [
                                scores[left:] * self.weight_scale[right],
                                inner_tails.pop((group, 1)),
                            ],
                            axis=0,
                        )
                        store(base + a, f1, prescaled=True)
                        store(base + b, f2, complete=is_complete, prescaled=True)
                else:
                    store(base + a, scores[:left])
                    store(base + b, scores[left:], right.start, is_complete)
            else:
                scores = _paired_scores(logits, self.weights, k.heads, k.sublanes)
                store(
                    done, scores, complete=(done % _GROUP == _GROUP - 1), prescaled=True
                )

    def publish(self, tile, *, fragments=None):
        k, slot = self._fk, self.output_slot(tile)
        if fragments is not None:
            k.counts[4 + slot] = fragments
        srow, cnt = self.groups[0].start, self.groups[0].count
        if not k.wrap:
            copy = partial(
                _dma_rows_bulk,
                dst_start=srow - k.begin,
                block_rows=k.sublanes,
            )
            for buf, out, writes in k.transfers:
                sem = writes.at[slot]
                size = k.output_width(buf, fragments) if fragments is not None else None
                src = buf.at[slot]
                dst = out.at[:, pl.ds(tile * src.shape[-1], src.shape[-1])]
                copy(src, dst, sem, cnt, size=size)
            return
        s0, contig = srow % k.ring_rows, (srow % k.ring_rows) + cnt <= k.ring_rows
        for buf, out, writes in k.transfers:
            sem = writes.at[slot]
            sz = k.output_width(buf, fragments) if fragments is not None else None
            src, dst = buf.at[slot], out.at[:, _ds(tile * buf.shape[-1], buf.shape[-1])]
            cols = slice(None) if sz is None else _ds(0, sz)

            def cp_contig(src=src, dst=dst, sem=sem, sz=sz):
                _dma_rows_bulk(
                    src, dst, sem, cnt, dst_start=s0, size=sz, block_rows=k.sublanes
                )

            def cp_wrap(src=src, dst=dst, sem=sem, cols=cols):
                for loc in range(k.q_tile):

                    @pl.when(loc < cnt)
                    def _(loc=loc):
                        r = (srow + loc) % k.ring_rows
                        _dma(
                            src.at[_ds(loc, 1), cols], dst.at[_ds(r, 1), cols], sem
                        ).start()

            lax.cond(contig, cp_contig, cp_wrap)

    def step_tile(self, tile, _):
        k, future, output = self._fk, tile + 2, self.output_slot(tile)
        self.live = self.live_keys(tile, self.limits[0])
        count = pl.cdiv(self.live, k.mxu_size)
        pages = pl.cdiv(self.live, k.layout.page_size)
        if k.tiles == 1:

            @pl.when(jnp.logical_not(k.resident))
            def wait_streamed():
                pl.when(tile + 3 < self.table_tiles)(partial(self.load_table, tile + 3))
                k.wait_keys(self.key_slot(tile), pages)

        else:
            pl.when(tile + 3 < self.table_tiles)(partial(self.load_table, tile + 3))
            k.wait_keys(self.key_slot(tile), pages)
        k.wait_slot(output, k.counts[output])

        first_invalid = jnp.maximum(
            0, k.valid_pages[self.groups[0].page_row] - tile * k.tile_pages
        )
        self.sanitize_keys(tile, pages, first_invalid)

        step = min(k.issue_step, k.fragments)
        fine_sizes = tuple(s for s in _FINE_WINDOW_SIZES if s < min(step, k.fragments))
        max_fine = fine_sizes[-1] if fine_sizes else 0
        tail_cap = min(_COARSE_TAIL_CAP, max_fine)
        coarse_sizes = tuple(range(step, k.fragments, step))
        if not coarse_sizes or k.fragments - coarse_sizes[-1] > tail_cap:
            coarse_sizes = (*coarse_sizes, k.fragments)
        emit = partial(self.emit, tile)

        # Pick 0/1 coarse window (snapping up when remainder exceeds tail_cap)
        # plus 0/1 fine window so arbitrary lengths finish in <= 2 unmasked emits.
        prev_edges = (0, *coarse_sizes[:-1])
        thresholds = (max_fine, *(prev + tail_cap for prev in prev_edges[1:]))
        coarse_cnt = sum(
            ((count > t).astype(jnp.int32) for t in thresholds), jnp.int32(0)
        )
        has_coarse = coarse_cnt > 0
        coarse_idx = jnp.maximum(coarse_cnt - 1, 0)
        coarse_frags = jnp.int32(0)
        for i, s in enumerate(coarse_sizes):
            coarse_frags = jnp.where(coarse_cnt == i + 1, s, coarse_frags)

        rem = jnp.maximum(0, count - coarse_frags)
        if fine_sizes:
            fine_idx = sum(
                ((rem > s).astype(jnp.int32) for s in fine_sizes[:-1]), jnp.int32(0)
            )
            fine_frags = jnp.int32(fine_sizes[-1])
            for i in range(len(fine_sizes) - 2, -1, -1):
                fine_frags = jnp.where(fine_idx == i, fine_sizes[i], fine_frags)
            fine_frags = jnp.where(rem > 0, fine_frags, 0)
        else:
            fine_idx, fine_frags = jnp.int32(0), jnp.int32(0)

        active = (
            jnp.logical_not(k.resident) & (future < self.total_tiles)
            if k.tiles == 1
            else future < self.total_tiles
        )
        future_pages = self.owner(future)[2]
        self.dma_pages = jnp.where(active, future_pages, 0)
        self.future_table = self.page_slot(jnp.where(active, future, tile))
        pl.when(active)(partial(self.load_table, future, wait=True))
        fetch = partial(self.prefill, future, future_pages, wait=False)
        pl.when(active & jnp.logical_not(has_coarse))(fetch)

        coarse_branches = tuple(partial(emit, s, prefetch=True) for s in coarse_sizes)
        if k.tiles == 1:
            coarse_noprefetch = tuple(
                partial(emit, s, prefetch=False) for s in coarse_sizes
            )
            pl.when(has_coarse)(
                lambda: lax.cond(
                    k.resident,
                    lambda: lax.switch(coarse_idx, coarse_noprefetch),
                    lambda: lax.switch(coarse_idx, coarse_branches),
                )
            )
        else:
            pl.when(has_coarse)(lambda: lax.switch(coarse_idx, coarse_branches))

        needed = pl.cdiv(coarse_frags * k.mxu_size, k.layout.page_size)
        spare = needed - self.dma_pages
        pl.when(active & has_coarse & (spare < 0))(partial(fetch, needed))
        wait_spare = (
            jnp.logical_not(k.resident) & has_coarse & (spare > 0)
            if k.tiles == 1
            else has_coarse & (spare > 0)
        )

        if fine_sizes:
            fine_branches = tuple(
                partial(emit, s, jnp.minimum(coarse_frags, k.fragments - s))
                for s in fine_sizes
            )
            pl.when(rem > 0)(lambda: lax.switch(fine_idx, fine_branches))

        self.mask_outputs(tile, pages, count, first_invalid)
        self.publish(tile, fragments=count)
        pl.when(wait_spare)(partial(k.wait_keys, self.prefetch_slot(tile), 0, spare))
        k.counts[output] = self.groups[0].count

    def run_fused(self, ready_in, min_ack):
        k, query, q_slot = self._fk, self.groups[0], self.q_slot
        prev_q = 1 - q_slot
        ready_in, min_ack = k.wait_ring_space(query, prev_q, ready_in, min_ack)

        k.copy_queries(self.groups[1], prev_q)
        rows, lengths = zip(*k.rows(query))
        live = jnp.maximum(jnp.stack(lengths), 0)
        self.remaining = live[:, None] - jnp.arange(PAGE_RECORDS)
        active_lens = [
            jnp.where(i < query.count, n, jnp.iinfo(jnp.int32).max)
            for i, n in enumerate(lengths)
        ]
        self.min_live = reduce(jnp.minimum, active_lens)
        scored = self.tile_count > 0

        if k.tiles == 1:

            def _prepare_resident():
                pages = pl.cdiv(self.limits[0], k.layout.page_size)
                need_load = scored & (pages > self.ready)

                @pl.when(need_load)
                def load_resident():
                    first_table = self.ready == 0
                    pl.when(first_table)(partial(self.load_table, 0))
                    pl.when(first_table)(partial(self.load_table, 0, wait=True))
                    self.prefill(0, pages, self.ready, wait=False)

                kept = (
                    self.limits[0] // k.layout.page_size
                    if k.plan
                    else jnp.maximum(self.ready, pages)
                )
                next_ready = jnp.where(scored, kept, self.ready)
                return jnp.where(
                    self.groups[1].page_row == query.page_row, next_ready, 0
                )

            def _prepare_stream():
                first = jnp.where(self.step == 0, 0, self.total_tiles)
                pl.loop(first, jnp.minimum(3, self.table_tiles))(self.load_table)

                @pl.loop(self.ready, jnp.minimum(2, self.total_tiles))
                def prefetch(i):
                    self.prefill(i, self.owner(i)[2])

                return jnp.minimum(2, self.total_tiles - self.tile_count)

            ready = lax.cond(k.resident, _prepare_resident, _prepare_stream)
        else:
            first = jnp.where(self.step == 0, 0, self.total_tiles)
            pl.loop(first, jnp.minimum(3, self.table_tiles))(self.load_table)
            ready = jnp.minimum(2, self.total_tiles - self.tile_count)

            @pl.loop(self.ready, jnp.minimum(2, self.total_tiles))
            def prefetch(i):
                self.prefill(i, self.owner(i)[2])

        k.copy_queries(query, q_slot, wait=True)
        weights = [k.weights[r] for r in rows]
        q = k.queries[pl.ds(q_slot * k.q_tile, k.q_tile)].reshape(-1, k.dim)
        if k.plan:
            # Match baseline dense_logits_v2 packed 6-row path (peak-normalized).
            peaks = [jnp.max(jnp.abs(w)) for w in weights]
            peaks = [jnp.where(p > 0, p, 1.0) for p in peaks]
            self.weight_scale: jax.Array | None = jnp.stack(peaks)[:, None]
            weight = jnp.concatenate([w[:, None] / p for w, p in zip(weights, peaks)])
            pack = partial(_paired_operands, plan=k.plan, heads=k.heads)
            self.lhs = pack(q, features=True)
            self.weights = pack(weight, sublanes=k.sublanes, width=k.mxu_size)
        else:
            # Direct 8-row prefill path: cast weights directly to BF16 without
            # row-peak division, matching baseline common._weighted_selector.
            self.weight_scale = None
            weight = jnp.concatenate([w[:, None] for w in weights])
            self.lhs = _paired_order(q, k.heads, features=True)
            self.weights = _paired_order(
                weight, k.heads, sublanes=k.sublanes, width=k.mxu_size
            )

        if k.tiles == 1:
            pl.when(scored)(partial(self.step_tile, jnp.int32(0), None))
        else:
            lax.fori_loop(0, self.tile_count, self.step_tile, None)

        base = (
            jnp.where(k.resident, self.tile_base, self.tile_base + self.tile_count)
            if k.tiles == 1
            else self.tile_base + self.tile_count
        )

        def pub_prev(cur):
            k.drain_q_slot(prev_q)
            return k.publish_ready(query.start, cur, wait=False)

        return (
            *self.groups[1:],
            self.limits[1:],
            self.step + 1,
            base,
            ready,
            lax.cond(self.step > 0, pub_prev, lambda x: x, ready_in),
            min_ack,
        )


def _build_tc_kernel(
    p: _Plan,
    layout: PackedFP8Layout,
    shapes,
    skip_short: int,
    *,
    ue8m0_scale: bool = False,
    issue_depth: int | None = None,
) -> Callable[..., tuple[jax.Array]]:
    tokens, num_reqs, num_banks, page_cnt, q_dt, rshift, slens, w_rows = shapes
    info, tile, kt, lanes = p.info, p.tile, p.key_tile, p.info.num_lanes
    block, cfg = (p.max_block if p.given else 0), PACKED_FP8_MQA_CONFIG
    depth = issue_depth or _FUSED_DEFAULT_ISSUE_DEPTH
    tiling = replace(cfg, key_tile=kt, query_tile=tile, issue_depth=depth)
    k_rows = (kt // layout.page_size) * layout.page_rows
    dbufs = [
        _VMEM((2 * tile, 32, 128), q_dt),
        _VMEM((cfg.key_buffers, k_rows, 128), _i32),
        _VMEM((4, tile, kt), _f32),
        _s(8),
        _s(4 * page_cnt),
    ]
    dsems = [(cfg.key_buffers,), (4,), (2,), (4,)]
    if block:
        dbufs.append(_VMEM((4, tile, _align(pl.cdiv(kt, block), lanes)), _f32))
        dsems.append((4,))
    if p.plan:
        p_rows = (PAGE_ROWS - 1) * (layout.page_size // PAGE_RECORDS)
        dbufs.append(_VMEM((2, p_rows, 128), _i32))
        dsems.append((1,))
    tc_bufs = (_VMEM((w_rows, 32), _f32), *map(_s, (*slens, lanes)))
    scratch: dict[str, Any] = {
        "dbufs": tuple(dbufs),
        "dsems": tuple(_DMA(s) for s in dsems),
        "sems": (_DMA((4,)), _DMA),
        "bufs": tc_bufs,
    }
    if p.wrap:
        scratch["ack"] = (_VMEM((p.stride, lanes), _i32), _DMA)
    meta = (
        tiling,
        p,
        layout,
        block,
        rshift,
        tokens,
        num_reqs,
        skip_short,
        ue8m0_scale,
    )

    def tc_body(q_ref, w_hbm, *rest, dbufs, dsems, bufs, sems, ack=None):
        w_v, off_s, len_s, val_s, rdy_s = bufs
        init_sem, rdy_sem = sems
        ack_v, ack_sem = ack if ack is not None else (None, None)
        banks, tail = rest[:num_banks], list(rest[num_banks:])
        tbl, off_h, len_h, val_h, s_ring = tail[:5]
        del tail[:5]
        m_ring = tail.pop(0) if block else None
        rdy_h = tail.pop(0)
        ack_h = tail.pop(0) if p.wrap else None
        dummy_out = tail.pop(0)
        pairs = ((off_h, off_s), (len_h, len_s), (val_h, val_s), (w_hbm, w_v))
        # A DMA semaphore counts bytes, so concurrent init copies for offsets,
        # lengths, valid_pages, and weights must each use a separate semaphore:
        # otherwise a wait can be satisfied by the bytes of another copy.
        inits = [_dma(s, d, init_sem.at[i]) for i, (s, d) in enumerate(pairs)]
        for c in inits:
            c.start()
        for c in inits:
            c.wait()
        refs = (s_ring, m_ring, (dbufs, dsems)) if block else (s_ring, (dbufs, dsems))
        smem, inp = (off_s, len_s, _i32(0), val_s), (q_ref, w_v, banks, tbl)
        rdy, ack_t = (rdy_h, rdy_s, rdy_sem), (ack_h, ack_v, ack_sem)
        _FusedDenseKernel(smem, inp, refs, meta, rdy, ack_t).run()
        # Write a deterministic zero so the caller can anchor this pure kernel via
        # data dependency instead of has_side_effects=True (rejected by SPMD when
        # exported without a device mesh).
        rdy_s[0] = _i32(0)
        _acopy(rdy_s, dummy_out, rdy_sem).wait()

    cp = pltpu.CompilerParams(
        has_side_effects=False,
        vmem_limit_bytes=info.vmem_capacity_bytes,
        disable_bounds_checks=True,
    )
    out_t = (jax.ShapeDtypeStruct((lanes,), _i32),)
    mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)
    name = "fp8_paged_mqa_logits_dense_v2_fused"
    return cast(
        Callable[..., tuple[jax.Array]],
        pl.kernel(
            tc_body,
            out_t,
            mesh=mesh,
            scratch_types=scratch,
            compiler_params=cp,
            name=name,
        ),
    )


# ---------------------------------------------------------------------------
# SparseCore persistent block top-k & optional score/candidate publisher
# ---------------------------------------------------------------------------


class _ScKernel:
    """Persistent SparseCore block top-k and optional score/candidate consumer."""

    def __init__(self, meta, s_ref, l_ref, refs, bufs, sems, dyn, ack):
        (
            p,
            rows,
            k,
            pub,
            skip,
            return_scores,
            cache,
            s_words,
            cap,
            fslots,
            fchunk,
            nsub,
        ) = meta
        sp = p.sp
        assert sp is not None
        self.lanes, self.align = p.sc_lanes, p.info.num_lanes
        self.width = p.capacity
        self.given, self.bsz, self.mblk = p.given, p.sel_block, p.max_block
        self.bw, self.blocks, self.flim, self.fblk = sp.bw, sp.blocks, sp.flim, sp.fblk
        self.res, self.buffers, self.bkeys = sp.resident, sp.buffers, sp.bkeys
        self.bblks = sp.bkeys // sp.fblk
        self.stride, self.ring, self.wrap = p.stride, p.ring_rows, p.wrap
        self.fold, self.fine = self.bsz // self.mblk, self.fblk != self.bsz
        self.rows, self.k, self.pub, self.skip, self.cache = rows, k, pub, skip, cache
        self.return_scores = return_scores
        self.compact_res = self.res and not self.pub and not self.fine and self.bsz > 1
        self.cap, self.fslots, self.fchunk = cap, fslots, fchunk
        self.span, self.pf_max = self.lanes * self.bsz, self.given and self.fold == 1
        self.wstep = self.align // math.gcd(self.align, self.fblk)
        self.wunit = self.wstep * self.fblk

        tail = list(refs)
        self.s_ref, self.l_ref = s_ref, l_ref
        self.m_ref = tail.pop(0) if self.given else None
        self.rdy_ref = tail.pop(0)
        self.ack_ref = tail.pop(0) if self.wrap else None
        self.out_ref = tail.pop(0)
        self.pub_ref = tail.pop(0) if pub else None
        self.score_out_ref = tail.pop(0) if return_scores else None
        self.hist, self.saved, self.bids, self.keys = bufs[:4]
        self.out, self.out_scores, self.lims, self.rdy_v = bufs[4:]
        self.s_sems, self.m_sem, self.o_sem, self.o_score_sem, self.l_sem = sems[:5]
        self.p_sem, self.f_sems, self.r_sem = sems[5:]
        if cache:
            (ar,) = dyn
            self.arena, self.maxm = ar, ar.at[_ds(0, self.bw)]
            self.sbufs = ar.at[_ds(self.bw, s_words)]
            self.fetch = ar.at[_ds(self.bw + s_words, sp.fetched_words)]
        else:
            self.arena = None
            self.sbufs, self.maxm, self.fetch = dyn
        self.ack_v, self.ack_sem = ack if ack is not None else (None, None)
        self.radix = _FusedRadix(self.hist, self.lanes)
        self.first = lax.axis_index("core") * nsub + lax.axis_index("subcore")

    def rslot(self, r):
        return r % self.ring if self.wrap else r

    def scalar(self, ref, idx):
        return plsc.load_gather(ref, [jnp.full(self.lanes, idx, _i32)])[0]

    def block_max(self, win, size):
        offs = self.radix.lane_ids * size
        vals = plsc.load_gather(win, [offs])
        for j in range(1, size):
            vals = jnp.maximum(vals, plsc.load_gather(win, [offs + j]))
        return vals

    def read_ready(self):
        _acopy(self.rdy_ref, self.rdy_v, self.r_sem).wait()
        return self.rdy_v[_ds(0, self.lanes)][0]

    def wait_ready(self, target, seen, tokens):
        # Poll until TC has published past `target` (ready > target) so all
        # scores/maxima DMAs for row `target` are visible in HBM.
        reps = jnp.clip(tokens >> 16, 1, _POLL_MAX_REPS)
        return lax.cond(
            seen > target,
            lambda c: c,
            lambda _: _poll_until(self.read_ready, target, reps, strict=True),
            seen,
        )

    def send_ack(self, val, inflight, *, wait: bool = False):
        if not self.wrap:
            return jnp.bool_(False)
        assert (
            self.ack_v is not None
            and self.ack_ref is not None
            and self.ack_sem is not None
        )
        cp = _sc_push_dma(self.ack_v, self.ack_ref.at[self.first], self.ack_sem)
        pl.when(inflight)(cp.wait)
        for s in range(0, self.align, self.lanes):
            self.ack_v[_ds(s, self.lanes)] = jnp.full((self.lanes,), val, _i32)
        cp.start()
        if wait:
            cp.wait()
        return jnp.bool_(not wait)

    def copy_blk(self, rs, dst, dslot, blk, sem):
        fb = self.fblk
        return _dma(
            self.s_ref.at[rs, _ds(blk * fb, fb)], dst.at[_ds(dslot * fb, fb)], sem
        )

    def issue_batch(self, rs, dst, start, count, sem):
        ln, full = self.lanes, (count // self.lanes) * self.lanes

        @pl.loop(0, full, step=ln)
        def _(off):
            ids = self.bids[_ds(start + off, ln)]
            for j in range(ln):
                self.copy_blk(rs, dst, off + j, ids[j], sem).start()

        pl.loop(full, count)(
            lambda off: self.copy_blk(
                rs, dst, off, self.scalar(self.bids, start + off), sem
            ).start()
        )

    def wait_batch(self, rs, dst, count, sem):
        ag = count // self.wstep
        aligned, words = ag * self.wstep, ag * self.wunit
        pl.when(aligned > 0)(
            lambda: _dma(
                self.s_ref.at[rs, _ds(0, words)], dst.at[_ds(0, words)], sem
            ).wait()
        )
        pl.loop(aligned, count)(lambda _: self.copy_blk(rs, dst, 0, 0, sem).wait())

    def expand_ids(self, parents, size, i):
        sh = size.bit_length() - 1
        par = plsc.load_gather(
            parents, [i * (self.lanes >> sh) + (self.radix.lane_ids >> sh)]
        )
        return par, (par << sh) | (self.radix.lane_ids & (size - 1))

    def row_cp(self, rs, slot, tokens):
        # Active-length bounded DMA: copy only the aligned visible prefix.
        sz = _align(tokens, self.align)
        return _dma(
            self.s_ref.at[rs, _ds(0, sz)],
            self.sbufs.at[_ds(slot * self.width, sz)],
            self.s_sems.at[slot],
        )

    def max_cp(self, rs, tok):
        assert self.m_ref is not None
        sz = _align(pl.cdiv(tok, self.bsz), self.align)
        return _dma(self.m_ref.at[rs, _ds(0, sz)], self.maxm.at[_ds(0, sz)], self.m_sem)

    def _maybe_pf(self, enabled, nr, seen, need_fn, start_fn):
        if not enabled:
            return jnp.bool_(False)

        def do_pf():
            nt = self.scalar(self.lims, nr)
            need = need_fn(nt)
            pl.when(need)(lambda: start_fn(self.rslot(nr), nt))
            return need

        return lax.cond((nr < self.rows) & (seen > nr), do_pf, lambda: jnp.bool_(False))

    def pf_row(self, nr, slot, seen):
        need = (lambda nt: nt > self.k) if self.skip else (lambda nt: nt > 0)
        return self._maybe_pf(
            self.res, nr, seen, need, lambda rs, nt: self.row_cp(rs, slot, nt).start()
        )

    def pf_maxima(self, nr, seen):
        def need(nt):
            ok = nt > 0
            if self.skip:
                ok = ok & (nt > self.k)
            return ok & (nt > self.cap) if self.cache else ok

        return self._maybe_pf(
            self.pf_max, nr, seen, need, lambda rs, nt: self.max_cp(rs, nt).start()
        )

    def patch_last(self, ref, live, force_last):
        ln = self.lanes

        @pl.when(live > 0)
        def _():
            last = pl.cdiv(live, ln) - 1
            pos, win = self.radix.positions(last), _ds(last * ln, ln)
            vals = (
                jnp.where(pos == live - 1, jnp.inf, ref[win])
                if force_last
                else ref[win]
            )
            ref[win] = jnp.where(pos < live, vals, -jnp.inf)

    def stream_folded(self, rs, elements):
        assert self.m_ref is not None
        fc, ln, fold = self.fchunk, self.lanes, self.fold
        reads, span_l = pl.cdiv(elements, fc), ln * fold

        def rd(c, s):
            return _dma(
                self.m_ref.at[rs, _ds(c * fc, fc)],
                self.sbufs.at[_ds(s * fc, fc)],
                self.s_sems.at[s],
            )

        pl.when(reads > 0)(lambda: rd(0, 0).start())

        @pl.loop(0, reads)
        def _(c):
            s = c % 2
            rd(c, s).wait()
            pl.when(c + 1 < reads)(lambda: rd(c + 1, 1 - s).start())

            @plsc.parallel_loop(0, fc // span_l, unroll=8)
            def _(i):
                win = self.sbufs.at[_ds(s * fc + i * span_l, span_l)]
                self.maxm[_ds(c * (fc // fold) + i * ln, ln)] = self.block_max(
                    win, fold
                )

    def select_fine(self, row_id, rs, tokens, parents, count):
        assert self.m_ref is not None and self.pub_ref is not None
        ln, bw, flim, pub = self.lanes, self.bw, self.flim, self.pub
        live, c_chunks = pl.cdiv(tokens, self.mblk), pl.cdiv(count * self.fold, ln)

        def child_ids(i):
            return self.expand_ids(parents, self.fold, i)[1]

        @pl.loop(0, pl.cdiv(live, bw))
        def _(c):
            start = c * bw
            sz = _align(jnp.minimum(live - start, bw), self.align)
            _acopy(
                self.m_ref.at[rs, _ds(start, sz)], self.maxm.at[_ds(0, sz)], self.m_sem
            ).wait()

            @plsc.parallel_loop(0, c_chunks, unroll=4)
            def _(i):
                ids = child_ids(i)
                off = ids - start
                vals = plsc.load_gather(self.maxm, [jnp.clip(off, 0, sz - 1)])
                valid = (off >= 0) & (off < bw) & (ids < live)
                vals = jnp.where(ids == live - 1, jnp.inf, vals)
                win = _ds(i * ln, ln)
                self.fetch[win] = jnp.where(
                    valid, vals, jnp.where(c == 0, -jnp.inf, self.fetch[win])
                )

        self.radix.prepare(
            self.fetch, c_chunks, lambda i: self.fetch[_ds(i * ln, ln)], unroll=8
        )
        if pub < flim:
            pbuf = self.keys.at[_ds(_align(self.blocks, self.align), pub)]
            self.radix.select(
                self.fetch, c_chunks, pbuf, child_ids, saved_histogram=self.saved
            )
            pcp = _sc_push_acopy(pbuf, self.pub_ref.at[row_id], self.p_sem)
            count = self.radix.select(self.fetch, c_chunks, self.bids, child_ids)
            pcp.wait()
        else:
            sh = self.saved if flim < pub else None
            count = self.radix.select(
                self.fetch, c_chunks, self.bids, child_ids, saved_histogram=sh
            )
            _sc_push_acopy(self.bids, self.pub_ref.at[row_id], self.p_sem).wait()
            if flim < pub:

                @pl.when(count > flim)
                def _():
                    dst = self.bids.at[_ds(0, flim)]
                    self.radix.select(self.fetch, c_chunks, dst, child_ids)

        return jnp.minimum(count, flim)

    def publish_ids(self, values, chunks, row_id):
        assert self.pub_ref is not None
        pbuf = self.keys.at[_ds(0, self.pub)]
        self.radix.select(values, chunks, pbuf, saved_histogram=self.saved)
        return _sc_push_acopy(pbuf, self.pub_ref.at[row_id], self.p_sem)

    def fill_iota(self, dst, count, limit, dst_hbm, sem):
        ln = self.lanes

        @plsc.parallel_loop(0, count // ln, unroll=8)
        def _(i):
            ids = self.radix.positions(i)
            dst[_ds(i * ln, ln)] = jnp.where(ids < limit, ids, -1)

        return _sc_push_acopy(dst, dst_hbm, sem)

    def wait_prev_out(self, row_id):
        @pl.when(row_id > self.first)
        def _():
            prev = row_id - self.stride
            _sc_push_dma(self.out, self.out_ref.at[prev], self.o_sem).wait()
            if self.score_out_ref is not None:
                _sc_push_dma(
                    self.out_scores, self.score_out_ref.at[prev], self.o_score_sem
                ).wait()

    def shortlist_blocks(self, row_id, rs, tokens, base, pf, cur, next_pf):
        ln = self.lanes
        live_b = pl.cdiv(tokens, self.bsz)
        b_chunks = pl.cdiv(live_b, ln)
        if self.pf_max:

            @pl.when(tokens > 0)
            def _():
                pl.when(jnp.logical_not(pf))(lambda: self.max_cp(rs, tokens).start())
                self.max_cp(rs, tokens).wait()
        elif self.given:
            self.stream_folded(rs, pl.cdiv(tokens, self.mblk))

        if self.res:

            def b_vals(i):
                pos = self.radix.positions(i)
                v = self.block_max(
                    self.sbufs.at[_ds(base + i * self.span, self.span)], self.bsz
                )
                if self.pub:
                    v = jnp.where(pos == live_b - 1, jnp.inf, v)
                return jnp.where(pos < live_b, v, -jnp.inf)

            self.radix.prepare(self.maxm, b_chunks, b_vals, unroll=8)
        else:
            self.patch_last(self.maxm, live_b, bool(self.pub))
            self.radix.prepare(
                self.maxm, b_chunks, lambda i: self.maxm[_ds(i * ln, ln)], unroll=8
            )
        pcp = (
            self.publish_ids(self.maxm, b_chunks, row_id)
            if (self.pub and not self.fine)
            else None
        )
        dst = self.keys.at[_ds(0, self.blocks)] if self.fine else self.bids
        if self.compact_res:
            cutoff = self.radix.threshold(self.maxm, b_chunks, self.flim)
            self.radix.emit(self.maxm, b_chunks, self.flim, cutoff, dst)
            total, _, gate, _, _ = cutoff
            chosen = jnp.minimum(total, self.flim)
        else:
            chosen = self.radix.select(self.maxm, b_chunks, dst)
            gate = jnp.uint32(ORDERED_NEG_INF + 1)
        if self.fine:
            chosen = self.select_fine(row_id, rs, tokens, dst, chosen)
        pf_after = self.pf_maxima(row_id + self.stride, cur) if self.pf_max else next_pf
        if pcp is not None:
            pcp.wait()
        return chosen, pf_after, gate

    def shortlist_resident(self, row_id, rs, tokens, next_pf):
        assert self.m_ref is not None and self.arena is not None
        ln = self.lanes
        live_b = pl.cdiv(tokens, self.mblk)
        chunks = pl.cdiv(live_b, ln)
        s_sz, m_sz = _align(tokens, self.align), _align(live_b, self.align)
        rd = _dma(
            self.s_ref.at[rs, _ds(0, s_sz)],
            self.arena.at[_ds(self.fslots, s_sz)],
            self.s_sems.at[0],
        )

        @pl.when(tokens > 0)
        def _():
            rd.start()
            _acopy(
                self.m_ref.at[rs, _ds(0, m_sz)], self.arena.at[_ds(0, m_sz)], self.m_sem
            ).wait()

        smax = self.arena.at[_ds(0, self.fslots)]
        self.patch_last(smax, live_b, bool(self.pub))
        self.radix.prepare(smax, chunks, lambda i: smax[_ds(i * ln, ln)], unroll=8)
        pcp = self.publish_ids(smax, chunks, row_id) if self.pub else None
        chosen = self.radix.select(smax, chunks, self.bids.at[_ds(0, self.flim)])
        if pcp is not None:
            pcp.wait()
        pl.when(tokens > 0)(rd.wait)
        return chosen, next_pf, jnp.uint32(ORDERED_NEG_INF + 1)

    def fetch_and_prepare(self, rs, tokens, chosen):
        ln, fb, bkeys, bblks = self.lanes, self.fblk, self.bkeys, self.bblks
        self.radix.clear()
        batches = pl.cdiv(chosen, bblks)
        sh = fb.bit_length() - 1
        loff, lblk, sc = (
            self.radix.lane_ids & (fb - 1),
            self.radix.lane_ids >> sh,
            bkeys // ln,
        )

        def buf_for(s):
            return self.fetch.at[_ds(s * bkeys, bkeys)]

        def b_cnt(b):
            return jnp.minimum(bblks, chosen - b * bblks)

        @pl.when(batches > 0)
        def _():
            self.issue_batch(rs, buf_for(0), 0, b_cnt(0), self.f_sems.at[0])

            @pl.loop(0, batches)
            def _(b):
                s, start, cnt, nb = b % 2, b * bblks, b_cnt(b), b + 1
                pl.when(nb < batches)(
                    lambda: self.issue_batch(
                        rs, buf_for(1 - s), nb * bblks, b_cnt(nb), self.f_sems.at[1 - s]
                    )
                )
                buf = buf_for(s)
                self.wait_batch(rs, buf, cnt, self.f_sems.at[s])
                n_keys = cnt * fb
                n_chunks = pl.cdiv(n_keys, ln)

                # Only the final batch's last chunk can contain trailing padding.
                @pl.when(nb == batches)
                def _():
                    lc = n_chunks - 1
                    in_b = lc * ln + self.radix.lane_ids < n_keys
                    slot = jnp.where(in_b, start + lc * (ln >> sh) + lblk, 0)
                    owner = plsc.load_gather(self.bids, [slot])
                    win = _ds(lc * ln, ln)
                    valid = in_b & (owner >= 0) & (((owner << sh) | loff) < tokens)
                    buf[win] = jnp.where(valid, buf[win], -jnp.inf)

                rd = lambda i: buf[_ds(i * ln, ln)]  # noqa: E731
                self.radix.stage_chunks(self.keys, b * sc, n_chunks, rd, unroll=8)

    def gather_from(self, src, offset, tokens):
        def _vals(i):
            owner, ids = self.expand_ids(self.bids, self.fblk, i)
            valid = (owner >= 0) & (ids < tokens)
            val = plsc.load_gather(src, [offset + jnp.where(valid, ids, 0)])
            return jnp.where(valid, val, -jnp.inf)

        return _vals

    def _emit_short(self, row_id, nr, wave, seen, ack_in, tokens):
        if self.res and self.buffers == 1:
            next_pf = self.pf_row(nr, 0, seen)
        else:
            next_pf = self.pf_maxima(nr, seen)
        next_ack = self.send_ack(wave + 1, ack_in)
        pcp = None
        if self.pub:
            assert self.pub_ref is not None
            nb = pl.cdiv(tokens, self.fblk)
            pbuf, pr = self.keys.at[_ds(0, self.pub)], self.pub_ref.at[row_id]
            pcp = self.fill_iota(pbuf, self.pub, nb, pr, self.p_sem)
        self.wait_prev_out(row_id)
        self.fill_iota(self.out, self.k, tokens, self.out_ref.at[row_id], self.o_sem)
        if pcp is not None:
            pcp.wait()
        return seen, next_pf, next_ack

    def _select_long(self, row_id, nr, wave, seen, pf, ack_in, slot, rs, tokens):
        rdx, base = self.radix, slot * self.width
        cur = self.wait_ready(row_id, seen, tokens)
        if self.res:

            @pl.when(tokens > 0)
            def _():
                pl.when(jnp.logical_not(pf))(
                    lambda: self.row_cp(rs, slot, tokens).start()
                )
                self.row_cp(rs, slot, tokens).wait()

        if self.res and self.buffers == 2:
            npf = self.pf_row(nr, 1 - slot, cur)
        else:
            npf = jnp.bool_(False)
        fits = tokens <= self.cap
        if self.cache:
            chosen, npf, gate = lax.cond(
                fits,
                lambda: self.shortlist_resident(row_id, rs, tokens, npf),
                lambda: self.shortlist_blocks(row_id, rs, tokens, base, pf, cur, npf),
            )
        else:
            chosen, npf, gate = self.shortlist_blocks(
                row_id, rs, tokens, base, pf, cur, npf
            )
        kc = pl.cdiv(chosen * self.fblk, self.lanes)
        if self.cache:
            assert self.arena is not None

            def prep_res():
                g = self.gather_from(self.arena, self.fslots, tokens)
                rdx.prepare(self.keys, kc, g, unroll=4)
                return self.pf_maxima(nr, cur)

            def prep_fetch():
                self.fetch_and_prepare(rs, tokens, chosen)
                return npf

            npf = lax.cond(fits, prep_res, prep_fetch)
        elif self.compact_res:
            # Each retained block holds a key >= gate; compact candidates in
            # ascending ID order so Stage 2 radix scans only ~k..2k keys.
            rdx.clear(1 << _BLOCK_RADIX_TOP_BITS)

            @plsc.parallel_loop(0, kc, carry=_i32(0), unroll=4)
            def compact_keys(i, offset):
                owner, ids = self.expand_ids(self.bids, self.fblk, i)
                valid = (owner >= 0) & (ids < tokens)
                val = plsc.load_gather(self.sbufs, [base + jnp.where(valid, ids, 0)])
                bits = _ordered_bits(val)
                match = valid & (bits >= gate)
                win = _ds(offset, self.lanes)
                plsc.store_compressed(self.keys.at[win], bits.view(_i32), mask=match)
                plsc.store_compressed(self.fetch.at[win], ids.view(_f32), mask=match)
                rdx.add(jnp.where(match, bits, jnp.uint32(ORDERED_NEG_INF)))
                return offset + plsc.all_reduce_population_count(match)[0]

            kc = pl.cdiv(compact_keys, self.lanes)

            @pl.when(compact_keys % self.lanes != 0)
            def _():
                start = (compact_keys // self.lanes) * self.lanes
                win = _ds(start, self.lanes)
                self.keys[win] = jnp.where(
                    start + rdx.lane_ids < compact_keys,
                    self.keys[win],
                    _i32(ORDERED_NEG_INF),
                )

        elif self.res:
            g = self.gather_from(self.sbufs, base, tokens)
            rdx.prepare(self.keys, kc, g, unroll=4)
        else:
            self.fetch_and_prepare(rs, tokens, chosen)

        # Acknowledge ring slot completion only after all score/maxima reads for
        # `row_id` have finished so TC can safely reuse the slot on wraparound.
        next_ack = self.send_ack(wave + 1, ack_in)
        if self.res and self.buffers == 1:
            need = (nr < self.rows) & (cur <= nr)
            cur = lax.cond(need, lambda _: self.read_ready(), lambda c: c, cur)
            npf = self.pf_row(nr, 0, cur)
        sel = rdx.threshold(self.keys, kc, self.k)
        self.wait_prev_out(row_id)
        if self.compact_res:
            emit_ids = lambda i: self.fetch[_ds(i * self.lanes, self.lanes)].view(_i32)  # noqa: E731
        else:
            emit_ids = lambda i: self.expand_ids(self.bids, self.fblk, i)[1]  # noqa: E731
        rdx.emit(
            self.keys,
            kc,
            self.k,
            sel,
            self.out,
            emit_ids,
            score_dst=self.out_scores if self.score_out_ref is not None else None,
        )
        _sc_push_acopy(self.out, self.out_ref.at[row_id], self.o_sem)
        if self.score_out_ref is not None:
            _sc_push_acopy(
                self.out_scores, self.score_out_ref.at[row_id], self.o_score_sem
            )
        return cur, npf, next_ack

    def step_row(self, state):
        row_id, wave, seen, pf, ack_in = state
        slot, rs = wave % self.buffers, self.rslot(row_id)
        tokens, nr = self.scalar(self.lims, row_id), row_id + self.stride
        long_args = (row_id, nr, wave, seen, pf, ack_in, slot, rs, tokens)
        if self.skip:
            short_args = (row_id, nr, wave, seen, ack_in, tokens)
            res = lax.cond(
                tokens <= self.k,
                lambda: self._emit_short(*short_args),
                lambda: self._select_long(*long_args),
            )
        else:
            res = self._select_long(*long_args)
        return nr, wave + 1, *res

    def run(self):
        _acopy(self.l_ref, self.lims, self.l_sem).wait()
        init = (self.first, _i32(0), _i32(0), jnp.bool_(False), jnp.bool_(False))
        _, _, _, _, ack_in = lax.while_loop(
            lambda s: s[0] < self.rows, self.step_row, init
        )
        last = self.first + ((self.rows - 1 - self.first) // self.stride) * self.stride

        @pl.when(self.first < self.rows)
        def _():
            _sc_push_dma(self.out, self.out_ref.at[last], self.o_sem).wait()
            if self.score_out_ref is not None:
                _sc_push_dma(
                    self.out_scores, self.score_out_ref.at[last], self.o_score_sem
                ).wait()

        if self.wrap:
            self.send_ack(_i32(_ACK_DONE_SENTINEL), ack_in, wait=True)


def _sc_scratch_layout(
    p: _Plan, k: int, publish: int
) -> tuple[bool, int, int, int, int, int, int]:
    """Return ``(cache, s_words, cap, fslots, fchunk, awords, total_words)``."""
    lanes, align, sp = p.sc_lanes, p.info.num_lanes, p.sp
    assert sp is not None
    fold, fine = p.sel_block // p.max_block, sp.fblk != p.sel_block
    cache = fine or (p.given and fold == 1 and not publish)
    mchunk = _chunk_size(sp.bw)
    staged = fold * mchunk if fold > 1 else lanes
    s_words = sp.buffers * p.capacity if sp.resident else staged
    avail = p.sc_vmem_bytes // 4 - sp.fixed_words - align * lanes
    units = max(0, min(p.capacity // align, avail // (align + align // p.max_block)))
    cap = units * align if cache else 0
    fslots = _align(cap // p.max_block, align)
    awords = max(sp.bw + s_words + sp.fetched_words, cap + fslots) if cache else 0
    if fine and cap + fslots >= sp.bw + 2 * staged + sp.fetched_words:
        s_words = 2 * staged
    fchunk = max(align, min(staged, mchunk * (s_words // (2 * mchunk))))
    dyn_words = awords if cache else (s_words + sp.bw + sp.fetched_words)
    total_words = sp.fixed_words + dyn_words
    return cache, s_words, cap, fslots, fchunk, awords, total_words


def _build_sc_kernel(
    p: _Plan,
    rows: int,
    k: int,
    publish: int,
    skip_short: bool,
    *,
    return_scores: bool = False,
) -> Callable[..., tuple[jax.Array, ...]]:
    align, sp = p.info.num_lanes, p.sp
    assert sp is not None
    skip = skip_short and not return_scores and can_skip_short_rows(k, sp.fblk, publish)
    cache, s_words, cap, fslots, fchunk, awords, _ = _sc_scratch_layout(p, k, publish)

    lens = (_BLOCK_RADIX_BUCKETS, sp.saved_hist_words, sp.blocks, sp.keys_words)
    out_score_len = k if return_scores else p.sc_lanes
    sc_bufs = (*map(_v, (*lens, k, out_score_len, sp.limit_words, align)),)
    if cache:
        sc_dyn: tuple[Any, ...] = (_v(awords, _f32),)
    else:
        sc_dyn = (_v(s_words, _f32), _v(sp.bw, _f32), _v(sp.fetched_words, _f32))
    sems = (_DMA((2,)), _DMA, _DMA, _DMA, _DMA, _DMA, _DMA((2,)), _DMA)
    scratch: dict[str, Any] = {"bufs": sc_bufs, "sems": sems, "dyn": sc_dyn}
    if p.wrap:
        scratch["ack"] = (_v(align), _DMA)
    sds = jax.ShapeDtypeStruct
    out_t: tuple[jax.ShapeDtypeStruct, ...] = (sds((rows, k), _i32),)
    if publish:
        out_t += (sds((rows, publish), _i32),)
    if return_scores:
        out_t += (sds((rows, k), _i32),)
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=p.sc_cores
    )
    m0 = (p, rows, k, publish, skip, return_scores, cache)
    meta = (*m0, s_words, cap, fslots, fchunk, mesh.num_subcores)

    def sc_body(s_ref, l_ref, *refs, bufs, sems, dyn, ack=None):
        _ScKernel(meta, s_ref, l_ref, refs, bufs, sems, dyn, ack).run()

    cp = pltpu.CompilerParams(has_side_effects=False, needs_layout_passes=False)
    return cast(
        Callable[..., tuple[jax.Array, ...]],
        pl.kernel(
            sc_body,
            out_t,
            mesh=mesh,
            scratch_types=scratch,
            compiler_params=cp,
            name="block_topk_fused",
        ),
    )


# ---------------------------------------------------------------------------
# SparseCore persistent GVR-V2 ring consumer (strict bit-order, zero overflow)
# ---------------------------------------------------------------------------


def _strict_ordered_bits(values: jax.Array) -> jax.Array:
    """Map float32 scores to strict total-order uint32 keys (-0.0 < +0.0, NaN -> 0)."""
    bits = lax.bitcast_convert_type(values, jnp.uint32)
    sign = lax.bitcast_convert_type(
        lax.bitcast_convert_type(bits, jnp.int32) >> jnp.int32(31), jnp.uint32
    )
    ordered = bits ^ (sign | jnp.uint32(_GVR_F32_SIGN_BIT))
    is_nan = (ordered > jnp.uint32(_GVR_ORDERED_POS_INF)) | (
        ordered < jnp.uint32(_GVR_ORDERED_NEG_INF)
    )
    return jnp.where(is_nan, jnp.uint32(_GVR_ORDERED_NAN), ordered)


def _ordered_u32_to_raw_i32(bits: jax.Array) -> jax.Array:
    """Invert ``_strict_ordered_bits`` to raw IEEE-754 int32 bits (preserving -0.0)."""
    raw = jnp.where(
        (bits & jnp.uint32(_GVR_F32_SIGN_BIT)) != 0,
        bits ^ jnp.uint32(_GVR_F32_SIGN_BIT),
        ~bits,
    )
    return lax.bitcast_convert_type(raw, jnp.int32)


class _StrictSCRadix256(_SCRadix256):
    """256-bin radix helper emitting ascending IDs and raw int32 FP32 score bits."""

    def clear_output(self, out_ids, out_vals=None, *, out_slots: int, start: int = 0):
        if start >= out_slots:
            return

        @plsc.parallel_loop(start, out_slots, _GVR_SC_LANES, unroll=4)
        def _clear(i):
            sl = _ds(i, _GVR_SC_LANES)
            out_ids[sl] = jnp.full(_GVR_SC_LANES, -1, _i32)
            if out_vals is not None:
                out_vals[sl] = jnp.full(_GVR_SC_LANES, BITS_NEG_INF, _i32)

    def emit_strict(
        self,
        bits_ref,
        length,
        selection: _GvrSelection,
        out_ids,
        ids_fn,
        *,
        out_scores=None,
        out_slots: int,
        clear_k: int = 0,
    ):
        """Emit ascending winning IDs and optional exact raw int32 FP32 score bits."""
        if clear_k > 0:
            tail_start = (clear_k // _GVR_SC_LANES) * _GVR_SC_LANES
            lax.cond(
                selection.total < clear_k,
                lambda: self.clear_output(out_ids, out_scores, out_slots=out_slots),
                lambda: self.clear_output(
                    out_ids, out_scores, out_slots=out_slots, start=tail_start
                ),
            )
        else:
            self.clear_output(out_ids, out_scores, out_slots=out_slots)

        def _write():
            def _do_whole():
                def _step(i, count, mask):
                    bits = bits_ref[_ds(i * _GVR_SC_LANES, _GVR_SC_LANES)]
                    sel = bits >= selection.gate
                    if mask is not None:
                        sel = sel & mask
                    plsc.store_compressed(
                        out_ids.at[_ds(count, _GVR_SC_LANES)], ids_fn(i), mask=sel
                    )
                    if out_scores is not None:
                        plsc.store_compressed(
                            out_scores.at[_ds(count, _GVR_SC_LANES)],
                            _ordered_u32_to_raw_i32(bits),
                            mask=sel,
                        )
                    return count + plsc.all_reduce_population_count(sel)[0]

                return self.for_chunks(length, 4, _step, carry=_i32(0))

            def _do_ranked():
                def _step(i, state, mask):
                    count, ties = state
                    bits = bits_ref[_ds(i * _GVR_SC_LANES, _GVR_SC_LANES)]
                    equal = (bits == selection.lower) & (bits >= self.min_eligible)
                    if mask is not None:
                        equal = equal & mask
                    ranks = plsc.cumsum(equal.astype(_i32)) + ties
                    sel = (bits >= self.min_eligible) & (
                        (bits > selection.lower)
                        | (equal & (ranks <= selection.remaining))
                    )
                    if mask is not None:
                        sel = sel & mask
                    dest_pos = count + plsc.cumsum(sel.astype(_i32)) - 1
                    plsc.store_scatter(out_ids, [dest_pos], ids_fn(i), mask=sel)
                    if out_scores is not None:
                        plsc.store_scatter(
                            out_scores,
                            [dest_pos],
                            _ordered_u32_to_raw_i32(bits),
                            mask=sel,
                        )
                    return (
                        count + plsc.all_reduce_population_count(sel),
                        ties + plsc.all_reduce_population_count(equal),
                    )

                init = (
                    jnp.zeros(_GVR_SC_LANES, _i32),
                    jnp.zeros(_GVR_SC_LANES, _i32),
                )
                return self.for_chunks(length, 4, _step, carry=init)[0][0]

            return lax.cond(selection.no_ties, _do_whole, _do_ranked)

        return lax.cond(selection.total > 0, _write, lambda: _i32(0))

    def emit_compact(
        self,
        bits_ref,
        length,
        selection: _GvrSelection,
        out_ids,
        out_bits,
        ids_fn,
    ):
        """Emit ascending winning (ids, ordered_bits) pairs for in-flight compaction."""

        def _write():
            def _do_whole():
                def _step(i, count, mask):
                    bits = bits_ref[_ds(i * _GVR_SC_LANES, _GVR_SC_LANES)]
                    sel = bits >= selection.gate
                    if mask is not None:
                        sel = sel & mask
                    plsc.store_compressed(
                        out_ids.at[_ds(count, _GVR_SC_LANES)], ids_fn(i), mask=sel
                    )
                    plsc.store_compressed(
                        out_bits.at[_ds(count, _GVR_SC_LANES)],
                        lax.bitcast_convert_type(bits, _i32),
                        mask=sel,
                    )
                    return count + plsc.all_reduce_population_count(sel)[0]

                return self.for_chunks(length, 4, _step, carry=_i32(0))

            def _do_ranked():
                def _step(i, state, mask):
                    count, ties = state
                    bits = bits_ref[_ds(i * _GVR_SC_LANES, _GVR_SC_LANES)]
                    equal = (bits == selection.lower) & (bits >= self.min_eligible)
                    if mask is not None:
                        equal = equal & mask
                    ranks = plsc.cumsum(equal.astype(_i32)) + ties
                    sel = (bits >= self.min_eligible) & (
                        (bits > selection.lower)
                        | (equal & (ranks <= selection.remaining))
                    )
                    if mask is not None:
                        sel = sel & mask
                    dest_pos = count + plsc.cumsum(sel.astype(_i32)) - 1
                    plsc.store_scatter(out_ids, [dest_pos], ids_fn(i), mask=sel)
                    plsc.store_scatter(
                        out_bits,
                        [dest_pos],
                        lax.bitcast_convert_type(bits, _i32),
                        mask=sel,
                    )
                    return (
                        count + plsc.all_reduce_population_count(sel),
                        ties + plsc.all_reduce_population_count(equal),
                    )

                init = (
                    jnp.zeros(_GVR_SC_LANES, _i32),
                    jnp.zeros(_GVR_SC_LANES, _i32),
                )
                return self.for_chunks(length, 4, _step, carry=init)[0][0]

            return lax.cond(selection.no_ties, _do_whole, _do_ranked)

        return lax.cond(selection.total > 0, _write, lambda: _i32(0))


def _gvr_visit_tile_vectors(
    base_vec_step, full_vecs, tail_len, digits, init, *, unroll: int
):
    if init is None:
        plsc.parallel_loop(0, full_vecs, unroll=unroll)(
            lambda i: base_vec_step(i * _GVR_SC_LANES, None, None)
        )
    else:
        init = plsc.parallel_loop(0, full_vecs, unroll=unroll, carry=init)(
            lambda i, st: base_vec_step(i * _GVR_SC_LANES, None, st)
        )
    if tail_len is not None:
        tail_off = full_vecs * _GVR_SC_LANES
        return base_vec_step(tail_off, tail_off + digits < tail_len, init)
    return init


class _GvrScKernel:
    """Persistent SparseCore GVR-V2 ring consumer with strict total-order parity.

    Replaces ``block_topk_fused`` when ``publish == 0``, eliminating TensorCore
    ``block_maxima`` computation/writes. Uses exact 1-instruction integer bit
    filtering (distinguishing ``-0.0 < +0.0`` and FTZ-safe for subnormals),
    endpoint-covering anti-aliased pilot strata, and in-flight VMEM compaction
    so candidate pools never overflow regardless of score distribution.
    """

    def __init__(self, meta, s_ref, l_ref, refs, bufs, sems, wide_bufs, ack):
        p, rows, k, skip, return_scores, nsub = meta
        gp = p.gvr_sp
        assert gp is not None
        self.lanes, self.align = _GVR_SC_LANES, p.info.num_lanes
        self.use_wide = gp.use_wide
        self.key_tile = gp.key_tile
        self.full_hbm_tiles = gp.full_hbm_tiles
        self.rem_hbm = gp.rem_hbm
        self.capacity = gp.capacity
        self.compact_watermark = gp.compact_watermark
        self.out_stride = gp.out_stride
        self.stride, self.ring, self.wrap = p.stride, p.ring_rows, p.wrap
        self.rows, self.k, self.skip = rows, k, skip
        self.return_scores = return_scores

        tail = list(refs)
        self.s_ref, self.l_ref = s_ref, l_ref
        self.rdy_ref = tail.pop(0)
        self.ack_ref = tail.pop(0) if self.wrap else None
        self.out_ref = tail.pop(0)
        self.score_out_ref = tail.pop(0) if return_scores else None

        self.row_scores, self.ordered, self.hist, self.out_id_bufs = bufs[:4]
        self.lims, self.rdy_v = bufs[4:6]
        self.out_score_bufs = bufs[6] if return_scores else None
        if self.use_wide:
            self.candidate_ids, self.compact_vals = wide_bufs
        else:
            self.candidate_ids, self.compact_vals = None, None

        self.tile_dma, self.out_id_sems, self.len_sem, self.r_sem = sems[:4]
        self.out_score_sems = sems[4] if return_scores else None
        self.ack_v, self.ack_sem = ack if ack is not None else (None, None)

        self.radix = _StrictSCRadix256(self.hist, min_eligible=_GVR_ORDERED_FINITE_MIN)
        self.first = lax.axis_index("core") * nsub + lax.axis_index("subcore")
        if self.use_wide:
            if self.compact_watermark > 1024:
                self.target_pool = min(
                    self.compact_watermark - 1024,
                    max(
                        self.k + self.k // 2,
                        math.isqrt(self.k * self.compact_watermark) + 1024,
                    ),
                )
            else:
                self.target_pool = self.compact_watermark
        else:
            self.target_pool = self.capacity

    def rslot(self, r):
        return r % self.ring if self.wrap else r

    def scalar(self, ref, idx):
        return plsc.load_gather(ref, [jnp.full(self.lanes, idx, _i32)])[0]

    def read_ready(self):
        _acopy(self.rdy_ref, self.rdy_v, self.r_sem).wait()
        return self.rdy_v[_ds(0, self.lanes)][0]

    def wait_ready(self, target, seen, tokens):
        reps = jnp.clip(tokens >> 16, 1, _POLL_MAX_REPS)
        return lax.cond(
            seen > target,
            lambda c: c,
            lambda _: _poll_until(self.read_ready, target, reps, strict=True),
            seen,
        )

    def send_ack(self, val, inflight, *, wait: bool = False):
        if not self.wrap:
            return jnp.bool_(False)
        assert (
            self.ack_v is not None
            and self.ack_ref is not None
            and self.ack_sem is not None
        )
        cp = _sc_push_dma(self.ack_v, self.ack_ref.at[self.first], self.ack_sem)
        pl.when(inflight)(cp.wait)
        for s in range(0, self.align, self.lanes):
            self.ack_v[_ds(s, self.lanes)] = jnp.full((self.lanes,), val, _i32)
        cp.start()
        if wait:
            cp.wait()
        return jnp.bool_(not wait)

    def _transfer_out(self, row, slot, *, wait: bool):
        off = pl.multiple_of(slot * self.out_stride, _GVR_HBM_ALIGN)
        op_id = _sc_push_dma(
            self.out_id_bufs.at[_ds(off, self.k)],
            self.out_ref.at[row],
            self.out_id_sems.at[slot],
        )
        op_id.wait() if wait else op_id.start()
        if self.return_scores:
            assert (
                self.out_score_bufs is not None
                and self.score_out_ref is not None
                and self.out_score_sems is not None
            )
            op_sc = _sc_push_dma(
                self.out_score_bufs.at[_ds(off, self.k)],
                self.score_out_ref.at[row],
                self.out_score_sems.at[slot],
            )
            op_sc.wait() if wait else op_sc.start()

    def _copy_tile(self, rs, t, *, wait: bool):
        slot = t % _GVR_DMA_BANKS
        src_off = t * self.key_tile
        dst_off = pl.multiple_of(slot * self.key_tile, _GVR_HBM_ALIGN)

        def _do(length):
            op = _dma(
                self.s_ref.at[rs, _ds(src_off, length)],
                self.row_scores.at[_ds(dst_off, length)],
                self.tile_dma.at[slot],
            )
            op.wait() if wait else op.start()

        if self.rem_hbm == 0:
            _do(self.key_tile)
        else:
            lax.cond(
                t < self.full_hbm_tiles,
                lambda: _do(self.key_tile),
                lambda: _do(self.rem_hbm),
            )

    def _run_short_resident(self, rs, row_len, out_ids, out_scores):
        key_tile = self.key_tile
        digits = self.radix.lane_ids
        full_tiles, tail_len, num_tiles = _gvr_row_tile_counts(row_len, key_tile)
        self.radix.clear()

        for offset in range(_GVR_DMA_BANKS):
            pl.when(offset < num_tiles)(
                lambda offset=offset: self._copy_tile(rs, _i32(offset), wait=False)
            )

        def _stage_tile(t_idx, full_vecs, tail, *, unroll: int, refill: bool):
            self._copy_tile(rs, t_idx, wait=True)
            base = pl.multiple_of((t_idx % _GVR_DMA_BANKS) * key_tile, _GVR_HBM_ALIGN)
            t_off = t_idx * key_tile

            def _vec(off, mask, _st):
                bits = _strict_ordered_bits(
                    self.row_scores[_ds(base + off, self.lanes)]
                )
                self.ordered[_ds(t_off + off, self.lanes)] = bits
                self.radix.add_top_byte(bits, mask=mask)

            _gvr_visit_tile_vectors(_vec, full_vecs, tail, digits, None, unroll=unroll)
            if refill:
                pl.when(t_idx + _GVR_DMA_BANKS < num_tiles)(
                    lambda: self._copy_tile(rs, t_idx + _GVR_DMA_BANKS, wait=False)
                )

        lax.fori_loop(
            0,
            full_tiles,
            lambda t, _: _stage_tile(
                t, key_tile // self.lanes, None, unroll=8, refill=True
            ),
            None,
        )
        pl.when(tail_len > 0)(
            lambda: _stage_tile(
                full_tiles, tail_len // self.lanes, tail_len, unroll=4, refill=False
            )
        )

        eff_k = jnp.minimum(_i32(self.k), row_len)
        sel = self.radix.refine_threshold(
            self.ordered, row_len, eff_k, self.radix.pivot(eff_k)
        )
        self.radix.emit_strict(
            self.ordered,
            row_len,
            sel,
            out_ids,
            self.radix.positions,
            out_scores=out_scores,
            out_slots=self.k,
        )

    def _pilot_bound(self, rs, row_len, num_tiles):
        """Estimate cutoff from anti-aliased interior strata while pre-seeding DMAs."""
        strata = jnp.clip(
            _gvr_cdiv(row_len, _GVR_WIDE_CAPACITY),
            _GVR_PILOT_MIN_STRATA,
            _GVR_PILOT_MAX_STRATA,
        )
        sample_count = strata * _GVR_PILOT_SLICE
        stratum = row_len // strata
        usable = stratum - _GVR_PILOT_SLICE

        def _pilot_copy(s, *, wait: bool):
            slot = s % _GVR_DMA_BANKS
            # Quasi-random coprime phase avoids periodic aliasing on repetitive
            # text and skips extreme sequence endpoints (e.g. attention sinks).
            phase = (s * _i32(29) + _i32(17)) & _i32(63)
            off_s = (
                (s * stratum + (usable * phase) // _i32(64)) // _GVR_HBM_ALIGN
            ) * _GVR_HBM_ALIGN
            dst_off = pl.multiple_of(slot * _GVR_PILOT_SLICE, _GVR_HBM_ALIGN)
            op = _dma(
                self.s_ref.at[rs, _ds(off_s, _GVR_PILOT_SLICE)],
                self.row_scores.at[_ds(dst_off, _GVR_PILOT_SLICE)],
                self.tile_dma.at[slot],
            )
            op.wait() if wait else op.start()

        for b in range(_GVR_DMA_BANKS):
            _pilot_copy(_i32(b), wait=False)

        self.radix.clear()

        def _pilot_step(s, _):
            _pilot_copy(s, wait=True)
            bb = pl.multiple_of((s % _GVR_DMA_BANKS) * _GVR_PILOT_SLICE, _GVR_HBM_ALIGN)
            db = s * _GVR_PILOT_SLICE

            @plsc.parallel_loop(0, _GVR_PILOT_SLICE // self.lanes, unroll=8)
            def _stage(i):
                off = i * self.lanes
                bits = _strict_ordered_bits(self.row_scores[_ds(bb + off, self.lanes)])
                self.ordered[_ds(db + off, self.lanes)] = bits
                self.radix.add_top_byte(bits)

            @pl.when(s + _GVR_DMA_BANKS < strata)
            def _refill():
                _pilot_copy(s + _GVR_DMA_BANKS, wait=False)

        lax.fori_loop(0, strata, _pilot_step, None)

        for offset in range(_GVR_DMA_BANKS):
            pl.when(offset < num_tiles)(
                lambda offset=offset: self._copy_tile(rs, _i32(offset), wait=False)
            )

        pilot_rank = jnp.clip(
            (_i32(self.target_pool) * sample_count) // row_len,
            _i32(1),
            sample_count,
        )
        sel = self.radix.refine_threshold(
            self.ordered,
            sample_count,
            pilot_rank,
            self.radix.pivot(pilot_rank),
            shifts=(16, 8),
        )
        tie_threshold = jnp.maximum(
            _i32(16),
            (_i32(self.compact_watermark) * sample_count) // row_len,
        )
        has_heavy_tie = (~sel.no_ties) & (sel.bucket_count >= tie_threshold)

        def _resolve_exact_tie():
            prefix24 = sel.lower >> jnp.uint32(8)
            self.radix.clear()

            def _acc_byte0(i, mask):
                bits = self.ordered[_ds(i * self.lanes, self.lanes)]
                self.radix.add_byte(
                    bits, 0, mask=mask, extra=(bits >> jnp.uint32(8)) == prefix24
                )

            self.radix.for_chunks(sample_count, 8, _acc_byte0)
            p = self.radix.pivot(sel.remaining)
            exact = sel.lower | p.bucket.astype(jnp.uint32)
            return jnp.maximum(exact, jnp.uint32(_GVR_ORDERED_FINITE_MIN))

        gate_u32 = lax.cond(has_heavy_tie, _resolve_exact_tie, lambda: sel.gate)
        bound_u32 = jnp.clip(
            gate_u32,
            jnp.uint32(_GVR_ORDERED_FINITE_MIN),
            jnp.uint32(_GVR_ORDERED_POS_INF),
        )
        return bound_u32, has_heavy_tie

    def _gather_tile_vals(
        self,
        t_off,
        base,
        cnt_before,
        cnt_after,
        eq_kept,
        bound_u32,
        *,
        count_eq: bool,
    ):
        assert self.candidate_ids is not None
        digits = self.radix.lane_ids
        tile_kept = cnt_after - cnt_before

        def _chunk(g, eq_acc):
            off_g = g * self.lanes
            in_tile = (off_g + digits) < tile_kept
            safe_idx = jnp.where(in_tile, cnt_before + off_g + digits, _i32(0))
            raw_ids = plsc.load_gather(self.candidate_ids, [safe_idx], mask=in_tile)
            local_idx = jnp.where(in_tile, raw_ids - t_off, _i32(0))
            vals = plsc.load_gather(self.row_scores, [base + local_idx], mask=in_tile)
            bits = _strict_ordered_bits(vals)
            plsc.store_compressed(
                self.ordered.at[_ds(cnt_before + off_g, self.lanes)],
                bits,
                mask=in_tile,
            )
            self.radix.add_top_byte(bits, mask=in_tile)
            if not count_eq:
                return eq_acc
            eq_mask = (bits == bound_u32) & in_tile
            return eq_acc + plsc.all_reduce_population_count(eq_mask)[0]

        return lax.fori_loop(0, _gvr_cdiv(tile_kept, self.lanes), _chunk, eq_kept)

    def _compact_candidates(self, cnt, bound_u32, strict, scratch_ids):
        """Compact in-VMEM candidates to exact prefix top-k and tighten cutoff."""
        assert self.candidate_ids is not None and self.compact_vals is not None
        first_pivot = self.radix.pivot(_i32(self.k))
        sel = self.radix.refine_threshold(self.ordered, cnt, _i32(self.k), first_pivot)
        new_cnt = jnp.minimum(sel.total, _i32(self.k))
        self.radix.emit_compact(
            self.ordered,
            cnt,
            sel,
            scratch_ids,
            self.compact_vals,
            lambda i: self.candidate_ids[_ds(i * self.lanes, self.lanes)],
        )
        self.radix.clear()

        def _restore():
            def _copy_back(i, mask):
                sl = _ds(i * self.lanes, self.lanes)
                bits = lax.bitcast_convert_type(self.compact_vals[sl], jnp.uint32)
                self.ordered[sl] = bits
                self.candidate_ids[sl] = scratch_ids[sl]
                self.radix.add_top_byte(bits, mask=mask)

            self.radix.for_chunks(new_cnt, 8, _copy_back)

        pl.when(new_cnt > 0)(_restore)
        tighten = sel.total >= _i32(self.k)
        new_bound = jnp.where(tighten, jnp.maximum(bound_u32, sel.lower), bound_u32)
        new_strict = jnp.where(tighten, jnp.bool_(True), strict)
        return new_cnt, _i32(0), new_bound, new_strict

    def _scan_one_tile(
        self,
        t_off,
        base,
        full_vecs,
        tail_len,
        state,
        *,
        unroll: int,
        cap_ties: bool,
    ):
        assert self.candidate_ids is not None
        cnt, eq_kept, bound_u32, strict = state
        digits = self.radix.lane_ids

        def _scan_active():
            eff_bound = jnp.where(strict, bound_u32 + jnp.uint32(1), bound_u32)
            is_nonneg = eff_bound >= jnp.uint32(_GVR_POS_ZERO_ORDERED)

            def _run_predicate(pred_fn):
                def _vec_step(off, mask, cur_cnt):
                    active = pred_fn(self.row_scores[_ds(base + off, self.lanes)])
                    if mask is not None:
                        active = active & mask
                    plsc.store_compressed(
                        self.candidate_ids.at[_ds(cur_cnt, self.lanes)],
                        t_off + off + digits,
                        mask=active,
                    )
                    return cur_cnt + plsc.all_reduce_population_count(active)[0]

                return _gvr_visit_tile_vectors(
                    _vec_step, full_vecs, tail_len, digits, cnt, unroll=unroll
                )

            def _scan_nonneg():
                b_i32 = lax.bitcast_convert_type(
                    eff_bound ^ jnp.uint32(_GVR_F32_SIGN_BIT), _i32
                )
                return _run_predicate(
                    lambda v: lax.bitcast_convert_type(v, _i32) >= b_i32
                )

            def _scan_neg():
                b_u32 = ~eff_bound
                return _run_predicate(
                    lambda v: lax.bitcast_convert_type(v, jnp.uint32) <= b_u32
                )

            cnt_after = lax.cond(is_nonneg, _scan_nonneg, _scan_neg)

            def _gather(*, count_eq: bool):
                return lax.cond(
                    cnt_after > cnt,
                    lambda: self._gather_tile_vals(
                        t_off,
                        base,
                        cnt,
                        cnt_after,
                        eq_kept,
                        bound_u32,
                        count_eq=count_eq,
                    ),
                    lambda: eq_kept,
                )

            if not cap_ties:
                _gather(count_eq=False)
                return cnt_after, eq_kept, bound_u32, strict

            next_eq = lax.cond(
                strict,
                lambda: _gather(count_eq=False),
                lambda: _gather(count_eq=True),
            )
            next_strict = strict | (next_eq >= _i32(self.k))
            return cnt_after, next_eq, bound_u32, next_strict

        done_early = strict & (bound_u32 == jnp.uint32(_GVR_ORDERED_POS_INF))
        return lax.cond(done_early, lambda: state, _scan_active)

    def _scan_candidates(
        self, rs, row_len, init_bound_u32, track_ties, scratch_ids, *, seed_ready
    ):
        key_tile = self.key_tile
        full_tiles, tail_len, num_tiles = _gvr_row_tile_counts(row_len, key_tile)

        def _scan_stream(*, cap_ties: bool, full_unroll: int):
            self.radix.clear()

            @pl.when(~seed_ready)
            def _seed():
                for offset in range(_GVR_DMA_BANKS):
                    pl.when(offset < num_tiles)(
                        lambda offset=offset: self._copy_tile(
                            rs, _i32(offset), wait=False
                        )
                    )

            def _step_tile(t_idx, state, full_vecs, tail, *, unroll: int, refill: bool):
                self._copy_tile(rs, t_idx, wait=True)
                base = pl.multiple_of(
                    (t_idx % _GVR_DMA_BANKS) * key_tile, _GVR_HBM_ALIGN
                )
                t_off = t_idx * key_tile
                next_state = self._scan_one_tile(
                    t_off,
                    base,
                    full_vecs,
                    tail,
                    state,
                    unroll=unroll,
                    cap_ties=cap_ties,
                )
                if refill:
                    pl.when(t_idx + _GVR_DMA_BANKS < num_tiles)(
                        lambda: self._copy_tile(rs, t_idx + _GVR_DMA_BANKS, wait=False)
                    )
                    nc, _, nb, ns = next_state
                    need_compact = (t_idx + 1 < num_tiles) & (
                        nc > _i32(self.compact_watermark)
                    )
                    next_state = lax.cond(
                        need_compact,
                        lambda: self._compact_candidates(nc, nb, ns, scratch_ids),
                        lambda: next_state,
                    )
                return next_state

            init_state = (_i32(0), _i32(0), init_bound_u32, jnp.bool_(False))
            state = lax.fori_loop(
                0,
                full_tiles,
                lambda t, st: _step_tile(
                    t, st, key_tile // self.lanes, None, unroll=full_unroll, refill=True
                ),
                init_state,
            )
            state = lax.cond(
                tail_len > 0,
                lambda: _step_tile(
                    full_tiles,
                    state,
                    tail_len // self.lanes,
                    tail_len,
                    unroll=4,
                    refill=False,
                ),
                lambda: state,
            )
            return state[0]

        return lax.cond(
            track_ties,
            lambda: _scan_stream(cap_ties=True, full_unroll=8),
            lambda: _scan_stream(cap_ties=False, full_unroll=16),
        )

    def _refine_candidates(self, count, sparse_all_finite, out_ids, out_scores):
        assert self.candidate_ids is not None

        def _zero():
            def _clear_ok():
                self.radix.clear_output(out_ids, out_scores, out_slots=self.k)
                return jnp.bool_(True)

            return lax.cond(sparse_all_finite, _clear_ok, lambda: jnp.bool_(False))

        def _refine():
            first_pivot = self.radix.pivot(_i32(self.k))
            exact_ok = (first_pivot.total >= _i32(self.k)) | sparse_all_finite

            def _emit_ok():
                sel = self.radix.refine_threshold(
                    self.ordered, count, _i32(self.k), first_pivot
                )
                self.radix.emit_strict(
                    self.ordered,
                    count,
                    sel,
                    out_ids,
                    lambda i: self.candidate_ids[_ds(i * self.lanes, self.lanes)],
                    out_scores=out_scores,
                    out_slots=self.k,
                    clear_k=self.k,
                )
                return jnp.bool_(True)

            return lax.cond(exact_ok, _emit_ok, lambda: jnp.bool_(False))

        return lax.cond(count == 0, _zero, _refine)

    def _run_wide_sampled(self, rs, row_len, out_ids, out_scores):
        _, _, num_tiles = _gvr_row_tile_counts(row_len, self.key_tile)
        bound_u32, track_ties = self._pilot_bound(rs, row_len, num_tiles)

        def _attempt(st):
            attempt, u32, ties, _ = st
            cnt = self._scan_candidates(
                rs,
                row_len,
                u32,
                ties,
                out_ids,
                seed_ready=attempt == 0,
            )
            sparse_ok = u32 <= jnp.uint32(_GVR_ORDERED_FINITE_MIN)
            done = self._refine_candidates(cnt, sparse_ok, out_ids, out_scores)
            # If attempt 0 under-selected, attempt 1 scans with the finite floor
            # and in-flight compaction, guaranteeing exact completion in 1 pass.
            return (
                attempt + _i32(1),
                jnp.uint32(_GVR_ORDERED_FINITE_MIN),
                jnp.bool_(False),
                done,
            )

        lax.while_loop(
            lambda s: (s[0] < _i32(2)) & (~s[3]),
            _attempt,
            (_i32(0), bound_u32, track_ties, jnp.bool_(False)),
        )

    def _emit_short(self, out_ids, row_len, wave, seen, ack_in):
        @plsc.parallel_loop(0, self.k // self.lanes, unroll=8)
        def _fill(i):
            ids = self.radix.positions(i)
            out_ids[_ds(i * self.lanes, self.lanes)] = jnp.where(ids < row_len, ids, -1)

        return seen, self.send_ack(wave + 1, ack_in)

    def _emit_empty(self, out_ids, out_scores, wave, seen, ack_in):
        self.radix.clear_output(out_ids, out_scores, out_slots=self.k)
        return seen, self.send_ack(wave + 1, ack_in)

    def _select_row_from_ring(
        self, row_id, rs, row_len, out_ids, out_scores, wave, seen, ack_in
    ):
        cur = self.wait_ready(row_id, seen, row_len)
        if not self.use_wide:
            self._run_short_resident(rs, row_len, out_ids, out_scores)
        else:
            lax.cond(
                row_len <= _i32(self.capacity),
                lambda: self._run_short_resident(rs, row_len, out_ids, out_scores),
                lambda: self._run_wide_sampled(rs, row_len, out_ids, out_scores),
            )
        next_ack = self.send_ack(wave + 1, ack_in)
        return cur, next_ack

    def step_row(self, state):
        row_id, wave, seen, ack_in = state
        slot = wave & _i32(1)
        pl.when(wave >= 2)(
            lambda: self._transfer_out(row_id - 2 * self.stride, slot, wait=True)
        )
        off = pl.multiple_of(slot * self.out_stride, _GVR_HBM_ALIGN)
        out_ids = self.out_id_bufs.at[_ds(off, self.out_stride)]
        out_scores = (
            self.out_score_bufs.at[_ds(off, self.out_stride)]
            if self.out_score_bufs is not None
            else None
        )
        row_len = self.scalar(self.lims, row_id)
        rs = self.rslot(row_id)
        if self.skip:
            next_seen, next_ack = lax.cond(
                row_len <= _i32(self.k),
                lambda: self._emit_short(out_ids, row_len, wave, seen, ack_in),
                lambda: self._select_row_from_ring(
                    row_id, rs, row_len, out_ids, out_scores, wave, seen, ack_in
                ),
            )
        else:
            next_seen, next_ack = lax.cond(
                row_len <= 0,
                lambda: self._emit_empty(out_ids, out_scores, wave, seen, ack_in),
                lambda: self._select_row_from_ring(
                    row_id, rs, row_len, out_ids, out_scores, wave, seen, ack_in
                ),
            )
        self._transfer_out(row_id, slot, wait=False)
        return row_id + self.stride, wave + 1, next_seen, next_ack

    def run(self):
        _acopy(self.l_ref, self.lims, self.len_sem).wait()
        init = (self.first, _i32(0), _i32(0), jnp.bool_(False))
        _, final_wave, _, final_ack = lax.while_loop(
            lambda s: s[0] < self.rows, self.step_row, init
        )
        for back in (1, 2):

            @pl.when(final_wave >= back)
            def _drain(back=back):
                w = final_wave - back
                self._transfer_out(self.first + w * self.stride, w & _i32(1), wait=True)

        if self.wrap:
            self.send_ack(_i32(_ACK_DONE_SENTINEL), final_ack, wait=True)


def _build_gvr_sc_kernel(
    p: _Plan,
    rows: int,
    k: int,
    skip_short: bool,
    *,
    return_scores: bool = False,
) -> Callable[..., tuple[jax.Array, ...]]:
    gp = p.gvr_sp
    assert gp is not None
    align = p.info.num_lanes
    skip = skip_short and not return_scores

    sc_bufs: list[Any] = [
        _v(_GVR_DMA_BANKS * gp.key_tile, _f32),
        _v(gp.capacity + _GVR_SC_LANES, jnp.uint32),
        _v(_GVR_RADIX_BINS, _i32),
        _v(2 * gp.out_stride, _i32),
        _v(gp.limit_words, _i32),
        _v(align, _i32),
    ]
    if return_scores:
        sc_bufs.append(_v(2 * gp.out_stride, _i32))
    sems: list[Any] = [_DMA((_GVR_DMA_BANKS,)), _DMA((2,)), _DMA, _DMA]
    if return_scores:
        sems.append(_DMA((2,)))
    scratch: dict[str, Any] = {
        "bufs": tuple(sc_bufs),
        "sems": tuple(sems),
    }
    if gp.use_wide:
        scratch["wide_bufs"] = (
            _v(gp.capacity + _GVR_SC_LANES, _i32),
            _v(gp.out_stride, _i32),
        )
    if p.wrap:
        scratch["ack"] = (_v(align), _DMA)

    sds = jax.ShapeDtypeStruct
    out_t: tuple[jax.ShapeDtypeStruct, ...] = (sds((rows, k), _i32),)
    if return_scores:
        out_t += (sds((rows, k), _i32),)
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=p.sc_cores
    )
    meta = (p, rows, k, skip, return_scores, mesh.num_subcores)

    def sc_body(s_ref, l_ref, *refs, bufs, sems, wide_bufs=None, ack=None):
        _GvrScKernel(meta, s_ref, l_ref, refs, bufs, sems, wide_bufs, ack).run()

    cp = pltpu.CompilerParams(has_side_effects=False, needs_layout_passes=False)
    return cast(
        Callable[..., tuple[jax.Array, ...]],
        pl.kernel(
            sc_body,
            out_t,
            mesh=mesh,
            scratch_types=scratch,
            compiler_params=cp,
            name="gvr_topk_fused",
        ),
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


# Not jitted: an outer jit / shard_map preserves the shared scheduling-group
# metadata between the concurrent TensorCore and SparseCore kernels.
def fused_score_and_block_topk(
    q: jax.Array,
    kv_cache: jax.Array | tuple[jax.Array, ...],
    page_table: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    query_start_loc: jax.Array,
    *,
    layout: PackedFP8Layout | None = None,
    topk: int,
    width: int,
    query_size: int,
    maxima_block: int = 8,
    publish: int = 0,
    skip_short_rows: bool = False,
    ue8m0_scale: bool = False,
    return_scores: bool = False,
    issue_depth: int | None = None,
    scheduling_group_id: int | None = None,
    sc_consumer: str = "auto",
) -> jax.Array | tuple[jax.Array, ...]:
    """Run persistent TensorCore scoring and SparseCore block top-k concurrently.

    Streams scores (and optional block maxima) across a transient HBM ring
    bounded to ``<= 512 MiB`` (``FUSED_SCORE_ELEMENTS`` FP32 elements),
    wrapping via ready/ack handshakes when ``tokens * aligned_width`` exceeds
    the ring budget.

    Args:
        q: FP8 E4M3 queries ``[tokens, 32, 128]``.
        kv_cache: Packed FP8 int32 bank(s) or 4D SAL uint8 cache.
        page_table: Int32 ``[num_reqs, pages_per_seq]`` page table (``-1`` for
            invalid holes).
        weights: Per-head weights ``[tokens, 32]`` (cast directly to BF16 on
            the 8-row direct prefill path, matching ``common._weighted_selector``).
        lengths: Int32 ``[tokens]`` visible key counts, clipped to ``[0, width]``.
        query_start_loc: Int32 ``[num_reqs + 1]`` cumulative query offsets.
        layout: Optional ``PackedFP8Layout`` inferred from ``kv_cache`` if omitted.
        topk: Number of selected keys per row.
        width: Static key width (padded internally to a ``key_tile`` multiple).
        query_size: Query tile hint (8 selects the direct prefill scorer; <= 6
            selects the packed multi-fragment scorer).
        maxima_block: Block size for coarse maxima reduction (power of two
            dividing 128).
        publish: Optional number of coarse block IDs to publish per row.
        skip_short_rows: Emit ``[0, ..., length - 1]`` directly when
            ``length <= topk`` and ``return_scores=False``.
        ue8m0_scale: Interpret per-key cache scales as UE8M0 bytes (SAL cache).
        return_scores: Also return ``int32`` raw FP32 score bits for selected IDs.
        issue_depth: Optional MXU issue depth override (defaults to 10).
        scheduling_group_id: Optional XLA scheduling-group ID.

    Returns:
        Int32 ``[tokens, topk]`` selected token IDs (or tuple adding published
        block IDs and/or int32 raw FP32 score bits when requested).

        Cutoff & ordering contract:
        - Keys are ranked by total 32-bit ordered FP32 bits (``-inf`` excluded;
          ``-0.0 < +0.0``).
        - All visible keys strictly above the ``topk``-th score are selected;
          ties at the exact ``topk``-th score keep the **lowest visible token
          IDs** across pages and within blocks.
        - Output IDs are emitted in **strictly ascending order**, padded with
          ``-1`` (and ``-inf`` bits when ``return_scores=True``) when
          ``length < topk``.
    """
    if q.ndim != 3 or q.shape[1:] != (32, 128):
        raise ValueError(f"Expected q shape [tokens, 32, 128], got {q.shape}")
    if q.dtype != jnp.float8_e4m3fn:
        raise ValueError(f"Expected FP8 E4M3 queries, got {q.dtype}")
    tokens = q.shape[0]
    if weights.shape != (tokens, 32):
        raise ValueError(f"Expected weights shape ({tokens}, 32), got {weights.shape}")
    if lengths.shape != (tokens,):
        raise ValueError(f"Expected lengths shape ({tokens},), got {lengths.shape}")
    if query_start_loc.shape != (page_table.shape[0] + 1,):
        raise ValueError(
            f"Expected query_start_loc shape ({page_table.shape[0] + 1},), "
            f"got {query_start_loc.shape}"
        )
    banks, resolved_layout = common._dense_cache(kv_cache, layout)
    p = _selection_and_ring_plan(
        tokens,
        width,
        topk,
        maxima_block,
        publish,
        query_size,
        resolved_layout,
        return_scores=return_scores,
        sc_consumer=sc_consumer,
    )
    if p is None:
        backend = jax.default_backend()
        gen = pltpu.get_tpu_info().generation if backend == "tpu" else None
        raise ValueError(
            "Unsupported fused_score_and_block_topk shapes: "
            f"tokens={tokens}, width={width}, topk={topk}, "
            f"maxima_block={maxima_block}, publish={publish}, "
            f"query_size={query_size}, return_scores={return_scores}, "
            f"sc_consumer={sc_consumer}, backend={backend}, tpu_generation={gen}"
        )

    lanes, cap, wrap = p.info.num_lanes, p.capacity, p.wrap
    eff_skip = (
        skip_short_rows
        and not return_scores
        and (
            p.gvr_sp is not None
            or (p.sp is not None and can_skip_short_rows(topk, p.sp.fblk, publish))
        )
    )
    bank_rows = common._bank_rows(banks, resolved_layout)
    row_shift = 4 if max(bank_rows) <= 1 << 27 else 2
    table, valid_pages = common._dense_page_table(
        page_table,
        resolved_layout,
        bank_rows[0],
        cap,
        p.key_tile,
        lanes,
        row_shift,
    )
    sc_lens = _pad_1d(jnp.clip(lengths.astype(_i32), 0, width), lanes)
    offsets = _pad_1d(
        jnp.minimum(query_start_loc.astype(_i32), tokens).at[-1].set(tokens),
        lanes,
        fill=tokens,
    )
    valid_pad = _pad_1d(valid_pages.astype(_i32), lanes)
    w_f32, w_rows = weights.astype(_f32), _align(tokens, p.info.num_sublanes)
    if w_rows > tokens:
        w_f32 = jnp.pad(w_f32, ((0, w_rows - tokens), (0, 0)))

    slens = (offsets.shape[0], sc_lens.shape[0], valid_pad.shape[0])
    s0 = (tokens, page_table.shape[0], len(banks), table.shape[-1])
    tc_call = _build_tc_kernel(
        p,
        resolved_layout,
        (*s0, q.dtype, row_shift, slens, w_rows),
        topk if eff_skip else 0,
        ue8m0_scale=ue8m0_scale,
        issue_depth=issue_depth,
    )
    if p.gvr_sp is not None:
        sc_call = _build_gvr_sc_kernel(
            p, tokens, topk, eff_skip, return_scores=return_scores
        )
    else:
        sc_call = _build_sc_kernel(
            p, tokens, topk, publish, eff_skip, return_scores=return_scores
        )

    scores_ring = lax.empty((p.ring_rows, cap), _f32)
    mcols = 0
    if p.given:
        assert p.sp is not None
        mcols = max(cap // maxima_block, (p.sel_block // maxima_block) * p.sp.bw)
    maxima_ring = lax.empty((p.ring_rows, mcols), _f32) if p.given else None
    sds = jax.ShapeDtypeStruct
    out_t: tuple[jax.ShapeDtypeStruct, ...] = (sds((tokens, topk), _i32),)
    if publish:
        out_t += (sds((tokens, publish), _i32),)
    if return_scores:
        out_t += (sds((tokens, topk), _i32),)

    gid = str(
        scheduling_group_id
        if scheduling_group_id is not None
        else reserve_scheduling_group_ids(1)
    )

    # Tie the single-iteration while_loop predicate to all inputs and ring buffers
    # so XLA cannot fold the loop away (its body isolates ready_h/ack_h zeroing
    # from LICM/CSE across layers or lax.scan) or hoist kernels past producers.
    opt_max = (maxima_ring,) if maxima_ring is not None else ()
    b0 = (jnp.bool_(True), q, w_f32, banks, table, offsets)
    start = lax.optimization_barrier((*b0, valid_pad, sc_lens, scores_ring, *opt_max))[
        0
    ]

    def launch(loop_state):
        def pin(x):
            return pltpu.with_memory_space_constraint(x, pltpu.HBM)

        zero_i32 = lax.optimization_barrier((_i32(0), loop_state[0], q, sc_lens))[0]
        scores_h, lens_h = pin(scores_ring), pin(sc_lens)
        ready_h = pin(jnp.broadcast_to(zero_i32, (lanes,)))
        max_opt = (pin(maxima_ring),) if maxima_ring is not None else ()
        ack_opt = (pin(jnp.broadcast_to(zero_i32, (p.stride, lanes))),) if wrap else ()
        shared = (scores_h, *max_opt, ready_h, *ack_opt)
        tc_head = tuple(map(pin, (q, w_f32, *banks, table, offsets)))
        # Share one program-unique scheduling group so XLA co-schedules the
        # persistent TC producer and SC consumer concurrently on the same ring.
        with set_xla_metadata(_scheduling_group_id=gid):
            sc_out = sc_call(scores_h, lens_h, *max_opt, ready_h, *ack_opt)
            (tc_dummy,) = tc_call(*tc_head, lens_h, pin(valid_pad), *shared)
        # Bind tc_dummy[0] (always 0) into every output so XLA cannot DCE the
        # pure tc_call even if a caller discards one of the outputs.
        anchored = tuple(out.at[0, 0].add(tc_dummy[0]) for out in sc_out)
        return False, anchored

    init_out = tuple(lax.empty(s.shape, s.dtype) for s in out_t)
    _, sc_out = lax.while_loop(lambda s: s[0], launch, (start, init_out))
    return sc_out if len(sc_out) > 1 else sc_out[0]
