# SPDX-FileCopyrightText: Copyright 2026 Google LLC
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Radix selection for fused_score_topk and scoring rules for candidate publication."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu_sc as plsc

FP32_BITS = jnp.finfo(jnp.float32).bits
FP32_SIGN_BIT = 1 << (FP32_BITS - 1)
UINT32_MAX = jnp.iinfo(jnp.uint32).max
FP32_NEG_INF_BITS = 0xFF800000
ORDERED_NEG_INF = UINT32_MAX ^ FP32_NEG_INF_BITS


def _ordered_bits(keys: jax.Array) -> jax.Array:
    """Preserve FP32 radix ordering, including signed zero."""
    bits = keys.view(jnp.uint32)
    sign = (bits.view(jnp.int32) >> (FP32_BITS - 1)).view(jnp.uint32)
    return bits ^ (sign | jnp.uint32(FP32_SIGN_BIT))


# 11-11-10 radix over 32-bit ordered FP32 keys: 3 passes max (often 2, since
# top 22 bits cover sign + full 8-bit exponent + 13 mantissa bits) in 8 KiB.
BLOCK_RADIX_PASSES = ((21, 11), (10, 11), (0, 10))
BLOCK_RADIX_TOP_SHIFT, BLOCK_RADIX_TOP_BITS = BLOCK_RADIX_PASSES[0]
BLOCK_RADIX_BUCKETS = 1 << max(bits for _, bits in BLOCK_RADIX_PASSES)
assert sum(bits for _, bits in BLOCK_RADIX_PASSES) == FP32_BITS


class Radix:
    """Radix selection over ordered FP32 key bits staged in VMEM.

    11-11-10 histograms refine the quota-th largest key, then one pass emits
    the winners in candidate order, so IDs come out ascending without a sort.
    """

    def __init__(self, histogram, lanes):
        self.histogram, self.lanes = histogram, lanes
        self.lane_ids = jnp.arange(lanes, dtype=jnp.int32)
        self.zero_vec = jnp.zeros(lanes, jnp.int32)

    def positions(self, i):
        return i * self.lanes + self.lane_ids

    def clear(self, size=BLOCK_RADIX_BUCKETS):
        @plsc.parallel_loop(0, size, self.lanes, unroll=8)
        def clear(i):
            self.histogram[pl.ds(i, self.lanes)] = self.zero_vec

    def add(self, bits):
        """Count the top 11 bits of the keys above -inf."""
        digits = (bits >> BLOCK_RADIX_TOP_SHIFT).astype(jnp.int32)
        counts, last = plsc.scan_count(digits, mask=bits > ORDERED_NEG_INF)
        plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

    def stage_chunks(self, dest, start_chunk, chunks, values, unroll=8):
        """Stage ordered bits starting at `start_chunk` and accumulate counts."""

        @plsc.parallel_loop(0, chunks, unroll=unroll)
        def stage(i):
            bits = _ordered_bits(values(i))
            dest[pl.ds((start_chunk + i) * self.lanes, self.lanes)] = bits.view(
                dest.dtype
            )
            self.add(bits)

    def prepare(self, dest, chunks, values, unroll=8):
        """Stage ordered bits and seed their top-digit histogram."""
        self.clear(1 << BLOCK_RADIX_TOP_BITS)
        self.stage_chunks(dest, 0, chunks, values, unroll=unroll)

    def pivot(self, quota, size=BLOCK_RADIX_BUCKETS, known_total=None):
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
            jnp.int32(quota), 1 << BLOCK_RADIX_TOP_BITS
        )
        keep_all = total <= quota
        done = keep_all | (remaining == count)
        remaining_bits = jnp.int32(BLOCK_RADIX_TOP_SHIFT)
        for shift, width in BLOCK_RADIX_PASSES[1:]:
            nbuckets = 1 << width
            mask = nbuckets - 1

            def run_pass(state, shift=shift, width=width, nbuckets=nbuckets, mask=mask):
                pfx, rem, _, cnt = state
                self.clear(nbuckets)

                @plsc.parallel_loop(0, chunks, unroll=8)
                def refine(i):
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

    def select(self, values, chunks, destination, ids=None, *, saved_histogram=None):
        quota = destination.shape[0]
        top_buckets = 1 << BLOCK_RADIX_TOP_BITS
        if saved_histogram is not None:

            @plsc.parallel_loop(0, top_buckets, self.lanes, unroll=8)
            def save(i):
                saved_histogram[pl.ds(i, self.lanes)] = self.histogram[
                    pl.ds(i, self.lanes)
                ]

        cutoff = self.threshold(values, chunks, quota)
        if saved_histogram is not None:

            @plsc.parallel_loop(0, top_buckets, self.lanes, unroll=8)
            def restore(i):
                self.histogram[pl.ds(i, self.lanes)] = saved_histogram[
                    pl.ds(i, self.lanes)
                ]

        self.emit(values, chunks, quota, cutoff, destination, ids)
        return jnp.minimum(cutoff[0], quota)

    def emit(self, values, chunks, quota, selection, destination, ids=None):
        """Write `ids(i)` (default: positions) of the selected keys, -1 after."""
        lanes, ids = self.lanes, ids or self.positions
        total, lower, gate, remaining, done = selection

        @plsc.parallel_loop(
            jnp.minimum(total // lanes * lanes, quota), quota, lanes, unroll=4
        )
        def initialize(i):
            destination[pl.ds(i, lanes)] = jnp.full(lanes, -1, jnp.int32)

        def store(i, count, selected):
            ranks = plsc.cumsum(selected.astype(jnp.int32))
            plsc.store_scatter(destination, [count + ranks - 1], ids(i), mask=selected)
            return count + plsc.all_reduce_population_count(selected)

        @plsc.parallel_loop(
            0, jnp.where(done, chunks, 0), carry=self.zero_vec, unroll=8
        )
        def emit_whole(i, count):
            bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            return store(i, count, bits >= gate)

        @plsc.parallel_loop(
            0,
            jnp.where(done, 0, chunks),
            carry=(self.zero_vec, self.zero_vec),
            unroll=4,
        )
        def emit_ranked(i, state):
            count, ties = state
            bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            equal = bits == lower
            ranks = plsc.cumsum(equal.astype(jnp.int32)) + ties
            selected = (bits > lower) | (equal & (ranks <= remaining))
            return store(i, count, selected), ties + plsc.all_reduce_population_count(
                equal
            )


@functools.partial(jax.jit, static_argnames=("block_size",))
def candidate_block_scores(
    scores: jax.Array, lengths: jax.Array, *, block_size: int
) -> jax.Array:
    """Reduce visible token scores by block and force the newest block to win."""
    rows, width = scores.shape
    # Only the newest visible block can be partial, and it always wins.
    padded = jnp.pad(
        scores, ((0, 0), (0, -width % block_size)), constant_values=-jnp.inf
    )
    maxima = padded.reshape(rows, pl.cdiv(width, block_size), block_size).max(-1)
    return visible_block_scores(
        maxima, jnp.clip(lengths, 0, width), block_size=block_size
    )


def visible_block_scores(
    maxima: jax.Array, lengths: jax.Array, *, block_size: int
) -> jax.Array:
    """`candidate_block_scores` from the scores' block maxima.

    Blocks at or past each row's length may hold anything; they become -inf,
    and the newest visible block is forced to win.
    """
    lengths = jnp.clip(lengths, 0, maxima.shape[1] * block_size)
    blocks = jnp.arange(maxima.shape[1])[None, :]
    live = pl.cdiv(lengths, block_size)[:, None]
    visible = jnp.where(blocks < live, maxima, -jnp.inf)
    return jnp.where(blocks == live - 1, jnp.inf, visible)
