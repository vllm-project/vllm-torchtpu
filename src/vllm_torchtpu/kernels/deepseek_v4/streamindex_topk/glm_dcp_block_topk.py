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
"""SparseCore block selection for GLM DCP2 long-window verify rows."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import BITS_NEG_INF

from .streaming_topk import (
    FP32_BITS,
    FP32_SIGN_BIT,
    ORDERED_NEG_INF,
    RADIX_BITS,
    RADIX_BUCKETS,
    RADIX_MASK,
    _ordered_bits,
)


class _Radix:
    """Radix selection over ordered FP32 key bits staged in VMEM.

    Byte histograms refine the quota-th largest key, then one pass emits the
    winners in candidate order, so IDs come out ascending without a sort.
    """

    def __init__(self, histogram, lanes):
        self.histogram, self.lanes = histogram, lanes
        self.lane_ids = jnp.arange(lanes, dtype=jnp.int32)

    def positions(self, i):
        return i * self.lanes + self.lane_ids

    def clear(self):
        @plsc.parallel_loop(0, RADIX_BUCKETS, self.lanes, unroll=4)
        def clear(i):
            self.histogram[pl.ds(i, self.lanes)] = jnp.zeros(self.lanes, jnp.int32)

    def add(self, bits):
        """Count the top byte of the keys above -inf."""
        digits = (bits >> (FP32_BITS - RADIX_BITS)).astype(jnp.int32)
        counts, last = plsc.scan_count(digits, mask=bits > ORDERED_NEG_INF)
        plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

    def prepare(self, dest, chunks, values, unroll=4):
        """Stage ordered bits and seed their top-byte histogram."""
        self.clear()

        @plsc.parallel_loop(0, chunks, unroll=unroll)
        def stage(i):
            bits = _ordered_bits(values(i))
            dest[pl.ds(i * self.lanes, self.lanes)] = bits.view(dest.dtype)
            self.add(bits)

    def pivot(self, quota):
        """The bucket holding the quota-th largest counted key."""
        histogram, lanes = self.histogram, self.lanes
        zero = jnp.asarray(0, jnp.int32)

        @plsc.parallel_loop(0, RADIX_BUCKETS, lanes, carry=zero, unroll=2)
        def total(i, running):
            cumulative = plsc.cumsum(histogram[pl.ds(i, lanes)]) + running
            histogram[pl.ds(i, lanes)] = cumulative
            return cumulative[-1]

        @plsc.parallel_loop(0, RADIX_BUCKETS, lanes, carry=zero, unroll=2)
        def find(i, bucket):
            below = histogram[pl.ds(i, lanes)] <= total - quota
            return bucket + plsc.all_reduce_population_count(below)[0]

        bucket = jnp.minimum(find, RADIX_MASK)
        index = jnp.maximum(bucket - self.lane_ids, 0)
        gathered = plsc.load_gather(histogram, [index])
        cumulative, previous = gathered[0], gathered[1]
        count = cumulative - jnp.where(bucket > 0, previous, 0)
        return bucket, quota - (total - cumulative), total, count

    def threshold(self, values, chunks, quota):
        """The quota-th largest key; the top byte's histogram is filled."""
        lanes = self.lanes
        prefix, remaining, total, count = self.pivot(jnp.int32(quota))
        keep_all = total <= quota
        done = keep_all | (remaining == count)
        remaining_bits = jnp.int32(FP32_BITS - RADIX_BITS)
        for shift in reversed(range(0, FP32_BITS - RADIX_BITS, RADIX_BITS)):
            self.clear()

            @plsc.parallel_loop(0, jnp.where(done, 0, chunks), unroll=8)
            def refine(i, shift=shift, prefix=prefix):
                bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
                match = (bits >> (shift + RADIX_BITS)) == prefix.astype(jnp.uint32)
                digits = ((bits >> shift) & RADIX_MASK).astype(jnp.int32)
                counts, last = plsc.scan_count(digits, mask=match)
                plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

            bucket, next_remaining, _, count = self.pivot(remaining)
            prefix = jnp.where(done, prefix, (prefix << RADIX_BITS) | bucket)
            remaining = jnp.where(done, remaining, next_remaining)
            remaining_bits = jnp.where(done, remaining_bits, shift)
            done |= remaining == count
        lower = prefix.astype(jnp.uint32) << remaining_bits.astype(jnp.uint32)
        floor = jnp.uint32(ORDERED_NEG_INF + 1)
        gate = jnp.where(keep_all, floor, jnp.maximum(lower, floor))
        return total, lower, gate, remaining, done

    def emit(
        self, values, chunks, quota, selection, destination, ids=None, score_dst=None
    ):
        """Write `ids(i)` (default: positions) of the selected keys, -1 after."""
        lanes, ids = self.lanes, ids or self.positions
        total, lower, gate, remaining, done = selection

        @plsc.parallel_loop(
            jnp.minimum(total // lanes * lanes, quota), quota, lanes, unroll=4
        )
        def initialize(i):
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
            0, jnp.where(done, chunks, 0), carry=jnp.zeros(lanes, jnp.int32), unroll=8
        )
        def emit_whole(i, count):
            bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            return store(i, count, bits >= gate)

        @plsc.parallel_loop(
            0,
            jnp.where(done, 0, chunks),
            carry=(jnp.zeros(lanes, jnp.int32), jnp.zeros(lanes, jnp.int32)),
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


# Measured on v7x for an 8 request x 6 verify-token bucket and 1M context.
_BLOCK_SIZE = 8
_CHUNK = 8192
_WIDTH = 524288
_K = 2048


def is_supported(shape: tuple[int, ...], k: int) -> bool:
    if shape != (48, _WIDTH) or k != _K or jax.default_backend() != "tpu":
        return False
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if (
        sc is None
        or info.num_lanes < shape[0]
        or sc.num_lanes % _BLOCK_SIZE
        or _CHUNK % (sc.num_lanes * _BLOCK_SIZE)
    ):
        return False
    blocks = pl.cdiv(k + 1, sc.num_lanes) * sc.num_lanes
    words = (
        RADIX_BUCKETS
        + blocks
        + 2 * blocks * _BLOCK_SIZE
        + 2 * k
        + info.num_lanes
        + _WIDTH // _BLOCK_SIZE
        + 2 * _CHUNK
    )
    return 4 * words <= sc.vmem_capacity_bytes


def select(
    score_words: jax.Array, row_lengths: jax.Array, scheduling_group_id: int | None
) -> tuple[jax.Array, jax.Array]:
    """Return local IDs in index order and matching raw FP32 score words.

    Ranking k blocks by maximum suffices because each block contributes a
    distinct witness. Force the last block (it may contain dirty padding)
    and reserve one extra block so the other k witnesses remain. Clip its
    keys to the real row length during the second radix selection.
    """
    rows, width = score_words.shape
    sc = plsc.get_sparse_core_info()
    lanes = sc.num_lanes
    blocks = pl.cdiv(_K + 1, lanes) * lanes
    candidates = blocks * _BLOCK_SIZE
    length_words = pltpu.get_tpu_info().num_lanes
    lengths = jnp.pad(jnp.clip(row_lengths, 0, width), (0, length_words - rows))
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=min(sc.num_cores, pl.cdiv(rows, sc.num_subcores)),
    )
    out = jax.ShapeDtypeStruct((rows, _K), jnp.int32)

    @pl.kernel(
        out_type=(out, out),
        mesh=mesh,
        scratch_types=dict(
            histogram=pltpu.VMEM((RADIX_BUCKETS,), jnp.int32),
            block_ids=pltpu.VMEM((blocks,), jnp.int32),
            maxima=pltpu.VMEM((width // _BLOCK_SIZE,), jnp.float32),
            score_buffers=pltpu.VMEM((2 * _CHUNK,), jnp.int32),
            fetched=pltpu.VMEM((candidates,), jnp.int32),
            keys=pltpu.VMEM((candidates,), jnp.int32),
            output=pltpu.VMEM((_K,), jnp.int32),
            output_scores=pltpu.VMEM((_K,), jnp.int32),
            limits=pltpu.VMEM((length_words,), jnp.int32),
            score_sems=pltpu.SemaphoreType.DMA((2,)),
            fetch_sem=pltpu.SemaphoreType.DMA,
            length_sem=pltpu.SemaphoreType.DMA,
            output_sem=pltpu.SemaphoreType.DMA,
            output_score_sem=pltpu.SemaphoreType.DMA,
        ),
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="glm_dcp_block_topk",
    )
    def kernel(
        score_ref,
        length_ref,
        out_ref,
        score_result,
        *,
        histogram,
        block_ids,
        maxima,
        score_buffers,
        fetched,
        keys,
        output,
        output_scores,
        limits,
        score_sems,
        fetch_sem,
        length_sem,
        output_sem,
        output_score_sem,
    ):
        radix = _Radix(histogram, lanes)
        first = jax.lax.axis_index("core") * mesh.num_subcores + jax.lax.axis_index(
            "subcore"
        )
        stride = mesh.num_cores * mesh.num_subcores
        span = lanes * _BLOCK_SIZE

        def scalar(ref, index):
            return plsc.load_gather(ref, [jnp.full(lanes, index, jnp.int32)])[0]

        def wait_output(row_id):
            pltpu.make_async_copy(output, out_ref.at[row_id], output_sem).wait()
            pltpu.make_async_copy(
                output_scores, score_result.at[row_id], output_score_sem
            ).wait()

        pltpu.async_copy(length_ref, limits, length_sem).wait()

        @pl.loop(first, rows, step=stride)
        def row(row_id):
            tokens = scalar(limits, row_id)
            reads = pl.cdiv(tokens, _CHUNK)

            def read(c, slot):
                return pltpu.make_async_copy(
                    score_ref.at[pl.ds(row_id * width + c * _CHUNK, _CHUNK)],
                    score_buffers.at[pl.ds(slot * _CHUNK, _CHUNK)],
                    score_sems.at[slot],
                )

            pl.when(reads > 0)(lambda: read(0, 0).start())

            @pl.loop(0, reads)
            def reduce_chunk(c):
                slot = c % 2
                read(c, slot).wait()
                pl.when(c + 1 < reads)(lambda: read(c + 1, 1 - slot).start())

                @plsc.parallel_loop(0, _CHUNK // span, unroll=8)
                def reduce(i):
                    window = score_buffers.at[pl.ds(slot * _CHUNK + i * span, span)]
                    offsets = radix.lane_ids * _BLOCK_SIZE
                    values = plsc.load_gather(window, [offsets]).view(jnp.float32)
                    for j in range(1, _BLOCK_SIZE):
                        values = jnp.maximum(
                            values,
                            plsc.load_gather(window, [offsets + j]).view(jnp.float32),
                        )
                    maxima[pl.ds(c * (_CHUNK // _BLOCK_SIZE) + i * lanes, lanes)] = (
                        values
                    )

            live_blocks = pl.cdiv(tokens, _BLOCK_SIZE)
            block_chunks = pl.cdiv(live_blocks, lanes)

            def block_values(i):
                positions = radix.positions(i)
                vals = maxima[pl.ds(i * lanes, lanes)]
                vals = jnp.where(positions == live_blocks - 1, jnp.inf, vals)
                return jnp.where(positions < live_blocks, vals, -jnp.inf)

            radix.prepare(maxima, block_chunks, block_values, unroll=8)
            cutoff = radix.threshold(maxima, block_chunks, blocks)
            radix.emit(maxima, block_chunks, blocks, cutoff, block_ids)
            chosen = jnp.minimum(cutoff[0], blocks)

            def copy(slot, block):
                return pltpu.make_async_copy(
                    score_ref.at[
                        pl.ds(row_id * width + block * _BLOCK_SIZE, _BLOCK_SIZE)
                    ],
                    fetched.at[pl.ds(slot * _BLOCK_SIZE, _BLOCK_SIZE)],
                    fetch_sem,
                )

            @pl.loop(0, chosen)
            def issue(slot):
                copy(slot, scalar(block_ids, slot)).start()

            pl.loop(0, chosen)(lambda _: copy(0, 0).wait())

            def owners(i):
                positions = radix.positions(i)
                parent = plsc.load_gather(block_ids, [positions // _BLOCK_SIZE])
                return parent, parent * _BLOCK_SIZE + positions % _BLOCK_SIZE

            def key_values(i):
                owner, ids = owners(i)
                values = fetched[pl.ds(i * lanes, lanes)].view(jnp.float32)
                return jnp.where((owner >= 0) & (ids < tokens), values, -jnp.inf)

            key_chunks = pl.cdiv(chosen * _BLOCK_SIZE, lanes)
            radix.prepare(keys, key_chunks, key_values)
            selection = radix.threshold(keys, key_chunks, _K)
            pl.when(row_id > first)(lambda: wait_output(row_id - stride))
            radix.emit(
                keys,
                key_chunks,
                _K,
                selection,
                output,
                lambda i: owners(i)[1],
                score_dst=output_scores,
            )
            pltpu.async_copy(output_scores, score_result.at[row_id], output_score_sem)
            pltpu.async_copy(output, out_ref.at[row_id], output_sem)

        @pl.when(first < rows)
        def drain():
            wait_output(first + ((rows - 1 - first) // stride) * stride)

    result = kernel(score_words.reshape(-1), lengths)
    if scheduling_group_id is not None:
        result = jax.tree.map(
            lambda x: xla_metadata.set_xla_metadata(
                x, _scheduling_group_id=scheduling_group_id
            ),
            result,
        )
    return result
