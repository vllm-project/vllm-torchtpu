# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2024-2025 SGLang Team
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SparseCore DeepSelect-style Top-K over logical key indices.

Adapted from deepseek-ai/DeepSelect's scan/filter/compact algorithm:
https://github.com/deepseek-ai/DeepSelect/blob/main/docs/DeepSelect-deep-dive.zh.md
Uses shuffled block visits, pipelined DMA and exact score/index radix selection.
"""

from __future__ import annotations

import functools
import math
import random
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.deepseek_v41.index_selection.tuned_block_sizes import (
    STREAMING_TOPK_CONFIG,
    STREAMING_TOPK_ROW_SPLIT,
    StreamingTopKConfig,
)

# Byte-wise radix passes over IEEE FP32 keys. These describe the representation,
# independently of TensorCore/SparseCore lane counts.
RADIX_BITS = jnp.iinfo(jnp.uint8).bits
RADIX_BUCKETS = 1 << RADIX_BITS
RADIX_MASK = RADIX_BUCKETS - 1
FP32_BITS = jnp.finfo(jnp.float32).bits
FP32_SIGN_BIT = 1 << (FP32_BITS - 1)
FP32_EXPONENT_MASK = ((1 << jnp.finfo(jnp.float32).nexp) - 1) << jnp.finfo(
    jnp.float32
).nmant
UINT32_MAX = jnp.iinfo(jnp.uint32).max
FP32_NEG_INF_BITS = 0xFF800000
ORDERED_NEG_INF = UINT32_MAX ^ FP32_NEG_INF_BITS
BF16_BITS = jnp.finfo(jnp.bfloat16).bits
BF16_HIGH_MASK = (UINT32_MAX << BF16_BITS) & UINT32_MAX


class _Selection(NamedTuple):
    count: jax.Array
    threshold: jax.Array
    threshold_id: jax.Array
    have_threshold: jax.Array
    boundary_ties: jax.Array


def _ordered_bits(keys: jax.Array) -> jax.Array:
    """Preserve FP32 radix ordering, including signed zero."""
    bits = keys.view(jnp.uint32)
    sign = (bits.view(jnp.int32) >> (FP32_BITS - 1)).view(jnp.uint32)
    return bits ^ (sign | jnp.uint32(FP32_SIGN_BIT))


class _BufferSizes(NamedTuple):
    output_width: int
    bootstrap_width: int
    chunk_size: int
    capacity: int
    id_capacity: int
    resident_bytes: int
    order_width: int


def _buffer_sizes(k, width, block_size, threshold, mapping_width, info, sc):
    config = STREAMING_TOPK_CONFIG.get(
        (info.generation, width, k), StreamingTopKConfig()
    )
    blocks = pl.cdiv(width, block_size)
    order_width = pl.cdiv(blocks, info.num_lanes) * info.num_lanes if blocks > 2 else 0
    output_width = pl.cdiv(k, info.num_lanes) * info.num_lanes
    bootstrap_width = min(block_size, config.bootstrap_multiplier * k)
    chunk_size = math.gcd(block_size, bootstrap_width)
    capacity = max(k + threshold + chunk_size, bootstrap_width, output_width)
    id_capacity = capacity
    word_bytes = jnp.dtype(jnp.int32).itemsize
    resident_bytes = word_bytes * (
        capacity
        + id_capacity
        + 2 * k
        + RADIX_BUCKETS
        + 2 * sc.num_lanes  # row lengths: the current row's and the next's
        + order_width
        + mapping_width
    )
    return _BufferSizes(
        output_width,
        bootstrap_width,
        chunk_size,
        capacity,
        id_capacity,
        resident_bytes,
        order_width,
    )


def is_supported(
    width: int,
    k: int,
    *,
    block_size: int = 8192,
    reconstruct_threshold: int = 8192,
    logical_block_count: int = 0,
) -> bool:
    """Check lane alignment and the minimum per-subcore scratch footprint."""
    if jax.default_backend() != "tpu" or not 0 < k <= width:
        return False
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if sc is None or any(
        value <= 0 or value % sc.num_lanes
        for value in (k, block_size, reconstruct_threshold)
    ):
        return False
    mapping_width = pl.cdiv(logical_block_count, info.num_lanes) * info.num_lanes
    sizes = _buffer_sizes(
        k, width, block_size, reconstruct_threshold, mapping_width, info, sc
    )
    return (
        sizes.resident_bytes + jnp.dtype(jnp.float32).itemsize * block_size
        <= sc.vmem_capacity_bytes
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "k",
        "block_size",
        "reconstruct_threshold",
        "exclude_neg_inf",
        "unordered",
        "scheduling_group_id",
        "order_in_kernel",
        "row_split",
    ),
)
def streaming_topk(
    scores: jax.Array,
    *,
    valid_lengths: jax.Array | None = None,
    k: int = 512,
    block_size: int = 8192,
    reconstruct_threshold: int = 8192,
    exclude_neg_inf: bool = False,
    unordered: bool = False,
    logical_blocks: jax.Array | None = None,
    start_request: jax.Array | None = None,
    scheduling_group_id: int | None = None,
    order_in_kernel: bool = False,
    row_split: int | None = None,
) -> jax.Array:
    """Return exact Top-K token IDs for each score row.

    Args:
        scores: Float32 [rows, N], request-major; NaNs are unsupported.
        valid_lengths: Optional int32 [rows], clipped to [0, N]; None uses N.
            With logical_blocks, use [requests, queries], whose product is rows.
        k: Number of selected tokens per row.
        block_size: Scores per streaming scan block, not candidate block size.
        reconstruct_threshold: Candidate count beyond k that triggers compaction.
        exclude_neg_inf: Exclude negative infinity from selection.
        unordered: Allow arbitrary output order and equal-score winners.
            Otherwise, IDs are ascending and ties prefer smaller logical IDs.
        logical_blocks: Optional int32 [all_requests, blocks] mapping compact
            blocks to logical blocks; blocks must divide N. IDs must increase
            unless unordered=True; padded blocks must have ineligible scores.
        start_request: Optional scalar request offset in logical_blocks; default 0.
        scheduling_group_id: Optional XLA scheduling-group ID.
        order_in_kernel: Write the block visit order into VMEM from constants
            instead of taking it as an operand, which XLA copies on the
            TensorCore before every call. Its unrolled writes lengthen the
            kernel, so only prefill tiles, whose calls sit at the head of the
            SparseCore chain, take it.
        row_split: Subcores that share each row (unordered only). Each scans
            every row_split-th block and leaves its Top-K in shared memory;
            one subcore merges them. Rows then cost about 1/row_split of a
            whole-row scan plus the merge, so decode buckets whose few live
            rows would leave most subcores idle finish sooner. None takes the
            measured choice for the shape, else 1. Shared memory holds
            rows * row_split * k winners: meant for decode buckets. Not
            supported with logical_blocks.

    Returns:
        Int32 [rows, k] token IDs, padded with -1. IDs are score-column indices
        unless logical_blocks supplies a logical token mapping.
    """
    if scores.ndim != 2 or scores.dtype != jnp.float32:
        raise ValueError("scores must be a rank-2 float32 array")
    batch_size, width = scores.shape
    if not 1 <= k <= width:
        raise ValueError("k must be in [1, N]")
    if block_size <= 0 or reconstruct_threshold <= 0:
        raise ValueError("block_size and reconstruct_threshold must be positive")
    if valid_lengths is not None and (
        valid_lengths.size != batch_size or valid_lengths.dtype != jnp.int32
    ):
        raise ValueError("valid_lengths must contain one int32 entry per score row")
    valid_width = width
    # HBM arrays retain TensorCore tiling when SparseCore consumes them.
    hbm_alignment = pltpu.get_tpu_info().num_lanes
    mapped = logical_blocks is not None
    mapping_width = 0
    if logical_blocks is not None:
        if (
            valid_lengths is None
            or valid_lengths.ndim != 2
            or logical_blocks.ndim != 2
            or logical_blocks.dtype != jnp.int32
            or logical_blocks.shape[0] < valid_lengths.shape[0]
            or not logical_blocks.shape[1]
            or valid_width % logical_blocks.shape[1]
        ):
            raise ValueError(
                "logical_blocks must be int32 [requests, blocks] covering "
                "the request/query length window, with blocks dividing N"
            )
        assert valid_lengths is not None
        queries = valid_lengths.shape[1]
        records_per_block = valid_width // logical_blocks.shape[1]
        mapping_width = pl.cdiv(logical_blocks.shape[1], hbm_alignment) * hbm_alignment
        logical_blocks = jnp.pad(
            logical_blocks,
            ((0, 0), (0, mapping_width - logical_blocks.shape[1])),
            constant_values=-1,
        )
    input_alignment = hbm_alignment if block_size % hbm_alignment == 0 else block_size
    padding = -width % input_alignment
    if padding:
        scores = jnp.pad(
            scores,
            ((0, 0), (0, padding)),
            constant_values=-jnp.inf,
        )
        width += padding
    info = plsc.get_sparse_core_info()
    config = STREAMING_TOPK_CONFIG.get(
        (pltpu.get_tpu_info().generation, valid_width, k), StreamingTopKConfig()
    )
    loop_unroll = config.loop_unroll
    lanes = info.num_lanes
    if any(n % lanes for n in (k, block_size, reconstruct_threshold)):
        raise ValueError("k, block_size and reconstruct_threshold must be lane-aligned")
    lengths = (
        jnp.full((batch_size,), valid_width, jnp.int32)
        if valid_lengths is None
        else jnp.clip(valid_lengths.reshape(-1), 0, valid_width)
    )
    lengths = jnp.pad(lengths, (0, -batch_size % hbm_alignment))
    num_blocks = pl.cdiv(width, block_size)
    split = row_split
    if split is None:
        split = (
            STREAMING_TOPK_ROW_SPLIT.get(
                (pltpu.get_tpu_info().generation, batch_size, valid_width, k), 1
            )
            if unordered and not mapped
            else 1
        )
    if split < 1 or (
        split > 1
        and (not unordered or mapped or info.num_subcores % split or split > num_blocks)
    ):
        raise ValueError(
            "row_split must divide the subcores, not exceed the scan blocks, "
            "and needs unordered=True without logical_blocks"
        )
    # Part p of a row visits blocks p, p + split, ...: the visit order indexes
    # those, so with split=1 it is the row's own block order.
    part_blocks = pl.cdiv(num_blocks, split)
    # One or two blocks have fixed order; no visit table or DMA is needed.
    order_width = (
        pl.cdiv(part_blocks, hbm_alignment) * hbm_alignment if part_blocks > 2 else 0
    )
    order = []
    block_order = ()
    if order_width:
        order = list(range(1, part_blocks))
        random.Random(0).shuffle(order)
        order.insert(0, 0)
        order.extend([0] * (order_width - part_blocks))
        if not order_in_kernel:
            block_order = (jnp.asarray(order, jnp.int32),)
    sizes = _buffer_sizes(
        k,
        valid_width,
        block_size,
        reconstruct_threshold,
        mapping_width,
        pltpu.get_tpu_info(),
        info,
    )
    (
        output_width,
        bootstrap_width,
        chunk_size,
        capacity,
        id_capacity,
        resident_bytes,
        _,
    ) = sizes
    histogram_size = RADIX_BUCKETS
    id_digits = max(1, pl.cdiv((valid_width - 1).bit_length(), RADIX_BITS))
    score_bytes, id_bytes = scores.dtype.itemsize, jnp.dtype(jnp.int32).itemsize
    candidate_bytes = score_bytes * capacity + id_bytes * id_capacity
    # A second candidate bank removes compaction's read/write alias. Keep the
    # ordered in-place path when the caller's capacity exhausts VMEM.
    candidate_buffers = (
        2
        if resident_bytes + candidate_bytes + score_bytes * block_size
        <= info.vmem_capacity_bytes
        else 1
    )
    resident_bytes += (candidate_buffers - 1) * candidate_bytes
    buffers = (
        2
        if resident_bytes + 2 * score_bytes * block_size <= info.vmem_capacity_bytes
        else 1
    )
    items = batch_size * split
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=min(info.num_cores, pl.cdiv(items, info.num_subcores))
        if batch_size
        else 1,
    )
    # A row's parts are consecutive items, so they run on one SparseCore and
    # meet in its shared memory: one slot of k winners per item of that core.
    waves = pl.cdiv(items, mesh.num_cores * mesh.num_subcores)
    shared_slots = waves * mesh.num_subcores if split > 1 else 0
    all_lengths_width = pl.cdiv(batch_size, lanes) * lanes
    if split > 1 and (
        candidate_buffers != 2
        or split * k > capacity
        or resident_bytes + buffers * score_bytes * block_size + 4 * all_lengths_width
        > info.vmem_capacity_bytes
    ):
        raise ValueError("row_split's merge does not fit this shape's VMEM")
    out_type = jax.ShapeDtypeStruct((batch_size, output_width), jnp.int32)

    @pl.kernel(
        out_type=out_type,
        mesh=mesh,
        scratch_types=(
            pltpu.VMEM((buffers, block_size), jnp.float32),
            pltpu.VMEM((candidate_buffers * capacity,), jnp.float32),
            pltpu.VMEM((candidate_buffers * id_capacity,), jnp.int32),
            pltpu.VMEM((k,), jnp.float32),
            pltpu.VMEM((k,), jnp.int32),
            pltpu.VMEM((histogram_size,), jnp.int32),
            pltpu.VMEM((2 * lanes,), jnp.int32),
            (pltpu.VMEM((order_width,), jnp.int32),) if order_width else (),
            (pltpu.VMEM((mapping_width,), jnp.int32),) if mapped else (),
            pltpu.SemaphoreType.DMA((buffers,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((2,)),
            (
                (
                    pltpu.VMEM_SHARED((shared_slots * k,), jnp.float32),
                    pltpu.VMEM_SHARED((shared_slots * k,), jnp.int32),
                    pltpu.VMEM((all_lengths_width,), jnp.int32),
                )
                if split > 1
                else ()
            ),
        ),
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="streaming_topk",
    )
    def kernel(
        scores_ref,
        lengths_ref,
        order_refs,
        mapping_refs,
        start_refs,
        out_indices_ref,
        *scratch,
    ):
        (
            blocks,
            candidate_banks,
            id_banks,
            selected,
            selected_ids,
            histogram,
            row_length,
            order_scratch,
            mapping_scratch,
            block_sems,
            sem,
            mapping_sem,
            length_sems,
            split_scratch,
        ) = scratch
        shared_banks = split_scratch[:2]
        all_lengths = split_scratch[2] if split > 1 else None
        candidates = candidate_banks.at[pl.ds(0, capacity)]
        candidate_ids = id_banks.at[pl.ds(0, id_capacity)]
        lane_ids = jnp.arange(lanes, dtype=jnp.int32)
        if order_width:
            visit_order = order_scratch[0]
        if order_width and not order_in_kernel:
            pltpu.async_copy(order_refs[0], visit_order, sem).wait()
        elif order_width:
            for base in range(0, order_width, lanes):
                values = jnp.full((lanes,), order[base], jnp.int32)
                for j in range(1, lanes):
                    values = jnp.where(lane_ids == j, order[base + j], values)
                visit_order[pl.ds(base, lanes)] = values
        request_start = 0
        if mapped:
            logical_blocks_ref = mapping_refs[0]
            if start_request is not None:
                pltpu.async_copy(
                    start_refs[0], row_length.at[pl.ds(0, lanes)], sem
                ).wait()
                request_start = row_length[...][0]

        def store_candidates(count, keys, ids, mask):
            plsc.store_compressed(candidates.at[pl.ds(count, lanes)], keys, mask=mask)
            plsc.store_compressed(candidate_ids.at[pl.ds(count, lanes)], ids, mask=mask)

        def clear_histogram():
            @plsc.parallel_loop(0, histogram_size, lanes, unroll=loop_unroll)
            def clear(i):
                histogram[pl.ds(i, lanes)] = jnp.zeros(lanes, jnp.int32)

        def sort_selected_radix():
            # Reuse selection scratch. Stable byte passes keep padding behind
            # valid IDs even when their low bytes coincide with the sentinel.

            def sort_digit(digit):
                clear_histogram()

                @plsc.parallel_loop(0, k, lanes, unroll=loop_unroll)
                def count_keys(i):
                    bits = candidate_ids[pl.ds(i, lanes)].astype(jnp.uint32)
                    digits = (
                        bits >> digit * RADIX_BITS & jnp.uint32(RADIX_MASK)
                    ).astype(jnp.int32)
                    counts, last = plsc.scan_count(digits)
                    plsc.addupdate_scatter(histogram, [digits], counts, mask=last)

                @plsc.parallel_loop(
                    0,
                    histogram_size,
                    lanes,
                    carry=jnp.asarray(0, jnp.int32),
                    unroll=loop_unroll,
                )
                def prefix(i, total):
                    counts = histogram[pl.ds(i, lanes)]
                    cumulative = jnp.cumsum(counts)
                    histogram[pl.ds(i, lanes)] = total + cumulative - counts
                    return total + cumulative[-1]

                def scatter(vector, carry):
                    i = vector * lanes
                    ids = candidate_ids[pl.ds(i, lanes)]
                    digits = (
                        ids.astype(jnp.uint32) >> digit * RADIX_BITS
                        & jnp.uint32(RADIX_MASK)
                    ).astype(jnp.int32)
                    counts, last = plsc.scan_count(digits)
                    positions = plsc.load_gather(histogram, [digits]) + counts - 1
                    plsc.store_scatter(selected_ids, [positions], ids)
                    plsc.addupdate_scatter(histogram, [digits], counts, mask=last)
                    return carry

                jax.lax.fori_loop(0, k // lanes, scatter, ())

                @plsc.parallel_loop(0, k, lanes, unroll=loop_unroll)
                def copy_sorted(i):
                    candidate_ids[pl.ds(i, lanes)] = selected_ids[pl.ds(i, lanes)]

            for digit in range(id_digits):
                sort_digit(digit)

        def sort_selected():
            if not config.bitonic_ids:
                sort_selected_radix()
                return
            vectors = k // lanes
            # Unsigned -1 sorts behind valid IDs. Alternate vector directions
            # to form bitonic runs, then merge across vectors before sorting
            # each vector with the native SparseCore instruction.
            for stage in range(vectors.bit_length()):
                span = 1 << stage
                for bit in reversed(range(stage)):
                    distance = 1 << bit
                    for group in range(vectors):
                        partner = group ^ distance
                        if partner <= group:
                            continue
                        left = candidate_ids[pl.ds(group * lanes, lanes)].view(
                            jnp.uint32
                        )
                        right = candidate_ids[pl.ds(partner * lanes, lanes)].view(
                            jnp.uint32
                        )
                        low, high = jnp.minimum(left, right), jnp.maximum(left, right)
                        descending = bool(group & span)
                        candidate_ids[pl.ds(group * lanes, lanes)] = (
                            high if descending else low
                        ).view(jnp.int32)
                        candidate_ids[pl.ds(partner * lanes, lanes)] = (
                            low if descending else high
                        ).view(jnp.int32)
                for group in range(vectors):
                    ids = candidate_ids[pl.ds(group * lanes, lanes)].view(jnp.uint32)
                    ordered, _ = plsc.sort_key_val(
                        ids, ids, descending=bool(group & span)
                    )
                    candidate_ids[pl.ds(group * lanes, lanes)] = ordered.view(jnp.int32)

        def compact(num_candidates):
            """Select by exact score bits, optionally breaking ties by index."""

            @plsc.parallel_loop(0, k, lanes, unroll=loop_unroll)
            def clear_selected(i):
                selected[pl.ds(i, lanes)] = jnp.full(lanes, -jnp.inf, jnp.float32)
                selected_ids[pl.ds(i, lanes)] = jnp.full(lanes, -1, jnp.int32)

            def cond(state):
                digit, remaining, found, bank = state
                return (digit >= 0) & (remaining > k - found)

            def radix_pass(state, *, by_id):
                digit, remaining, found, bank = state
                limit = pl.cdiv(remaining, lanes) * lanes

                next_bank = 1 - bank if candidate_buffers == 2 else bank
                source_keys = candidate_banks.at[pl.ds(bank * capacity, capacity)]
                source_ids = id_banks.at[pl.ds(bank * id_capacity, id_capacity)]
                destination_keys = candidate_banks.at[
                    pl.ds(next_bank * capacity, capacity)
                ]
                destination_ids = id_banks.at[
                    pl.ds(next_bank * id_capacity, id_capacity)
                ]

                clear_histogram()

                def digits_for(bits):
                    return bits >> (digit * RADIX_BITS).astype(jnp.uint32) & jnp.uint32(
                        RADIX_MASK
                    )

                @plsc.parallel_loop(0, limit, lanes, unroll=loop_unroll)
                def fill_histogram(i):
                    bits = (
                        ~source_ids[pl.ds(i, lanes)].astype(jnp.uint32)
                        if by_id
                        else _ordered_bits(source_keys[pl.ds(i, lanes)])
                    )
                    digits = digits_for(bits)
                    valid = i + lane_ids < remaining
                    counts, mask = plsc.scan_count(digits, mask=valid)
                    plsc.addupdate_scatter(histogram, [digits], counts, mask=mask)

                below = remaining - (k - found)
                init = (jnp.zeros(lanes, jnp.int32), jnp.zeros(lanes, jnp.int32))

                @plsc.parallel_loop(
                    0, histogram_size, lanes, carry=init, unroll=loop_unroll
                )
                def find_pivot(i, carry):
                    pivot, prefix = carry
                    cumulative = jnp.cumsum(histogram[pl.ds(i, lanes)])
                    offset = plsc.all_reduce_ffs(prefix + cumulative > below)
                    return (pivot + offset, prefix + cumulative[-1])

                pivot, _ = find_pivot

                def filter_candidates(i, carry: tuple[jax.Array, jax.Array]):
                    survivors, outputs = carry
                    keys = source_keys[pl.ds(i, lanes)]
                    ids = source_ids[pl.ds(i, lanes)]
                    bits = ~ids.astype(jnp.uint32) if by_id else _ordered_bits(keys)
                    digits = digits_for(bits)
                    valid = i + lane_ids < remaining
                    accept = valid & (digits > pivot)
                    survive = valid & (digits == pivot)
                    plsc.store_compressed(
                        selected.at[pl.ds(outputs, lanes)], keys, mask=accept
                    )
                    plsc.store_compressed(
                        selected_ids.at[pl.ds(outputs, lanes)], ids, mask=accept
                    )
                    plsc.store_compressed(
                        destination_keys.at[pl.ds(survivors, lanes)], keys, mask=survive
                    )
                    plsc.store_compressed(
                        destination_ids.at[pl.ds(survivors, lanes)], ids, mask=survive
                    )
                    return (
                        survivors + plsc.all_reduce_population_count(survive)[0],
                        outputs + plsc.all_reduce_population_count(accept)[0],
                    )

                initial = (jnp.asarray(0, jnp.int32), found)
                if candidate_buffers == 2:
                    survivors, outputs = plsc.parallel_loop(
                        0, limit, lanes, carry=initial, unroll=loop_unroll
                    )(filter_candidates)
                else:
                    survivors, outputs = jax.lax.fori_loop(
                        0,
                        pl.cdiv(remaining, lanes),
                        lambda i, carry: filter_candidates(i * lanes, carry),
                        initial,
                    )
                return (digit - 1, survivors, outputs, next_bank)

            _, remaining, found, bank = jax.lax.while_loop(
                cond,
                functools.partial(radix_pass, by_id=False),
                (
                    jnp.int32(FP32_BITS // RADIX_BITS - 1),
                    num_candidates,
                    jnp.int32(0),
                    jnp.int32(0),
                ),
            )
            score_ties = remaining > k - found
            if not unordered:
                _, remaining, found, bank = jax.lax.while_loop(
                    cond,
                    functools.partial(radix_pass, by_id=True),
                    (jnp.int32(id_digits - 1), remaining, found, bank),
                )
            needed = jnp.minimum(remaining, k - found)

            @plsc.parallel_loop(
                0, pl.cdiv(needed, lanes) * lanes, lanes, unroll=loop_unroll
            )
            def postfill(i):
                mask = i + lane_ids < needed
                plsc.store_compressed(
                    selected.at[pl.ds(found + i, lanes)],
                    candidate_banks[pl.ds(bank * capacity + i, lanes)],
                    mask=mask,
                )
                plsc.store_compressed(
                    selected_ids.at[pl.ds(found + i, lanes)],
                    id_banks[pl.ds(bank * id_capacity + i, lanes)],
                    mask=mask,
                )

            initial = (
                jnp.full(lanes, jnp.uint32(UINT32_MAX)),
                jnp.full(lanes, -1, jnp.int32),
                jnp.zeros(lanes, jnp.int32),
            )

            @plsc.parallel_loop(0, k, lanes, carry=initial, unroll=loop_unroll)
            def retain_topk(i, carry):
                minimum, last_id, multiplicity = carry
                keys = selected[pl.ds(i, lanes)]
                ids = selected_ids[pl.ds(i, lanes)]
                candidates[pl.ds(i, lanes)] = keys
                candidate_ids[pl.ds(i, lanes)] = ids
                bits = jnp.where(ids >= 0, _ordered_bits(keys), jnp.uint32(UINT32_MAX))
                if not unordered:
                    last_id = jnp.where(
                        bits < minimum,
                        ids,
                        jnp.where(bits == minimum, jnp.maximum(last_id, ids), last_id),
                    )
                    multiplicity = jnp.where(
                        bits < minimum,
                        1,
                        multiplicity + (bits == minimum).astype(jnp.int32),
                    )
                return (jnp.minimum(minimum, bits), last_id, multiplicity)

            minimum, last_id, multiplicity = retain_topk
            threshold = jnp.min(minimum)
            threshold_id = jnp.int32(-1)
            boundary_ties = score_ties
            if not unordered:
                threshold_id = jnp.max(jnp.where(minimum == threshold, last_id, -1))
                boundary_ties |= (
                    jnp.sum(jnp.where(minimum == threshold, multiplicity, 0)) > 1
                )
            return _Selection(
                jnp.minimum(num_candidates, k),
                threshold,
                threshold_id,
                num_candidates >= k,
                boundary_ties,
            )

        def part_block(part, index):
            return index if split == 1 else part + split * index

        def lookup(position, part):
            indices = jnp.full((lanes,), jnp.minimum(position, part_blocks - 1))
            return part_block(part, plsc.load_gather(visit_order, [indices])[0])

        def next_valid(position, length, part):
            if not order_width:
                return position, part_block(
                    part, jnp.minimum(position, part_blocks - 1)
                )

            def cond(state):
                step, block_id = state
                return (step < part_blocks) & (block_id * block_size >= length)

            def advance(state):
                step = state[0] + 1
                return (step, lookup(step, part))

            return jax.lax.while_loop(cond, advance, (position, lookup(position, part)))

        def transfer(row, block_id, slot, *, wait):
            def move(source, destination):
                copy = pltpu.make_async_copy(source, destination, block_sems.at[slot])
                if wait:
                    copy.wait()
                else:
                    copy.start()

            def full():
                move(
                    scores_ref.at[row, pl.ds(block_id * block_size, block_size)],
                    blocks.at[slot],
                )

            tail_size = width % block_size
            if tail_size:

                def tail():
                    move(
                        scores_ref.at[row, pl.ds(width - tail_size, tail_size)],
                        blocks.at[slot, pl.ds(0, tail_size)],
                    )

                if width < block_size:
                    tail()
                else:
                    jax.lax.cond(block_id == num_blocks - 1, tail, full)
            else:
                full()

        def finish_row(row, mapping_copy):
            """Map, order and write the row's winners from candidate_ids[:k]."""
            if mapped:
                if not unordered:
                    sort_selected()
                mapping_copy.wait()
                mapping = mapping_scratch[0]

                @plsc.parallel_loop(0, k, lanes, unroll=loop_unroll)
                def map_winners(i):
                    slots = candidate_ids[pl.ds(i, lanes)]
                    blocks = plsc.load_gather(
                        mapping,
                        [jnp.clip(slots, 0, valid_width - 1) // records_per_block],
                    )
                    logical = blocks * records_per_block + slots % records_per_block
                    candidate_ids[pl.ds(i, lanes)] = jnp.where(slots >= 0, logical, -1)
            elif not unordered:
                sort_selected()
            pltpu.async_copy(
                candidate_ids.at[:output_width], out_indices_ref.at[row], sem
            ).wait()

        subcore = jax.lax.axis_index("subcore")
        core = jax.lax.axis_index("core")
        first_row = core * mesh.num_subcores + subcore
        row_stride = mesh.num_cores * mesh.num_subcores

        # With two block buffers, a row's last block scan also loads the next
        # row's length and first block into the free buffer, so neither waits
        # at the next row's start.
        prefetch_rows = buffers == 2 and bootstrap_width < valid_width

        def length_copy(row, slot):
            return pltpu.make_async_copy(
                lengths_ref.at[pl.ds(row // lanes * lanes, lanes)],
                row_length.at[pl.ds(slot * lanes, lanes)],
                length_sems.at[slot],
            )

        def row_and_part(item):
            if split == 1:
                return item, jnp.int32(0)
            return item // split, item % split

        def start_row(item, slot):
            row, part = row_and_part(item)
            # Each part's visit order starts at its first block, `part`.
            transfer(row, part, slot, wait=False)
            if split == 1:
                length_copy(row, slot).start()

        if split > 1:
            # Every subcore reads all row lengths once: parts and merges of
            # empty rows then skip their DMAs.
            pltpu.async_copy(
                lengths_ref.at[pl.ds(0, all_lengths_width)], all_lengths, sem
            ).wait()

        def row_length_of(row):
            return plsc.load_gather(all_lengths, [jnp.full((lanes,), row)])[0]

        def part_blocks_of(length, part):
            # A part's blocks: part, part + split, ... below the length.
            return pl.cdiv(jnp.maximum(pl.cdiv(length, block_size) - part, 0), split)

        def item_blocks(item):
            row, part = row_and_part(item)
            return part_blocks_of(row_length_of(jnp.minimum(row, batch_size - 1)), part)

        @pl.loop(
            first_row,
            items,
            step=row_stride,
            init_carry=(jnp.int32(0), jnp.bool_(False)),
        )
        def process_row(item, carry):
            # `base`: the buffer of the item's first block; `started`: whether
            # the previous item already loads it and the length.
            base, started = carry
            row, part = row_and_part(item)
            # Unsplit, the row's mapping and first block (block 0 leads every
            # visit order) load while its length is read; nothing waits on
            # them yet. Split, the merge loads the mapping.
            if mapped and split == 1:
                mapping = mapping_scratch[0]
                mapping_copy = pltpu.make_async_copy(
                    logical_blocks_ref.at[request_start + row // queries],
                    mapping,
                    mapping_sem,
                )
                mapping_copy.start()
            position, block_id = jnp.int32(0), part
            following = item + row_stride
            if split == 1:
                pl.when(~started)(functools.partial(start_row, item, base))
                length_copy(row, base).wait()
                length = plsc.load_gather(
                    row_length, [jnp.full((lanes,), base * lanes + row % lanes)]
                )[0]
                row_blocks = pl.cdiv(length, block_size)
                jax.lax.cond(
                    row_blocks > 0,
                    lambda: None,
                    lambda: transfer(row, block_id, base, wait=True),
                )
                next_live = following < items
            else:
                length = row_length_of(row)
                row_blocks = part_blocks_of(length, part)
                pl.when(~started & (row_blocks > 0))(
                    functools.partial(start_row, item, base)
                )
                next_live = (following < items) & (item_blocks(following) > 0)
            # The scan's last iteration starts the following row.
            starts_next = (
                (row_blocks > 0) & next_live if prefetch_rows else jnp.bool_(False)
            )

            @plsc.parallel_loop(0, output_width, lanes, unroll=loop_unroll)
            def clear_outputs(i):
                candidates[pl.ds(i, lanes)] = jnp.full(lanes, -jnp.inf, jnp.float32)
                candidate_ids[pl.ds(i, lanes)] = jnp.full(lanes, -1, jnp.int32)

            def scan_block(iteration, state):
                selection, position, block_id = state
                slot = (base + iteration) % buffers
                free = (base + iteration + 1) % buffers

                def prefetch():
                    next_position, next_id = next_valid(position + 1, length, part)
                    transfer(row, next_id, free, wait=False)
                    return (next_position, next_id)

                def last_block():
                    pl.when(starts_next)(functools.partial(start_row, following, free))
                    return (position, block_id)

                def advance():
                    return jax.lax.cond(
                        iteration + 1 < row_blocks, prefetch, last_block
                    )

                next_position, next_id = (
                    advance() if buffers == 2 else (position, block_id)
                )
                jax.lax.cond(
                    iteration > 0,
                    lambda: transfer(row, block_id, slot, wait=True),
                    lambda: None,
                )

                def scan_chunk(visit, selection: _Selection):
                    chunk = block_size // chunk_size - 1 - visit
                    count, threshold, threshold_id, have_threshold, boundary_ties = (
                        selection
                    )
                    offset = block_id * block_size + chunk * chunk_size
                    cutoff_raw = jnp.where(
                        threshold >= jnp.uint32(FP32_SIGN_BIT),
                        threshold ^ jnp.uint32(FP32_SIGN_BIT),
                        ~threshold,
                    )
                    cutoff_raw = jnp.where(
                        have_threshold, cutoff_raw, jnp.uint32(FP32_NEG_INF_BITS)
                    )
                    cutoff_hi = cutoff_raw >> jnp.uint32(BF16_BITS)
                    cutoff_pair = cutoff_hi | cutoff_hi << jnp.uint32(BF16_BITS)
                    cutoff_bf16 = plsc.bitcast(
                        jnp.full((lanes,), cutoff_pair, jnp.uint32), jnp.bfloat16
                    )
                    paired_size = chunk_size // (2 * lanes) * (2 * lanes)

                    # BF16 high words only screen; retain original FP32 values
                    # and use inclusive comparisons so the screen cannot lose
                    # a winner. The final radix selection remains exact.
                    def append_packed(inclusive, full_block, count: jax.Array):
                        @plsc.parallel_loop(
                            0, paired_size, 2 * lanes, carry=count, unroll=loop_unroll
                        )
                        def append_pairs(i, count):
                            keys0 = blocks[slot, pl.ds(chunk * chunk_size + i, lanes)]
                            keys1 = blocks[
                                slot, pl.ds(chunk * chunk_size + (i + lanes), lanes)
                            ]
                            raw0 = keys0.view(jnp.uint32)
                            raw1 = keys1.view(jnp.uint32)
                            packed = raw0 >> jnp.uint32(BF16_BITS) | raw1 & jnp.uint32(
                                BF16_HIGH_MASK
                            )
                            projected = plsc.bitcast(packed, jnp.bfloat16)
                            screen = (
                                projected >= cutoff_bf16
                                if inclusive
                                else projected > cutoff_bf16
                            )
                            mask_words = plsc.bitcast(
                                screen.astype(jnp.uint16), jnp.uint32
                            )
                            mask0 = mask_words & jnp.uint32(1) != 0
                            mask1 = mask_words & jnp.uint32(1 << BF16_BITS) != 0
                            ids0 = offset + i + lane_ids
                            ids1 = ids0 + lanes
                            accept0 = mask0
                            accept1 = mask1
                            if not full_block:
                                accept0 = accept0 & (ids0 < length)
                                accept1 = accept1 & (ids1 < length)
                            added0 = plsc.all_reduce_population_count(accept0)[0]
                            added1 = plsc.all_reduce_population_count(accept1)[0]
                            store_candidates(count, keys0, ids0, accept0)
                            store_candidates(count + added0, keys1, ids1, accept1)
                            return count + added0 + added1

                        count = append_pairs
                        if paired_size != chunk_size:
                            keys = blocks[
                                slot, pl.ds(chunk * chunk_size + paired_size, lanes)
                            ]
                            ids = offset + paired_size + lane_ids
                            projected = (
                                keys.view(jnp.uint32) & jnp.uint32(BF16_HIGH_MASK)
                            ).view(jnp.float32)
                            cutoff = jnp.full(
                                lanes, cutoff_hi << jnp.uint32(BF16_BITS), jnp.uint32
                            ).view(jnp.float32)
                            accept = (
                                projected >= cutoff if inclusive else projected > cutoff
                            )
                            if not full_block:
                                accept = accept & (ids < length)
                            store_candidates(count, keys, ids, accept)
                            count = count + plsc.all_reduce_population_count(accept)[0]
                        return count

                    def packed_mode(inclusive):
                        return jax.lax.cond(
                            offset + chunk_size <= length,
                            lambda: append_packed(inclusive, True, count),
                            lambda: append_packed(inclusive, False, count),
                        )

                    def append_exact(use_float):
                        def append(full_block):
                            @plsc.parallel_loop(
                                0, chunk_size, lanes, carry=count, unroll=loop_unroll
                            )
                            def append_candidates(i, count):
                                keys = blocks[
                                    slot, pl.ds(chunk * chunk_size + i, lanes)
                                ]
                                ids = offset + i + lane_ids
                                if use_float:
                                    cutoff = jnp.full(
                                        lanes, cutoff_raw, jnp.uint32
                                    ).view(jnp.float32)
                                    accept = keys > cutoff
                                    if not unordered:
                                        accept |= (keys == cutoff) & (
                                            ids < threshold_id
                                        )
                                else:
                                    bits = _ordered_bits(keys)
                                    accept = bits > threshold
                                    if not unordered:
                                        accept |= (bits == threshold) & (
                                            ids < threshold_id
                                        )
                                if not full_block:
                                    accept = accept & (ids < length)
                                store_candidates(count, keys, ids, accept)
                                return (
                                    count + plsc.all_reduce_population_count(accept)[0]
                                )

                            return append_candidates

                        return jax.lax.cond(
                            offset + chunk_size <= length,
                            lambda: append(True),
                            lambda: append(False),
                        )

                    count = jax.lax.cond(
                        boundary_ties,
                        # Zero and subnormal thresholds need bit ordering;
                        # ordinary FP32 comparisons may flush tiny values.
                        lambda: jax.lax.cond(
                            (cutoff_raw & jnp.uint32(FP32_EXPONENT_MASK)) == 0,
                            lambda: append_exact(False),
                            lambda: append_exact(True),
                        ),
                        lambda: jax.lax.cond(
                            have_threshold,
                            lambda: packed_mode(True),
                            lambda: packed_mode(not exclude_neg_inf),
                        ),
                    )
                    should_compact = (
                        count >= k + reconstruct_threshold
                    ) | ~have_threshold & (count >= k)
                    return jax.lax.cond(
                        should_compact,
                        lambda: compact(count),
                        lambda: selection._replace(count=count),
                    )

                # Bootstrap consumes a single-chunk block on its first visit.
                # Express the remaining zero-or-one scan directly, without a loop.
                if block_size == chunk_size:
                    selection = jax.lax.cond(
                        iteration > 0,
                        lambda: scan_chunk(0, selection),
                        lambda: selection,
                    )
                else:
                    chunks_to_scan = block_size // chunk_size - jnp.where(
                        iteration == 0, bootstrap_width // chunk_size, 0
                    )
                    selection = jax.lax.fori_loop(
                        jnp.int32(0), chunks_to_scan, scan_chunk, selection
                    )
                selection = jax.lax.cond(
                    (iteration + 1 == row_blocks) & (selection.count > k),
                    lambda: compact(selection.count),
                    lambda: selection,
                )
                if buffers == 1:
                    next_position, next_id = advance()
                return (selection, next_position, next_id)

            initial_threshold = jnp.uint32(ORDERED_NEG_INF if exclude_neg_inf else 0)

            def establish_threshold():
                transfer(row, block_id, base, wait=True)

                @plsc.parallel_loop(
                    0,
                    bootstrap_width,
                    lanes,
                    carry=jnp.asarray(0, jnp.int32),
                    unroll=loop_unroll,
                )
                def bootstrap(i, count):
                    keys = blocks[base, pl.ds(i, lanes)]
                    ids = block_id * block_size + i + lane_ids
                    accept = ids < length
                    if exclude_neg_inf:
                        accept = accept & (keys > -jnp.inf)
                    store_candidates(count, keys, ids, accept)
                    return count + plsc.all_reduce_population_count(accept)[0]

                selection = compact(bootstrap)
                have = selection.have_threshold
                return selection._replace(
                    threshold=jnp.where(have, selection.threshold, initial_threshold),
                    boundary_ties=have & selection.boundary_ties,
                )

            seed = jax.lax.cond(
                row_blocks > 0,
                establish_threshold,
                lambda: _Selection(
                    jnp.int32(0),
                    initial_threshold,
                    jnp.int32(-1),
                    jnp.bool_(False),
                    jnp.bool_(False),
                ),
            )
            if bootstrap_width < valid_width:
                jax.lax.fori_loop(0, row_blocks, scan_block, (seed, position, block_id))
            if split > 1:
                # Leave this part's winners for the row's merge, which reads
                # only the parts that have blocks.
                slot = (item // row_stride * mesh.num_subcores + subcore) * k
                shared_keys, shared_ids = shared_banks

                @pl.when(row_blocks > 0)
                def publish():
                    pltpu.async_copy(
                        candidates.at[pl.ds(0, k)], shared_keys.at[pl.ds(slot, k)], sem
                    ).wait()
                    pltpu.async_copy(
                        candidate_ids.at[pl.ds(0, k)],
                        shared_ids.at[pl.ds(slot, k)],
                        sem,
                    ).wait()
            else:
                finish_row(row, mapping_copy if mapped else None)
            return jnp.where(starts_next, (base + row_blocks) % buffers, 0), starts_next

        if split > 1:
            plsc.subcore_barrier()
            shared_keys, shared_ids = shared_banks
            staged_keys = candidate_banks.at[pl.ds(capacity, split * k)]
            staged_ids = id_banks.at[pl.ds(id_capacity, split * k)]
            # Rows of one wave on this core, merged one per subcore.
            wave_rows = mesh.num_subcores // split

            @pl.loop(subcore, waves * wave_rows, step=mesh.num_subcores)
            def merge_row(local):
                wave, group = local // wave_rows, local % wave_rows
                first_item = (
                    wave * row_stride + core * mesh.num_subcores + group * split
                )
                first_slot = (wave * mesh.num_subcores + group * split) * k

                @pl.when(first_item < items)
                def merge():
                    row = first_item // split
                    mapping_copy = None
                    if mapped:
                        mapping_copy = pltpu.make_async_copy(
                            logical_blocks_ref.at[request_start + row // queries],
                            mapping_scratch[0],
                            mapping_sem,
                        )
                        mapping_copy.start()
                    # Parts past the row's last block published nothing.
                    parts = jnp.minimum(pl.cdiv(row_length_of(row), block_size), split)
                    copies = [
                        pltpu.make_async_copy(
                            source.at[pl.ds(first_slot + p * k, k)],
                            destination.at[pl.ds(p * k, k)],
                            sem,
                        )
                        for p in range(split)
                        for source, destination in (
                            (shared_keys, staged_keys),
                            (shared_ids, staged_ids),
                        )
                    ]
                    for index, copy in enumerate(copies):
                        pl.when(index // 2 < parts)(copy.start)
                    for index, copy in enumerate(copies):
                        pl.when(index // 2 < parts)(copy.wait)

                    @plsc.parallel_loop(0, output_width, lanes, unroll=loop_unroll)
                    def clear_outputs(i):
                        candidates[pl.ds(i, lanes)] = jnp.full(
                            lanes, -jnp.inf, jnp.float32
                        )
                        candidate_ids[pl.ds(i, lanes)] = jnp.full(lanes, -1, jnp.int32)

                    @plsc.parallel_loop(
                        0,
                        parts * k,
                        lanes,
                        carry=jnp.asarray(0, jnp.int32),
                        unroll=loop_unroll,
                    )
                    def gather_parts(i, count):
                        ids = staged_ids[pl.ds(i, lanes)]
                        valid = ids >= 0
                        store_candidates(
                            count, staged_keys[pl.ds(i, lanes)], ids, valid
                        )
                        return count + plsc.all_reduce_population_count(valid)[0]

                    jax.lax.cond(
                        gather_parts > k,
                        lambda: compact(gather_parts).count,
                        lambda: gather_parts,
                    )
                    finish_row(row, mapping_copy)

    start = (
        (jnp.broadcast_to(jnp.asarray(start_request, jnp.int32), (lanes,)),)
        if mapped and start_request is not None
        else ()
    )
    result = kernel(
        scores, lengths, block_order, (logical_blocks,) if mapped else (), start
    )
    if output_width != k:
        result = result[:, :k]
    if scheduling_group_id is not None:
        result = xla_metadata.set_xla_metadata(
            result, _scheduling_group_id=scheduling_group_id
        )
    return result


__all__ = ["streaming_topk"]
