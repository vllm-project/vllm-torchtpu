# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 Markov projection, base-logit addition and greedy selection.

The BF16 ordered key preserves NaNs-first and lowest-index tie behavior.
The 16384-column tile is measured for K256/V129280 on TPU v7x at the request
rows in SLOT_ROWS; callers must gate that envelope (`slot_rows`). Keep the
FP32 accumulator through the add.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import softmax_stats

# Request rows per slot: whole BF16 sublane tiles, so every slot's base-logit
# block starts on a tile boundary.
SLOT_ROWS = (16, 32, 48, 64)


def slot_rows(num_reqs: int) -> int | None:
    """Rows per slot for `num_reqs` requests (zero-padded), None if too many."""
    return next((rows for rows in SLOT_ROWS if rows >= num_reqs), None)


def _pipelined_kernel(x, w, base, vo, io, *, group, vocab_size):
    """Per-tile top-1 keys under a double-slot MXU schedule.

    Two RHS staging slots and two accumulators per MXU (the CSA2 pattern):
    chunk c+1 is pushed into the other slot before chunk c is accumulated, and
    chunk c-1 is popped only after chunk c is issued, so push, accumulate and
    pop of adjacent chunks overlap. Keys are max-reduced elementwise across
    chunks (they carry the column, so the winner is unchanged) with one
    cross-lane max per tile, and are built with fewer VALU ops.
    """
    m = x.shape[0]
    key_shift = (group - 1).bit_length()
    low_bits = (1 << key_shift) - 1
    chunks = group // 512
    lhs = x[...]
    acc = [
        [
            jax.empty_ref(
                jax.ShapeDtypeStruct((m, 256), jnp.float32), memory_space=pltpu.ACC(mx)
            )
            for _ in range(2)
        ]
        for mx in range(2)
    ]
    col = jnp.arange(256, dtype=jnp.int32)[None, :]
    rev0 = jnp.int32(group - 1) - col
    tile0 = pl.program_id(0) * group

    def push(c):
        for mx in range(2):
            pltpu.matmul_push_rhs(
                w[pl.ds(c * 512 + mx * 256, 256), :], c % 2, mx, transpose=True
            )

    def issue(c):
        for mx in range(2):
            pltpu.matmul_acc_lhs(acc[mx][c % 2], lhs, load_staged_rhs=c % 2)

    def keys(c, lane):
        mat = [pltpu.matmul_pop(acc[mx][c % 2]) for mx in range(2)]
        for mx in range(2):
            start = c * 512 + mx * 256
            scores = (
                (mat[mx] + base[:, pl.ds(start, 256)].astype(jnp.float32))
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
            # Ordered key: mag = bits & 0x7fff folds +-0 (mag == 0)
            # and detects NaN (mag > 0x7f80); the sign flip is one XOR.
            raw = jax.lax.bitcast_convert_type(scores, jnp.int32)
            bits = jax.lax.shift_right_logical(raw, 16)
            mag = bits & 0x7FFF
            flip = jnp.int32(0x8000) | (
                jax.lax.shift_right_arithmetic(raw, 31) & 0x7FFF
            )
            rank = bits ^ flip
            rank = jnp.where(mag == 0, jnp.int32(0x8000), rank)
            rank = jnp.where(mag > 0x7F80, jnp.int32(0xFFFF), rank)
            rank = jnp.where(tile0 + start + col < vocab_size, rank, jnp.int32(0))
            lane = jnp.maximum(lane, (rank << key_shift) | (rev0 - start))
        return lane

    lane = jnp.zeros((m, 256), jnp.int32)
    push(0)
    for c in range(chunks):
        if c + 1 < chunks:
            push(c + 1)
        issue(c)
        if c > 0:
            lane = keys(c - 1, lane)
    lane = keys(chunks - 1, lane)
    packed = jnp.max(lane, axis=1, keepdims=True).astype(jnp.uint32)
    best_rank = packed >> jnp.uint32(key_shift)
    winner = (jnp.uint32(group - 1) - (packed & jnp.uint32(low_bits))).astype(
        jnp.int32
    ) + tile0
    bits = jnp.where(
        best_rank >= jnp.uint32(32768),
        best_rank ^ jnp.uint32(32768),
        ~best_rank & jnp.uint32(65535),
    )
    best = jax.lax.bitcast_convert_type(bits << jnp.uint32(16), jnp.float32)
    best = jnp.where(best_rank == 0, -jnp.inf, best)
    winner = jnp.where(best_rank == 0, jnp.iinfo(jnp.int32).max, winner)
    vo[0, :, :] = best
    io[0, :, :] = winner


def supports_group(group: int) -> bool:
    """Whether a ``group``-column tile fits the kernel: whole 512-column
    chunks, and a 16-bit score plus the column in one int32 key."""
    return group % 512 == 0 and 16 + (group - 1).bit_length() <= 31


def slot_candidates(
    x: jax.Array,
    w: jax.Array,
    base: jax.Array,
    *,
    slot: int,
    group: int = 16384,
) -> tuple[jax.Array, jax.Array]:
    """Each ``group``-column tile's top-1 (value, index) of one slot's
    ``base + x @ w.T`` scores: two [tiles, rows] arrays (``reduce_candidates``
    picks the winner). A tile with no column below ``w.shape[0]`` reports
    -inf at the int32 max index."""
    m = x.shape[0]
    assert m % 16 == 0 and x.shape[1] == w.shape[1] == 256
    assert base.shape == (5 * m, w.shape[0]) and 0 <= slot < 5
    assert x.dtype == w.dtype == base.dtype == jnp.bfloat16
    assert supports_group(group), group
    vocab_size = w.shape[0]
    nt = (vocab_size + group - 1) // group

    def buf(shape, fn):
        return pl.BlockSpec(
            shape, fn, memory_space=pltpu.VMEM, pipeline_mode=pl.Buffered(2)
        )

    value, index = pl.pallas_call(
        functools.partial(
            _pipelined_kernel,
            group=group,
            vocab_size=vocab_size,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((nt, m, 1), jnp.float32),
            jax.ShapeDtypeStruct((nt, m, 1), jnp.int32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(nt,),
            in_specs=(
                pl.BlockSpec(
                    (m, 256),
                    lambda i: (jnp.int32(0), jnp.int32(0)),
                    memory_space=pltpu.VMEM,
                ),
                buf((group, 256), lambda i: (i, jnp.int32(0))),
                buf(
                    (pl.Element(m), pl.Element(group)),
                    lambda i: (
                        jnp.int32(slot * m),
                        i * jnp.int32(group // 128) * jnp.int32(128),
                    ),
                ),
            ),
            out_specs=(
                buf((1, m, 1), lambda i: (i, jnp.int32(0), jnp.int32(0))),
                buf((1, m, 1), lambda i: (i, jnp.int32(0), jnp.int32(0))),
            ),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name=f"markov_pipelined_n{group}_key",
    )(x, w, base)
    return value[:, :, 0], index[:, :, 0]


def reduce_candidates(value: jax.Array, index: jax.Array) -> jax.Array:
    """[candidates, rows] (value, index) -> [rows] int32 winners: any NaN
    first, else the largest value; the lowest index among equals."""
    anynan = jnp.any(jnp.isnan(value), axis=0)
    vmax = jnp.max(jnp.where(jnp.isnan(value), -jnp.inf, value), axis=0)
    eligible = jnp.where(anynan[None, :], jnp.isnan(value), value == vmax[None, :])
    return jnp.min(jnp.where(eligible, index, jnp.iinfo(jnp.int32).max), axis=0)


def sample_slot(
    x: jax.Array,
    w: jax.Array,
    base: jax.Array,
    *,
    slot: int,
) -> jax.Array:
    assert x.shape[0] in SLOT_ROWS
    assert w.shape == (129280, 256)
    return reduce_candidates(*slot_candidates(x, w, base, slot=slot)).astype(jnp.int64)


# Sampled drafting (`gumbel_samples`): every slot in one call. A vocab tile is
# a tenth of the vocabulary, the largest cut in whole 128-lane columns; the
# first RESIDENT weight tiles stay in VMEM over the slots, the rest stream
# through a ring once per slot.
GUMBEL_ROWS = (16, 32, 48)
GUMBEL_VOCAB = 129280
_RANK = 256
_SLOTS = 5
_TILES = 10
_RESIDENT = 5
_STREAMED = 2  # streamed weight tiles in flight
_READS = 2  # base-logit and random-bit tiles in flight
_WRITES = 2  # q tiles in flight
_LANES = 128
_CHUNK = 512  # columns per matmul
# As the drafter's XLA path: float32 1.0's bits over 23 random mantissa bits.
# Its upper clip, 1 - 1e-7, is the largest uniform these give.
_ONE_BITS = np.uint32(0x3F800000)
_U_MIN = 1e-20


def _gumbel_kernel(
    first,  # HBM [m, 128] i32: each request's anchor token, over the lanes
    e,  # HBM [V, 256] bf16: Markov embedding
    w,  # HBM [V, 256] bf16: Markov projection
    base,  # HBM [5m, V] bf16: draft logits, slot-major
    bits,  # HBM [5m, V] u32: random bits
    temps,  # [m, 1] f32
    rates,  # [m, 1] f32: `softmax_stats.rate` of the temperatures of log q
    q,  # HBM [5m, V] bf16
    drafts,  # HBM [5m, 128] i32: the drawn token in lane 0, and _record's
    wb,  # [resident + streamed, tile, 256] bf16
    bb,  # [reads, m, tile] bf16
    rb,  # [reads, m, tile] u32
    qb,  # [writes, m, tile] bf16
    pairs,  # [2m, 256] bf16: each token's even-odd pair of embedding rows
    x,  # [m, 256] bf16
    best,  # [m, 128] f32: per lane, the best score so far
    piece,  # [m, 128] i32: its 128-column piece of the vocabulary
    drawn_z,  # [m, 128] f32: and its logit
    tile_top,  # [m, 128] f32: per lane, the maximum of the last tile scored
    top,  # [m, 128] f32: per lane, the row's maximum before that tile
    total,  # [m, 128] f32: and `softmax_stats.fold`'s sum at that maximum
    drawn,  # [m, 128] i32: the token conditioned on, in lane 0
    ids,  # SMEM [m, 128] i32
    wsem,  # DMA [resident + streamed]
    bsem,  # DMA [reads]
    rsem,  # DMA [reads]
    qsem,  # DMA [writes]
    tsem,  # DMA: tokens
    psem,  # DMA: embedding pairs
):
    m, tile = qb.shape[1:]
    ring = _TILES - _RESIDENT  # tiles streamed per slot
    row = jax.lax.broadcasted_iota(jnp.int32, (m, 2 * m), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (m, 2 * m), 1)

    def slot_rows_(k):
        return pl.ds(pl.multiple_of(k * m, m), m)

    def cols(i):
        return pl.ds(pl.multiple_of(i * tile, _LANES), tile)

    def w_copy(i, b):
        rows = pl.ds(pl.multiple_of(i * tile, _LANES), tile)
        return pltpu.make_async_copy(w.at[rows], wb.at[b], wsem.at[b])

    def streamed(g):  # the g-th streamed tile of the call
        return w_copy(_RESIDENT + g % ring, _RESIDENT + g % _STREAMED)

    def reads(t):  # the t-th tile of the call
        b, at = t % _READS, (slot_rows_(t // _TILES), cols(t % _TILES))
        return (
            pltpu.make_async_copy(base.at[at], bb.at[b], bsem.at[b]),
            pltpu.make_async_copy(bits.at[at], rb.at[b], rsem.at[b]),
        )

    def write(t):
        b, at = t % _WRITES, (slot_rows_(t // _TILES), cols(t % _TILES))
        return pltpu.make_async_copy(qb.at[b], q.at[at], qsem.at[b])

    def fetch_pairs(source):
        copy = pltpu.make_async_copy(source, ids, tsem)
        copy.start()
        copy.wait()

        def start(r, carry):
            pair = pl.multiple_of(ids[r, 0] // 2 * 2, 2)
            pltpu.make_async_copy(
                e.at[pl.ds(pair, 2)], pairs.at[pl.ds(2 * r, 2)], psem
            ).start()
            return carry

        jax.lax.fori_loop(0, m, start, 0, unroll=8)

    def fold(t):
        """The row statistics with tile t, still in its q buffer."""

        def q_piece(p):
            return qb[t % _WRITES, :, pl.ds(p * _LANES, _LANES)].astype(jnp.float32)

        new = jnp.maximum(top[...], tile_top[...])
        return new, softmax_stats.fold(
            q_piece, tile // _LANES, new, top[...], total[...], rates[...]
        )

    def score_tile(t, b):
        i = t % _TILES
        for c in reads(t):
            c.wait()

        @pl.when(t >= _WRITES)
        def _():
            write(t - _WRITES).wait()

        # The tile before this one: its sums fill the cycles in which this
        # one's matmuls take their weights. A slot's first has none before it.
        row_top, row_total = fold(t + _WRITES - 1)
        top[...] = jnp.where(i == 0, softmax_stats.LOWEST, row_top)
        total[...] = jnp.where(i == 0, 0.0, row_total)
        lhs, minus_scale = x[...], -temps[...]
        high, high_piece, high_z = best[...], piece[...], drawn_z[...]
        z_top = jnp.full(tile_top.shape, softmax_stats.LOWEST, tile_top.dtype)
        for start in range(0, tile, _CHUNK):
            width = min(_CHUNK, tile - start)
            at = pl.ds(start, width)
            bias = jax.lax.dot_general(
                lhs,
                wb[b, at],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            for off in range(0, width, _LANES):
                lanes = pl.ds(start + off, _LANES)
                # The row is drawn from as cached: rounded to bf16.
                logits = (
                    bb[t % _READS, :, lanes].astype(jnp.float32)
                    + bias[:, off : off + _LANES].astype(jnp.float32)
                ).astype(jnp.bfloat16)
                qb[t % _WRITES, :, lanes] = logits
                u = jax.lax.bitcast_convert_type(
                    (rb[t % _READS, :, lanes] >> 9) | _ONE_BITS, jnp.float32
                )
                u = jnp.maximum(u - 1.0, _U_MIN)
                noise = jnp.log(-jnp.log(u)) * minus_scale
                z = logits.astype(jnp.float32)
                z_top = jnp.maximum(z_top, z)
                score = z + noise
                # Strictly better only: the earliest column among equals.
                better = score > high
                high = jnp.where(better, score, high)
                high_z = jnp.where(better, z, high_z)
                high_piece = jnp.where(
                    better, i * (tile // _LANES) + (start + off) // _LANES, high_piece
                )
        best[...], piece[...], drawn_z[...] = high, high_piece, high_z
        tile_top[...] = z_top
        write(t).start()

        @pl.when(t + _READS < _SLOTS * _TILES)
        def _():
            for c in reads(t + _READS):
                c.start()

    for b in range(_READS):
        for c in reads(b):
            c.start()
    copy = pltpu.make_async_copy(first, drawn, tsem)
    copy.start()
    for b in range(_RESIDENT):
        w_copy(b, b).start()
    for b in range(_STREAMED):
        streamed(b).start()
    copy.wait()

    def slot(k, carry):
        pltpu.make_async_copy(e.at[pl.ds(0, 2 * m)], pairs, psem).wait()
        # Picks each pair's row: a bf16 row alone is no DMA slice.
        odd = drawn[:, pl.ds(0, 1)] & 1
        pick = jnp.where(lane == 2 * row + odd, 1.0, 0.0).astype(jnp.bfloat16)
        x[...] = jnp.dot(pick, pairs[...], preferred_element_type=jnp.float32).astype(
            x.dtype
        )
        best[...] = jnp.full(best.shape, -jnp.inf, best.dtype)
        piece[...] = jnp.zeros(piece.shape, piece.dtype)

        def resident(i, carry):
            @pl.when(k == 0)
            def _():
                w_copy(i, i).wait()

            score_tile(k * _TILES + i, i)
            return carry

        def stream(j, carry):
            g = k * ring + j
            streamed(g).wait()
            score_tile(k * _TILES + _RESIDENT + j, _RESIDENT + g % _STREAMED)

            @pl.when(g + _STREAMED < _SLOTS * ring)
            def _():
                streamed(g + _STREAMED).start()

            return carry

        jax.lax.fori_loop(0, _RESIDENT, resident, 0)
        jax.lax.fori_loop(0, ring, stream, 0)
        lanes = jax.lax.broadcasted_iota(jnp.int32, piece.shape, 1)
        column = piece[...] * _LANES + lanes
        tied = best[...] == jnp.max(best[...], axis=1, keepdims=True)
        token = -jnp.max(
            jnp.where(tied, -column, jnp.iinfo(jnp.int32).min), axis=1, keepdims=True
        )
        z = jnp.where(lanes == token % _LANES, drawn_z[...], 0.0)
        row_top, row_total = softmax_stats.reduce_lanes(
            *fold((k + 1) * _TILES - 1), rates[...]
        )
        record = token
        for at, value in enumerate(
            (jnp.sum(z, axis=1, keepdims=True), row_top, row_total), 1
        ):
            bits_ = jax.lax.bitcast_convert_type(value, jnp.int32)
            record = jnp.where(lanes == at, bits_, record)
        drawn[...] = record
        out = pltpu.make_async_copy(drawn, drafts.at[slot_rows_(k)], tsem)
        out.start()
        out.wait()

        @pl.when(k + 1 < _SLOTS)
        def _():
            fetch_pairs(drafts.at[slot_rows_(k)])

        return carry

    fetch_pairs(first)
    jax.lax.fori_loop(0, _SLOTS, slot, 0)
    for t in range(_SLOTS * _TILES - _WRITES, _SLOTS * _TILES):
        write(t).wait()


def gumbel_samples(
    base: jax.Array,
    bits: jax.Array,
    embedding: jax.Array,
    weight: jax.Array,
    anchors: jax.Array,
    temperatures: jax.Array,
    q_temperatures: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Five DSpark drafts per request, each drawn given the one before it.

    Slot k of request r scores row ``k * m + r``: q = bf16(base +
    bf16(embedding[previous] @ weight.T)), draft = argmax(q + T * Gumbel), the
    Gumbel noise from 23 of each random ``bits`` word: the drafter's XLA
    expressions, bit for bit. Returns ([5m] int32 drafts, [5m, vocab] bf16 q,
    [5m] f32 log softmax(q / q_temperatures)[draft]), slot-major."""
    m = anchors.shape[0]
    tile = GUMBEL_VOCAB // _TILES
    assert m in GUMBEL_ROWS and base.shape == bits.shape == (_SLOTS * m, GUMBEL_VOCAB)
    assert embedding.shape == weight.shape == (GUMBEL_VOCAB, _RANK)
    first = jnp.broadcast_to(anchors.astype(jnp.int32)[:, None], (m, _LANES))
    dma, vmem = pltpu.SemaphoreType.DMA, pltpu.VMEM
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    first, embedding, weight, base, bits = (
        pltpu.with_memory_space_constraint(a, pltpu.HBM)
        for a in (first, embedding, weight, base, bits)
    )
    q, drafts = pl.pallas_call(
        _gumbel_kernel,
        out_shape=(
            jax.ShapeDtypeStruct(base.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct((_SLOTS * m, _LANES), jnp.int32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[hbm] * 5 + [pl.BlockSpec(memory_space=vmem)] * 2,
            out_specs=(hbm, hbm),
            scratch_shapes=(
                vmem((_RESIDENT + _STREAMED, tile, _RANK), jnp.bfloat16),
                vmem((_READS, m, tile), jnp.bfloat16),
                vmem((_READS, m, tile), jnp.uint32),
                vmem((_WRITES, m, tile), jnp.bfloat16),
                vmem((2 * m, _RANK), jnp.bfloat16),
                vmem((m, _RANK), jnp.bfloat16),
                vmem((m, _LANES), jnp.float32),
                vmem((m, _LANES), jnp.int32),
                *(vmem((m, _LANES), jnp.float32),) * 4,
                vmem((m, _LANES), jnp.int32),
                pltpu.SMEM((m, _LANES), jnp.int32),
                dma((_RESIDENT + _STREAMED,)),
                dma((_READS,)),
                dma((_READS,)),
                dma((_WRITES,)),
                dma,
                dma,
            ),
            grid=(),
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=60 * 1024 * 1024),
        name=f"markov_gumbel_m{m}",
    )(
        first,
        embedding,
        weight,
        base,
        bits,
        temperatures.reshape(m, 1),
        softmax_stats.rate(q_temperatures).reshape(m, 1),
    )
    z, top, total = jax.lax.bitcast_convert_type(drafts[:, 1:4], jnp.float32).T
    scale = jnp.tile(q_temperatures, _SLOTS)
    return drafts[:, 0], q, (z - top) / scale - jnp.log(total)
