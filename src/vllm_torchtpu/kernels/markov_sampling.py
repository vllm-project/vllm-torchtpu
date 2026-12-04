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
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Request rows per slot: whole BF16 sublane tiles, so every slot's base-logit
# block starts on a tile boundary.
SLOT_ROWS = (16, 32, 48, 64)


def slot_rows(num_reqs: int) -> int | None:
    """Rows per slot for `num_reqs` requests (zero-padded), None if too many."""
    return next((rows for rows in SLOT_ROWS if rows >= num_reqs), None)


def _accumulators(m):
    """Two [m, 256] float32 accumulators on each MXU (`_tile_top1`'s)."""
    return [
        [
            jax.empty_ref(
                jax.ShapeDtypeStruct((m, 256), jnp.float32), memory_space=pltpu.ACC(mx)
            )
            for _ in range(2)
        ]
        for mx in range(2)
    ]


def _tile_top1(lhs, w, base_cols, valid, *, group, tile0, acc=None):
    """Each row's top-1 (value, column) over one ``group``-column tile of
    ``base + lhs @ w.T`` under a double-slot MXU schedule.

    Two RHS staging slots and two accumulators per MXU (the CSA2 pattern):
    chunk c+1 is pushed into the other slot before chunk c is accumulated, and
    chunk c-1 is popped only after chunk c is issued, so push, accumulate and
    pop of adjacent chunks overlap. Keys are max-reduced elementwise across
    chunks (they carry the column, so the winner is unchanged) with one
    cross-lane max per tile, and are built with fewer VALU ops.

    base_cols(start) -> the [m, 256] base columns at tile column ``start``,
    or None for columns that hold no candidate; valid(start, col) -> the
    candidate mask of those columns, or None when all are candidates.
    Returns [m, 1] float32 values (-inf for a row without a candidate) and
    int32 columns (the int32 max for none). ``acc`` reuses
    `_accumulators(m)` across calls in one kernel.
    """
    m = lhs.shape[0]
    key_shift = (group - 1).bit_length()
    low_bits = (1 << key_shift) - 1
    chunks = group // 512
    if acc is None:
        acc = _accumulators(m)
    col = jnp.arange(256, dtype=jnp.int32)[None, :]
    rev0 = jnp.int32(group - 1) - col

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
            cols = base_cols(start)
            if cols is None:
                continue
            scores = (
                (mat[mx] + cols.astype(jnp.float32))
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
            mask = valid(start, col)
            if mask is not None:
                rank = jnp.where(mask, rank, jnp.int32(0))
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
    return best, winner


def _pipelined_kernel(x, w, base, vo, io, *, group, vocab_size):
    """Per-tile top-1 keys of one slot (`_tile_top1` over grid tile i)."""
    tile0 = pl.program_id(0) * group
    best, winner = _tile_top1(
        x[...],
        w,
        lambda start: base[:, pl.ds(start, 256)],
        lambda start, col: tile0 + start + col < vocab_size,
        group=group,
        tile0=tile0,
    )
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


# The chained sampler's remote-DMA collective id: 0-5 are taken by the MoE,
# SparseCore, routing-exchange and chip-pair kernels.
CHAIN_COLLECTIVE_ID = 6
_INT_MIN = jnp.iinfo(jnp.int32).min
_INT_MAX = jnp.iinfo(jnp.int32).max


def chain_supported(rows: int) -> bool:
    """Whether `markov_chain` takes ``rows`` (every rank's requests per slot):
    whole BF16 sublane tiles, one 128-lane row per exchanged field."""
    return rows % 16 == 0 and rows <= 128


def _col_to_lane(v: jax.Array) -> jax.Array:
    """[m, 1] int32 -> [1, 128], row r in lane r (m <= 128)."""
    m = v.shape[0]
    r = jax.lax.broadcasted_iota(jnp.int32, (m, 128), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (m, 128), 1)
    return jnp.max(
        jnp.where(r == lane, jnp.broadcast_to(v, (m, 128)), _INT_MIN),
        axis=0,
        keepdims=True,
    )


def _lane_to_col(v: jax.Array, m: int) -> jax.Array:
    """[1, 128] int32 -> [m, 1], lane r in row r."""
    r = jax.lax.broadcasted_iota(jnp.int32, (m, 128), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (m, 128), 1)
    return jnp.max(
        jnp.where(r == lane, jnp.broadcast_to(v, (m, 128)), _INT_MIN),
        axis=1,
        keepdims=True,
    )


def _reduce_lanes(value_bits: jax.Array, index: jax.Array) -> jax.Array:
    """`reduce_candidates` over the sublanes of [candidates, 128] arrays."""
    value = jax.lax.bitcast_convert_type(value_bits, jnp.float32)
    isnan = jnp.isnan(value)
    anynan = jnp.max(jnp.where(isnan, 1, 0), axis=0, keepdims=True) > 0
    vmax = jnp.max(jnp.where(isnan, -jnp.inf, value), axis=0, keepdims=True)
    eligible = (anynan & isnan) | (~anynan & (value == vmax))
    return jnp.min(jnp.where(eligible, index, _INT_MAX), axis=0, keepdims=True)


def _chain_kernel(
    meta, anchors_s, anchors_v, emb, w, base,  # inputs (meta, anchors_s: SMEM)
    tokens,  # output
    xbuf, bbuf, send, recv, idxv, prev_s,  # scratch
    gsem, bsem, psem, ssem, rsem,
    *, ep, slots, rows, group, shard, min_limit,
):  # fmt: skip
    """The whole greedy Markov chain of one rank's vocabulary slice; see
    `markov_chain`."""
    me, limit = meta[0], meta[1]
    vocab_last = emb.shape[0] - 1
    barrier = pltpu.get_barrier_semaphore()

    def signal(i, c):
        pl.semaphore_signal(
            barrier,
            inc=1,
            device_id=(jax.lax.rem(me + i, ep),),
            device_id_type=pl.DeviceIdType.MESH,
        )
        return c

    # Peers' winners land in `recv` (VMEM), so every peer must be inside
    # this call before any push: signalled now, waited before the first push.
    jax.lax.fori_loop(0, ep, signal, jnp.int32(0))

    def base_copy(s):
        return pltpu.make_async_copy(
            base.at[pl.ds(s * rows, rows)], bbuf.at[s % 2], bsem.at[s % 2]
        )

    base_copy(0).start()
    acc = _accumulators(rows)  # one set for every slot: ACC space is small
    sub = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    mine = pl.ds(pl.multiple_of(me * 8, 8), 8)
    prev = anchors_v[0:1, :]
    for s in range(slots):
        if s + 1 < slots:
            base_copy(s + 1).start()
        index_ref = anchors_s if s == 0 else prev_s

        # Each token's Markov embedding row, as the BF16 row pair holding it:
        # a single BF16 row is half a packed sublane, which a DMA cannot address.
        def gather(i, c, index_ref=index_ref):
            token = jnp.minimum(jnp.maximum(index_ref[i], 0), vocab_last)
            pltpu.make_async_copy(
                emb.at[pl.ds(pl.multiple_of(token & -2, 2), 2)],
                xbuf.at[pl.ds(pl.multiple_of(2 * i, 2), 2)],
                gsem,
            ).start()
            return c

        jax.lax.fori_loop(0, rows, gather, jnp.int32(0), unroll=8)
        pltpu.make_async_copy(xbuf, xbuf, gsem).wait()
        pairs = pltpu.bitcast(xbuf[...], jnp.uint32)  # row pair i in row i
        odd = (_lane_to_col(jnp.clip(prev, 0, vocab_last), rows) & 1) == 1
        half = jnp.where(odd, pairs >> 16, pairs & 0xFFFF)
        x = jax.lax.bitcast_convert_type(half << 16, jnp.float32)
        base_copy(s).wait()
        slab = bbuf.at[s % 2]
        best, winner = _tile_top1(
            x.astype(jnp.bfloat16),
            w,
            lambda start, slab=slab: (
                slab[:, pl.ds(start, 256)] if start < shard else None
            ),
            # Only columns some rank can find past its limit need the mask.
            lambda start, col: (
                None if start + 256 <= min_limit else start + col < limit
            ),
            group=group,
            tile0=0,
            acc=acc,
        )
        index = jnp.where(winner == _INT_MAX, _INT_MAX, winner + me * shard)
        value_lane = _col_to_lane(jax.lax.bitcast_convert_type(best, jnp.int32))
        tile = jnp.where(
            sub == 0, value_lane, jnp.where(sub == 1, _col_to_lane(index), 0)
        )
        send[s] = tile
        if s == 0:
            pl.semaphore_wait(barrier, ep)

        def push(i, c, s=s):
            pltpu.make_async_remote_copy(
                src_ref=send.at[s],
                dst_ref=recv.at[s, mine],
                send_sem=ssem,
                recv_sem=rsem.at[s],
                device_id=(jax.lax.rem(me + i, ep),),
                device_id_type=pl.DeviceIdType.MESH,
            ).start()
            return c

        jax.lax.fori_loop(1, ep, push, jnp.int32(0))
        recv[s, mine, :] = tile
        # DMA semaphores count bytes: one wait the size of ep - 1 tiles
        # retires every incoming tile of this slot.
        others = recv.at[s, pl.ds(0, (ep - 1) * 8)]
        pltpu.make_async_copy(others, others, rsem.at[s]).wait()
        got = recv.at[s]
        prev = _reduce_lanes(
            got[pl.ds(0, ep, stride=8), :], got[pl.ds(1, ep, stride=8), :]
        )
        tokens[pl.ds(s, 1), :] = prev
        if s + 1 < slots:
            idxv[...] = jnp.broadcast_to(prev, (8, 128))
            to_smem = pltpu.make_async_copy(idxv.at[0], prev_s, psem)
            to_smem.start()
            to_smem.wait()
    for s in range(slots):
        others = recv.at[s, pl.ds(0, (ep - 1) * 8)]
        pltpu.make_async_copy(others, others, ssem).wait()


def markov_chain(
    prev: jax.Array,
    base: jax.Array,
    embed: jax.Array,
    w: jax.Array,
    rank: jax.Array,
    limit: jax.Array,
    *,
    ep: int,
    slots: int,
    min_limit: int = 0,
) -> jax.Array:
    """Greedy Markov tokens of every rank's requests from one rank's
    vocabulary slice, inside ``shard_map`` over ``ep`` ranks: the per-slot
    `slot_candidates` + all-to-all + `reduce_candidates` chain of
    `vocab_parallel_head.dspark_samples` as one kernel, the slot winners
    exchanged by remote DMA.

    prev: [R] int32 anchor tokens, rank-major (R = ep * requests per rank);
    base: [slots * R, S] slot-major base logits of this rank's S-column
        vocabulary slice (not widened to ``w``'s rows);
    embed: the full [vocab, 256] BF16 Markov embedding (HBM);
    w: this rank's [C, 256] Markov head slice, C >= S whole 512-column chunks;
    rank, limit: scalars, this rank's mesh index and its valid columns
        (columns at or past ``limit`` are not candidates);
    min_limit: no rank's ``limit`` is below it (static).
    Returns [R, slots] int32 tokens, equal to the per-slot chain's.
    """
    rows = prev.shape[0]
    shard = base.shape[1]
    group = w.shape[0]
    assert chain_supported(rows) and slots <= 8, (rows, slots)
    assert base.shape[0] == slots * rows and shard % 256 == 0 and shard <= group
    assert supports_group(group) and embed.shape[0] % 2 == 0
    assert base.dtype == w.dtype == embed.dtype == jnp.bfloat16
    meta = jnp.stack([rank, limit]).astype(jnp.int32).reshape(2)
    prev = prev.astype(jnp.int32)
    lanes = jnp.zeros((8, 128), jnp.int32).at[0, :rows].set(prev)
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(
            _chain_kernel,
            ep=ep,
            slots=slots,
            rows=rows,
            group=group,
            shard=shard,
            min_limit=min_limit,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(),
            in_specs=[vmem, hbm, vmem, hbm],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((2 * rows, 256), jnp.bfloat16),
                pltpu.VMEM((2, rows, shard), jnp.bfloat16),
                pltpu.VMEM((slots, 8, 128), jnp.int32),
                pltpu.VMEM((slots, ep * 8, 128), jnp.int32),
                pltpu.VMEM((8, 128), jnp.int32),
                pltpu.SMEM((128,), jnp.int32),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((slots,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            collective_id=CHAIN_COLLECTIVE_ID,
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        name=f"markov_chain_ep{ep}_r{rows}_n{group}",
    )(meta, prev, lanes, embed, w, base)[:slots, :rows].T
