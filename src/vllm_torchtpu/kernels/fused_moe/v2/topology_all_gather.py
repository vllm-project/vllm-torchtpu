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
"""Three-phase activation all-gathers for a 2 x 2 x 1 dual-die mesh."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.compute_on import compute_on
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc


def all_gather(x: jax.Array, axis_name: str, masks: tuple) -> jax.Array:
    """Gather eight shards using four colors and two batches per color."""
    (xmask, ymask, diemask), (origin, d0, d1, d2) = masks
    assert x.size % 8 == 0
    chunk = x.size // 8
    data = x.reshape(-1)

    def body(src, out, send, recv, local_sem, barrier, shared):
        rank = lax.axis_index(axis_name)
        # All ranks initialize their semaphore storage before remote writes.
        for peer in range(8):
            pl.semaphore_signal(barrier, 1, device_id={axis_name: peer, "sc": 0})
        pl.semaphore_wait(barrier, 8)

        def wire_slot(source_rank, color):
            physical = (
                origin
                ^ ((source_rank & 1) * d0)
                ^ (((source_rank >> 1) & 1) * d1)
                ^ (((source_rank >> 2) & 1) * d2)
            )
            first_bit, second_bit = (1, 2) if color < 2 else (2, 1)
            return (
                (physical & 1) * 4
                + ((physical >> second_bit) & 1) * 2
                + ((physical >> first_bit) & 1)
            )

        def transfer(color, source_rank, peer, slot, pair=False):
            return pltpu.async_remote_copy(
                shared.at[
                    pl.ds(
                        (
                            color * 8
                            + (wire_slot(source_rank, color) & (~1 if pair else -1))
                        )
                        * chunk,
                        (2 if pair else 1) * chunk,
                    )
                ],
                shared.at[
                    pl.ds(
                        (
                            color * 8
                            + (wire_slot(source_rank, color) & (~1 if pair else -1))
                        )
                        * chunk,
                        (2 if pair else 1) * chunk,
                    )
                ],
                send.at[slot],
                recv.at[slot],
                device_id={axis_name: peer, "sc": 0},
            )

        @pl.loop(0, 2)
        def batches(batch):
            with jax.named_scope("phase1_four_colors"):
                pending = []
                for color in range(4):
                    first = xmask if color < 2 else ymask
                    pltpu.async_copy(
                        src.at[pl.ds((color * 2 + batch) * chunk, chunk)],
                        shared.at[
                            pl.ds((color * 8 + wire_slot(rank, color)) * chunk, chunk)
                        ],
                        local_sem.at[color],
                    ).wait()
                    pending.append(transfer(color, rank, rank ^ first, color * 7))
                for dma in pending:
                    dma.wait()
            with jax.named_scope("phase2_four_colors_cross_and_die"):
                pending = []
                for color in range(4):
                    second = ymask if color < 2 else xmask
                    pending.append(
                        transfer(color, rank, rank ^ second, color * 7 + 1, pair=True)
                    )
                    pending.append(
                        transfer(color, rank, rank ^ diemask, color * 7 + 3, pair=True)
                    )
                for dma in pending:
                    dma.wait()
            with jax.named_scope("phase3_four_colors_to_die"):
                pending = []
                for color in range(4):
                    second = ymask if color < 2 else xmask
                    pending.append(
                        transfer(
                            color,
                            rank ^ second,
                            rank ^ diemask,
                            color * 7 + 5,
                            pair=True,
                        )
                    )
                for dma in pending:
                    dma.wait()
            with jax.named_scope("drain_spmem_to_hbm"):
                drains = []
                for source_rank in range(8):
                    for color in range(4):
                        drains.append(
                            pltpu.async_copy(
                                shared.at[
                                    pl.ds(
                                        (color * 8 + wire_slot(source_rank, color))
                                        * chunk,
                                        chunk,
                                    )
                                ],
                                out.at[
                                    pl.ds(
                                        (source_rank * 8 + color * 2 + batch) * chunk,
                                        chunk,
                                    )
                                ],
                                local_sem.at[source_rank * 4 + color],
                            )
                        )
                for dma in drains:
                    dma.wait()

    kernel = pl.kernel(
        body,
        mesh=plsc.ScalarSubcoreMesh(axis_name="sc", num_cores=1),
        out_type=jax.ShapeDtypeStruct((8 * x.size,), x.dtype),
        scratch_types=[
            pltpu.SemaphoreType.DMA((28,)),
            pltpu.SemaphoreType.DMA((28,)),
            pltpu.SemaphoreType.DMA((32,)),
            pltpu.SemaphoreType.REGULAR,
            pltpu.VMEM_SHARED((32 * chunk,), x.dtype),
        ],
        name="topology_three_phase_ag",
    )
    with jax.named_scope("moe_activation_ag"):
        result = compute_on(
            kernel,
            compute_type="tpu_sparsecore",
            out_memory_spaces=jax.memory.Space.Device,
            compiler_options={"sparse_core_config": {"core_ids": [1]}},
        )(data)
    return result.reshape((8 * x.shape[0], *x.shape[1:]))


# Rows the ragged gather's chain blocks are aligned to; fused_moe/v2/layer.py
# RAGGED_DISPATCH_MIN_ROWS sends at least one such block of every shard.
_RAGGED_ROW_ALIGN = 8
# Blocks each half of a shard's rows is cut into, so a core forwards a block
# while the next one is still arriving.
_RAGGED_SPLITS = 4
# Words of each shard's row count in the count gather. At 8 words XLA turns
# the gather into an all-reduce over both SparseCores, outside the call,
# that waits for the routing payload's gather to drain; a lane block of
# words stays an all-gather (seen with libtpu 0.0.50: deviceless compile and
# the served image's DeepSeek-V4.1 trace).
_COUNT_WORDS = 128
# A core's incoming chip streams, by (half, hop along its chain).
_RAGGED_STREAMS = (("A", 1), ("A", 2), ("A", 3), ("B", 1), ("B", 2), ("B", 3))


# Row counts the calling shard's own rows are written in, smaller than its
# block (which is always the last): a lockstep prefill step's shards without
# the chunk hold a decode batch's rows, tens to a few hundred.
_OWN_ROWS_SIZES = (64, 256)


def write_own_rows(
    gathered: jax.Array, x: jax.Array, count: jax.Array, block: jax.Array
) -> jax.Array:
    """`gathered` with the first `count` rows of x written into its block
    `block` (i32 [1] each): the calling shard's part of a ragged_all_gather,
    which leaves its own block unwritten.

    Only the smallest of _OWN_ROWS_SIZES rows that covers the count is
    written; no row past the count is in any expert's slab. At the prefill
    buckets of a lockstep step most shards hold only a few live rows, so a
    copy of the whole block (5 MB at 1024 rows) is mostly padding, and it runs
    after the gather, on the path to the expert kernel of the shard the rows
    reach last. (A DMA of the rows straight from HBM to HBM is no way around
    it: it moves about 35 GB/s, 160 us for the 1024 rows of a chunk.)
    """
    t = x.shape[0]
    sizes = sorted({min(s, t) for s in _OWN_ROWS_SIZES} | {t})
    index = jnp.sum(jnp.asarray(sizes[:-1], jnp.int32) < count.reshape(-1)[0])

    def put(rows):
        return lambda g: lax.dynamic_update_slice_in_dim(
            g, x[:rows], block.reshape(-1)[0] * t, axis=0
        )

    return lax.switch(index, [put(rows) for rows in sizes], gathered)


def _align_rows(n):
    return (n + _RAGGED_ROW_ALIGN - 1) // _RAGGED_ROW_ALIGN * _RAGGED_ROW_ALIGN


def ragged_all_gather(
    x: jax.Array, count: jax.Array, axis_name: str, masks: tuple
) -> jax.Array:
    """Gather the first count rows of every other shard into its block of
    [8 t, ...]; count is this shard's i32 [1].

    The calling shard's own block and every row past its shard's count are
    left unwritten. A shard's rows leave in two halves along two chains
    of chips, half A along X, Y, X and half B along Y, X, Y, so each
    chip-to-chip link direction carries at most one half of one shard; every
    core forwards what it receives, block by block, to the next chip on its
    chain and to the other die of its chip. Every DMA lands at the rows'
    final position, so no row is written twice and nothing is staged.
    """
    xmask, ymask, diemask = masks
    t = x.shape[0]
    splits = _RAGGED_SPLITS

    def body(src, rows_hbm, out, rows_sm, send, recv, die_recv, barrier):
        pltpu.sync_copy(rows_hbm, rows_sm)
        rank = lax.axis_index(axis_name)
        for peer in range(8):
            pl.semaphore_signal(barrier, 1, device_id={axis_name: peer, "sc": 0})
        pl.semaphore_wait(barrier, 8)

        def first(half):
            return xmask if half == "A" else ymask

        def other(half):
            return ymask if half == "A" else xmask

        def crossed(half, hop):
            """The chip axis hop `hop` of a half's chain crosses."""
            return first(half) if hop in (1, 3) else other(half)

        def source(core, half, hop):
            """The shard whose half reaches `core` at hop `hop`."""
            return {
                1: core ^ first(half),
                2: core ^ first(half) ^ other(half),
                3: core ^ other(half),
            }[hop]

        def block(shard, half, j):
            """(first row, rows) of block j of a half of the shard's rows."""
            n = rows_sm[shard * _COUNT_WORDS]
            n_a = jnp.minimum(_align_rows((n + 1) // 2), n)
            start, length = (0, n_a) if half == "A" else (n_a, n - n_a)
            step = _align_rows((length + splits - 1) // splits)
            offset = jnp.minimum(j * step, length)
            return start + offset, jnp.minimum(step, length - offset)

        def stream(half, hop):
            return _RAGGED_STREAMS.index((half, hop))

        def push(shard, first_row, n, peer, sem, own=False):
            """Rows [first_row, first_row + n) of a shard's block to the same
            rows of `peer`'s output; this shard's own rows (`own`) are read
            from the input."""

            @pl.when(n > 0)
            def _():
                dst = out.at[pl.ds(shard * t + first_row, n)]
                pltpu.make_async_remote_copy(
                    src.at[pl.ds(first_row, n)] if own else dst,
                    dst,
                    send,
                    sem,
                    device_id={axis_name: peer, "sc": 0},
                ).start()

        def wait(sem, n):
            # DMA semaphores count bytes: one wait of n rows retires them all.
            @pl.when(n > 0)
            def _():
                rows_ref = out.at[pl.ds(0, n)]
                pltpu.make_async_copy(rows_ref, rows_ref, sem).wait()

        # This shard's rows: down both chains and to the other die. Its own
        # block is the caller's to fill: a SparseCore copy into this core's
        # own HBM runs at a fraction of the link rate.
        n_own = rows_sm[rank * _COUNT_WORDS]
        push(rank, jnp.int32(0), n_own, rank ^ diemask, die_recv, own=True)
        sent = n_own
        die_in = rows_sm[(rank ^ diemask) * _COUNT_WORDS]
        for half in ("A", "B"):
            for j in range(splits):
                first_row, n = block(rank, half, j)
                push(
                    rank,
                    first_row,
                    n,
                    rank ^ first(half),
                    recv.at[stream(half, 1) * splits + j],
                    own=True,
                )
                sent += n
        # Forward every incoming chip stream block by block, in wavefront
        # order: hop 1 of block k, hop 2 of block k - 1, hop 3 of block k - 2.
        for k in range(splits + 2):
            for hop in (1, 2, 3):
                j = k - hop + 1
                if not 0 <= j < splits:
                    continue
                for half in ("A", "B"):
                    shard = source(rank, half, hop)
                    first_row, n = block(shard, half, j)
                    wait(recv.at[stream(half, hop) * splits + j], n)
                    if hop < 3:
                        peer = rank ^ crossed(half, hop + 1)
                        push(
                            shard,
                            first_row,
                            n,
                            peer,
                            recv.at[stream(half, hop + 1) * splits + j],
                        )
                        sent += n
                    push(shard, first_row, n, rank ^ diemask, die_recv)
                    sent += n
                    die_in += block(source(rank ^ diemask, half, hop), half, j)[1]
        # Both waits view out's first rows: a core sends at most its rows
        # twice and four half streams twice and two once (7 t) and takes at
        # most 4 t from the other die, inside out's 8 t rows.
        wait(die_recv, die_in)
        wait(send, sent)

    kernel = pl.kernel(
        body,
        mesh=plsc.ScalarSubcoreMesh(axis_name="sc", num_cores=1),
        out_type=jax.ShapeDtypeStruct((8 * t, *x.shape[1:]), x.dtype),
        scratch_types=[
            pltpu.SMEM((8 * _COUNT_WORDS,), jnp.int32),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((len(_RAGGED_STREAMS) * splits,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.REGULAR,
        ],
        compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=True),
        name="ragged_chain_ag",
    )

    def exchange(x, count):
        # The counts travel in an all-gather of their own inside the same
        # SparseCore call. Besides handing every shard every count, it makes
        # the call a collective to the scheduler, which then submits it as
        # soon as its operands exist; a call holding only the kernel is
        # submitted just before its result is read.
        # _COUNT_WORDS words a shard: the SparseCore gathers no narrower
        # slices; the kernel reads the first of each shard's words.
        return kernel(x, lax.all_gather(count, axis_name, axis=0, tiled=True))

    with jax.named_scope("moe_ragged_activation_ag"):
        return compute_on(
            exchange,
            compute_type="tpu_sparsecore",
            out_memory_spaces=jax.memory.Space.Device,
            compiler_options={"sparse_core_config": {"core_ids": [1]}},
        )(x, jnp.broadcast_to(count.astype(jnp.int32).reshape(-1)[:1], (_COUNT_WORDS,)))
