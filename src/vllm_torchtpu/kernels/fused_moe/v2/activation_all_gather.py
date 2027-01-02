# SPDX-License-Identifier: Apache-2.0
"""Activation all-gather for a 2 x 2 x 1 mesh of dual-die chips, in one kernel.

Each rank writes its rows straight into both neighbour chips' outputs. Of each
neighbour's rows one half goes on to the diagonal chip, so both links carry 1.5
ranks' rows a die, the least a 2 x 2 ring allows. Every block that lands is also
copied to the chip's other die. All copies run HBM to HBM: the link, not HBM, is
the limit, and XLA's gather, which goes through shared memory, waits for it.
"""

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.compute_on import compute_on
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

# Two blocks in flight of this size cover a copy's round trip at link speed;
# larger blocks would keep the small routing exchange waiting behind them.
BLOCK_BYTES = 160 * 1024
IN_FLIGHT = 2
# A packed 1-D HBM array is tiled by this much; a copy moves whole tiles.
TILE_BYTES = 1024


def _block_count(local_bytes: int) -> int | None:
    """Fewest blocks of at most BLOCK_BYTES whose halves are whole tiles."""
    least = -(-local_bytes // BLOCK_BYTES)
    for blocks in range(max(least, 1), 2 * least + 1):
        if local_bytes % (2 * blocks * TILE_BYTES) == 0:
            return blocks
    return None


def supports_activation_all_gather(local_bytes: int) -> bool:
    return _block_count(local_bytes) is not None


def activation_all_gather(
    x: jax.Array, axis_name: str, masks: tuple[int, int, int]
) -> jax.Array:
    """`lax.all_gather(x, axis_name, tiled=True)` over eight ranks.

    `masks` maps a rank to its X neighbour, Y neighbour and other die by xor.
    """
    x_mask, y_mask, die_mask = masks
    blocks = _block_count(x.size * x.dtype.itemsize)
    assert blocks is not None
    n, block = x.size, x.size // blocks
    half = block // 2

    def body(src, out, send, recv, local, barrier):
        rank = lax.axis_index(axis_name)
        x_rank, y_rank = rank ^ x_mask, rank ^ y_mask
        diagonal, other_die = x_rank ^ y_mask, rank ^ die_mask
        # Every rank's semaphores exist before any rank writes to it.
        for peer in range(8):
            pl.semaphore_signal(barrier, 1, device_id={axis_name: peer, "sc": 0})
        pl.semaphore_wait(barrier, 8)

        def copy(lane, i, source, target, peer):
            slot = lane * blocks + i
            return pltpu.make_async_remote_copy(
                source,
                target,
                send.at[slot],
                recv.at[slot],
                device_id={axis_name: peer, "sc": 0},
            )

        def rows(owner, i, second=0, size=block):
            return out.at[pl.ds(owner * n + i * block + second * half, size)]

        def mine(i):
            return src.at[pl.ds(i * block, block)]

        # One copy a lane: from a rank's view what it sends, and what it waits
        # for is the same lane of the rank on the other side.
        def to_x(i):
            return copy(0, i, mine(i), rows(rank, i), x_rank)

        def to_y(i):
            return copy(1, i, mine(i), rows(rank, i), y_rank)

        def x_rows_on(i):
            held = rows(x_rank, i, 0, half)
            return copy(2, i, held, held, y_rank)

        def y_rows_on(i):
            held = rows(y_rank, i, 1, half)
            return copy(3, i, held, held, x_rank)

        def to_die(lane, owner, i):
            return copy(lane, i, rows(owner, i), rows(owner, i), other_die)

        sent, die = [], []

        def start(dma, into=sent):
            dma.start()
            into.append(dma)

        for i in range(min(IN_FLIGHT, blocks)):
            start(to_x(i))
            start(to_y(i))
        whole = src.at[pl.ds(0, n)]
        own = pltpu.async_copy(whole, out.at[pl.ds(rank * n, n)], local)
        start(copy(7, 0, whole, out.at[pl.ds(rank * n, n)], other_die), die)
        for i in range(blocks + IN_FLIGHT):
            if i < blocks:
                to_x(i).wait_recv()
                to_y(i).wait_recv()
                if i + IN_FLIGHT < blocks:
                    start(to_x(i + IN_FLIGHT))
                    start(to_y(i + IN_FLIGHT))
                start(x_rows_on(i))
                start(y_rows_on(i))
                start(to_die(4, x_rank, i), die)
                start(to_die(5, y_rank, i), die)
            if 0 <= i - IN_FLIGHT < blocks:
                x_rows_on(i - IN_FLIGHT).wait_recv()
                y_rows_on(i - IN_FLIGHT).wait_recv()
                start(to_die(6, diagonal, i - IN_FLIGHT), die)
        own.wait()
        for dma in sent:
            dma.wait_send()
        for dma in die:
            dma.wait()

    kernel = pl.kernel(
        body,
        mesh=plsc.ScalarSubcoreMesh(axis_name="sc", num_cores=1),
        out_type=jax.ShapeDtypeStruct((8 * n,), x.dtype),
        scratch_types=[
            pltpu.SemaphoreType.DMA((8 * blocks,)),
            pltpu.SemaphoreType.DMA((8 * blocks,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.REGULAR,
        ],
        name="activation_all_gather",
    )
    # compilation/moe_schedule.py finds the gathers by this name (the scope's in
    # jax, the kernel's through torch_tpu, which drops the scope) and places them.
    with jax.named_scope("activation_all_gather"):
        gathered = compute_on(
            kernel,
            compute_type="tpu_sparsecore",
            out_memory_spaces=jax.memory.Space.Device,
        )(x.reshape(-1))
    return gathered.reshape((8 * x.shape[0], *x.shape[1:]))
