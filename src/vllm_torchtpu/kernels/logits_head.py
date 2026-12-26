# SPDX-License-Identifier: Apache-2.0
"""BF16 linear head writing BF16 logits with full-K weight tiles."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Measured on v7x for the DSpark drafter's [240, 5120] x [129280, 5120]^T:
# 435 us against 530 us for the XLA dot (the HBM floor is 448 us). The 80-
# and 160-row slot-major draft buckets (16 and 32 requests per slot) reuse the
# tile: the weight stream is the same and their VMEM footprint is smaller.
# The target model's sampled rows (8-128), device time against the XLA dot:
# 405/469 us at 8 and 16 rows, 424/497 at 32, 435/518 at 64, 455/527 at 128.
# A spec-decode verify step samples every row of its token bucket: 427/442/462
# us against 488/531/543 for the XLA dot at 48/96/192 rows.
TUNED_TILES = {
    (8, 5120, 129280): 1280,
    (16, 5120, 129280): 1280,
    (32, 5120, 129280): 1280,
    (48, 5120, 129280): 1280,
    (64, 5120, 129280): 1280,
    (80, 5120, 129280): 1280,
    (96, 5120, 129280): 1280,
    (128, 5120, 129280): 1280,
    (160, 5120, 129280): 1280,
    (192, 5120, 129280): 1280,
    (240, 5120, 129280): 1280,
}


def is_supported_shape(rows: int, weight_shape: tuple[int, ...]) -> bool:
    return (
        len(weight_shape) == 2
        and (rows, weight_shape[1], weight_shape[0]) in TUNED_TILES
    )


def logits_head(hidden: jax.Array, weight: jax.Array) -> jax.Array:
    """``hidden @ weight.T`` in BF16 with FP32 accumulation, for [vocab, K] W."""
    rows, width = hidden.shape
    vocab, weight_width = weight.shape
    assert hidden.dtype == weight.dtype == jnp.bfloat16
    assert width == weight_width
    tile = TUNED_TILES[(rows, width, vocab)]

    def kernel(hidden_ref, weight_ref, logits_ref):
        logits_ref[...] = jnp.dot(
            hidden_ref[...], weight_ref[...].T, preferred_element_type=jnp.float32
        ).astype(logits_ref.dtype)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, vocab), jnp.bfloat16),
        grid=(vocab // tile,),
        in_specs=(
            pl.BlockSpec((rows, width), lambda n: (0, 0)),
            pl.BlockSpec((tile, width), lambda n: (n, 0)),
        ),
        out_specs=pl.BlockSpec((rows, tile), lambda n: (0, n)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name=f"logits_head_m{rows}_n{tile}",
    )(hidden, weight)


# Chip-pair split (``logits_head_pair``): the two TensorCores of a chip each
# multiply both cores' rows by their share of the weight's TUNED_TILES-wide
# row tiles (half 0 takes the extra tile of an odd count), so each streams
# about half of it. The tiles are logits_head's, which keeps its bits.
PAIR_MAX_ROWS = 192
_PAIR_ROW_TILE = 16
PAIR_DEPTH = 3  # weight tiles in flight
PAIR_OUT_SLOTS = 3  # output tiles in flight to HBM and to the chip-mate
# Barrier semaphore id; distinct from the push MoE kernels' (0-2) and the
# shared expert pair's (5).
PAIR_COLLECTIVE_ID = 6


def is_pair_supported(rows: int, weight_shape: tuple[int, ...]) -> bool:
    return (
        is_supported_shape(rows, weight_shape)
        and rows % _PAIR_ROW_TILE == 0
        and rows <= PAIR_MAX_ROWS
    )


def _pair_kernel(
    ids,  # SMEM [2] i32: the chip-mate's mesh index, this core's half (0, 1)
    h,  # HBM [R, K]: this core's rows
    w,  # HBM [V, K]
    out,  # HBM [R, V]: this core's logits
    hb,  # VMEM [2R, K]: half h's rows at rows h * R
    wb,  # VMEM [depth, tile, K]
    ob,  # VMEM [slots, 2R, tile]
    hsem,  # DMA: the local row copy
    wsem,  # DMA [depth]
    osem,  # DMA [slots]: local output copies
    ssem,  # DMA [slots + 1]: sends to the mate (outputs, then the rows)
    hrecv,  # DMA: the mate's rows
    orecv,  # DMA: the mate's tiles of this core's rows
    *,
    tile,
):
    rows = h.shape[0]
    depth, slots = wb.shape[0], ob.shape[0]
    total = w.shape[0] // tile
    first = (total + 1) // 2  # half 0's tiles
    mate, half = ids[0], ids[1]
    mine_tiles = jnp.where(half == 0, first, total - first)
    mate_tiles = total - mine_tiles
    t0 = half * first
    peer = dict(device_id=(mate,), device_id_type=pl.DeviceIdType.MESH)
    mine = pl.multiple_of(half * rows, _PAIR_ROW_TILE)
    theirs = pl.multiple_of(rows - mine, _PAIR_ROW_TILE)

    def cols(i):
        return pl.ds(pl.multiple_of((t0 + i) * tile, tile), tile)

    def w_copy(i):
        return pltpu.make_async_copy(
            w.at[cols(i)], wb.at[i % depth], wsem.at[i % depth]
        )

    def out_copy(i):
        s = i % slots
        return pltpu.make_async_copy(
            ob.at[s, pl.ds(mine, rows)], out.at[:, cols(i)], osem.at[s]
        )

    def out_send(i):
        s = i % slots
        return pltpu.make_async_remote_copy(
            ob.at[s, pl.ds(theirs, rows)], out.at[:, cols(i)], ssem.at[s], orecv, **peer
        )

    h_copy = pltpu.make_async_copy(h, hb.at[pl.ds(mine, rows)], hsem)
    h_send = pltpu.make_async_remote_copy(
        h, hb.at[pl.ds(mine, rows)], ssem.at[slots], hrecv, **peer
    )
    # Both cores must be inside this call before either writes to the other's
    # scratch or output; signal first, wait once the local copies are queued.
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, 1, **peer)
    h_copy.start()
    for i in range(depth):
        w_copy(i).start()
    pl.semaphore_wait(barrier, 1)
    h_send.start()
    h_copy.wait()
    h_send.wait_recv()  # the mate's rows, same size

    def body(i, carry):
        @pl.when(i >= slots)
        def _():
            out_copy(i - slots).wait()
            out_send(i - slots).wait_send()

        w_copy(i).wait()
        logits = jax.lax.dot_general(
            hb[...],
            wb[i % depth],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

        @pl.when(i + depth < mine_tiles)
        def _():
            w_copy(i + depth).start()

        ob[i % slots] = logits.astype(ob.dtype)
        out_copy(i).start()
        out_send(i).start()
        return carry

    jax.lax.fori_loop(0, mine_tiles, body, 0)

    def drain(i, carry):
        out_copy(i).wait()
        out_send(i).wait_send()
        return carry

    jax.lax.fori_loop(jnp.maximum(mine_tiles - slots, 0), mine_tiles, drain, 0)

    def receive(i, carry):
        out_send(0).wait_recv()  # every tile from the mate has one size
        return carry

    jax.lax.fori_loop(0, mate_tiles, receive, 0)
    h_send.wait_send()


def logits_head_pair(hidden: jax.Array, weight: jax.Array, ids: jax.Array) -> jax.Array:
    """``logits_head(hidden, weight)``, bit for bit, with the weight's tiles
    split between this core and its chip-mate, which runs the same call on
    its own rows: each multiplies both cores' rows by its tiles and sends the
    mate its rows of them. ``ids`` is [the mate's mesh index, this core's
    half]; call inside ``shard_map`` over the mesh axis ``ids`` indexes."""
    rows, width = hidden.shape
    vocab = weight.shape[0]
    assert is_pair_supported(rows, tuple(weight.shape)), (rows, weight.shape)
    tile = TUNED_TILES[(rows, width, vocab)]
    # The kernel starts PAIR_DEPTH weight copies before its loop.
    assert vocab // tile // 2 >= PAIR_DEPTH, (vocab, tile)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    dma = pltpu.SemaphoreType.DMA
    return pl.pallas_call(
        functools.partial(_pair_kernel, tile=tile),
        out_shape=jax.ShapeDtypeStruct((rows, vocab), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm, hbm],
            out_specs=hbm,
            scratch_shapes=(
                pltpu.VMEM((2 * rows, width), hidden.dtype),
                pltpu.VMEM((PAIR_DEPTH, tile, width), weight.dtype),
                pltpu.VMEM((PAIR_OUT_SLOTS, 2 * rows, tile), jnp.bfloat16),
                dma,
                dma((PAIR_DEPTH,)),
                dma((PAIR_OUT_SLOTS,)),
                dma((PAIR_OUT_SLOTS + 1,)),
                dma,
                dma,
            ),
            grid=(),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=PAIR_COLLECTIVE_ID, vmem_limit_bytes=48 * 1024 * 1024
        ),
        name=f"logits_head_pair_m{rows}_n{tile}",
    )(ids.astype(jnp.int32).reshape(2), hidden, weight)
