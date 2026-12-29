# SPDX-License-Identifier: Apache-2.0
"""Linear LM heads with full-K weight tiles: BF16 logits from BF16 or scaled
FP8 operands."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Vocab tile per [vocab, K] weight. Measured on v7x for the DSpark drafter's
# [240, 5120] x [129280, 5120]^T: 435 us against 530 us for the XLA dot (the
# HBM floor is 448 us). The tile sets how the weight streams, so every row
# count up to MAX_ROWS that fills whole BF16 sublane tiles (16 rows) shares it,
# and so do 8 rows. The target model's sampled rows (8-128), device time
# against the XLA dot: 405/469 us at 8 and 16 rows, 424/497 at 32, 435/518 at
# 64, 455/527 at 128.
TUNED_TILES = {(5120, 129280): 1280}
MAX_ROWS = 288

# `logits_head_slice` (the vocabulary-parallel heads) runs the 1280-column
# tile of the replicated head on 8 ranks' rows: each tile's logits are then
# the same dot, bit for bit (the row count does not change them; another tile
# width does).
SLICE_TILE = 1280
# Rows of 8 ranks' target rows (8-64 each) and DSpark slot blocks (5 x 8-32).
SLICE_ROWS = (64, 128, 256, 320, 512, 640, 1280)
SLICE_BLOCK_ROWS = 640
SLICE_VMEM_LIMIT_BYTES = 56 * 1024 * 1024


FP8 = jnp.float8_e4m3fn


def quantize_rows(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """[n, K] -> FP8 rows and their [n, 1] float32 scales (row max |x| over
    the FP8 maximum; 1 for a zero row)."""
    x = x.astype(jnp.float32)
    scale = jnp.max(jnp.abs(x), axis=1, keepdims=True) / float(jnp.finfo(FP8).max)
    scale = jnp.where(scale == 0.0, 1.0, scale)
    return (x / scale).astype(FP8), scale


def is_supported_shape(rows: int, weight_shape: tuple[int, ...]) -> bool:
    return (
        len(weight_shape) == 2
        and 0 < rows <= MAX_ROWS
        and (rows % 16 == 0 or rows == 8)
        and (weight_shape[1], weight_shape[0]) in TUNED_TILES
    )


def _kernel(hidden_ref, weight_ref, logits_ref):
    logits_ref[...] = jnp.dot(
        hidden_ref[...], weight_ref[...].T, preferred_element_type=jnp.float32
    ).astype(logits_ref.dtype)


def logits_head(hidden: jax.Array, weight: jax.Array) -> jax.Array:
    """``hidden @ weight.T`` in BF16 with FP32 accumulation, for [vocab, K] W."""
    rows, width = hidden.shape
    vocab, weight_width = weight.shape
    assert hidden.dtype == weight.dtype == jnp.bfloat16
    assert width == weight_width
    tile = TUNED_TILES[(width, vocab)]

    return pl.pallas_call(
        _kernel,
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


def is_supported_slice(rows: int, width: int) -> bool:
    return rows in SLICE_ROWS and width == 5120


def _slice_logits(hidden_ref, weight_ref, scale_refs):
    """FP32 logits of a row block and a weight tile; with FP8 operands,
    ``scale_refs`` holds the rows' [block, 1] and the tile's [1, tile] scales."""
    if not scale_refs:  # BF16: the replicated head's dot (`_kernel`)
        return jnp.dot(
            hidden_ref[...], weight_ref[...].T, preferred_element_type=jnp.float32
        )
    logits = jax.lax.dot_general(
        hidden_ref[...],
        weight_ref[...],
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return logits * scale_refs[0][...] * scale_refs[1][...]


# Weight tile buffers of the slice kernels. A BlockSpec pipeline double-buffers,
# so one tile's copy is in flight at a time; with three, two are. On tpu7x,
# 13 tiles of an FP8 slice (85 MB): records at 128 rows 37.4 -> 33.4 us, the
# DSpark draft head at 80 / 320 rows 34.0 -> 31.3 / 40.2 -> 35.4 us. A fourth
# buffer adds nothing.
WEIGHT_SLOTS = 3


class _WeightRing:
    """``num_tiles`` weight tiles from tile ``first`` of the [S, K] slice in
    HBM, through WEIGHT_SLOTS VMEM buffers: `start` before the tile loop,
    `wait` for tile ``n``'s buffer, `release` it once its reads are done."""

    def __init__(self, weight_hbm, buf, sems, first: int, num_tiles: int):
        self.weight_hbm, self.buf, self.sems = weight_hbm, buf, sems
        self.first, self.num_tiles = first, num_tiles

    def _copy(self, n):
        slot, tile = n % WEIGHT_SLOTS, self.buf.shape[1]
        return pltpu.make_async_copy(
            self.weight_hbm.at[pl.ds((self.first + n) * tile, tile)],
            self.buf.at[slot],
            self.sems.at[slot],
        )

    def start(self):
        for n in range(min(WEIGHT_SLOTS, self.num_tiles)):
            self._copy(n).start()

    def wait(self, n):
        self._copy(n).wait()
        return self.buf.at[n % WEIGHT_SLOTS]

    def release(self, n):
        @pl.when(n + WEIGHT_SLOTS < self.num_tiles)
        def _():
            self._copy(n + WEIGHT_SLOTS).start()


def _weight_ring_scratch(tile: int, width: int, dtype) -> list:
    return [
        pltpu.VMEM((WEIGHT_SLOTS, tile, width), dtype),
        pltpu.SemaphoreType.DMA((WEIGHT_SLOTS,)),
    ]


def _tile_scales(scale_refs, n, tile: int):
    """The rows' scales and tile ``n``'s slice of the columns' (FP8)."""
    if not scale_refs:
        return ()
    rows, cols = scale_refs
    return rows, cols.at[:, pl.ds(pl.multiple_of(n * tile, tile), tile)]


def _slice_kernel(hidden_ref, weight_hbm, *refs, tile_start, num_tiles):
    *scale_refs, logits_hbm, weight_buf, weight_sems, out_buf, out_sems = refs
    block, tile = out_buf.shape[1:]
    rows = pl.ds(pl.program_id(0) * block, block)
    ring = _WeightRing(weight_hbm, weight_buf, weight_sems, tile_start, num_tiles)
    ring.start()

    def write(n):  # tile n's logits out, double-buffered
        return pltpu.make_async_copy(
            out_buf.at[n % 2],
            logits_hbm.at[rows, pl.ds(pl.multiple_of(n * tile, tile), tile)],
            out_sems.at[n % 2],
        )

    def step(n, carry):
        weight = ring.wait(n)
        scales = _tile_scales(scale_refs, tile_start + n, tile)
        logits = _slice_logits(hidden_ref, weight, scales)

        @pl.when(n >= 2)
        def _():
            write(n - 2).wait()

        out_buf[n % 2] = logits.astype(out_buf.dtype)
        ring.release(n)
        write(n).start()
        return carry

    jax.lax.fori_loop(0, num_tiles, step, 0)
    for n in range(max(0, num_tiles - 2), num_tiles):
        write(n).wait()


def _check_slice_operands(hidden, weight, scales):
    rows, width = hidden.shape
    assert width == weight.shape[1] and is_supported_slice(rows, width)
    dtype = jnp.bfloat16 if scales is None else jnp.float8_e4m3fn
    assert hidden.dtype == weight.dtype == dtype
    if scales is not None:
        assert scales[0].shape == (rows, 1)
        assert scales[1].shape == (1, weight.shape[0])


def logits_head_slice(
    hidden: jax.Array,
    weight: jax.Array,
    *,
    tile_start: int = 0,
    num_tiles: int,
    scales: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Logits of ``num_tiles`` ``SLICE_TILE``-row tiles of [vocab, K] W from
    tile ``tile_start``: [rows, num_tiles * SLICE_TILE] BF16.

    BF16 operands, or FP8 (e4m3) operands with ``scales``: the rows' [rows, 1]
    and the weight rows' [1, vocab] float32 dequantization scales."""
    _check_slice_operands(hidden, weight, scales)
    return _tiles(hidden, weight, scales, tile_start=tile_start, num_tiles=num_tiles)


def logits_head_fp8(
    hidden: jax.Array, weight: jax.Array, weight_scale: jax.Array
) -> jax.Array:
    """``hidden @ weight.T`` for an FP8 (e4m3) [vocab, K] W and its [1, vocab]
    float32 scales: the rows go to FP8 with one scale each and multiply on the
    FP8 MXU, FP32 accumulation, BF16 logits [rows, vocab]. Any row count: the
    rows pad to FP8's 32-row tile, past SLICE_BLOCK_ROWS to whole blocks."""
    rows, width = hidden.shape
    vocab = weight.shape[0]
    assert weight.dtype == FP8 and weight.shape[1] == width
    assert weight_scale.shape == (1, vocab) and vocab % SLICE_TILE == 0
    unit = 32 if rows <= SLICE_BLOCK_ROWS else SLICE_BLOCK_ROWS
    padded = -(-rows // unit) * unit
    hidden_q, hidden_scale = quantize_rows(
        jnp.pad(hidden, ((0, padded - rows), (0, 0)))
    )
    logits = _tiles(
        hidden_q,
        weight,
        (hidden_scale, weight_scale),
        tile_start=0,
        num_tiles=vocab // SLICE_TILE,
    )
    return logits[:rows]


def _tiles(hidden, weight, scales, *, tile_start: int, num_tiles: int) -> jax.Array:
    rows, width = hidden.shape
    assert (tile_start + num_tiles) * SLICE_TILE <= weight.shape[0]
    tile = SLICE_TILE
    # Past SLICE_BLOCK_ROWS the rows go in blocks, each streaming the weight
    # tiles again: such row counts are MXU-bound, and the rows fit VMEM.
    block = min(rows, SLICE_BLOCK_ROWS)
    in_specs = [
        # One buffer: a row block is fetched once per pass over the tiles.
        pl.BlockSpec((block, width), lambda r: (r, 0), pipeline_mode=pl.Buffered(1)),
        pl.BlockSpec(memory_space=pl.ANY),
    ]
    if scales is not None:
        in_specs += [
            pl.BlockSpec((block, 1), lambda r: (r, 0)),
            pl.BlockSpec((1, weight.shape[0]), lambda r: (0, 0)),
        ]
    fp8 = "_fp8" if scales is not None else ""
    return pl.pallas_call(
        functools.partial(_slice_kernel, tile_start=tile_start, num_tiles=num_tiles),
        out_shape=jax.ShapeDtypeStruct((rows, num_tiles * tile), jnp.bfloat16),
        grid=(rows // block,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=[
            *_weight_ring_scratch(tile, width, weight.dtype),
            pltpu.VMEM((2, block, tile), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=SLICE_VMEM_LIMIT_BYTES,
        ),
        name=f"logits_head_slice{fp8}_m{rows}_t{num_tiles}",
    )(hidden, weight, *(scales or ()))


# Chip-pair split (`logits_head_fp8_pair`): the two TensorCores of a chip each
# multiply both cores' rows by half of the weight's SLICE_TILE-row tiles (half
# 0 takes the extra tile of an odd count) and send the mate its rows of them,
# so each streams half of the weight. Past PAIR_MAX_ROWS rows a core, the FP8
# MXU and not the weight read bounds the split head.
PAIR_MAX_ROWS = 192
PAIR_DEPTH = 3  # weight tiles in flight
PAIR_OUT_SLOTS = 3  # output tiles in flight to HBM and to the chip-mate
_FP8_ROW_TILE = 32
# Barrier semaphore id; distinct from the MoE kernels' (0-2) and the paired
# output, Q-B and shared-expert projections' (3-5).
PAIR_COLLECTIVE_ID = 6


def _pair_kernel(
    ids,  # SMEM [2] i32: the chip-mate's mesh index, this core's half (0, 1)
    h,  # [R, K] fp8: this core's quantized rows
    hs,  # [R, 1] f32: their row scales
    w,  # HBM [V, K] fp8
    ws,  # HBM [1, V] f32
    out,  # HBM [R, V] bf16: this core's logits
    hb,  # [2R, K] fp8: half h's rows at rows h * R
    hsb,  # [2R, 1] f32
    wb,  # [depth, tile, K] fp8
    wsb,  # [1, V] f32
    ob,  # [slots, 2R, tile] bf16
    rsem,  # DMA [2]: local row copies
    wsem,  # DMA [depth + 1]: weight tiles, then the weight scales
    osem,  # DMA [slots]: local output copies
    ssem,  # DMA [slots]: outputs to the mate
    rsend,  # DMA [2]: this core's rows to the mate
    rrecv,  # DMA [2]: the mate's rows
    orecv,  # DMA: the mate's tiles of this core's rows
):
    rows = h.shape[0]
    depth, slots, tile = wb.shape[0], ob.shape[0], wb.shape[1]
    total = w.shape[0] // tile
    first = (total + 1) // 2  # half 0's tiles
    mate, half = ids[0], ids[1]
    mine_tiles = jnp.where(half == 0, first, total - first)
    t0 = half * first
    peer = dict(device_id=(mate,), device_id_type=pl.DeviceIdType.MESH)
    mine = pl.multiple_of(half * rows, _FP8_ROW_TILE)
    theirs = pl.multiple_of(rows - mine, _FP8_ROW_TILE)

    def cols(i):
        return pl.ds(pl.multiple_of((t0 + i) * tile, tile), tile)

    def w_copy(i):
        s = i % depth
        return pltpu.make_async_copy(w.at[cols(i)], wb.at[s], wsem.at[s])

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

    operands = tuple(enumerate(((h, hb), (hs, hsb))))
    row_copies = tuple(
        pltpu.make_async_copy(src, dst.at[pl.ds(mine, rows)], rsem.at[r])
        for r, (src, dst) in operands
    )
    row_sends = tuple(
        pltpu.make_async_remote_copy(
            src, dst.at[pl.ds(mine, rows)], rsend.at[r], rrecv.at[r], **peer
        )
        for r, (src, dst) in operands
    )
    scale_copy = pltpu.make_async_copy(ws, wsb, wsem.at[depth])

    # Both cores must be inside this call before either writes to the other's
    # scratch or output; signal first, wait once the local copies are queued.
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, 1, **peer)
    for c in row_copies:
        c.start()
    scale_copy.start()
    for i in range(depth):
        w_copy(i).start()
    pl.semaphore_wait(barrier, 1)
    for c in row_sends:
        c.start()
    for c in row_copies:
        c.wait()
    for c in row_sends:
        c.wait_recv()  # the mate's rows, same sizes, same semaphores
    scale_copy.wait()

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

        # `_slice_logits`' order: row scale, then column scale.
        ob[i % slots] = (logits * hsb[...] * wsb[:, cols(i)]).astype(ob.dtype)
        out_copy(i).start()
        out_send(i).start()
        return carry

    jax.lax.fori_loop(0, mine_tiles, body, 0)

    def drain(i, carry):
        out_copy(i).wait()
        out_send(i).wait_send()
        return carry

    jax.lax.fori_loop(mine_tiles - slots, mine_tiles, drain, 0)

    def receive(i, carry):
        out_send(0).wait_recv()  # every tile from the mate has one size
        return carry

    jax.lax.fori_loop(0, total - mine_tiles, receive, 0)
    for c in row_sends:
        c.wait_send()


def logits_head_fp8_pair(
    hidden: jax.Array, weight: jax.Array, weight_scale: jax.Array, ids: jax.Array
) -> jax.Array:
    """``logits_head_fp8(hidden, weight, weight_scale)``, bit for bit, with the
    weight's tiles split between this core and its chip-mate, which runs the
    same call on its own rows: each multiplies both cores' rows by its tiles
    and sends the mate its rows of them. Up to PAIR_MAX_ROWS rows. ``ids`` is
    [the mate's mesh index, this core's half]; call inside ``shard_map`` over
    the mesh axis ``ids`` indexes. Logits that leave the program cost a copy:
    the mate writes into them, so XLA keeps them where both cores have them at
    one address, which a program output is not."""
    rows, width = hidden.shape
    vocab = weight.shape[0]
    assert rows <= PAIR_MAX_ROWS and weight.dtype == FP8 and weight.shape[1] == width
    assert weight_scale.shape == (1, vocab) and vocab % SLICE_TILE == 0
    # The kernel starts PAIR_DEPTH weight copies before its loop.
    assert vocab // SLICE_TILE // 2 >= max(PAIR_DEPTH, PAIR_OUT_SLOTS)
    padded = -(-rows // _FP8_ROW_TILE) * _FP8_ROW_TILE
    hidden_q, hidden_scale = quantize_rows(
        jnp.pad(hidden, ((0, padded - rows), (0, 0)))
    )
    hbm, any_space = (pl.BlockSpec(memory_space=m) for m in (pltpu.HBM, pl.ANY))
    weight, weight_scale = (
        pltpu.with_memory_space_constraint(a, pltpu.HBM) for a in (weight, weight_scale)
    )
    dma, f32 = pltpu.SemaphoreType.DMA, jnp.float32
    logits = pl.pallas_call(
        _pair_kernel,
        out_shape=jax.ShapeDtypeStruct((padded, vocab), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[any_space, any_space, hbm, hbm],
            out_specs=hbm,
            scratch_shapes=(
                pltpu.VMEM((2 * padded, width), FP8),
                pltpu.VMEM((2 * padded, 1), f32),
                pltpu.VMEM((PAIR_DEPTH, SLICE_TILE, width), FP8),
                pltpu.VMEM((1, vocab), f32),
                pltpu.VMEM((PAIR_OUT_SLOTS, 2 * padded, SLICE_TILE), jnp.bfloat16),
                dma((2,)),
                dma((PAIR_DEPTH + 1,)),
                dma((PAIR_OUT_SLOTS,)),
                dma((PAIR_OUT_SLOTS,)),
                dma((2,)),
                dma((2,)),
                dma,
            ),
            grid=(),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=PAIR_COLLECTIVE_ID, vmem_limit_bytes=48 * 1024 * 1024
        ),
        name=f"logits_head_fp8_pair_m{padded}",
    )(ids.astype(jnp.int32).reshape(2), hidden_q, hidden_scale, weight, weight_scale)
    return logits[:rows]


# Lanes of `logits_head_slice_records`'s [rows, 128] int32 output.
RECORD_LANES = 128
_NO_COLUMN = 2**30


def _records_kernel(
    scalars_ref,
    hidden_ref,
    weight_hbm,
    temperature_ref,
    excluded_ref,
    *refs,
    vocab_size,
    num_tiles,
):
    *scale_refs, records_ref, weight_buf, weight_sems = refs[:-4]
    best_ref, best_col_ref, drawn_ref, drawn_col_ref = refs[-4:]
    row_block = pl.program_id(0)
    tile = weight_buf.shape[1]
    ring = _WeightRing(weight_hbm, weight_buf, weight_sems, 0, num_tiles)
    ring.start()
    for value, col in ((best_ref, best_col_ref), (drawn_ref, drawn_col_ref)):
        value[...] = jnp.full(value.shape, -jnp.inf, jnp.float32)
        col[...] = jnp.zeros(col.shape, jnp.int32)

    def step(n, carry):
        weight = ring.wait(n)
        # The BF16 logits `logits_head_slice` writes, so argmaxes agree with it.
        logits = (
            _slice_logits(hidden_ref, weight, _tile_scales(scale_refs, n, tile))
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        ring.release(n)
        col = n * tile + jax.lax.broadcasted_iota(jnp.int32, logits.shape, 1)
        valid = scalars_ref[1] + col < vocab_size

        def keep_max(scores, value_ref, col_ref):
            # Earlier tiles hold lower columns: a tie keeps the earlier winner.
            top = jnp.max(scores, axis=1, keepdims=True)
            at = jnp.min(
                jnp.where(scores == top, col, _NO_COLUMN), axis=1, keepdims=True
            )
            take = top > value_ref[...]
            value_ref[...] = jnp.where(take, top, value_ref[...])
            col_ref[...] = jnp.where(take, at, col_ref[...])

        # NaN logits come out of a broken model either way; they rank first, as
        # in an argmax over the row, for both records.
        logits = jnp.where(jnp.isnan(logits), jnp.inf, logits)
        keep_max(jnp.where(valid, logits, -jnp.inf), best_ref, best_col_ref)
        pltpu.prng_seed(scalars_ref[0], row_block * 256 + n)
        bits = pltpu.prng_random_bits(logits.shape)
        uniform = (
            jax.lax.bitcast_convert_type(
                jax.lax.shift_right_logical(bits, 9) | 0x3F800000, jnp.float32
            )
            - 1.0
        )
        finfo = jnp.finfo(jnp.float32)
        gumbel = -jnp.log(-jnp.log(jnp.clip(uniform, finfo.tiny, 1.0 - finfo.eps)))
        keep_max(
            jnp.where(
                valid & (col != excluded_ref[...]),
                logits / temperature_ref[...] + gumbel,
                -jnp.inf,
            ),
            drawn_ref,
            drawn_col_ref,
        )
        return carry

    jax.lax.fori_loop(0, num_tiles, step, 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, records_ref.shape, 1)
    start = scalars_ref[1]
    records_ref[...] = jnp.where(
        lane == 0,
        jax.lax.bitcast_convert_type(best_ref[...], jnp.int32),
        jnp.where(
            lane == 1,
            best_col_ref[...] + start,
            jnp.where(
                lane == 2,
                jax.lax.bitcast_convert_type(drawn_ref[...], jnp.int32),
                jnp.where(lane == 3, drawn_col_ref[...] + start, 0),
            ),
        ),
    )


def logits_head_slice_records(
    hidden: jax.Array,
    weight: jax.Array,
    temperature: jax.Array,
    excluded: jax.Array,
    seed: jax.Array,
    start: jax.Array,
    *,
    vocab_size: int,
    scales: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """`logits_head_slice` over every tile of a vocabulary slice, reduced per
    row to records instead of written out: lanes 0-1 of the [rows, 128] int32
    result hold the row's largest logit (float32 bits) and its vocabulary id,
    lanes 2-3 its Gumbel-max winner (score bits, id).

    weight: the slice's [S, K] rows, vocabulary ids from ``start``; ids at
        or past ``vocab_size`` are padding and never win;
    temperature: [rows, 1] float32 divisor of the logits for the draw;
    excluded: [rows, 1] int32 slice column (id - start) the draw skips;
    seed: int32 scalar of this call's draws (the hardware PRNG, reseeded per
        grid step); start: int32 scalar;
    scales: as `logits_head_slice`'s, for FP8 operands.
    """
    rows, width = hidden.shape
    _check_slice_operands(hidden, weight, scales)
    tile = SLICE_TILE
    num_tiles = weight.shape[0] // tile
    block = min(rows, SLICE_BLOCK_ROWS)
    per_row = pl.BlockSpec((block, 1), lambda r, _: (r, 0))
    in_specs = [
        pl.BlockSpec((block, width), lambda r, _: (r, 0), pipeline_mode=pl.Buffered(1)),
        pl.BlockSpec(memory_space=pl.ANY),
        per_row,
        per_row,
    ]
    if scales is not None:
        in_specs += [per_row, pl.BlockSpec((1, weight.shape[0]), lambda r, _: (0, 0))]
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(rows // block,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((block, RECORD_LANES), lambda r, _: (r, 0)),
        scratch_shapes=[
            *_weight_ring_scratch(tile, width, weight.dtype),
            pltpu.VMEM((block, 1), jnp.float32),
            pltpu.VMEM((block, 1), jnp.int32),
            pltpu.VMEM((block, 1), jnp.float32),
            pltpu.VMEM((block, 1), jnp.int32),
        ],
    )
    fp8 = "_fp8" if scales is not None else ""
    return pl.pallas_call(
        functools.partial(_records_kernel, vocab_size=vocab_size, num_tiles=num_tiles),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((rows, RECORD_LANES), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=SLICE_VMEM_LIMIT_BYTES,
        ),
        name=f"logits_head_slice_records{fp8}_m{rows}_t{num_tiles}",
    )(
        jnp.stack([seed, start]).astype(jnp.int32),
        hidden,
        weight,
        temperature,
        excluded,
        *(scales or ()),
    )
