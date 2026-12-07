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


def _slice_kernel(hidden_ref, weight_ref, *refs):
    *scale_refs, logits_ref = refs
    logits_ref[...] = _slice_logits(hidden_ref, weight_ref, scale_refs).astype(
        logits_ref.dtype
    )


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
        pl.BlockSpec((block, width), lambda r, n: (r, 0), pipeline_mode=pl.Buffered(1)),
        pl.BlockSpec((tile, width), lambda r, n: (n + tile_start, 0)),
    ]
    if scales is not None:
        in_specs += [
            pl.BlockSpec((block, 1), lambda r, n: (r, 0)),
            pl.BlockSpec((1, tile), lambda r, n: (0, n + tile_start)),
        ]
    fp8 = "_fp8" if scales is not None else ""
    return pl.pallas_call(
        _slice_kernel,
        out_shape=jax.ShapeDtypeStruct((rows, num_tiles * tile), jnp.bfloat16),
        grid=(rows // block, num_tiles),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((block, tile), lambda r, n: (r, n)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=SLICE_VMEM_LIMIT_BYTES,
        ),
        name=f"logits_head_slice{fp8}_m{rows}_t{num_tiles}",
    )(hidden, weight, *(scales or ()))


# Lanes of `logits_head_slice_records`'s [rows, 128] int32 output.
RECORD_LANES = 128
_NO_COLUMN = 2**30


def _records_kernel(
    scalars_ref,
    hidden_ref,
    weight_ref,
    temperature_ref,
    excluded_ref,
    *refs,
    vocab_size,
):
    *scale_refs, records_ref, best_ref, best_col_ref, drawn_ref, drawn_col_ref = refs
    row_block, n = pl.program_id(0), pl.program_id(1)

    @pl.when(n == 0)
    def _():
        for value, col in ((best_ref, best_col_ref), (drawn_ref, drawn_col_ref)):
            value[...] = jnp.full(value.shape, -jnp.inf, jnp.float32)
            col[...] = jnp.zeros(col.shape, jnp.int32)

    # The BF16 logits `logits_head_slice` writes, so argmaxes agree with it.
    logits = (
        _slice_logits(hidden_ref, weight_ref, scale_refs)
        .astype(jnp.bfloat16)
        .astype(jnp.float32)
    )
    col = n * weight_ref.shape[0] + jax.lax.broadcasted_iota(jnp.int32, logits.shape, 1)
    valid = scalars_ref[1] + col < vocab_size

    def keep_max(scores, value_ref, col_ref):
        # Earlier tiles hold lower columns: a tie keeps the earlier winner.
        top = jnp.max(scores, axis=1, keepdims=True)
        at = jnp.min(jnp.where(scores == top, col, _NO_COLUMN), axis=1, keepdims=True)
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

    @pl.when(n == pl.num_programs(1) - 1)
    def _():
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
    per_row = pl.BlockSpec((block, 1), lambda r, n, _: (r, 0))
    in_specs = [
        pl.BlockSpec(
            (block, width), lambda r, n, _: (r, 0), pipeline_mode=pl.Buffered(1)
        ),
        pl.BlockSpec((tile, width), lambda r, n, _: (n, 0)),
        per_row,
        per_row,
    ]
    if scales is not None:
        in_specs += [per_row, pl.BlockSpec((1, tile), lambda r, n, _: (0, n))]
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(rows // block, num_tiles),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((block, RECORD_LANES), lambda r, n, _: (r, 0)),
        scratch_shapes=[
            pltpu.VMEM((block, 1), jnp.float32),
            pltpu.VMEM((block, 1), jnp.int32),
            pltpu.VMEM((block, 1), jnp.float32),
            pltpu.VMEM((block, 1), jnp.int32),
        ],
    )
    fp8 = "_fp8" if scales is not None else ""
    return pl.pallas_call(
        functools.partial(_records_kernel, vocab_size=vocab_size),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((rows, RECORD_LANES), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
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
