# SPDX-License-Identifier: Apache-2.0
"""RoPE rows for the attention-preprocessing kernels.

The model's ``cos_sin_cache`` (the model's ``_tpu_rope_cache``) is
``[max_position, rotary_dim]`` FP32 with ``[cos | sin]`` packed side by side.
Every layer of one forward step uses the same positions, so the caller gathers
the ``[tokens, rotary_dim]`` rows once per step (``gather_rows``) and every
kernel reads them as an ordinary tiled input. An in-kernel DMA gather was
measured slower: about 0.1 us per contiguous run, so decode batches and
non-contiguous positions cost up to 2-3x the kernel itself. A standalone DMA
gather (`gather_paired_rows_dma`) pays off only for 1024-token batches, whose
rows are mostly a prefill chunk's contiguous run.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANE = 128


def _quantize_rows(x):
    values = x.astype(jnp.float32)
    limit = float(jnp.finfo(jnp.float8_e4m3fn).max)
    scale = jnp.max(jnp.abs(values), axis=-1, keepdims=True) / limit
    scale = jnp.where(scale == 0, 1.0, scale)
    encoded = jnp.clip(values / scale, -limit, limit)
    return encoded.astype(jnp.float8_e4m3fn), scale


def _lane_gather(operand, indices):
    rank = operand.ndim
    lanes = indices.shape[0]
    coords = jnp.broadcast_to(indices, (*operand.shape[:-1], lanes))[..., None]
    batching = tuple(range(rank - 1))
    dimension_numbers = jax.lax.GatherDimensionNumbers(
        offset_dims=(),
        collapsed_slice_dims=(rank - 1,),
        start_index_map=(rank - 1,),
        operand_batching_dims=batching,
        start_indices_batching_dims=batching,
    )
    return jax.lax.gather(
        operand,
        coords,
        dimension_numbers=dimension_numbers,
        slice_sizes=(1,) * rank,
        unique_indices=False,
        mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


# Measured on tpu7x for FP32 rows of a [98816, 64] table (all rows consumed):
# one gather of 240 rows 4.6 us, of 288 rows 13.3 us, of 512 rows 13.2 us, of
# 2048 rows 7.8 us; 288 rows as gathers of 256 + 32 rows 7.2 us.
_ROW_BLOCK = 256
_ROW_BLOCKS_UP_TO = 1024


def by_row_blocks(gather, rows: jax.Array, blocked: bool) -> jax.Array:
    """``gather(rows)``, issued as 256-row gathers for 256 < rows <= 1024."""
    count = rows.shape[0]
    if not blocked or count <= _ROW_BLOCK or count > _ROW_BLOCKS_UP_TO:
        return gather(rows)
    return jnp.concatenate(
        [gather(rows[i : i + _ROW_BLOCK]) for i in range(0, count, _ROW_BLOCK)]
    )


def _clamped_rows(cos_sin_cache, positions, blocked):
    clamped = jnp.clip(positions, 0, cos_sin_cache.shape[0] - 1)
    return by_row_blocks(
        lambda rows: jnp.take(cos_sin_cache, rows, axis=0), clamped, blocked
    )


def gather_rows(cos_sin_cache: jax.Array, positions: jax.Array) -> jax.Array:
    """``[tokens, rotary_dim]`` rows for ``positions``, clamped to the table."""
    return _clamped_rows(cos_sin_cache, positions, False)


def gather_rows_blocked(cos_sin_cache: jax.Array, positions: jax.Array) -> jax.Array:
    """``gather_rows`` issued through ``by_row_blocks``; bitwise equal."""
    return _clamped_rows(cos_sin_cache, positions, True)


def gather_paired_rows(pairs: jax.Array, positions: jax.Array) -> jax.Array:
    """``gather_rows`` from a table packed two rows per 128-lane row.

    ``pairs`` is ``[ceil(max_position / 2), 2 * rotary_dim]``: row ``i`` holds
    table rows ``2i`` and ``2i + 1`` side by side, an odd table padded with a
    copy of its last row (so clamping to the padded length is still exact).
    A 64-wide FP32 row fills half a lane block, and XLA lowers that gather
    about 10x slower than a full-lane one (11.2 -> 1.0 us at 288 tokens).
    """
    clamped = _clamp_paired(pairs, positions)
    return _select_half(jnp.take(pairs, clamped >> 1, axis=0), clamped)


def gather_paired_rows_sc(pairs: jax.Array, positions: jax.Array) -> jax.Array:
    """``gather_paired_rows`` with the row gather on SparseCore.

    The paired-row fetch runs as one SparseCore row-DMA program
    (``ragged_gather_v2``), an async offload the TensorCore does not wait on
    until the rows are consumed, so it can overlap TensorCore work that does
    not depend on it (the DSpark main_proj). The even/odd half select stays
    on the TensorCore. Falls back to ``gather_paired_rows`` without
    SparseCore. Bit-exact.
    """
    from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import ragged_gather_v2

    if not _has_sparse_core():
        return gather_paired_rows(pairs, positions)
    clamped = _clamp_paired(pairs, positions)
    rows = ragged_gather_v2(
        pairs,
        clamped >> 1,
        jnp.zeros((1,), jnp.int32),
        jnp.full((1,), positions.shape[0], jnp.int32),
    )
    return _select_half(rows, clamped)


# `gather_paired_rows_by_size` takes the DMA path from this many tokens. On
# tpu7x (anvil, 2026-12) the XLA gather of a prefill chunk's rows costs 6.0 us
# at 512 and 14.0 us at 1024 rows; the DMA path 5.0 and 6.0 us.
DMA_GATHER_MIN_TOKENS = 1024
# The kernel holds the batch in VMEM in one grid step (~3 KB per token); sizes
# above this are not compiled or timed.
DMA_GATHER_MAX_TOKENS = 1024
# Output rows per tile: one window DMA per contiguous tile.
_DMA_TILE = 64


def _dma_rows_kernel(
    runs_ref, rows_ref, odd_ref, pairs_ref, out_ref, pair_rows, win, sem
):
    tiles = runs_ref.shape[0]
    rows_per_tile = pair_rows.shape[0] // tiles
    half_rows = rows_per_tile // 2
    window = win.shape[1]

    def first_row(t):
        return rows_ref[t * rows_per_tile] >> 1

    def window_start(t):
        # Kept inside the table: a run ending at its last row starts the
        # window up to two rows before the run's first pair row.
        return jnp.minimum(first_row(t), pairs_ref.shape[0] - window)

    def window_copy(t):
        return pltpu.make_async_copy(
            pairs_ref.at[pl.ds(window_start(t), window)], win.at[t], sem
        )

    def row_copies(t, action):
        # A 0/1-trip loop branches; a `pl.when` around DMAs is predicated.
        def body(_, carry):
            def one(j, c):
                row = t * rows_per_tile + j
                action(
                    pltpu.make_async_copy(
                        pairs_ref.at[pl.ds(rows_ref[row] >> 1, 1)],
                        pair_rows.at[pl.ds(row, 1)],
                        sem,
                    )
                )
                return c

            return jax.lax.fori_loop(0, rows_per_tile, one, carry)

        jax.lax.fori_loop(0, 1 - runs_ref[t], body, 0)

    def contiguous(t, action):
        jax.lax.fori_loop(
            0, runs_ref[t], lambda _, c: (action(window_copy(t)), c)[1], 0
        )

    def issue(t, carry):
        contiguous(t, lambda c: c.start())
        row_copies(t, lambda c: c.start())
        return carry

    def wait(t, carry):
        contiguous(t, lambda c: c.wait())
        row_copies(t, lambda c: c.wait())
        return carry

    jax.lax.fori_loop(0, tiles, issue, 0)
    jax.lax.fori_loop(0, tiles, wait, 0)

    def spread(t, carry):
        # A run of positions p, p + 1, ...: output row 2k takes pair row
        # (p >> 1) + k, row 2k + 1 pair row (p >> 1) + k + (p & 1).
        def body(_, c):
            base = pl.multiple_of(t * rows_per_tile, 8)
            stage = win[t]
            even = first_row(t) - window_start(t)
            odd = even + (rows_ref[t * rows_per_tile] & 1)
            for offset in range(window - half_rows + 1):
                rows = stage[offset : offset + half_rows]

                @pl.when(even == offset)
                def _(*, rows=rows):
                    pair_rows[pl.ds(base, half_rows, stride=2), :] = rows

                @pl.when(odd == offset)
                def _(*, rows=rows):
                    pair_rows[pl.ds(base + 1, half_rows, stride=2), :] = rows

            return c

        return jax.lax.fori_loop(0, runs_ref[t], body, carry)

    jax.lax.fori_loop(0, tiles, spread, 0)
    rows = pair_rows[...]
    half = out_ref.shape[1]
    odd = jnp.broadcast_to(odd_ref[...], rows.shape) == 1
    out_ref[...] = jnp.where(odd, pltpu.roll(rows, half, 1), rows)[:, :half]


def gather_paired_rows_dma(pairs: jax.Array, positions: jax.Array) -> jax.Array:
    """``gather_paired_rows`` by DMA from the table in HBM. Bit-exact.

    A tile of positions that runs ``p, p + 1, ...`` (a prefill chunk) is one
    DMA of its pair rows, spread to output rows in VMEM; any other tile is one
    DMA per row. XLA's gather costs 8-16 ns per row at a 1024-row step
    whatever the positions.
    """
    tokens = positions.shape[0]
    tile = _DMA_TILE
    if tokens % tile or pairs.shape[0] < tile // 2 + 2:
        raise ValueError(f"{tokens=} or a {pairs.shape[0]}-row table unsupported")
    clamped = _clamp_paired(pairs, positions)
    tiles = clamped.reshape(-1, tile)
    runs = jnp.all(tiles[:, 1:] - tiles[:, :-1] == 1, axis=1).astype(jnp.int32)
    lanes = pairs.shape[1]
    return pl.pallas_call(
        _dma_rows_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((tokens, 1), lambda i, *_: (0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((tokens, lanes // 2), lambda i, *_: (0, 0)),
            scratch_shapes=[
                pltpu.VMEM((tokens, lanes), pairs.dtype),
                pltpu.VMEM((tokens // tile, tile // 2 + 2, lanes), pairs.dtype),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((tokens, lanes // 2), pairs.dtype),
        name="rope_rows_dma",
    )(runs, clamped, (clamped & 1).reshape(-1, 1), pairs)


def gather_paired_rows_by_size(pairs: jax.Array, positions: jax.Array) -> jax.Array:
    """``gather_paired_rows``, by DMA for batches the DMA path takes. Bit-exact."""
    tokens = positions.shape[0]
    if (
        DMA_GATHER_MIN_TOKENS <= tokens <= DMA_GATHER_MAX_TOKENS
        and tokens % _DMA_TILE == 0
        and pairs.shape[0] >= _DMA_TILE // 2 + 2
    ):
        return gather_paired_rows_dma(pairs, positions)
    return gather_paired_rows(pairs, positions)


def _clamp_paired(pairs: jax.Array, positions: jax.Array) -> jax.Array:
    return jnp.clip(positions, 0, 2 * pairs.shape[0] - 1)


def _select_half(rows: jax.Array, clamped: jax.Array) -> jax.Array:
    """Table row ``clamped`` from its packed pair row."""
    half = rows.shape[1] // 2
    even = ((clamped & 1) == 0)[:, None]
    return jnp.where(even, rows[:, :half], rows[:, half:])


def _has_sparse_core() -> bool:
    from jax.experimental.pallas import tpu as pltpu

    # Check the device, not only the backend name: host-traced TPU branches
    # have no TPU device kind to query (same check as cache._sparse_core_rows).
    return (
        jax.devices()[0].platform == "tpu"
        and pltpu.get_tpu_info().sparse_core is not None
    )


def coefficients(cos_sin):
    """``[rows, rotary_dim]`` packed rows -> 128-lane cos and sign-folded sin.

    The rotated channels are the tail of the last lane block; NoPE lanes get
    the identity (cos 1, sin 0). Pair partners are lanes ``i`` and ``i ^ 1``;
    the GPT-J sign (negative on even lanes) is folded into sin, which is exact.
    """
    rotary_dim = cos_sin.shape[-1]
    half = rotary_dim // 2
    lane = jnp.arange(_LANE)
    channel = lane - (_LANE - rotary_dim)
    is_rot = channel >= 0
    freq = jnp.maximum(channel, 0) >> 1
    sign = jnp.where((lane & 1) == 0, -1.0, 1.0)
    cos = jnp.where(is_rot, _lane_gather(cos_sin, freq), 1.0)
    sin = jnp.where(is_rot, _lane_gather(cos_sin, half + freq), 0.0) * sign
    return cos, sin


def check_rope_rows(rope_rows, tokens, head_dim):
    if rope_rows.ndim != 2 or rope_rows.dtype != jnp.float32:
        raise ValueError("rope_rows must be FP32 [tokens, rotary_dim]")
    if rope_rows.shape[0] != tokens:
        raise ValueError("rope_rows needs one row per token")
    rotary_dim = rope_rows.shape[1]
    if rotary_dim % 2 or not 0 < rotary_dim <= _LANE or rotary_dim >= head_dim:
        raise ValueError("Rotary dim must be even, at most one lane block")
