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
"""Hy4-Flash Engram rows read by DMA engines from host memory.

Each chip keeps its hash heads' table rows in pinned host memory, about 2.5
GiB per head and layer, which does not fit in HBM next to the model. A
TensorCore DMA can read pinned host memory. On a v6e it did so only into HBM
and only in whole 4 KiB tiles at 4 KiB-aligned addresses (observed). So the
rows are stored in tiles:

- `pack_tiles` puts 16 rows of up to `ROW_WORDS` u32 words in each `[8, 128]`
  u32 tile, two rows per sublane (row `2s` in lanes `[0, 64)`, row `2s + 1` in
  lanes `[64, 128)`).
- The host table is `[8, tiles * 128]`: tile `j` is columns
  `[128 j, 128 j + 128)`, 4 KiB contiguous at offset `4096 j` in its
  `(8, 128)`-tiled layout. (A `[tiles, 8, 128]` array has the same bytes. On
  a v6e, a host DMA from it was refused: Mosaic addressed its leading index
  in 512-byte rows (observed).)

`engram_gather` copies the tile of every requested row into HBM, then picks
the row out of its tile with a select and a sum. A row costs a 4 KiB read;
at about 28 GB/s per chip on a v6e that is 0.15 us a row, against a host
round trip of milliseconds per decode step.

With `sparse_core`, where the chip has SparseCores, their scalar subcores
issue the tile copies of larger chunks (`_sc_gather_kernel`) and the
TensorCore is free meanwhile. In xprof traces on a v6e, XLA runs a
SparseCore call alongside the TensorCore's work until its result is needed,
given `--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true`.
Without that flag it waits for the call right after starting it. On a v6e,
the SparseCore's host DMAs kept the same 4 KiB granularity: a smaller read
got its offset rounded down to the 4 KiB boundary (observed). The reads took
as long as the TensorCore's (measured). Only the overlap gains. A program
with a SparseCore call also loads the SparseCore's code at its start, about
10 us before the TensorCore's first op on a v6e: more than the overlap gains
for a decode step's few rows. On a v6e, the vector subcores couldn't read
host memory at all (observed).
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.cost_estimate import estimate
from vllm_torchtpu.kernels.pow2_div import floor_mod as mod
from vllm_torchtpu.kernels.sparse_core import core_map_helper
from vllm_torchtpu.models.hy_v4_flash.kernels import sparse_core_info

HOST = jax.memory.Space.Host
TILE_ROWS = 16
ROW_WORDS = 64
TILE_BYTES = 8 * 128 * 4
_INFLIGHT = 32
_SC_INFLIGHT = 16
# Chunks from this many tokens copy their tiles on the SparseCores: a layer's
# 2 heads of 256 tokens take about 75 us on a v6e. A decode step's 64 tokens
# take about 20 us, too little to repay the SparseCore code load at program
# start.
SC_MIN_TOKENS = 256
# Each scalar subcore's tile indices: a multiple of 128 words, so that its
# slice of the indices starts on a tile of their HBM layout.
_SC_INDEX_ALIGN = 128
# Tokens per block of `_spread`.
_SPREAD_TOKENS = 256


def num_tiles(rows: int) -> int:
    return -(-rows // TILE_ROWS)


def pack_tiles(rows: np.ndarray, tiles: int | None = None) -> np.ndarray:
    """`[R, W]` 32-bit rows (`W <= ROW_WORDS`) as `[tiles, 8, 128]`.

    The result's tile `j` holds rows `16 j ..`; `[tiles, 8, 128]` -> `[8,
    tiles * 128]` (transpose the first two axes) is the host table's layout.
    `tiles` (at least `num_tiles(R)`) pads with zero tiles.
    """
    count, words = rows.shape
    if rows.dtype.itemsize != 4 or words > ROW_WORDS:
        raise ValueError(f"Rows must be 32-bit with at most {ROW_WORDS} words")
    tiles = num_tiles(count) if tiles is None else tiles
    if tiles < num_tiles(count):
        raise ValueError(f"{count} rows need {num_tiles(count)} tiles, not {tiles}")
    out = np.zeros((tiles * TILE_ROWS, ROW_WORDS), rows.dtype)
    out[:count, :words] = rows
    return out.reshape(-1, 8, 128)


def _gather_kernel(tiles_ref, *refs, heads: int, tokens: int):
    tables, out_ref, sem = refs[:heads], refs[heads], refs[heads + 1]

    def copy(t, h, slot):
        col = pl.multiple_of(tiles_ref[t * heads + h] * 128, 128)
        return pltpu.make_async_copy(
            tables[h].at[:, pl.ds(col, 128)], out_ref.at[t, h], sem.at[slot]
        )

    window = min(_INFLIGHT, tokens)
    for t in range(window):
        for h in range(heads):
            copy(t, h, t * heads + h).start()

    def body(t, carry):
        base = lax.rem(t, window) * heads
        for h in range(heads):
            copy(t, h, base + h).wait()

        @pl.when(t + window < tokens)
        def _():
            for h in range(heads):
                copy(t + window, h, base + h).start()

        return carry

    lax.fori_loop(0, tokens, body, 0)


def _gather_tiles(tiles: jax.Array, tables: Sequence[jax.Array]) -> jax.Array:
    """`[T, H, 8, 128]` in HBM: the tile `tiles[t, h]` of table `h`."""
    tokens, heads = tiles.shape
    assert len(tables) == heads, (len(tables), heads)
    window = min(_INFLIGHT, tokens)
    return pl.pallas_call(
        lambda *refs: _gather_kernel(*refs, heads=heads, tokens=tokens),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=HOST)] * heads,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[pltpu.SemaphoreType.DMA((window * heads,))],
        ),
        out_shape=pltpu.HBM((tokens, heads, 8, 128), tables[0].dtype),
        cost_estimate=estimate(bytes_accessed=2 * tokens * heads * TILE_BYTES),
        name="hy4_flash_engram_gather",
    )(tiles.reshape(-1), *tables)


def _sc_gather_kernel(
    tiles_hbm, *refs, heads: int, items: int, per_core: int, inflight: int
):
    """One scalar subcore's share of the tile copies: items `[start, start +
    per_core)`, item `i` being token `i // heads`'s tile of table `i % heads`,
    `inflight` copies in flight."""
    tables, out_ref, tiles_smem, sems = (
        refs[:heads],
        refs[heads],
        refs[heads + 1],
        refs[heads + 2],
    )
    start = lax.axis_index("core") * per_core
    count = jnp.clip(items - start, 0, per_core)
    pltpu.sync_copy(
        tiles_hbm.at[pl.ds(pl.multiple_of(start, _SC_INDEX_ALIGN), per_core)],
        tiles_smem,
    )

    def each(j, act):
        """`act` on item `start + j`'s copy (its table is a static operand)."""
        head = mod(start + j, heads)
        for h in range(heads):

            @pl.when(head == h)
            def _(h=h):
                col = pl.multiple_of(tiles_smem[j] * 128, 128)
                act(
                    pltpu.make_async_copy(
                        tables[h].at[:, pl.ds(col, 128)],
                        out_ref.at[start + j],
                        sems.at[mod(j, inflight)],
                    )
                )

    @pl.loop(0, count)
    def _(j):
        @pl.when(j >= inflight)
        def _():
            each(j - inflight, lambda copy: copy.wait())

        each(j, lambda copy: copy.start())

    @pl.loop(jnp.maximum(count - inflight, 0), count)
    def _(j):
        each(j, lambda copy: copy.wait())


def _sc_gather_tiles(
    tiles: jax.Array, tables: Sequence[jax.Array], num_cores: int
) -> jax.Array:
    """`_gather_tiles` with the copies issued by the SparseCores' scalar
    subcores, the items split evenly between the cores."""
    tokens, heads = tiles.shape
    assert len(tables) == heads, (len(tables), heads)
    items = tokens * heads
    per_core = -(-items // num_cores)
    per_core = -(-per_core // _SC_INDEX_ALIGN) * _SC_INDEX_ALIGN
    flat = jnp.pad(tiles.reshape(-1), (0, per_core * num_cores - items))
    inflight = min(_SC_INFLIGHT, per_core)
    out = core_map_helper.kernel(
        lambda *refs: _sc_gather_kernel(
            *refs, heads=heads, items=items, per_core=per_core, inflight=inflight
        ),
        out_type=jax.ShapeDtypeStruct((items, 8, 128), tables[0].dtype),
        mesh=plsc.ScalarSubcoreMesh(axis_name="core", num_cores=num_cores),
        scratch_types=[
            pltpu.SMEM((per_core,), jnp.int32),
            pltpu.SemaphoreType.DMA((inflight,)),
        ],
        # No cost estimate. In xprof traces on a v6e, with an estimate of the
        # bytes at HBM speed, about 10 us for a 1,024-token chunk's two heads,
        # XLA waited for the call right after it started. Without one it
        # waited where the tiles are used.
        name="hy4_flash_engram_gather_sc",
    )(
        flat,
        # A `pl.kernel` takes its operands' memory spaces from their types,
        # which a caller's trace may give as HBM.
        *(pltpu.with_memory_space_constraint(t, HOST) for t in tables),
    )
    return out.reshape(tokens, heads, 8, 128)


def engram_gather(
    rows: jax.Array,
    live: jax.Array,
    tables: Sequence[jax.Array],
    *,
    head_dim: int,
    sparse_core: bool = False,
    sparse_core_min_tokens: int = SC_MIN_TOKENS,
    after: jax.Array | None = None,
) -> jax.Array:
    """This chip's Engram table rows for a chunk of tokens.

    Args:
        rows: `[T, H]` int32 row of each token in each local head's table.
        live: `[T]`, nonzero for tokens with rows; the others come back zero.
        tables: `H` host tables, `[8, tiles * 128]` 32-bit words each
            (`pack_tiles`), in pinned host memory.
        head_dim: bf16 values per row.
        sparse_core: Copy the tiles with the SparseCores where the chip has
            them and the chunk has `sparse_core_min_tokens` tokens; else, or
            if False, with the TensorCore.
        sparse_core_min_tokens: The fewest tokens copied by the SparseCores.
        after: An array the SparseCore copies start after, such as the input
            of a layer shortly before the rows are used. In xprof traces on a
            v6e, XLA issues the SparseCore calls as soon as their operands
            exist, one after another (the SparseCores ran one call at a
            time), and then waits for each of them soon after it starts.

    Returns:
        `[T, H * head_dim]` bf16.
    """
    tokens, heads = rows.shape
    words = head_dim // 2
    assert head_dim % 2 == 0 and words <= ROW_WORDS, head_dim
    live = live != 0
    rows = jnp.where(live[:, None], rows, 0)
    use_sc = sparse_core and tokens >= sparse_core_min_tokens
    sc_info = None
    if use_sc:
        sc_info = sparse_core_info(
            "prefill chunks copy their Engram rows on the TensorCore"
        )
    if sc_info is None:
        tiles = _gather_tiles(rows // TILE_ROWS, tables)  # [T, H, 8, 128]
    else:
        indices = rows // TILE_ROWS
        if after is not None:
            indices, _ = lax.optimization_barrier((indices, after))
        tiles = _sc_gather_tiles(indices, tables, sc_info.num_cores)
    slot = (rows % TILE_ROWS).reshape(-1, 1, 1)
    # The sublane of each row, then its half of the sublane: a select and a
    # sum over the sublanes, not a gather. In xprof traces on a v6e, XLA
    # handed a gather to the SparseCores, behind the tile copies.
    sublane = lax.broadcasted_iota(jnp.int32, (1, 8, 1), 1)
    pair = jnp.sum(
        jnp.where(sublane == slot // 2, tiles.reshape(tokens * heads, 8, 128), 0),
        axis=1,
    )  # [T * H, 128]
    half = jnp.where(slot[:, 0] % 2 == 0, pair[:, :ROW_WORDS], pair[:, ROW_WORDS:])
    lane = lax.broadcasted_iota(jnp.int32, half.shape, 1)
    half = jnp.where(jnp.repeat(live, heads)[:, None] & (lane < words), half, 0)
    return _spread(half, heads=heads, head_dim=head_dim)


def _spread_kernel(words_ref, out_ref, *, heads: int, head_dim: int):
    """Token block `[bt, H * head_dim]` bf16 of its `[bt * H, ROW_WORDS]` u32
    row words (token-major), each word's low half the even value."""
    tokens, width = out_ref.shape
    row = lax.broadcasted_iota(jnp.int32, (ROW_WORDS, width), 0)
    col = lax.broadcasted_iota(jnp.int32, (ROW_WORDS, width), 1)
    inside = row < head_dim // 2
    out = jnp.zeros((tokens, width), jnp.float32)
    for h in range(heads):
        word = words_ref[pl.ds(h, tokens, stride=heads), :]
        # Each half moved to the top of an f32 is its bf16 value exactly.
        low = pltpu.bitcast(word << 16, jnp.float32).astype(jnp.bfloat16)
        high = pltpu.bitcast(word & jnp.int32(-65536), jnp.float32)
        to = h * head_dim + 2 * row
        # One-hot matmuls put word `k`'s halves in columns `2k` and `2k + 1`
        # (one nonzero product per output, so exact).
        for half, column in ((low, to), (high.astype(jnp.bfloat16), to + 1)):
            spread = jnp.where(inside & (col == column), 1.0, 0.0)
            out += jnp.dot(
                half,
                spread.astype(jnp.bfloat16),
                preferred_element_type=jnp.float32,
            )
    out_ref[...] = out.astype(jnp.bfloat16)


def _spread(words: jax.Array, *, heads: int, head_dim: int) -> jax.Array:
    """`[T, H * head_dim]` bf16 rows of their `[T * H, ROW_WORDS]` u32 words.

    A bitcast to bf16 pairs and a reshape in XLA cost relayout copies: with
    the select before them, 96 us for 1,024 tokens of 2 heads on a v6e,
    against 21 us with this kernel.
    """
    tokens = words.shape[0] // heads
    block = min(_SPREAD_TOKENS, tokens)
    width = heads * head_dim
    return pl.pallas_call(
        lambda *refs: _spread_kernel(*refs, heads=heads, head_dim=head_dim),
        grid=(pl.cdiv(tokens, block),),
        in_specs=[pl.BlockSpec((block * heads, ROW_WORDS), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((block, width), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16),
        cost_estimate=estimate(
            flops=2 * 2 * tokens * heads * ROW_WORDS * width,
            bytes_accessed=words.size * 4 + tokens * width * 2,
        ),
        name="hy4_flash_engram_spread",
    )(words)
