# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Engram HBM lookup: a decode bucket's table rows by DMA.

The HBM lookup (``engram_hbm``) reads, for every token of the node and every
head this rank holds, one FP8 row ``[dim]`` of the head-shard table and its
E8M0 scale bytes ``[blocks]``. In a decode bucket most of those rows belong to
padding tokens. XLA gathers every one on the TensorCore, ~22 ns a table row and
~31 ns a scale row on tpu7x (the scale table is stored transposed, ``[blocks,
rows]`` physically, so a row's bytes are spread over its tile). This kernel
finds the valid rows from the node's hashes and copies only those, at ~14 ns a
copy:

- a table row is a quarter of a packed u8 sublane, which a DMA cannot address:
  it copies the 32-bit word row holding it and its three neighbours, and keeps
  its byte of each word. It reads the table through a 32-bit view: a DMA's
  dynamic offset counts elements of its ref in 32 bits (on tpu7x a u8 ref
  wraps past 4 GiB, the u32 view of the same bytes past 16 GiB), and a
  served head shard is ~12 GB;
- a scale row is one lane of the ``[blocks, 128]`` tile of the transposed table
  holding it: it copies that tile and keeps the row's lane.

It returns each row with its scale bytes appended, the merged exchange's
operand. A row with no table row here (a padding token, a dead n-gram, a head
past the table's columns) copies nothing: its table bytes come out 0 and its
scale bytes the invalid scale, which zeroes it when dequantized. Valid rows
are bitwise the table's.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

INVALID_SCALE = 255
_LANES = 128
_PACK = 4  # u8 rows per 32-bit sublane word
_BLOCKS = 2 * _PACK  # scale bytes per row: two words of a transposed tile
# Table and scale-table rows must be multiples of these: every copied word
# row (4 table rows) and scale tile (128 rows) is whole.
TABLE_ROW_ALIGN = _PACK
SCALE_ROW_ALIGN = _LANES
# A DMA's dynamic offset wraps past this many elements of its ref.
_MAX_DMA_ELEMENTS = 2**32
# Copies of a kind waited for at once.
_WAIT_GROUP = 8


def supports(
    table_rows: int,
    scale_rows: int,
    dim: int,
    blocks: int,
    n_cols: int,
    num_rows: int,
) -> bool:
    """Whether `lookup_rows` takes these tables (table rows, scale-table rows,
    row width, scales per row), hash columns and this many looked-up rows
    (node tokens x heads)."""
    return (
        0 < n_cols <= _LANES
        and table_rows >= _WAIT_GROUP * _BLOCKS
        and table_rows % TABLE_ROW_ALIGN == 0
        and scale_rows % SCALE_ROW_ALIGN == 0
        and scale_rows > 0
        and table_rows // _PACK * dim <= _MAX_DMA_ELEMENTS
        and dim % _LANES == 0
        and blocks == _BLOCKS
        and num_rows > 0
        and num_rows % 32 == 0
    )


def _lane_or(x: jax.Array) -> jax.Array:
    """OR of each row's lanes, in every lane (a lane sum would round 32-bit
    values through FP32)."""
    step = _LANES // 2
    while step:
        x |= pltpu.roll(x, step, 1)
        step //= 2
    return x


def _kernel(
    hashes_ref,
    shards_ref,
    shard_ref,
    hashes_v_ref,
    table_ref,
    scales_ref,
    out_ref,
    quads,
    tiles,
    picked,
    tile_words,
    wide,
    row_of,
    valid_ids,
    valid_rows,
    sems,
    *,
    nodes: int,
    heads: int,
):
    n = out_ref.shape[0]
    tokens = n // (nodes * heads)  # per node
    n_cols = hashes_ref.shape[1]
    dim = out_ref.shape[1] - _BLOCKS
    shard = shard_ref[0]
    head_start, vocab_start, vocab_end = (shards_ref[k, shard] for k in range(3))

    def table_row(head, ids):
        """The table row of hash `ids` in column `head`; -1 when none here."""
        valid = (head < n_cols) & (ids >= vocab_start) & (ids < vocab_end)
        return jnp.where(valid, ids - vocab_start, -1)

    # The valid rows first, so that the copy loops run over them only: a
    # predicated copy still pays its descriptor. Rows are node-, head-, then
    # token-major: the exchange's layout.
    def find(node, t, count):
        j = node * tokens + t
        for h in range(heads):
            head = head_start + h
            r = table_row(head, hashes_ref[j, jnp.minimum(head, n_cols - 1)])
            valid_ids[count] = (node * heads + h) * tokens + t
            valid_rows[count] = r
            count += (r >= 0).astype(jnp.int32)
        return count

    count = 0
    for node in range(nodes):
        count = jax.lax.fori_loop(
            0, tokens, functools.partial(find, node), count, unroll=4
        )

    table_words = table_ref.bitcast(jnp.uint32)  # [rows / 4, dim]: row quads

    def copies(k):
        i, r = valid_ids[k], valid_rows[k]
        return (
            pltpu.make_async_copy(
                table_words.at[pl.ds(r // _PACK, 1)], quads.at[pl.ds(i, 1)], sems.at[0]
            ),
            pltpu.make_async_copy(
                scales_ref.at[:, pl.ds(pl.multiple_of(r & -_LANES, _LANES), _LANES)],
                tiles.at[pl.ds(pl.multiple_of(i * _BLOCKS, _BLOCKS), _BLOCKS)],
                sems.at[1],
            ),
        )

    def start(k, carry):
        for c in copies(k):
            c.start()
        return carry

    jax.lax.fori_loop(0, count, start, 0)

    # While the copies fly: each row's table row as a vector, for the byte
    # picking below. This shard's head columns, rolled to lanes 0..heads-1.
    wide[...] = jnp.zeros_like(wide)
    wide[:, :n_cols] = hashes_v_ref[...]
    shift = jnp.where(head_start == 0, 0, _LANES - head_start)
    ids = pltpu.roll(wide[...], shift, 1)
    for h in range(heads):
        rows_h = table_row(head_start + h, ids[:, h : h + 1])
        for node in range(nodes):
            part = rows_h[node * tokens : (node + 1) * tokens]
            row_of[pl.ds((node * heads + h) * tokens, tokens), :] = jnp.broadcast_to(
                part, (tokens, _LANES)
            )
    row = row_of[:, :1]
    valid = row >= 0

    # Wait for 8 copies at a time: a DMA semaphore counts bytes, so one wait
    # sized like 8 copies of a kind (a descriptor never started) waits for 8.
    # Only the descriptors' byte counts matter: the scale wait's source is a
    # table slice of the tiles' shape, never read.
    group = _WAIT_GROUP
    table_batch = (table_words.at[pl.ds(0, group)], quads)
    scale_batch = (table_ref.at[pl.ds(0, group * _BLOCKS), pl.ds(0, _LANES)], tiles)

    def wait_group(g, carry):
        for sem, (src, dst) in enumerate((table_batch, scale_batch)):
            rows = src.shape[0]
            pltpu.make_async_copy(src, dst.at[pl.ds(0, rows)], sems.at[sem]).wait()
        return carry

    jax.lax.fori_loop(0, count // group, wait_group, 0)

    def wait_one(k, carry):
        for c in copies(k):
            c.wait()
        return carry

    jax.lax.fori_loop(count // group * group, count, wait_one, 0)

    # Table bytes: quad i in word row i; the row's byte, then four rows a word.
    shift = (8 * (row & (_PACK - 1))).astype(jnp.uint32)
    words = quads[...]
    byte = jnp.where(valid, (words >> shift) & 0xFF, 0)
    # Strided loads take 128-lane rows: one plane per 128 columns.
    for p in range(picked.shape[0]):
        cols = slice(p * _LANES, (p + 1) * _LANES)
        picked[p] = byte[:, cols]
        packed = picked[p, pl.ds(0, n // _PACK, stride=_PACK), :]
        for k in range(1, _PACK):
            packed |= picked[p, pl.ds(k, n // _PACK, stride=_PACK), :] << (8 * k)
        out_ref[:, cols] = pltpu.bitcast(packed, jnp.uint8)

    # Scale bytes: tile i in word rows 2i (scales 0-3 of each lane) and 2i + 1
    # (scales 4-7). Keep the row's lane, then spread its bytes over 8 lanes.
    tile_words[...] = pltpu.bitcast(tiles[...], jnp.int32)
    lanes = jax.lax.broadcasted_iota(jnp.int32, (n, _LANES), 1)
    hit = lanes == (row & (_LANES - 1))
    word0, word1 = (
        _lane_or(jnp.where(hit, tile_words[pl.ds(s, n, stride=2), :], 0))
        for s in range(2)
    )
    word = jnp.where(lanes < _PACK, word0, word1)
    scale = (word >> (8 * (lanes & (_PACK - 1)))) & 0xFF
    scale = jnp.where(valid, scale, INVALID_SCALE)[:, :_BLOCKS]
    out_ref[:, pl.ds(dim, _BLOCKS)] = scale.astype(jnp.uint8)


def lookup_rows(
    table: jax.Array,
    scales_t: jax.Array,
    hashes: jax.Array,
    shards: jax.Array,
    shard: jax.Array,
    *,
    heads: int,
    interpret=False,
) -> jax.Array:
    """The rows of `heads` heads for each token of a node, with their scale
    bytes appended: u8 ``[nodes, tokens, heads, dim + blocks]``.

    ``hashes`` int32 ``[nodes, tokens, n_cols]`` are the tokens' n-gram hashes
    (the table's global row ids); ``shards`` int32 ``[3, num_shards]`` each
    shard's first head and its ``[vocab_start, vocab_end)`` rows; ``shard``
    int32 ``[1]`` this shard's index; ``table`` u8 ``[rows, dim]`` and
    ``scales_t`` u8 ``[blocks, scale_rows]`` (the scale table transposed, at
    least ``rows`` rows) its rows."""
    rows, dim = table.shape
    blocks, scale_rows = scales_t.shape
    nodes, tokens, n_cols = hashes.shape
    n = nodes * tokens * heads
    if (
        table.dtype != jnp.uint8
        or scales_t.dtype != jnp.uint8
        or scale_rows < rows
        or not supports(rows, scale_rows, dim, blocks, n_cols, n)
    ):
        raise ValueError(
            f"unsupported Engram lookup {table.shape=} {scales_t.shape=} "
            f"{hashes.shape=} {heads=}"
        )
    hashes = hashes.astype(jnp.int32).reshape(nodes * tokens, n_cols)
    out = pl.pallas_call(
        functools.partial(_kernel, nodes=nodes, heads=heads),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((nodes * tokens, n_cols), lambda i, *_: (0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((n, dim + blocks), lambda i, *_: (0, 0)),
            scratch_shapes=[
                pltpu.VMEM((n, dim), jnp.uint32),
                pltpu.VMEM((n * blocks, _LANES), jnp.uint8),
                pltpu.VMEM((dim // _LANES, n, _LANES), jnp.uint32),
                pltpu.VMEM((n * blocks // _PACK, _LANES), jnp.int32),
                pltpu.VMEM((nodes * tokens, _LANES), jnp.int32),
                pltpu.VMEM((n, _LANES), jnp.int32),
                pltpu.SMEM((n,), jnp.int32),
                pltpu.SMEM((n,), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((n, dim + blocks), jnp.uint8),
        name="engram_lookup_rows",
        interpret=interpret,
    )(
        hashes,
        shards.astype(jnp.int32),
        shard.astype(jnp.int32).reshape(1),
        hashes,
        table,
        scales_t,
    )
    return jnp.swapaxes(out.reshape(nodes, heads, tokens, dim + blocks), 1, 2)
