# SPDX-License-Identifier: Apache-2.0
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41 import engram_lookup_rows

ROWS, DIM, BLOCKS, N_COLS, HEADS, NODE = 4096, 256, 8, 24, 3, 8
VOCAB_START = 100_007
VOCAB_END = VOCAB_START + ROWS - 5  # the shard's last rows are table padding


def _hashes(tokens: int, real_pct: int, seed: int) -> np.ndarray:
    """A node's hashes: real tokens' ids in the shard (some dead), padding
    tokens' mostly not."""
    rng = np.random.default_rng(seed)
    hashes = rng.integers(-1, 2 * VOCAB_END, (tokens, N_COLS)).astype(np.int32)
    real = rng.random(tokens) < real_pct / 100
    hashes[real] = VOCAB_START + rng.integers(
        0, VOCAB_END - VOCAB_START, (int(real.sum()), N_COLS)
    )
    hashes[real & (rng.random(tokens) < 0.2), 0] = -1  # dead n-grams
    if real.any():
        # The shard's first and last rows: quad and tile edges of the table.
        first, last = np.nonzero(real)[0][[0, -1]]
        hashes[first] = VOCAB_END - 1
        hashes[last] = VOCAB_START
    return hashes


def _reference(table, scales, hashes, head_start):
    dim = table.shape[1]
    out = np.zeros((*hashes.shape[:2], HEADS, dim + BLOCKS), np.uint8)
    out[..., dim:] = engram_lookup_rows.INVALID_SCALE
    for (node, t), token in np.ndenumerate(hashes[..., 0]):
        for h in range(HEADS):
            head = head_start + h
            ids = hashes[node, t, min(head, N_COLS - 1)]
            if head < N_COLS and VOCAB_START <= ids < VOCAB_END:
                out[node, t, h, :dim] = table[ids - VOCAB_START]
                out[node, t, h, dim:] = scales[ids - VOCAB_START]
    return out


def _check(tokens, real_pct, head_start, dim=DIM):
    rng = np.random.default_rng(tokens)
    table = rng.integers(0, 256, (ROWS, dim), dtype=np.uint8)
    scales = rng.integers(0, 256, (ROWS, BLOCKS), dtype=np.uint8)
    hashes = _hashes(NODE * tokens, real_pct, tokens + real_pct + head_start)
    hashes = hashes.reshape(NODE, tokens, N_COLS)
    # This shard is the second of two.
    shards = np.array([[0, head_start], [0, VOCAB_START], [0, VOCAB_END]], np.int32)
    interpret = jax.default_backend() != "tpu" and pltpu.InterpretParams()
    lookup = functools.partial(
        engram_lookup_rows.lookup_rows, heads=HEADS, interpret=interpret
    )
    out = jax.jit(lookup)(
        jnp.asarray(table),
        jnp.asarray(scales.T),
        jnp.asarray(hashes),
        shards,
        np.array([1], np.int32),
    )
    np.testing.assert_array_equal(
        np.asarray(out), _reference(table, scales, hashes, head_start)
    )


@pytest.mark.parametrize("tokens", [16, 32])
@pytest.mark.parametrize("real_pct", [0, 10, 50, 100])
# A middle shard, and the last one, whose third head is past the table.
@pytest.mark.parametrize("head_start", [3, 22])
def test_lookup_rows_match_the_tables(tokens, real_pct, head_start):
    _check(tokens, real_pct, head_start)


# Table rows of other widths: their copies move other byte counts than the
# scale tiles' (the batched copy waits must count each kind apart).
@pytest.mark.parametrize("dim", [128, 512])
def test_lookup_rows_of_other_widths(dim):
    _check(16, 100, 3, dim=dim)


def _row_bytes(rows, width):
    """A table row's bytes as a function of its id (numpy or jax), so a
    table past 4 GiB can be built on the device and checked on the host."""
    xp = jnp if isinstance(rows, jax.Array) else np
    r = rows.astype(xp.uint32)[:, None]
    j = xp.arange(width, dtype=xp.uint32)[None, :]
    h = (r * xp.uint32(2654435761)) ^ (r >> 13)
    return ((h >> ((j & 3) * 8)) ^ (j * 37) ^ (r >> 20)).astype(xp.uint8)


def test_lookup_rows_past_4_gib():
    # Checked here, not in a skipif: test collection must not start a backend.
    if jax.default_backend() != "tpu":
        pytest.skip("a 12.9 GB table on the TPU's HBM")
    # A u8 ref's DMA offset wraps past 2**32 elements: rows from 2**24 on (at
    # 256 bytes) read other rows unless the table is read through a u32 view.
    # Served head shards are ~48 M rows: past 2**31 words of that view too.
    # Padded as upload_table pads: the table to words (it keeps 8-row tiles,
    # as served), the scales to 128-row tiles.
    rows = 3 * 2**24 + 2**14 + 8
    scale_rows = -(-rows // 128) * 128
    table = jax.jit(lambda: _row_bytes(jnp.arange(rows), DIM))()
    scales_t = jax.jit(lambda: _row_bytes(jnp.arange(scale_rows), BLOCKS).T)()
    tokens = 16
    ids = np.array([0, 2**24 - 1, 2**24, 2**25 - 1, 2**25, 3 * 2**24, rows - 1])
    rest = np.random.default_rng(0).integers(0, rows, NODE * tokens * HEADS - len(ids))
    ids = np.concatenate([ids, rest])
    hashes = np.full((NODE * tokens, N_COLS), -1, np.int32)
    hashes[:, 3 : 3 + HEADS] = VOCAB_START + ids.reshape(-1, HEADS)
    shards = np.array([[0, 3], [0, VOCAB_START], [0, VOCAB_START + rows]], np.int32)
    out = jax.jit(functools.partial(engram_lookup_rows.lookup_rows, heads=HEADS))(
        table,
        scales_t,
        jnp.asarray(hashes.reshape(NODE, tokens, N_COLS)),
        shards,
        np.array([1], np.int32),
    )
    out = np.asarray(out).reshape(-1, DIM + BLOCKS)  # node, token, head order
    np.testing.assert_array_equal(out[:, :DIM], _row_bytes(ids, DIM))
    np.testing.assert_array_equal(out[:, DIM:], _row_bytes(ids, BLOCKS))


def test_supports():
    assert engram_lookup_rows.supports(ROWS, ROWS, DIM, BLOCKS, N_COLS, 384)
    # The table in whole 32-bit words (4 rows), its scales in 128-row tiles.
    assert engram_lookup_rows.supports(ROWS + 4, ROWS + 128, DIM, BLOCKS, N_COLS, 384)
    assert not engram_lookup_rows.supports(ROWS - 1, ROWS, DIM, BLOCKS, N_COLS, 384)
    assert not engram_lookup_rows.supports(ROWS, ROWS + 4, DIM, BLOCKS, N_COLS, 384)
    assert not engram_lookup_rows.supports(ROWS, ROWS, DIM, 4, N_COLS, 384)
    assert not engram_lookup_rows.supports(ROWS, ROWS, DIM, BLOCKS, 200, 384)
    assert not engram_lookup_rows.supports(ROWS, ROWS, DIM, BLOCKS, N_COLS, 100)
    # Past 2**32 words of the table's u32 view.
    assert engram_lookup_rows.supports(2**26, 2**26, DIM, BLOCKS, N_COLS, 384)
    big = 2**26 + ROWS
    assert not engram_lookup_rows.supports(big, big, DIM, BLOCKS, N_COLS, 384)
