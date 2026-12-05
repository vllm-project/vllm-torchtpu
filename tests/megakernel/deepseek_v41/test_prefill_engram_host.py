# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill window's Engram hashes against the stock host hash
(``NgramHashState.hash_on_host``) on the same chunks, and the rank gather
and exchange layout (CPU)."""

import types

import numpy as np
import pytest
import torch

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_engram_host as peh
from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as pp
from vllm_torchtpu.megakernel.deepseek_v41.kernels import engram

pytestmark = pytest.mark.cpu_test

VOCAB, COMPRESSED, SENTINEL, PAD = 4096, 3000, 4000, 2


def _stock_hash(piece, ids, token_map, tables):
    from vllm_torchtpu.models.vllm.deepseek_v41.common.engram import NgramHashState

    state = types.SimpleNamespace(
        token_map=torch.tensor(token_map),
        multipliers=torch.tensor(tables.multipliers),
        primes=torch.tensor(np.asarray(tables.primes).reshape(2, 3, 8)),
        offsets=torch.tensor(tables.offsets),
        lookback_depth=3,
        pad_id=PAD,
    )
    chunk = ids[piece.start : piece.end]
    limit = peh.lookback_limit(piece)
    pos = piece.start - 1 - np.arange(3)
    lookback = np.where((pos >= 0) & (pos < limit), ids[np.maximum(pos, 0)], -1)
    out = NgramHashState.hash_on_host(
        state,
        torch.tensor(chunk),
        torch.arange(piece.start, piece.end),
        torch.tensor([0, chunk.size]),
        torch.tensor(chunk == SENTINEL),
        torch.tensor(lookback[None]),
        torch.tensor(lookback[None] == SENTINEL),
    )
    return np.asarray(out)


def test_window_hashes_equal_the_stock_host_hash():
    rng = np.random.default_rng(0)
    tables = engram.layout_tables((1, 14), 200, COMPRESSED)
    token_map = rng.integers(3, COMPRESSED, VOCAB).astype(np.int64)
    rows = {r: rng.integers(0, VOCAB, 9000) for r in range(5)}
    for r in rows.values():
        r[rng.random(r.size) < 0.02] = SENTINEL  # image tokens block their n-grams
    chunks = [
        pp.PromptChunk(0, 0, 300, 5000, 5000),  # the prompt's start: p - s < 0
        pp.PromptChunk(1, 1000, 1500, 2000, 2000),  # a middle chunk: lookback
        pp.PromptChunk(2, 3968, 4200, 4300, 4300, replay_start=3968),  # hit admission
        pp.PromptChunk(3, 4300, 4400, 4500, 4600, replay_start=3968),  # past the prompt
        pp.PromptChunk(4, 1, 3, 4, 4),
    ]
    (window,) = pp.step_windows(chunks)
    hashed = peh.window_hashes(
        window, rows, token_map, tables, pad_id=PAD, sentinel=SENTINEL
    )
    for piece, offset in zip(window.pieces, window.offsets):
        stock = _stock_hash(piece, rows[piece.request], token_map, tables)
        np.testing.assert_array_equal(hashed[offset : offset + piece.length], stock)
    assert (hashed[window.positions() < 0] == -1).all()
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        threaded = peh.window_hashes(
            window,
            rows,
            token_map,
            tables,
            pad_id=PAD,
            sentinel=SENTINEL,
            pool=pool,
            block=64,
        )
    np.testing.assert_array_equal(threaded, hashed)


def test_gather_and_pack_follow_the_exchange_layout():
    rng = np.random.default_rng(1)
    ranks, tile = 8, 16
    tables = engram.layout_tables((1, 14), 200, COMPRESSED)
    chunks = [pp.PromptChunk(0, 0, 400, 1000, 1000), pp.PromptChunk(1, 50, 80, 81, 81)]
    (window,) = pp.step_windows(chunks)
    token_map = rng.integers(3, COMPRESSED, VOCAB).astype(np.int64)
    rows = {r: rng.integers(0, VOCAB, 2000) for r in range(2)}
    hashed = peh.window_hashes(
        window, rows, token_map, tables, pad_id=PAD, sentinel=SENTINEL
    )
    shard = 5
    cols = engram.COLUMNS // ranks
    raw, scales = [], []
    for layer in range(2):
        n = tables.shard_rows(layer, shard, cols)
        raw.append(rng.integers(0, 256, (n, 256), np.uint8))
        scales.append(rng.integers(100, 140, (n, 8), np.uint8))
    got = peh.gather_rows(hashed, tables, shard, raw, scales, ranks)
    packed = peh.pack_rows(got, ranks, tile)
    stripe = window.size // ranks
    for t in np.nonzero(window.positions() >= 0)[0][::7]:
        for layer in range(2):
            for i in range(cols):
                row = hashed[t, layer, shard * cols + i] - tables.shard_start(
                    layer, shard, cols
                )
                words = engram._row_words(
                    raw[layer][row : row + 1], scales[layer][row : row + 1]
                )
                words = np.asarray(words).astype(np.uint32).view(np.int32)
                np.testing.assert_array_equal(got[layer, t, i], words[0])
                d, u, r = t // stripe, (t % stripe) // tile, t % tile
                at = (u * cols + i) * tile + r
                np.testing.assert_array_equal(packed[layer, d, at, :66], words[0])
    assert not got[:, window.positions() < 0].any()
    direct = peh.exchange_rows(hashed, tables, shard, raw, scales, ranks, tile)
    np.testing.assert_array_equal(direct, packed)
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_engram as pen

    natural = peh.exchange_rows(
        hashed, tables, shard, raw, scales, ranks, tile, natural=True
    )
    rows_per = packed.shape[2]
    np.testing.assert_array_equal(
        np.asarray(pen.repack_words(natural, ranks, rows_per)), packed
    )


def test_the_engines_repack_of_every_ranks_tight_rows():
    """The prefill op's Engram input: every rank's tight rows repacked on the
    device equal the host's packed exchange layout of every rank."""
    import jax
    from jax.sharding import Mesh

    from vllm_torchtpu.megakernel.deepseek_v41.prefill_engine import engram_repack

    rng = np.random.default_rng(2)
    ranks, window = 8, 1024
    tile = min(128, window // ranks)
    tables = engram.layout_tables((1, 14), 200, COMPRESSED)
    chunks = [pp.PromptChunk(0, 0, 900, 2000, 2000), pp.PromptChunk(1, 50, 80, 81, 81)]
    (win,) = pp.step_windows(chunks, (window,))
    token_map = rng.integers(3, COMPRESSED, VOCAB).astype(np.int64)
    rows = {r: rng.integers(0, VOCAB, 2100) for r in range(2)}
    hashed = peh.window_hashes(
        win, rows, token_map, tables, pad_id=PAD, sentinel=SENTINEL
    )
    cols = engram.COLUMNS // ranks
    tight, packed = [], []
    for shard in range(ranks):
        raw, scales = [], []
        for layer in range(2):
            n = tables.shard_rows(layer, shard, cols)
            raw.append(rng.integers(0, 256, (n, 256), np.uint8))
            scales.append(rng.integers(100, 140, (n, 8), np.uint8))
        args = (hashed, tables, shard, raw, scales, ranks, tile)
        tight.append(peh.exchange_rows(*args, natural=True))
        packed.append(peh.exchange_rows(*args))
        assert tight[-1].shape == peh.natural_shape(window, ranks)
    devices = np.asarray(jax.devices()[:ranks])
    if devices.size < ranks:
        import pytest

        pytest.skip(
            "needs 8 devices (XLA_FLAGS=--xla_force_host_platform_device_count=8)"
        )
    mesh = Mesh(devices, ("x",))
    got = engram_repack(mesh, "x", window)(np.concatenate(tight, axis=1))
    np.testing.assert_array_equal(np.asarray(got), np.concatenate(packed, axis=1))


def test_tight_rows_written_into_a_reused_buffer_equal_fresh_ones():
    """The engine's per-window-size buffer: two windows in a row through one
    buffer give each window's fresh rows (no row of the first survives)."""
    rng = np.random.default_rng(2)
    ranks, tile = 8, 16
    tables = engram.layout_tables((1, 14), 200, COMPRESSED)
    token_map = rng.integers(3, COMPRESSED, VOCAB).astype(np.int64)
    shard, cols = 3, engram.COLUMNS // ranks
    raw, scales = [], []
    for layer in range(2):
        n = tables.shard_rows(layer, shard, cols)
        raw.append(rng.integers(0, 256, (n, 256), np.uint8))
        scales.append(rng.integers(100, 140, (n, 8), np.uint8))
    buffer = None
    for chunks in (
        [pp.PromptChunk(0, 0, 900, 1000, 1000)],
        [pp.PromptChunk(0, 50, 80, 81, 81), pp.PromptChunk(1, 10, 300, 900, 900)],
    ):
        (window,) = pp.step_windows(chunks, (1024,))
        rows = {r: rng.integers(0, VOCAB, 2000) for r in range(2)}
        hashed = peh.window_hashes(
            window, rows, token_map, tables, pad_id=PAD, sentinel=SENTINEL
        )
        args = (hashed, tables, shard, raw, scales, ranks, tile)
        fresh = peh.exchange_rows(*args, natural=True)
        if buffer is None:
            buffer = np.zeros(peh.natural_shape(window.size, ranks), np.int32)
        got = peh.exchange_rows(*args, natural=True, out=buffer)
        assert got is buffer
        np.testing.assert_array_equal(got, fresh)
