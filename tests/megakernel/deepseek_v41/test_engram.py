# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interpret-mode checks of the Engram phase on 8 ranks: hashes against the
stock ``engram_hash``, gathered rows against the stock FP8 x E8M0 dequant."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.engram_hash import engram_hash, hash_tables
from vllm_torchtpu.megakernel.deepseek_v41.kernels import engram

from .helpers import interpret_params, rank_mesh

pytestmark = pytest.mark.cpu_test

SENTINEL = 129264
VOCAB = 129280
BLOCK = 64


def _dequant(raw, scale):
    values = np.asarray(jnp.asarray(raw).view(jnp.float8_e4m3fn).astype(jnp.float32))
    power = (scale.astype(np.uint32) << 23).view(np.float32)
    power = np.repeat(power, 32, -1)
    with np.errstate(invalid="ignore"):
        out = np.where(np.repeat(scale == 255, 32, -1), 0.0, values * power)
    return np.asarray(jnp.asarray(out, jnp.bfloat16).astype(jnp.float32))


@pytest.mark.parametrize("verify", [False, True])
def test_hash_and_rows_match_stock(verify):
    mesh = rank_mesh()
    rng = np.random.default_rng(0)
    tables = engram.layout_tables((1, 14), 600, 99092)
    token_map = engram.pack_token_map(rng.integers(0, 99092, VOCAB)).reshape(-1)
    pad_id = int(token_map[2])
    per = 6 if verify else 1
    requests = 2 if verify else 5
    rows = requests * per
    starts = np.array([1, 30, 0, 7, 2][:requests], np.int32)
    ids = rng.integers(0, VOCAB, rows).astype(np.int32)
    ids[3] = SENTINEL
    positions = np.concatenate(
        [starts[r] + np.arange(per) for r in range(requests)]
    ).astype(np.int32)
    req = np.repeat(np.arange(requests), per).astype(np.int32)
    lookback = rng.integers(0, VOCAB, (requests, 3)).astype(np.int32)
    lookback[0, 1] = -1
    lookback[1, 0] = SENTINEL
    block_table = (np.arange(requests * 2).reshape(requests, 2) * 3 + 1).astype(
        np.int32
    )
    cache = rng.integers(0, 99092, int(block_table.max() + 1) * BLOCK).astype(np.int32)

    limbs, primes, offsets = hash_tables(
        token_map,
        tables.multipliers,
        tables.primes.reshape(2, 3, 8),
        tables.offsets,
        pad_id,
    )
    qsl = np.arange(0, rows + 1, per, dtype=np.int32)
    want = np.asarray(
        engram_hash(
            jnp.asarray(token_map),
            jnp.asarray(limbs),
            jnp.asarray(primes),
            jnp.asarray(offsets),
            jnp.asarray(ids),
            jnp.asarray(positions),
            jnp.asarray(qsl),
            jnp.asarray(ids == SENTINEL),
            jnp.asarray(lookback),
            jnp.asarray(lookback == SENTINEL),
            jnp.asarray(cache),
            jnp.asarray(block_table),
            lookback_depth=3,
            block_size=BLOCK,
            pad_id=pad_id,
            dead_id=-1,
            use_cache=True,
            sentinel=SENTINEL,
        )
    )
    prior = engram.resolve_prior(
        jnp.asarray(token_map),
        lookback,
        starts,
        jnp.asarray(cache),
        jnp.asarray(block_table),
        BLOCK,
    )

    spec = engram.EngramSpec(rows=rows, requests=requests, pad_id=pad_id)
    cols = spec.cols
    n_rows = int(tables.primes[0].sum())
    raw = rng.integers(0, 256, (n_rows, 256), dtype=np.uint8)
    raw[(raw & 0x7F) == 0x7F] -= 1
    scale = rng.integers(110, 140, (n_rows, 8), dtype=np.uint8)
    scale[rng.uniform(size=scale.shape) < 0.05] = 255
    shards = []
    for r in range(8):
        start, count = tables.shard_start(0, r, cols), tables.shard_rows(0, r, cols)
        shards.append(
            engram.pack_table_shard(
                raw[start : start + count], scale[start : start + count]
            )
        )
    lines = max(s.shape[0] for s in shards)
    table = np.stack([np.pad(s, ((0, lines - s.shape[0]), (0, 0))) for s in shards])
    table = jax.device_put(jnp.asarray(table), NamedSharding(mesh, P("x")))
    wspec = spec.wkv
    tp = spec.padded_rows

    def pad(a):
        return jnp.asarray(np.pad(np.asarray(a), (0, tp - len(a))))

    call = engram.engram_call(mesh, spec, stages="rows", interpret=interpret_params())
    _, emb, local = call(
        jnp.array([1], jnp.int32),
        pad(ids),
        pad(positions),
        pad(req),
        jnp.asarray(starts),
        jnp.asarray(np.asarray(prior).reshape(-1)),
        pad(np.ones(rows, np.int32)),
        jnp.asarray(tables.rank_constants(8)),
        jnp.asarray(engram.pack_token_map(token_map)),
        table,
        jnp.zeros(wspec.weight_shape(1), jnp.float8_e4m3fn),
        jnp.zeros(wspec.scale_shape(1), jnp.float32),
        jnp.zeros((8, 5120), jnp.float32),
        jnp.zeros((tp, 20480), jnp.bfloat16),
    )
    local = np.asarray(local)
    got = np.zeros_like(want)
    for r in range(8):
        for layer in range(2):
            for i in range(cols):
                got[:, layer, r * cols + i] = local[
                    r, layer * cols + i, :rows
                ] + tables.shard_start(layer, r, cols)
    np.testing.assert_array_equal(got, want)
    rows_want = _dequant(raw[want[:, 0]], scale[want[:, 0]]).reshape(rows, -1)
    emb = np.asarray(jnp.asarray(emb, jnp.float32))
    for r in (0, 7):
        np.testing.assert_array_equal(emb[r, :rows], rows_want)
        np.testing.assert_array_equal(emb[r, rows:], 0)


def test_pack_table_shard_roundtrip():
    rng = np.random.default_rng(1)
    raw = rng.integers(0, 256, (37, 256), dtype=np.uint8)
    scale = rng.integers(0, 256, (37, 8), dtype=np.uint8)
    packed = engram.pack_table_shard(raw, scale).view(np.uint32).reshape(-1)
    for row in (0, 1, 17, 36):
        words = packed[row * 66 : row * 66 + 66]
        for k in range(4):
            np.testing.assert_array_equal(
                (words[:64] >> (8 * k)) & 0xFF, raw[row, k * 64 : (k + 1) * 64]
            )
        for k in range(8):
            assert (words[64 + k // 4] >> (8 * (k % 4))) & 0xFF == scale[row, k]


def test_host_tiles_hold_15_packed_rows_each():
    rng = np.random.default_rng(2)
    raw = rng.integers(0, 256, (47, 256), dtype=np.uint8)
    scale = rng.integers(0, 256, (47, 8), dtype=np.uint8)
    rows = engram.pack_table_shard(raw, scale).view(np.uint32).reshape(-1)
    tiles = engram.pack_host_tiles(raw, scale).view(np.uint32)
    assert tiles.shape == (4, 1024)
    for row in (0, 14, 15, 29, 46):
        tile, slot = divmod(row, 15)
        np.testing.assert_array_equal(
            tiles[tile, slot * 66 : slot * 66 + 66], rows[row * 66 : row * 66 + 66]
        )
    np.testing.assert_array_equal(tiles[3, 2 * 66 :], 0)  # the last tile's padding


def test_host_table_geometry_is_uniform_over_ranks():
    tables = engram.layout_tables((1, 14), 3000, 99092)
    host = engram.HostTableSpec.of(tables, 8)
    cols = 3
    for layer in range(2):
        assert host.layer_rows[layer] == max(
            tables.shard_rows(layer, r, cols) for r in range(8)
        )
    assert host.bases == (0, host.layer_tiles[0])
    assert host.tiles % 8 == 0 and host.tiles >= sum(host.layer_tiles)
    assert host.shape == (host.tiles, 1024)


def test_rank_constants_follow_the_shard_of_each_rank():
    tables = engram.layout_tables((1, 14), 3000, 99092)
    shards = (0, 1, 6, 7, 2, 3, 4, 5)
    by_shard = tables.rank_constants(8)
    np.testing.assert_array_equal(
        tables.rank_constants(8, shards), by_shard[list(shards)]
    )
    spec = engram.EngramSpec(rows=8, requests=8, shard_of_rank=shards)
    assert spec.rank_of_shard == (0, 1, 4, 5, 6, 7, 2, 3)
    with pytest.raises(ValueError, match="permutation"):
        engram.EngramSpec(rows=8, requests=8, shard_of_rank=(0,) * 8)


def test_chunked_kv_matches_whole():
    """kv in parts (the value, then each copy's key) gives the whole-kv
    injection's residual bit for bit."""
    import dataclasses

    mesh = rank_mesh()
    rng = np.random.default_rng(3)
    tables = engram.layout_tables((1, 14), 600, 99092)
    token_map = engram.pack_token_map(rng.integers(0, 99092, VOCAB)).reshape(-1)
    pad_id = int(token_map[2])
    requests, rows = 3, 3
    starts = np.array([4, 9, 0], np.int32)
    ids = rng.integers(0, VOCAB, rows).astype(np.int32)
    positions = starts.copy()
    req = np.arange(requests).astype(np.int32)
    lookback = rng.integers(0, VOCAB, (requests, 3)).astype(np.int32)
    block_table = (np.arange(requests * 2).reshape(requests, 2) * 3 + 1).astype(
        np.int32
    )
    cache = rng.integers(0, 99092, int(block_table.max() + 1) * BLOCK).astype(np.int32)
    prior = engram.resolve_prior(
        jnp.asarray(token_map),
        lookback,
        starts,
        jnp.asarray(cache),
        jnp.asarray(block_table),
        BLOCK,
    )
    base = engram.EngramSpec(rows=rows, requests=requests, pad_id=pad_id)
    cols = base.cols
    n_rows = int(tables.primes[0].sum())
    raw = rng.integers(0, 256, (n_rows, 256), dtype=np.uint8)
    raw[(raw & 0x7F) == 0x7F] -= 1
    scale = rng.integers(110, 140, (n_rows, 8), dtype=np.uint8)
    shards = []
    for r in range(8):
        start, count = tables.shard_start(0, r, cols), tables.shard_rows(0, r, cols)
        shards.append(
            engram.pack_table_shard(
                raw[start : start + count], scale[start : start + count]
            )
        )
    lines = max(s.shape[0] for s in shards)
    table = np.stack([np.pad(s, ((0, lines - s.shape[0]), (0, 0))) for s in shards])
    table = jax.device_put(jnp.asarray(table), NamedSharding(mesh, P("x")))
    wspec = base.wkv
    tp = base.padded_rows
    weight = jnp.asarray(
        rng.standard_normal(wspec.weight_shape(1)) * 0.05, jnp.float8_e4m3fn
    )
    scales = jnp.asarray(
        rng.uniform(0.5, 1.5, wspec.scale_shape(1)) * 0.02, jnp.float32
    )
    qk = jnp.asarray(rng.uniform(0.5, 1.5, (8, 5120)), jnp.float32)
    residual = jnp.asarray(rng.standard_normal((tp, 20480)), jnp.bfloat16)

    def pad(a):
        return jnp.asarray(np.pad(np.asarray(a), (0, tp - len(a))))

    outs = []
    chunked = dataclasses.replace(base, kv_chunked=True)
    for spec in (base, chunked, dataclasses.replace(chunked, copy_parallel=True)):
        call = engram.engram_call(
            mesh, spec, stages="all", interpret=interpret_params()
        )
        res, _, _ = call(
            jnp.array([2], jnp.int32),
            pad(ids),
            pad(positions),
            pad(req),
            jnp.asarray(starts),
            jnp.asarray(np.asarray(prior).reshape(-1)),
            pad(np.ones(rows, np.int32)),
            jnp.asarray(tables.rank_constants(8)),
            jnp.asarray(engram.pack_token_map(token_map)),
            table,
            weight,
            scales,
            qk,
            residual,
        )
        outs.append(np.asarray(jnp.asarray(res, jnp.float32)))
    np.testing.assert_array_equal(outs[1], outs[0])
    np.testing.assert_array_equal(outs[2], outs[0])
    assert not np.array_equal(
        outs[0][0], np.asarray(jnp.asarray(residual, jnp.float32))
    )
