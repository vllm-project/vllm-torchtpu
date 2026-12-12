# SPDX-License-Identifier: Apache-2.0
"""The Engram prep kernel equals engram_prep's XLA program bit for bit."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.engram_prep import (
    engram_prep_kernel,
    supported,
)
from vllm_torchtpu.kernels.engram_hash import engram_prep, hash_tables

VOCAB, COMPRESSED, BLOCK, DEAD, SENTINEL = 129280, 99092, 64, 1, 2**20 + 7
LAYERS, NGRAM, HEADS, DEPTH = 2, 4, 8, 3


@pytest.fixture(autouse=True)
def _tpu_only(device):
    if device.type != "tpu":
        pytest.skip("Pallas TPU kernel")


@pytest.fixture(scope="module")
def tables():
    rng = np.random.default_rng(0)
    token_map = rng.integers(0, COMPRESSED, VOCAB).astype(np.int32)
    multipliers = rng.integers(1, 2**60, (LAYERS, NGRAM))
    primes = rng.integers(1000, 2**23, (LAYERS, NGRAM - 1, HEADS))
    offsets = np.cumsum(rng.integers(1000, 10**5, (LAYERS, (NGRAM - 1) * HEADS)), 1)
    pad_id = int(token_map[2])
    limbs, primes, offsets = hash_tables(
        token_map, multipliers, primes, offsets, pad_id
    )
    return token_map, limbs, primes, offsets, pad_id


def _inputs(rng, requests, per_request, padding, num_reqs, width, size):
    count = requests * per_request + padding
    lengths = rng.integers(1, per_request + 1, requests)
    starts = np.concatenate(([0], np.cumsum(lengths)))
    qsl = np.concatenate((starts, [starts[-1]] * (num_reqs - requests)))
    positions = np.zeros(count, np.int64)
    for r in range(requests):
        first = rng.integers(0, 3) if r == 0 else rng.integers(0, (width - 2) * BLOCK)
        positions[starts[r] : starts[r + 1]] = first + np.arange(lengths[r])
    ids = rng.integers(0, VOCAB, count)
    ids[rng.random(count) < 0.1] = SENTINEL
    lookback = rng.integers(0, VOCAB, (num_reqs, DEPTH))
    lookback[rng.random(lookback.shape) < 0.2] = SENTINEL
    lookback[rng.random(lookback.shape) < 0.3] = -1
    cache = rng.integers(0, COMPRESSED, size)
    cache[rng.random(size) < 0.05] = DEAD
    arrays = (
        cache,
        ids,
        positions,
        qsl,
        lookback,
        rng.integers(0, size // BLOCK, num_reqs * width),
    )
    return [jnp.asarray(a, dtype=jnp.int32) for a in arrays]


@pytest.mark.parametrize(
    "requests,per_request,padding,num_reqs,width,size",
    [
        (2, 6, 4, 64, 64, 2048 * BLOCK),  # decode bucket 16
        (5, 6, 2, 64, 64, 2048 * BLOCK + 64),  # bucket 32, partial last tile
        (1, 1, 15, 8, 128, 512 * BLOCK),
        (4, 6, 0, 64, 64, 4 * BLOCK + 64),  # four blocks: colliding slots
        (2, 6, 4, 64, 16, 8 * BLOCK),
    ],
)
def test_kernel_matches_xla_program(
    tables, requests, per_request, padding, num_reqs, width, size
):
    token_map, limbs, primes, offsets, pad_id = tables
    rng = np.random.default_rng(requests * 1000 + size)
    cache, *inputs = _inputs(rng, requests, per_request, padding, num_reqs, width, size)
    statics = dict(
        num_reqs=num_reqs,
        lookback_depth=DEPTH,
        block_size=BLOCK,
        pad_id=pad_id,
        dead_id=DEAD,
        sentinel=SENTINEL,
    )
    tables = [jnp.asarray(t) for t in (token_map, limbs, primes, offsets)]
    ids, _, qsl, lookback, block_tables = inputs
    assert supported(
        *tables[:3], cache, ids, qsl, lookback, block_tables, num_reqs, DEPTH
    )
    want = engram_prep(*tables, cache, *inputs, **statics, tiles=True)
    got = engram_prep_kernel(*tables, jnp.array(cache), *inputs, **statics)
    for w, g in zip(want, got, strict=True):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))
