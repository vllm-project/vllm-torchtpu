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
"""The fused Engram hash equals an int64 PyTorch reference bit for bit."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.models.deepseek_v41.common import engram as upstream

from vllm_torchtpu.models.deepseek_v41.kernels.engram_hash import (
    engram_hash,
    engram_prep,
    hash_tables,
)

VOCAB, COMPRESSED, BLOCK = 129280, 99092, 64


@pytest.fixture(scope="module")
def tables():
    config = SimpleNamespace(
        engram_layer_ids=[1, 14],
        engram_num_embeddings=[384006168, 384016682],
        engram_max_ngram_size=4,
        engram_vocab_size=16000000,
        engram_n_heads=8,
        engram_head_dim=256,
        engram_compressed_vocab_size=COMPRESSED,
        engram_pad_token_id=2,
    )
    layout = upstream.EngramLayout(config)
    rng = np.random.default_rng(0)
    token_map = torch.tensor(rng.integers(0, COMPRESSED, VOCAB), dtype=torch.int32)
    multipliers = upstream.compute_hash_multipliers(
        layout.layer_ids, layout.max_ngram_size, COMPRESSED
    )
    primes = torch.tensor(layout.primes)
    return token_map, multipliers, primes, layout.offsets, int(token_map[2])


def _inputs(rng, requests, per_request, padding, use_cache):
    count = requests * per_request + padding
    lengths = rng.integers(0, per_request + 1, requests)
    lengths[: requests // 2] = per_request
    starts = np.concatenate(([0], np.cumsum(lengths)))
    positions = np.zeros(count, np.int32)
    for r in range(requests):
        first = rng.integers(0, 100000)
        positions[starts[r] : starts[r + 1]] = first + np.arange(lengths[r])
    positions[: min(3, count)] = np.arange(min(3, count))  # a request near position 0
    lookback = rng.integers(0, VOCAB, (requests, 3)).astype(np.int32)
    lookback[rng.random(lookback.shape) < 0.2] = -1
    cache = rng.integers(0, COMPRESSED, 4096 * BLOCK).astype(np.int32)
    cache[rng.random(cache.shape) < 0.05] = upstream.DEAD_ID
    return dict(
        input_ids=rng.integers(0, VOCAB, count).astype(np.int32),
        positions=positions,
        query_start_loc=np.concatenate((starts, [starts[-1]] * 0)).astype(np.int32),
        dead_mask=rng.random(count) < 0.05,
        lookback_token_ids=lookback,
        lookback_dead_mask=rng.random(lookback.shape) < 0.05,
        cache=cache,
        block_table=rng.integers(0, 4096, (requests, 1600)).astype(np.int32),
        use_cache=use_cache,
    )


def _hash(tables, data, fallback, lookback_depth=3):
    """Rolling n-gram hashes of every row, in int64, one gather per term.

    A row's n-gram reads its own chunk first, then its request's lookback
    window, then ``fallback`` for history neither holds; a dead or missing
    token pads the rest of the n-gram.
    """
    token_map, multipliers, primes, offsets, pad_id = tables
    input_ids = torch.from_numpy(data["input_ids"])
    positions = torch.from_numpy(data["positions"])
    query_start_loc = torch.from_numpy(data["query_start_loc"])
    lookback_token_ids = torch.from_numpy(data["lookback_token_ids"])
    count = input_ids.numel()
    ngram = multipliers.shape[1]
    rows = torch.arange(count)
    reqs = torch.bucketize(rows, query_start_loc[1:], right=True).clamp(
        max=lookback_token_ids.shape[0] - 1
    )
    starts = query_start_loc[reqs].long().clamp(max=count - 1)
    chunk_positions = positions[starts]
    shifts = torch.arange(ngram)
    past = positions[:, None] - shifts
    in_chunk = past >= chunk_positions[:, None]
    indices = (rows[:, None] - shifts).clamp(min=0)
    mapped_batch = token_map[input_ids.long()].masked_fill(
        torch.from_numpy(data["dead_mask"]), upstream.DEAD_ID
    )
    batch = mapped_batch[indices]
    cols = chunk_positions[:, None] - 1 - past
    in_window = ~in_chunk & (cols >= 0) & (cols < lookback_depth)
    cols = cols.clamp(min=0, max=lookback_depth - 1).long()
    reqs_col = reqs[:, None]
    known = in_window & (lookback_token_ids[reqs_col, cols] >= 0)
    mapped_lookback = token_map[lookback_token_ids.clamp(min=0).long()].masked_fill(
        torch.from_numpy(data["lookback_dead_mask"]), upstream.DEAD_ID
    )
    window = mapped_lookback[reqs_col, cols]
    missing = fallback(past, reqs_col, window)
    source = torch.where(in_chunk, batch, torch.where(known, window, missing)).long()
    blocked = ((past < 0) | (source == upstream.DEAD_ID)).cumsum(dim=1) > 0
    source = source.masked_fill(blocked, pad_id)
    terms = source[:, None, :] * multipliers[None, :, :]
    rolling = terms[:, :, 0]
    rolling_steps = []
    for shift in range(1, ngram):
        rolling = rolling ^ terms[:, :, shift]
        rolling_steps.append(rolling)
    rolled = torch.stack(rolling_steps, dim=2)
    hashed = (rolled[:, :, :, None] % primes[None, :, :, :]).flatten(2)
    return (hashed + offsets[None, :, :]).to(torch.int32)


def _reference(tables, data):
    pad_id = tables[-1]
    cache = torch.from_numpy(data["cache"])
    block_table = torch.from_numpy(data["block_table"])

    def fallback(past, reqs, window):
        if not data["use_cache"]:
            return torch.full_like(window, pad_id)
        logical = past.clamp(min=0, max=block_table.shape[1] * BLOCK - 1).long()
        blocks = block_table[reqs, logical // BLOCK].long()
        slots = (blocks * BLOCK + logical % BLOCK).clamp(min=0, max=cache.numel() - 1)
        return cache[slots]

    return _hash(tables, data, fallback).numpy()


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize(
    "requests,per_request,padding", [(48, 6, 0), (5, 6, 3), (1, 1, 0), (7, 3, 11)]
)
def test_fused_hash_matches_reference(
    tables, use_cache, requests, per_request, padding
):
    rng = np.random.default_rng(requests * 100 + per_request + padding)
    data = _inputs(rng, requests, per_request, padding, use_cache)
    token_map, multipliers, primes, offsets, pad_id = tables
    limbs, primes32, offsets32 = hash_tables(
        token_map.numpy(), multipliers.numpy(), primes.numpy(), offsets.numpy(), pad_id
    )
    fused = engram_hash(
        jnp.asarray(token_map.numpy()),
        jnp.asarray(limbs),
        jnp.asarray(primes32),
        jnp.asarray(offsets32),
        jnp.asarray(data["input_ids"]),
        jnp.asarray(data["positions"]),
        jnp.asarray(data["query_start_loc"]),
        jnp.asarray(data["dead_mask"]),
        jnp.asarray(data["lookback_token_ids"]),
        jnp.asarray(data["lookback_dead_mask"]),
        jnp.asarray(data["cache"]),
        jnp.asarray(data["block_table"]),
        lookback_depth=3,
        block_size=BLOCK,
        pad_id=pad_id,
        dead_id=upstream.DEAD_ID,
        use_cache=use_cache,
    )
    np.testing.assert_array_equal(np.asarray(fused), _reference(tables, data))


@pytest.mark.parametrize("use_cache", [False, True])
def test_fused_hash_sentinel_masks(tables, use_cache):
    # With `sentinel` the kernel derives both dead masks from the ids and
    # ignores the mask operands.
    rng = np.random.default_rng(5)
    data = _with_sentinels(rng, _inputs(rng, 48, 6, 0, use_cache))
    token_map, multipliers, primes, offsets, pad_id = tables
    limbs, primes32, offsets32 = hash_tables(
        token_map.numpy(), multipliers.numpy(), primes.numpy(), offsets.numpy(), pad_id
    )
    from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

    def run(dead, lookback_dead, sentinel):
        return np.asarray(
            engram_hash(
                jnp.asarray(token_map.numpy()),
                jnp.asarray(limbs),
                jnp.asarray(primes32),
                jnp.asarray(offsets32),
                jnp.asarray(data["input_ids"]),
                jnp.asarray(data["positions"]),
                jnp.asarray(data["query_start_loc"]),
                jnp.asarray(dead),
                jnp.asarray(data["lookback_token_ids"]),
                jnp.asarray(lookback_dead),
                jnp.asarray(data["cache"]),
                jnp.asarray(data["block_table"]),
                lookback_depth=3,
                block_size=BLOCK,
                pad_id=pad_id,
                dead_id=upstream.DEAD_ID,
                use_cache=use_cache,
                sentinel=sentinel,
            )
        )

    given = run(data["dead_mask"], data["lookback_dead_mask"], None)
    derived = run(data["input_ids"], data["lookback_token_ids"], IMAGE_SENTINEL_BASE_ID)
    np.testing.assert_array_equal(derived, given)
    np.testing.assert_array_equal(derived, _reference(tables, data))


def test_hash_tables_reject_out_of_range(tables):
    token_map, multipliers, primes, offsets, pad_id = tables
    with pytest.raises(ValueError):
        hash_tables(
            token_map.numpy(),
            multipliers.numpy(),
            primes.numpy() * 2,
            offsets.numpy(),
            pad_id,
        )


def _with_sentinels(rng, data):
    """Place image sentinels among the ids; the dead masks are exactly those."""
    from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

    ids, lookback = data["input_ids"].copy(), data["lookback_token_ids"].copy()
    ids[rng.random(ids.shape) < 0.1] = IMAGE_SENTINEL_BASE_ID
    lookback[rng.random(lookback.shape) < 0.1] = IMAGE_SENTINEL_BASE_ID
    return dict(
        data,
        input_ids=ids,
        lookback_token_ids=lookback,
        dead_mask=ids == IMAGE_SENTINEL_BASE_ID,
        lookback_dead_mask=lookback == IMAGE_SENTINEL_BASE_ID,
    )


@pytest.mark.tpu_test
def test_engram_prep_writes_slots_then_hashes(tables):
    if jax.default_backend() != "tpu":
        pytest.skip("The slot write is a Pallas TPU kernel")
    from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

    rng = np.random.default_rng(13)
    requests = 48
    data = _with_sentinels(rng, _inputs(rng, requests, 6, 5, True))
    token_map, multipliers, primes, offsets, pad_id = tables
    limbs, primes32, offsets32 = hash_tables(
        token_map.numpy(), multipliers.numpy(), primes.numpy(), offsets.numpy(), pad_id
    )
    cache, hashes, keep = engram_prep(
        jnp.asarray(token_map.numpy()),
        jnp.asarray(limbs),
        jnp.asarray(primes32),
        jnp.asarray(offsets32),
        jnp.asarray(data["cache"]),
        jnp.asarray(data["input_ids"]),
        jnp.asarray(data["positions"]),
        jnp.asarray(data["query_start_loc"]),
        jnp.asarray(data["lookback_token_ids"]),
        jnp.asarray(data["block_table"]),
        num_reqs=requests,
        lookback_depth=3,
        block_size=BLOCK,
        pad_id=pad_id,
        dead_id=upstream.DEAD_ID,
        sentinel=IMAGE_SENTINEL_BASE_ID,
    )
    ids, positions = data["input_ids"], data["positions"]
    starts, table = data["query_start_loc"], data["block_table"]
    rows = np.arange(ids.size)
    reqs = np.minimum((starts[None, 1:] <= rows[:, None]).sum(1), requests - 1)
    columns = np.minimum(positions // BLOCK, table.shape[1] - 1)
    slots = table[reqs, columns] * BLOCK + positions % BLOCK
    live = rows < starts[-1]
    dead = ids == IMAGE_SENTINEL_BASE_ID
    mapped = np.where(
        dead, upstream.DEAD_ID, token_map.numpy()[np.clip(ids, 0, VOCAB - 1)]
    )
    expected = data["cache"].copy()
    expected[slots[live]] = mapped[live]
    np.testing.assert_array_equal(np.asarray(cache), expected)
    np.testing.assert_array_equal(np.asarray(keep), ~dead)
    want = _reference(tables, dict(data, cache=expected))
    np.testing.assert_array_equal(np.asarray(hashes), want)
