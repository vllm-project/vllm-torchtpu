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
"""CPU tests for the kpool tail ring and pool completion across steps.

Every step runs :func:`kpool.kpool_update` on a flattened batch and is checked
against a sequential per-token torch reference of the tail-ring kernel, and
every pool whose four tokens are accepted is checked against the pool compressed
directly from the accepted token history.
"""

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from glm53_dsa_reference import RefTailState, ref_pool_compress

from vllm_torchtpu.kernels.glm53_dsa import kpool

D = kpool.INDEX_HEAD_DIM
K = kpool.INDEX_KPOOL
NUM_SLOTS = 4


def _bf16_bits(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.float().numpy().view(np.uint32)
    return np.asarray(jnp.asarray(x).astype(jnp.float32)).view(np.uint32)


def _rand_tokens(rng, n):
    k = torch.from_numpy(rng.standard_normal((n, D)).astype(np.float32))
    g = torch.from_numpy(rng.standard_normal((n, D)).astype(np.float32) * 2)
    return k.to(torch.bfloat16), g.to(torch.bfloat16)


class Harness:
    """Drives the JAX kpool update and the sequential reference side by side."""

    def __init__(self, ring_size: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.ape = torch.from_numpy(rng.standard_normal((K, D)).astype(np.float32))
        self.ring = jnp.zeros((NUM_SLOTS, 2, ring_size, D), jnp.bfloat16)
        self.ref = RefTailState(NUM_SLOTS, ring_size, self.ape)
        # Last record written per (slot, pool) by the JAX path.
        self.records: dict[tuple[int, int], np.ndarray] = {}

    def step(self, rows, pad: int = 0):
        """rows: list of (slot, pos, k[128] bf16, gate[128] bf16), batch order."""
        slots = [r[0] for r in rows] + [-1] * pad
        positions = [r[1] for r in rows] + [-1] * pad
        ks = torch.stack(
            [r[2] for r in rows] + [torch.zeros(D, dtype=torch.bfloat16)] * pad
        )
        gs = torch.stack(
            [r[3] for r in rows] + [torch.zeros(D, dtype=torch.bfloat16)] * pad
        )
        update = kpool.kpool_update(
            jnp.asarray(ks.float().numpy()).astype(jnp.bfloat16),
            jnp.asarray(gs.float().numpy()).astype(jnp.bfloat16),
            jnp.asarray(self.ape.numpy()),
            jnp.asarray(positions, jnp.int32),
            jnp.asarray(slots, jnp.int32),
            self.ring,
        )
        self.ring = update.ring
        complete = np.asarray(update.complete)
        pooled = _bf16_bits(update.pooled)
        for i, (slot, pos, k, g) in enumerate(rows):
            self.ref.step(slot, pos, k, g)
            assert complete[i] == (pos % K == K - 1)
            if complete[i]:
                key = (slot, pos // K)
                np.testing.assert_array_equal(
                    pooled[i], _bf16_bits(self.ref.records[key])
                )
                self.records[key] = pooled[i]
        assert not complete[len(rows) :].any()
        np.testing.assert_array_equal(_bf16_bits(self.ring), _bf16_bits(self.ref.ring))

    def check_history(self, slot, hist_k, hist_g, upto):
        """Records of all pools ending before ``upto`` match the true history."""
        for pool in range(upto // K):
            sl = slice(pool * K, pool * K + K)
            truth = ref_pool_compress(hist_k[sl][None], hist_g[sl][None], self.ape)[0]
            np.testing.assert_array_equal(self.records[(slot, pool)], _bf16_bits(truth))


@pytest.mark.parametrize("tokens", [1, 3, 4, 9])
def test_gather_pool_tokens_matches_per_token_gather(tokens):
    rng = np.random.default_rng(tokens)
    ring_size, slots = 8, 3
    k = rng.standard_normal((tokens, D)).astype(np.float32)
    gate = rng.standard_normal((tokens, D)).astype(np.float32)
    ring = rng.standard_normal((slots, 2, ring_size, D)).astype(np.float32)
    positions = np.arange(10, 10 + tokens, dtype=np.int32)
    ring_slots = np.full(tokens, 1, np.int32)
    if tokens > 3:  # a second request and a padding row
        ring_slots[2:] = 2
        positions[2:] = np.arange(5, 5 + tokens - 2)
        ring_slots[-1], positions[-1] = -1, -1
    bf16 = jnp.bfloat16
    got_k, got_g = kpool.gather_pool_tokens(
        jnp.asarray(k, bf16),
        jnp.asarray(gate, bf16),
        jnp.asarray(positions),
        jnp.asarray(ring_slots),
        jnp.asarray(ring, bf16),
    )

    def _bf16_round(x):
        return np.asarray(jnp.asarray(x, bf16).astype(jnp.float32))

    k, gate, ring = _bf16_round(k), _bf16_round(gate), _bf16_round(ring)
    for t in range(tokens):
        for j in range(K):
            back = K - 1 - j
            pos, slot = positions[t] - back, ring_slots[t]
            src = t - back
            in_batch = src >= 0 and ring_slots[src] == slot and positions[src] == pos
            want_k = k[src] if in_batch else ring[max(slot, 0), 0, pos % ring_size]
            want_g = gate[src] if in_batch else ring[max(slot, 0), 1, pos % ring_size]
            np.testing.assert_array_equal(np.asarray(got_k[t, j], np.float32), want_k)
            np.testing.assert_array_equal(np.asarray(got_g[t, j], np.float32), want_g)


@pytest.mark.parametrize("split", range(1, 10))
def test_prefill_chunk_split_every_offset(split):
    """A 23-token prompt split at ``split`` (pos % 4 = 0..3 at the chunk start),
    then decode, batched with a second request that is decoding."""
    rng = np.random.default_rng(split)
    h = Harness(kpool.tail_ring_size(K, 0) * 2, seed=split)
    total = 30
    a_k, a_g = _rand_tokens(rng, total)
    b_k, b_g = _rand_tokens(rng, total)
    # Request B (slot 3) prefills 6 tokens first.
    h.step([(3, p, b_k[p], b_g[p]) for p in range(6)])
    b_pos = 6
    chunks = [(0, split), (split, 23)] + [(p, p + 1) for p in range(23, total)]
    for start, end in chunks:
        rows = [(1, p, a_k[p], a_g[p]) for p in range(start, end)]
        rows = [(3, b_pos, b_k[b_pos], b_g[b_pos])] + rows
        b_pos += 1
        h.step(rows, pad=3)
    h.check_history(1, a_k, a_g, total)
    h.check_history(3, b_k, b_g, b_pos)


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 7, 13])
def test_prefill_uniform_chunks_longer_and_shorter_than_ring(chunk):
    rng = np.random.default_rng(100 + chunk)
    h = Harness(kpool.tail_ring_size(K, 3), seed=chunk)
    total = 41
    tk, tg = _rand_tokens(rng, total)
    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        h.step([(2, p, tk[p], tg[p]) for p in range(start, end)])
    h.check_history(2, tk, tg, total)


@pytest.mark.parametrize("next_n", [1, 2, 3, 4])
def test_verify_windows_with_rejected_drafts(next_n):
    num_spec = next_n - 1
    rng = np.random.default_rng(200 + next_n)
    h = Harness(kpool.tail_ring_size(K, num_spec), seed=next_n)
    max_len = 80
    true_k, true_g = _rand_tokens(rng, 4 * max_len)
    histories = {}
    prefill = {0: 9, 2: 6}
    for slot, n in prefill.items():
        h.step([(slot, p, true_k[p], true_g[p]) for p in range(n)])
        histories[slot] = n
    # Different true streams per request.
    streams = {
        0: (true_k, true_g),
        2: (true_k.flip(0).contiguous(), true_g.flip(0).contiguous()),
    }
    # Re-run request 2's prefill with its own stream from a fresh ring slot.
    h.ring = h.ring.at[2].set(0)
    h.ref.ring[2] = 0
    h.step([(2, p, streams[2][0][p], streams[2][1][p]) for p in range(prefill[2])])
    while min(histories.values()) < max_len:
        rows, accepted = [], {}
        for slot in (0, 2):
            start = histories[slot]
            sk, sg = streams[slot]
            n_acc = int(rng.integers(0, num_spec + 1))
            accepted[slot] = n_acc
            for i in range(next_n):
                p = start + i
                if i == 0 or i <= n_acc:
                    rows.append((slot, p, sk[p], sg[p]))
                else:
                    dk, dg = _rand_tokens(rng, 1)
                    rows.append((slot, p, dk[0], dg[0]))
        h.step(rows, pad=2)
        for slot in (0, 2):
            # The first token plus accepted drafts are now final.
            histories[slot] += 1 + accepted[slot]
    for slot in (0, 2):
        h.check_history(slot, *streams[slot], histories[slot])


def test_preemption_recompute_reseeds_ring():
    rng = np.random.default_rng(300)
    h = Harness(8, seed=3)
    tk, tg = _rand_tokens(rng, 19)
    h.step([(1, p, tk[p], tg[p]) for p in range(10)])
    h.step([(1, p, tk[p], tg[p]) for p in range(10, 14)])
    first = dict(h.records)
    # Preempted: the slot is reused by another request, then recomputed.
    ok, og = _rand_tokens(rng, 7)
    h.step([(1, p, ok[p], og[p]) for p in range(7)])
    h.step([(1, p, tk[p], tg[p]) for p in range(17)])
    h.step([(1, 17, tk[17], tg[17]), (1, 18, tk[18], tg[18])])
    for key, value in first.items():
        np.testing.assert_array_equal(h.records[key], value)
    h.check_history(1, tk, tg, 19)


def test_compress_pools_records_and_ids():
    rng = np.random.default_rng(400)
    tk, tg = _rand_tokens(rng, 12)
    ring = jnp.zeros((2, 2, 8, D), jnp.bfloat16)
    ape = jnp.asarray(rng.standard_normal((K, D)), jnp.float32)
    positions = jnp.arange(12, dtype=jnp.int32)
    slots = jnp.zeros(12, jnp.int32)
    k = jnp.asarray(tk.float().numpy()).astype(jnp.bfloat16)
    g = jnp.asarray(tg.float().numpy()).astype(jnp.bfloat16)
    records, complete, _ = kpool.compress_pools(k, g, ape, positions, slots, ring)
    assert records.shape == (12, kpool.RECORD_WORDS)
    np.testing.assert_array_equal(np.asarray(complete), np.arange(12) % 4 == 3)
    update = kpool.kpool_update(k, g, ape, positions, slots, ring)
    values, scales = kpool.unpack_index_records(records)
    ref_values, ref_scales = kpool.ue8m0_quantize(update.pooled)
    np.testing.assert_array_equal(
        np.asarray(values.astype(jnp.float32)),
        np.asarray(ref_values.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(np.asarray(scales), np.asarray(ref_scales))
    # Pool coordinates: block_size 8 tokens -> 2 records per block.
    table = jnp.tile(jnp.asarray([[5, 3, 9, 1]], jnp.int32), (12, 1))
    ids = kpool.index_record_ids(positions, complete, table, records_per_block=2)
    expected = np.full(12, -1)
    expected[[3, 7, 11]] = [5 * 2 + 0, 5 * 2 + 1, 3 * 2 + 0]
    np.testing.assert_array_equal(np.asarray(ids), expected)
