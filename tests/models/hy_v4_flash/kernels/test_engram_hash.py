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
"""Hy4-Flash Engram hash and carry kernels against `EngramHasher.buckets`
and a per-request port of the carry."""

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.models.hy_v4_flash.kernels.engram_hash import (
    CARRY_FIELDS,
    MAX_PRIME,
    MIN_PRIME,
    EngramStaging,
    head_params,
    pack_term_table,
)

VOCAB = 300
PAD = 7
HEADS = 4


def _hasher():
    from vllm_torchtpu.models.hy_v4_flash.engram import EngramHasher

    primes = [
        10312007,
        10312019,
        10312021,
        10312049,
        10312063,
        10312087,
        10312091,
        10312093,
    ]
    config = SimpleNamespace(
        engram_layer_ids=[2, 12],
        engram_max_ngram_size=3,
        engram_n_head_per_ngram=HEADS,
        engram_pad_id=PAD,
        vocab_size=VOCAB,
        engram_seed=0,
        engram_layer_head_vocab_sizes={
            "2": [primes[:4], primes[4:]],
            "12": [primes[4:], primes[:4]],
        },
    )
    hasher = EngramHasher(config)
    hasher.load_lookup(np.random.default_rng(1).integers(0, 120, size=VOCAB - 20))
    return hasher


def _table(hasher):
    terms = np.concatenate([hasher.token_terms()[None], hasher.older_terms()])
    return pack_term_table(terms, PAD)


def test_term_table_rows_hold_each_positions_terms():
    hasher = _hasher()
    table = _table(hasher)
    assert table.shape == (VOCAB + 1, 128)
    words = table[:VOCAB, :12].view(np.int64).reshape(VOCAB, 3, 2)
    np.testing.assert_array_equal(words[:, 0].T, hasher.token_terms())
    np.testing.assert_array_equal(words[:, 1:].transpose(1, 2, 0), hasher.older_terms())
    live, valid = table[:, 12], table[:, 13]
    assert live[PAD] == 0 and live[VOCAB] == 0 and live.sum() == VOCAB - 1
    assert valid[:VOCAB].all() and not table[VOCAB].any()


@pytest.mark.parametrize("prime", [MIN_PRIME - 1, MAX_PRIME])
def test_head_params_refuse_primes_outside_the_exact_range(prime):
    with pytest.raises(ValueError, match="outside"):
        head_params([prime], [0])


def _chunk(rng, num_tokens, layout):
    """A chunk of requests with sources and lookbacks as `hooks.engram_sources`
    stages them, and each token's full history `[T, 3]` (`-1` before the
    sequence start) for `buckets`."""
    staged = np.full(layout.size, -1, np.int32)
    tokens = staged[: layout.lookback].reshape(3, layout.max_tokens).T
    lookbacks = staged[layout.lookback : layout.requests].reshape(layout.max_reqs, 2)
    requests = staged[layout.requests : layout.num_reqs].reshape(2, -1)
    tokens[:, 2] = 0
    ids = np.zeros(num_tokens, np.int64)
    history = np.full((num_tokens, 3), -1, np.int64)
    real = num_tokens - 5  # padding at the tail
    counts = [1, 6, 2, 30, 1, 6]
    counts.append(real - sum(counts))
    t = 0
    for r, count in enumerate(counts):
        before = rng.integers(0, 3)  # 0, 1 or 2 ids before the chunk
        seq = rng.integers(0, VOCAB + 10, size=before + count)
        seq[rng.random(seq.shape) < 0.05] = PAD
        lookbacks[r, :before] = seq[:before][::-1]
        for j in range(count):
            ids[t + j] = seq[before + j]
            for k in range(3):
                at = before + j - k
                history[t + j, k] = seq[at] if at >= 0 else -1
            for k in (1, 2):
                tokens[t + j, k - 1] = (
                    t + j - k if j >= k else num_tokens + r * 2 + (k - j - 1)
                )
            tokens[t + j, 2] = 1
        requests[:, r] = (t, count)
        t += count
    staged[layout.num_reqs] = len(counts)
    return staged, ids, history, real


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_tokens", [64, 300])
def test_hash_matches_the_buckets(num_tokens):
    """Seven requests, from a single decode token to a 30-token prefill, with
    0 to 2 ids before their chunks, pad and out-of-vocabulary ids, and
    padding tokens; one block and three."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.hy_v4_flash.kernels.engram_hash import engram_hash

    hasher = _hasher()
    layout = EngramStaging(max_tokens=384, max_reqs=8, orders=2)
    staged, ids, history, real = _chunk(np.random.default_rng(2), num_tokens, layout)
    want = hasher.buckets(history)  # [layers, T, 16] table offsets
    # Rank 1 of 2: heads 4..7 of each layer (order 1), then a mixed split.
    for heads in (range(4, 8), range(2, 6)):
        columns, primes, orders = [], [], []
        for layer in range(2):
            for h in heads:
                columns.append(layer)
                primes.append(hasher.sizes[layer][h])
                orders.append(h // HEADS)
        out = engram_hash(
            jnp.asarray(staged),
            jnp.asarray(ids.astype(np.int32)),
            jnp.asarray(_table(hasher)),
            jnp.asarray(head_params(primes, orders)),
            layout=layout,
            columns=tuple(columns),
            layers=2,
            pad_row=PAD,
        )
        out = np.asarray(out)[:, :num_tokens]
        live = (ids >= 0) & (ids < VOCAB) & (ids != PAD)
        live[real:] = False
        np.testing.assert_array_equal(out[len(columns)] != 0, live)
        for c, (layer, h) in enumerate(zip(columns, list(heads) * 2)):
            got = out[c, live] + hasher.offsets[layer, h]
            np.testing.assert_array_equal(got, want[layer, live, h])


@pytest.mark.tpu_test
def test_mod_is_exact_for_signed_64_bit_values():
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    from vllm_torchtpu.models.hy_v4_flash.kernels import engram_hash as kernel

    rng = np.random.default_rng(3)
    primes = np.array(
        [MIN_PRIME, 10312007, MAX_PRIME - 3, 65537, 3 << 20, 99991, 10313201, 4099]
    )
    values = rng.integers(-(2**63), 2**63 - 1, size=(8, 512), dtype=np.int64)
    values[0, :4] = [-1, 0, -(2**63), 2**63 - 1]
    # Multiples of the prime below 2^32: for some, the f32 quotient is one low.
    values[:, 4:420] = primes[:, None] * np.arange(1, 417)
    words = values.view("<i4").reshape(8, 512, 2)

    def run(lo, hi, prime):
        def body(lo_ref, hi_ref, p_ref, o_ref):
            wrap = jnp.broadcast_to(p_ref[:, 1:2], o_ref.shape)
            p = jnp.broadcast_to(p_ref[:, 0:1], o_ref.shape)
            o_ref[...] = kernel._mod_i64(hi_ref[...], lo_ref[...], p, wrap)

        return pl.pallas_call(
            body, out_shape=jax.ShapeDtypeStruct(lo.shape, jnp.int32)
        )(lo, hi, prime)

    params = np.zeros((8, 128), np.int32)
    params[:, 0] = primes
    params[:, 1] = [(1 << 64) % int(p) for p in primes]
    got = run(
        jnp.asarray(words[..., 0]), jnp.asarray(words[..., 1]), jnp.asarray(params)
    )
    np.testing.assert_array_equal(np.asarray(got), np.mod(values, primes[:, None]))


def _carry_reference(staged, windows, rejected, ids, layout, width):
    reqs, orders = layout.max_reqs, layout.orders
    span = orders + width
    fields = staged[layout.carry :].reshape(CARRY_FIELDS, reqs)
    firsts = staged[layout.requests : layout.requests + reqs]
    staged_lookback = staged[layout.lookback : layout.requests].reshape(reqs, orders)
    windows = windows.reshape(reqs, span)
    lookback = staged_lookback.copy()
    out = np.zeros((reqs, span), np.int32)
    for r in range(reqs):
        marked, row, index, drafts = fields[:, r]
        first = firsts[r]
        if marked:
            kept = min(max(drafts - rejected[index], 0), width - 1)
            lookback[r] = [windows[row, kept + orders - m] for m in range(orders)]
        out[r, :orders] = lookback[r, ::-1]
        out[r, orders:] = [ids[min(first + i, len(ids) - 1)] for i in range(width)]
    return lookback.reshape(-1), out.reshape(-1)


@pytest.mark.tpu_test
def test_carry_matches_the_reference():
    import jax.numpy as jnp

    from vllm_torchtpu.models.hy_v4_flash.kernels.engram_hash import engram_carry

    rng = np.random.default_rng(4)
    layout = EngramStaging(max_tokens=64, max_reqs=16, orders=2)
    width = 6
    staged = rng.integers(-1, 300, size=layout.size).astype(np.int32)
    fields = staged[layout.carry :].reshape(CARRY_FIELDS, layout.max_reqs)
    fields[0] = rng.integers(0, 2, size=layout.max_reqs)
    fields[1] = rng.permutation(layout.max_reqs)
    fields[2] = rng.permutation(layout.max_reqs)
    fields[3] = rng.integers(0, width, size=layout.max_reqs)
    staged[layout.requests : layout.requests + layout.max_reqs] = rng.integers(
        0, 40, size=layout.max_reqs
    )
    num_reqs = 11
    staged[layout.num_reqs] = num_reqs
    windows = rng.integers(0, 300, size=layout.max_reqs * (2 + width)).astype(np.int32)
    rejected = rng.integers(0, width, size=24).astype(np.int32)
    ids = rng.integers(0, 300, size=48).astype(np.int32)

    lookback, out = engram_carry(
        jnp.asarray(staged),
        jnp.asarray(windows),
        jnp.asarray(rejected),
        jnp.asarray(ids),
        layout=layout,
        width=width,
    )
    want_lookback, want_out = _carry_reference(
        staged, windows, rejected, ids, layout, width
    )
    # Requests past the chunk's are not written.
    np.testing.assert_array_equal(
        np.asarray(lookback)[: num_reqs * 2], want_lookback[: num_reqs * 2]
    )
    span = 2 + width
    np.testing.assert_array_equal(
        np.asarray(out)[: num_reqs * span], want_out[: num_reqs * span]
    )
