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
"""The DSpark draft's fused decode ops against the ordinary computation (TPU).

`samples` chains 5 greedy Markov steps for 48 requests: slot s adds the
rank-256 bias of the previous token to rows [48 s, 48 s + 48) of the base
logits and takes the argmax, which then feeds slot s + 1. Integer-valued
weights keep every score exact in BF16, so both sides break ties by the lowest
index and must agree token for token.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.v2 import dspark_sampling

pytestmark = [
    pytest.mark.tpu_test,
    pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="TPU7x kernels"),
]

REQUESTS, SLOTS, VOCAB, RANK, HIDDEN, MULT = 48, 5, 129280, 256, 5120, 4


def _markov_reference(logits, embedding, markov_weight, anchors):
    previous, tokens = anchors, []
    for slot in range(SLOTS):
        bias = jnp.dot(
            embedding[previous], markov_weight.T, preferred_element_type=jnp.float32
        )
        rows = logits[slot * REQUESTS : (slot + 1) * REQUESTS].astype(jnp.float32)
        previous = jnp.argmax(bias + rows, axis=-1).astype(jnp.int32)
        tokens.append(previous)
    return jnp.stack(tokens, axis=1).astype(jnp.int64)


def test_fused_samples_match_sequential_markov_argmax():
    rng = np.random.default_rng(0)
    # Embedding rows hold 0/1 values (16 ones on average, at most 64) and the
    # projection is in {-1, 0, 1}, so every bias is an integer in [-64, 64];
    # with base logits in [-64, 64] every score is an integer in [-128, 128],
    # exact in BF16.
    embedding = (rng.random((VOCAB, RANK)) < 16 / RANK).astype(np.float32)
    assert embedding.sum(axis=1).max() <= 64
    markov_weight = rng.integers(-1, 2, (VOCAB, RANK)).astype(np.float32)
    logits = rng.integers(-64, 65, (REQUESTS * SLOTS, VOCAB)).astype(np.float32)
    anchors = rng.integers(0, VOCAB, REQUESTS).astype(np.int32)
    args = (
        jnp.asarray(logits, jnp.bfloat16),
        jnp.asarray(embedding, jnp.bfloat16),
        jnp.asarray(markov_weight, jnp.bfloat16),
        jnp.asarray(anchors),
    )
    got = jax.jit(dspark_sampling.samples)(*args)
    want = jax.jit(_markov_reference)(*args)
    assert got.shape == (REQUESTS, SLOTS)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_flat_collapse_matches_stream_sum():
    rng = np.random.default_rng(1)
    tokens = REQUESTS * SLOTS
    flat = jnp.asarray(rng.standard_normal((tokens, MULT * HIDDEN)), jnp.bfloat16)
    coeff = jnp.asarray(rng.random((tokens, MULT)), jnp.float32)
    got = jax.jit(dspark_sampling.collapse_flat)(flat, coeff)
    terms = coeff[..., None] * flat.reshape(tokens, MULT, HIDDEN).astype(jnp.float32)
    want = terms.sum(1).astype(jnp.bfloat16)
    assert got.shape == (tokens, HIDDEN) and got.dtype == jnp.bfloat16
    # Both round one FP32 sum of the same 4 terms to BF16: they differ by at
    # most one BF16 step of the terms' magnitude.
    bound = np.asarray(jnp.abs(terms).sum(1)) * 2.0**-7 + 1e-6
    diff = np.abs(np.asarray(got, np.float32) - np.asarray(want, np.float32))
    assert np.all(diff <= bound)
