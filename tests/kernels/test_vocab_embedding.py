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
"""TPU test of the vocabulary-parallel embedding lookup: a shard's rows,
copied exactly, and zero rows for the other shards' tokens."""

import jax.numpy as jnp
import numpy as np
import pytest

from tests.utils.cost_estimates import kernel_cost_estimates
from vllm_torchtpu.kernels import vocab_embedding

pytestmark = pytest.mark.tpu_test

VOCAB, DIM = 1000, 3072


@pytest.mark.parametrize("num_tokens", [16, 300])  # decode; a partial block
@pytest.mark.parametrize("start", [0, 1000])  # the first or the second shard
def test_vocab_embedding_gathers_this_shards_rows(num_tokens, start):
    rng = np.random.default_rng(num_tokens + start)
    table = rng.standard_normal((VOCAB, DIM)).astype(jnp.bfloat16)
    ids = rng.integers(0, 2 * VOCAB, num_tokens).astype(np.int32)
    ids[:2] = (start, start + VOCAB - 1)  # the shard's first and last rows
    bounds = np.array([start, start + VOCAB], np.int32)

    got = vocab_embedding.vocab_embedding(
        jnp.asarray(ids), jnp.asarray(table), jnp.asarray(bounds)
    )

    local = (ids >= start) & (ids < start + VOCAB)
    want = np.where(local[:, None], table[np.where(local, ids - start, 0)], 0)
    assert got.shape == (num_tokens, DIM) and got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(got, np.float32), want.astype(np.float32))


def test_vocab_embedding_estimates_one_row_pair_per_token():
    ids = jnp.zeros((16,), jnp.int32)
    table = jnp.zeros((VOCAB, DIM), jnp.bfloat16)
    bounds = jnp.asarray([0, VOCAB], jnp.int32)
    got = kernel_cost_estimates(vocab_embedding.vocab_embedding, ids, table, bounds)
    # A u32 row pair in, a bf16 row out; the ids twice and the bounds.
    assert got["vocab_embedding"]["bytes_accessed"] == (
        16 * DIM * 4 + 16 * DIM * 2 + (2 * 16 + 2) * 4
    )
    assert got["vocab_embedding"]["flops"] == 0
