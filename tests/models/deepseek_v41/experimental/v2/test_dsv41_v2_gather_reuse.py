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
"""Layers of one stage reuse the gathered global KV
(`gathered_kv_cache_scope`)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.v2 import (
    attention_kernels,
)
from vllm_torchtpu.models.deepseek_v41.experimental.v2.attention_kernels import (
    paged_attention_jax,
)


@pytest.mark.parametrize("banks", [1, 2])
@pytest.mark.parametrize("dim", [64, 512])
def test_bf16_gathered_attention_matches_inline_gather(monkeypatch, banks, dim):
    """Reuse the global payload while each layer changes Q, SWA and its sink."""
    from vllm_torchtpu.models.deepseek_v41.experimental.v2.cache import (
        scatter_cache_values,
    )

    rng = np.random.default_rng(42)
    values = jnp.asarray(rng.normal(size=(128, dim)), dtype=jnp.bfloat16)
    pool = scatter_cache_values(
        jnp.zeros((128 * dim // 256, 128), jnp.int32),
        jnp.arange(128, dtype=jnp.int32),
        values,
    )
    lo, hi = (pool, None) if banks == 1 else tuple(jnp.split(pool, 2))
    main = pool if hi is None else (lo, hi)
    records = jnp.array([[1, 70, -1], [100, 2, 3], [-1, -1, -1]], jnp.int32)
    gathered = attention_kernels.gather_bf16_kv_jax(lo, hi, records, dim)
    original = attention_kernels.gather_cache_pieces
    # A separate SWA tensor makes any accidental main-cache read observable.
    swa = pool.copy()

    def checked_gather(source, *args):
        assert source is swa, "consumer gathered global KV again"
        return original(source, *args)

    for layer in range(6):
        q = jnp.asarray(rng.normal(size=(3, 2, dim)), dtype=jnp.bfloat16)
        swa_records = jnp.array([[layer, -1], [layer + 1, 7], [-1, -1]], jnp.int32)
        sink = jnp.array([layer / 10, -0.3], jnp.float32)
        expected = paged_attention_jax(q, pool, main, swa_records, records, sink, 0.05)
        with monkeypatch.context() as patcher:
            patcher.setattr(attention_kernels, "gather_cache_pieces", checked_gather)
            actual = paged_attention_jax(
                q, swa, main, swa_records, records, sink, 0.05, gathered
            )
        np.testing.assert_array_equal(actual, expected)
