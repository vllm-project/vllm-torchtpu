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
"""kernels.bf16_lm_head in interpret mode: the XLA dot's logits, a partial last
vocab tile included."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import bf16_lm_head as k


@pytest.mark.parametrize("rows", [1, 32, 154])
def test_bf16_lm_head_matches_dot(monkeypatch, rows):
    monkeypatch.setattr(k, "BLOCK_V", 256)
    rng = np.random.default_rng(rows)
    hidden, vocab = 512, 1000  # 4 tiles, the last one 232 rows
    x = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((vocab, hidden)) * 0.05, jnp.bfloat16)
    got = k.bf16_lm_head(x, w, interpret=True)
    want = jax.lax.dot_general(
        x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    assert got.shape == (rows, vocab) and got.dtype == jnp.bfloat16
    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(want, np.float32), rtol=1e-2, atol=1e-2
    )
