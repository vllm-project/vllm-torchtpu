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
"""`_scores_at`, the caller's-picks weight read of `fused_ep_moe_v2`, holds
the bits of the `jnp.take_along_axis` it replaces: NaN rows (padding),
zero-score replica columns, wrapped negative and out-of-range picks."""

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.kernels.fused_moe.v2.layer import _scores_at


def test_scores_at_is_the_gather_bit_for_bit():
    rows, slots, topk = 64, 160, 4
    k1, k2 = jax.random.split(jax.random.key(0))
    scores = jax.nn.sigmoid(jax.random.normal(k1, (rows, slots), jnp.float32))
    scores = scores.at[3].set(jnp.nan).at[:, 16:20].set(0.0)
    idx = jax.random.randint(k2, (rows, topk), 0, slots, jnp.int32)
    idx = idx.at[5, 0].set(-1).at[6, 1].set(slots).at[7, 2].set(-slots - 1)
    want = np.asarray(jnp.take_along_axis(scores, idx, axis=-1))
    got = np.asarray(jax.jit(_scores_at)(scores, idx))
    np.testing.assert_array_equal(got.view(np.int32), want.view(np.int32))
    assert np.isnan(got[3]).all() and np.isnan(got[6, 1]) and np.isnan(got[7, 2])
