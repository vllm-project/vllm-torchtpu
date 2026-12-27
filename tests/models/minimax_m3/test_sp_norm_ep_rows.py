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
"""`sp_norm.add_norm_quant(ep_rows=True)` on CPU (interpret mode): the extra
output is the e4m3 rows' [S, H / 128, 128] view, bit for bit, and the other
outputs are those of the plain call."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import sp_norm

EPS = 1e-6


def _inputs(rows, hidden, seed=0):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    shard = jax.random.normal(k1, (rows, hidden), jnp.float32).astype(jnp.bfloat16)
    update = jax.random.normal(k2, (rows, hidden), jnp.float32).astype(jnp.bfloat16)
    weight = 1.0 + 0.1 * jax.random.normal(k3, (hidden,), jnp.float32)
    return shard, update, weight


def _bits(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


@pytest.mark.parametrize("rows, hidden", [(256, 512), (128, 6144)])
def test_ep_rows_are_the_rows_view(rows, hidden):
    shard, update, weight = _inputs(rows, hidden)
    res, q, scale = sp_norm.add_norm_quant(
        shard, update, weight, eps=EPS, interpret=True
    )
    res_e, q_e, scale_e, ep = sp_norm.add_norm_quant(
        shard, update, weight, eps=EPS, interpret=True, ep_rows=True
    )
    assert ep.shape == sp_norm.ep_rows_shape(rows, hidden) and ep.dtype == q.dtype
    np.testing.assert_array_equal(
        np.asarray(res_e, np.float32), np.asarray(res, np.float32)
    )
    np.testing.assert_array_equal(_bits(q_e), _bits(q))
    np.testing.assert_array_equal(np.asarray(scale_e), np.asarray(scale))
    np.testing.assert_array_equal(_bits(ep), _bits(q.reshape(ep.shape)))


def test_ep_rows_catch_a_lane_block_shift():
    """A view off by one lane block is not the rows' view."""
    shard, update, weight = _inputs(128, 512, seed=1)
    _, q, _, ep = sp_norm.add_norm_quant(
        shard, update, weight, eps=EPS, interpret=True, ep_rows=True
    )
    shifted = jnp.roll(q.reshape(ep.shape), 1, axis=1)
    assert not np.array_equal(_bits(ep), _bits(shifted))


def test_ep_rows_and_words_are_exclusive():
    shard, update, weight = _inputs(128, 512)
    with pytest.raises(AssertionError):
        sp_norm.add_norm_quant(
            shard, update, weight, eps=EPS, interpret=True, words=True, ep_rows=True
        )
