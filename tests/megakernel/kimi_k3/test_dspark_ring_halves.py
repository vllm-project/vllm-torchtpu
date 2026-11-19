# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The DSpark ring's pool format: each rank of a KV head stores half the ring
and a header; a reader joins its half with its partner's."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark

pytestmark = pytest.mark.cpu_test

CONFIG = dspark.DraftConfig(
    aux_layers=(76, 80, 84, 88, 92), mask_token=163839, markov_rank=512
)


def _ring(seed):
    shape = (1, CONFIG.layers, CONFIG.window, 2 * CONFIG.head_dim)
    values = np.random.default_rng(seed).standard_normal(shape, np.float32)
    return jnp.asarray(values, jnp.bfloat16)


def test_halves_fit_the_state_blocks():
    assert (
        dspark.ring_rows(CONFIG) // 2 + 1
        <= dspark.RING_STATE_LAYERS * dspark.RING_BLOCK_ROWS
    )


@pytest.mark.parametrize("parity", [0, 1])
def test_round_trip(parity):
    ring, meta = _ring(0), jnp.asarray([[5000, 1200]], jnp.int32)
    halves = [dspark.pack_ring(ring, meta, p)[0] for p in (0, 1)]
    assert halves[0].shape == (
        dspark.RING_STATE_LAYERS,
        dspark.RING_BLOCK_ROWS,
        dspark.RING_ROW_LANES,
    )
    got, got_meta = dspark.unpack_ring(
        CONFIG, halves[parity], halves[1 - parity], parity, 5000
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ring[0]))
    np.testing.assert_array_equal(np.asarray(got_meta), [5000, 1200])


def test_wrong_length_or_mixed_halves_are_empty():
    ring = _ring(1)
    own = dspark.pack_ring(ring, jnp.asarray([[5000, 0]], jnp.int32), 0)[0]
    partner = dspark.pack_ring(ring, jnp.asarray([[5000, 0]], jnp.int32), 1)[0]
    stale = dspark.pack_ring(ring, jnp.asarray([[4000, 0]], jnp.int32), 1)[0]
    _, meta = dspark.unpack_ring(CONFIG, own, partner, 0, 6000)
    np.testing.assert_array_equal(np.asarray(meta), [6000, 6000])
    _, meta = dspark.unpack_ring(CONFIG, own, stale, 0, 5000)
    np.testing.assert_array_equal(np.asarray(meta), [5000, 5000])
