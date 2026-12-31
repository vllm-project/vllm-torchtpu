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
"""CPU (interpret mode): the indexer token-row kernel equals the XLA expansion
of packed pools plus the padding-row fill."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.glm53_dsa import expand_rows, kpool

WIDTH = kpool.topk_buffer_width()
SELECTED = kpool.INDEX_TOPK_POOLS


def _reference(packed, positions, valid, kp, width):
    rows = kpool.expand_packed_pools(packed, positions, kpool=kp, width=width)
    first = jnp.arange(width)[None, :] == 0
    return jnp.where(valid[:, None], rows, jnp.where(first, 0, -1))


@pytest.mark.parametrize(
    "kp,selected", [(kpool.INDEX_KPOOL, SELECTED), (2, 256), (8, 128)]
)
@pytest.mark.parametrize("seed", [0, 1])
def test_expand_rows_matches_xla(kp, selected, seed):
    rng = np.random.default_rng(seed)
    num_rows = 512
    width = kpool.topk_buffer_width(selected * kp, kp)
    positions = rng.integers(-3, 6000, num_rows).astype(np.int32)
    # Rows with no, few and all-selected pools, and tails of 0..kp-1 tokens.
    positions[:8] = [0, 1, 2, 3, 4, 2046, 2047, 2050]
    ids = rng.integers(-1, 1600, (num_rows, selected)).astype(np.int32)
    packed = kpool.pack_pools(jnp.asarray(ids), jnp.asarray(positions), kpool=kp)
    valid = jnp.asarray(rng.random(num_rows) < 0.9)
    got = expand_rows.expand_rows(
        packed,
        jnp.asarray(positions),
        valid,
        kpool_size=kp,
        width=width,
        interpret=True,
    )
    want = _reference(packed, jnp.asarray(positions), valid, kp, width)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_expand_rows_rejects_partial_row_blocks():
    assert not expand_rows.supports(32, SELECTED, WIDTH, kpool.INDEX_KPOOL)
    with pytest.raises(ValueError):
        expand_rows.expand_rows(
            jnp.zeros((32, SELECTED), jnp.int32),
            jnp.zeros((32,), jnp.int32),
            jnp.ones((32,), bool),
            kpool_size=kpool.INDEX_KPOOL,
            width=WIDTH,
            interpret=True,
        )


def test_packed_pools_u16_round_trip():
    """Ids up to 0xFFFE and the none sentinel survive the 16-bit gather form."""
    packed = jnp.asarray(
        [[0, 1, 0xFFFE, kpool.PACKED_POOL_NONE], [5, kpool.PACKED_POOL_NONE] * 2],
        jnp.int32,
    )
    small = kpool.packed_pools_to_u16(packed)
    assert small.dtype == jnp.uint16
    np.testing.assert_array_equal(
        np.asarray(kpool.packed_pools_from_u16(small)), np.asarray(packed)
    )
