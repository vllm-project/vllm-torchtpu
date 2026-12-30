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
"""Tests for the GLM-5.3-Flash decode pool sort kernel (`pool_sort.py`).

The kernel must equal :func:`kpool.pack_pools` exactly: interpret mode on CPU,
the compiled kernel on TPU.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.glm53_dsa import kpool, pool_sort


def _case(rows: int, width: int, seed: int):
    """Ids in any order, -1 holes, ids past the visible count, negative rows."""
    rng = np.random.default_rng(seed)
    positions = rng.integers(-3, 4 * 3000, rows).astype(np.int32)
    positions[0] = -1
    ids = np.full((rows, width), -1, np.int32)
    for r in range(rows):
        n = int(rng.integers(0, width + 1)) if r else width
        ids[r, :n] = rng.choice(3000, n, replace=False)
        rng.shuffle(ids[r])
    if rows > 1:
        ids[1, :] = np.arange(width)[::-1]  # a reversed full row
        positions[1] = 4 * width + 3
    return jnp.asarray(ids), jnp.asarray(positions)


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("width", [256, 512, 1024])
def test_pool_sort_interpret_matches_pack_pools(rows, width):
    ids, positions = _case(rows, width, seed=rows * width)
    want = kpool.pack_pools(ids, positions)
    got = pool_sort.pack_pools(ids, positions, interpret=True)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_pool_sort_kpool_size():
    ids, positions = _case(4, 512, seed=3)
    want = kpool.pack_pools(ids, positions, kpool=8)
    got = pool_sort.pack_pools(ids, positions, kpool_size=8, interpret=True)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_pool_sort_rejects_unsupported_shapes():
    with pytest.raises(ValueError, match="unsupported shapes"):
        pool_sort.pack_pools(jnp.zeros((9, 512), jnp.int32), jnp.zeros((9,), jnp.int32))
    with pytest.raises(ValueError, match="unsupported shapes"):
        pool_sort.pack_pools(jnp.zeros((4, 384), jnp.int32), jnp.zeros((4,), jnp.int32))
    assert pool_sort.supports(4, 512)
    assert not pool_sort.supports(2, 4)  # small test configs keep the XLA sort
    assert not pool_sort.supports(9, 512)


@pytest.mark.tpu_test
@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_tpu_pool_sort_matches_pack_pools(rows):
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    ids, positions = _case(rows, kpool.INDEX_TOPK_POOLS, seed=rows)
    want = jax.jit(kpool.pack_pools)(ids, positions)
    got = pool_sort.pack_pools(ids, positions)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
