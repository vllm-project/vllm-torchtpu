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
"""write_own_rows against the whole-block dynamic_update_slice it replaces,
on the rows anything reads: the shard's first `count` rows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from vllm_torchtpu.kernels.fused_moe.v2.topology_all_gather import write_own_rows


def _inputs(t):
    x = jax.random.normal(jax.random.key(0), (t, 40, 128)).astype(jnp.float8_e4m3fn)
    gathered = jax.random.normal(jax.random.key(1), (8 * t, 40, 128)).astype(
        jnp.float8_e4m3fn
    )
    return x, gathered


def _check(out, x, gathered, count, block):
    t = x.shape[0]
    reference = lax.dynamic_update_slice_in_dim(gathered, x, block * t, axis=0)
    out, reference = (np.asarray(a).view(np.uint8) for a in (out, reference))
    own = slice(block * t, block * t + count)
    np.testing.assert_array_equal(out[own], reference[own])
    # Every other shard's block is untouched.
    others = np.ones(8 * t, bool)
    others[block * t : (block + 1) * t] = False
    np.testing.assert_array_equal(out[others], reference[others])


# (rows, count, block): each size the rows are written in (64, 256, the whole
# block) and either side of its boundary, and blocks smaller than a size.
CASES = [
    (1024, 1, 5),
    (1024, 64, 3),
    (1024, 65, 0),
    (1024, 200, 4),
    (1024, 256, 6),
    (1024, 257, 1),
    (1024, 1024, 7),
    (200, 130, 1),
    (40, 40, 2),
]


@pytest.mark.cpu_test
@pytest.mark.parametrize(("t", "count", "block"), CASES)
def test_own_rows_match_the_block_update(t, count, block):
    x, gathered = _inputs(t)
    out = write_own_rows(gathered, x, jnp.array([count]), jnp.array([block]))
    _check(out, x, gathered, count, block)


@pytest.mark.cpu_test
def test_own_rows_check_catches_a_short_copy():
    x, gathered = _inputs(1024)
    out = write_own_rows(gathered, x, jnp.array([64]), jnp.array([2]))
    with pytest.raises(AssertionError):
        _check(out, x, gathered, 70, 2)


@pytest.mark.parametrize(
    ("t", "count", "block"), [(1024, 8, 3), (1024, 1024, 7), (200, 200, 6)]
)
def test_own_rows_on_device(t, count, block):
    if jax.default_backend() != "tpu":
        pytest.skip("requires a TPU")
    x, gathered = _inputs(t)
    out = jax.jit(write_own_rows)(gathered, x, jnp.array([count]), jnp.array([block]))
    _check(out, x, gathered, count, block)
