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
"""The many-pool page copy, on a TPU and in the Pallas interpreter: each pair
copies its source page to its destination page in every pool, a pair onto
itself copies nothing, and no other page changes."""

import jax.numpy as jnp
import numpy as np
import pytest

from tests.utils.interpret import v6e_interpreter
from vllm_torchtpu.kernels.page_copy import copy_pages


def _pools(rng):
    # A KV cache's fp8 pages, an indexer's f32 ring and its bf16 pool, and
    # the TensorCore sparse-MLA layout's u8 nope and rope pages.
    shapes = [((7, 256, 128), jnp.float8_e5m2), ((7, 16, 128), jnp.float32)]
    shapes.append(((7, 64, 128), jnp.bfloat16))
    shapes += [((7, 256, 4, 128), jnp.uint8), ((7, 64, 4, 128), jnp.uint8)]
    return [
        rng.integers(0, 256, shape).astype(np.uint8)
        if dtype == jnp.uint8
        else rng.standard_normal(shape).astype(np.float32).astype(dtype)
        for shape, dtype in shapes
    ]


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "src, dst",
    [([3], [0]), ([3, 5], [0, 5]), ([5, 5], [5, 5]), ([1, 2], [6, 4])],
)
def test_copies_each_source_page_onto_its_destination(src, dst):
    rng = np.random.default_rng(0)
    pools = _pools(rng)
    want = [pool.copy() for pool in pools]
    for s, d in zip(src, dst):
        for w in want:
            w[d] = w[s]

    got = copy_pages(
        jnp.asarray(src, jnp.int32),
        jnp.asarray(dst, jnp.int32),
        *(jnp.asarray(pool) for pool in pools),
    )

    assert len(got) == len(pools)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and g.shape == w.shape
        np.testing.assert_array_equal(
            np.asarray(g).astype(np.float32), w.astype(np.float32)
        )


def test_copies_pages_in_the_interpreter():
    """The same check on a host with no TPU: one copy and one pair onto
    itself."""
    with v6e_interpreter():
        test_copies_each_source_page_onto_its_destination([3, 5], [0, 5])
