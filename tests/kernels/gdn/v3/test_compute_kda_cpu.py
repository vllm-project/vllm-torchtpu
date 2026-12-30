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
"""CPU tests for the chunked KDA solve's building blocks in `compute_kda`."""

import jax
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.gdn.v3 import compute_kda


@pytest.mark.parametrize("chunk", [4, 64])
def test_chunk_cumsum_matches_cumsum(chunk):
    # `pltpu.roll` only lowers inside a kernel, so run it in interpret mode.
    def kernel(x_ref, o_ref):
        o_ref[...] = compute_kda._chunk_cumsum(x_ref[...])

    x = jax.random.uniform(jax.random.key(chunk), (8, chunk, 128), minval=-5.0)
    cumsum = jax.jit(
        pl.pallas_call(
            kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype), interpret=True
        )
    )
    np.testing.assert_allclose(
        np.asarray(cumsum(x)), np.cumsum(np.asarray(x, np.float64), axis=1), rtol=1e-5
    )


def test_forward_substitute_matches_triangular_solve():
    heads, block, width = 8, 16, 64
    key_l, key_rhs = jax.random.split(jax.random.key(0))
    # Only the strict lower triangle is read; the rest must not leak in.
    L = jax.random.normal(key_l, (heads, block, block)) * 0.3
    rhs = jax.random.normal(key_rhs, (heads, block, width))

    x = jax.jit(compute_kda._forward_substitute)(L, rhs)

    unit_lower = np.tril(np.asarray(L, np.float64), -1) + np.eye(block)
    expected = np.linalg.solve(unit_lower, np.asarray(rhs, np.float64))
    np.testing.assert_allclose(np.asarray(x), expected, rtol=1e-4, atol=1e-5)
