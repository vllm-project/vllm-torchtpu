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
import jax.numpy as jnp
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


def _unit_lower(L):
    """I + StrictTril(L) in float64; only the strict lower triangle is read."""
    return np.tril(np.asarray(L, np.float64), -1) + np.eye(L.shape[-1])


@pytest.mark.parametrize("heads", [1, 4, 8])
def test_unit_lower_inverses_match_inverse(heads):
    block, count = 16, 8
    keys = jax.random.split(jax.random.key(heads), count)
    # Only the strict lower triangles are read; the rest must not leak in.
    ls = [jax.random.normal(key, (heads, block, block)) * 0.3 for key in keys]

    packed = jax.jit(compute_kda._unit_lower_inverses)(ls)

    assert packed.shape == (heads, block, count * block)
    for i, L in enumerate(ls):
        expected = np.linalg.inv(_unit_lower(L))
        np.testing.assert_allclose(
            np.asarray(packed[..., i * block : (i + 1) * block]),
            expected,
            rtol=1e-4,
            atol=1e-5,
        )


@pytest.mark.parametrize("num_blocks", [1, 2, 3, 4, 8])
def test_factored_wy_solves_unit_lower_system(num_blocks):
    heads, block, width = 8, 16, 256
    chunk = num_blocks * block
    key_l, key_rhs = jax.random.split(jax.random.key(num_blocks))
    L = jax.random.normal(key_l, (heads, chunk, chunk)) * (0.3 / np.sqrt(block))
    rhs = jax.random.normal(key_rhs, (heads, chunk, width))
    rows = np.arange(chunk)
    block_lower = (rows[:, None] // block) > (rows[None, :] // block)
    l_diag = [
        L[:, b * block : (b + 1) * block, b * block : (b + 1) * block]
        for b in range(num_blocks)
    ]
    # The diagonal blocks' upper parts are garbage the solve must ignore.
    l_off = jnp.where(block_lower[None], L, 0.0)

    x = jax.jit(compute_kda._factored_wy)(l_diag, l_off, rhs)

    expected = np.linalg.solve(_unit_lower(L), np.asarray(rhs, np.float64))
    # The block-coupling rounds run at the MXU's default precision (bf16
    # operands), as the forward substitution's strip updates did before.
    np.testing.assert_allclose(np.asarray(x), expected, rtol=2e-2, atol=2e-2)
    if num_blocks > 1:
        # A solve that drops the off-diagonal blocks must fail the check.
        only_diag = jax.jit(compute_kda._factored_wy)(
            l_diag, jnp.zeros_like(l_off), rhs
        )
        assert np.max(np.abs(np.asarray(only_diag) - expected)) > 0.1
