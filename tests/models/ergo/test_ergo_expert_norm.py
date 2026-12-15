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
"""Ergo's Pallas expert norm against the XLA loop it replaces, in interpret mode.

The kernel sums each row's squares in another order than XLA's reduction, so
outputs may differ by one BF16 ulp; anything larger is a bug.
"""

import functools

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.ergo.kernels import expert_norm
from vllm_torchtpu.models.ergo.kernels import routed_experts as jax_experts

_EPS = 1e-12


def _case(num_rows: int, total_rows: int, hidden: int, seed: int):
    rng = np.random.default_rng(seed)
    num_experts = 16
    y = rng.normal(0.0, 1.0, (total_rows, hidden))
    y *= np.exp2(rng.integers(-8, 8, (total_rows, 1)))
    y[num_rows:] = np.nan  # never written by the GMM
    sizes = rng.multinomial(num_rows, rng.dirichlet(np.ones(num_experts)))
    sizes[3] = 0
    sizes[0] += num_rows - sizes.sum()
    scale = rng.normal(1.0, 0.5, (num_experts, hidden))
    return (
        jnp.asarray(y, jnp.float32).astype(jnp.bfloat16),
        jnp.asarray(scale, jnp.float32),
        jnp.asarray(np.cumsum(sizes), jnp.int32),
    )


def _reference(y, scale, ends):
    fn = functools.partial(
        jax_experts.expert_norm_rows, group_ends=ends, norm_scale=scale, eps=_EPS
    )
    return jax_experts._map_computed_rows(fn, y, ends[-1], use_ep=True)


@pytest.mark.parametrize("num_rows", [1, 511, 512, 1300, 2048])
def test_expert_norm_matches_xla_loop(num_rows):
    y, scale, ends = _case(num_rows, 2048, 256, seed=num_rows)
    expected = np.asarray(_reference(y, scale, ends).astype(jnp.float32))
    with pltpu.force_tpu_interpret_mode():
        got = np.asarray(
            expert_norm.expert_norm_rows(y, scale, ends, eps=_EPS).astype(jnp.float32)
        )
    computed = -(-num_rows // expert_norm.BLOCK_ROWS) * expert_norm.BLOCK_ROWS
    # Rows of the computed blocks: equal up to one BF16 ulp (zeros past the groups).
    ulp = np.abs(expected[:computed]) * 2.0**-7
    np.testing.assert_array_less(
        np.abs(got[:computed] - expected[:computed]), ulp + 1e-30
    )
    np.testing.assert_array_equal(got[num_rows:computed], 0.0)
    # Blocks past them keep their contents.
    assert np.isnan(got[computed:]).all()


def test_expert_norm_catches_wrong_expert():
    y, scale, ends = _case(1300, 2048, 256, seed=0)
    expected = np.asarray(_reference(y, scale, ends).astype(jnp.float32))
    with pltpu.force_tpu_interpret_mode():
        got = np.asarray(
            expert_norm.expert_norm_rows(y, scale, ends + 1, eps=_EPS).astype(
                jnp.float32
            )
        )
    assert np.abs(got[:1300] - expected[:1300]).max() > 1e-2


def test_fits():
    scale = jnp.zeros((16, 8192), jnp.float32)
    assert expert_norm.fits(jnp.zeros((65536, 8192), jnp.bfloat16), scale)
    assert not expert_norm.fits(jnp.zeros((256, 8192), jnp.bfloat16), scale)
    assert not expert_norm.fits(jnp.zeros((65536, 8192), jnp.float32), scale)
