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
"""vp_topp_cand_mass: the top-p candidate masses of the vocabulary-parallel verify.

The threshold search compares these masses with top_p. Against float64 they
must sit within f32 accumulation error, a bound tight enough that a `>` in
place of `>=` fails it."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import vp_spec_verify_pallas as vp

# Pallas TPU kernel (no CPU interpret mode): off the CPU unit-test lane.
pytestmark = pytest.mark.tpu_test

RTOL = 2e-6


def _inputs(m, n_pad, num_cand, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.standard_normal((m, n_pad)) * 3.0
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p = (p / (8.0 * p.sum(-1, keepdims=True))).astype(np.float32)
    # Thresholds on element values, so `>=` and `>` keep different sets.
    q = np.sort(p, axis=-1)
    cols = np.linspace(n_pad // 2, n_pad - 2, num_cand).astype(int)
    return jnp.asarray(p), jnp.asarray(q[:, cols].T)


def _f64(p, thr):
    p = np.asarray(p, np.float64)
    return np.stack(
        [np.where(p >= t[:, None], p, 0.0).sum(-1) for t in np.asarray(thr)]
    )


def _masses(p, thr):
    return np.asarray(vp.vp_topp_cand_mass(p, thr))


# n_pad 19456: the GLM-5.2 shard at TP8. 96 rows: the served decode bucket.
@pytest.mark.parametrize("m", [5, 96])
@pytest.mark.parametrize("n_pad", [256, 1280, 19456])
@pytest.mark.parametrize("num_cand", [1, 7, 15])
def test_cand_mass_matches_float64(m, n_pad, num_cand):
    p, thr = _inputs(m, n_pad, num_cand)
    np.testing.assert_allclose(_masses(p, thr), _f64(p, thr), rtol=RTOL)


def test_cand_mass_at_the_largest_shape():
    # The longest unrolled row and the most candidates the wrapper admits.
    p, thr = _inputs(96, vp.MAX_N_PAD, vp.MAX_CAND)
    np.testing.assert_allclose(_masses(p, thr), _f64(p, thr), rtol=RTOL)


def test_float64_check_rejects_a_strict_compare():
    p, thr = _inputs(96, 19456, 7)
    strict = _masses(p, jnp.nextafter(thr, jnp.inf))
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(strict, _f64(p, thr), rtol=RTOL)
