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
"""TPU_DSPARK_MARKOV_KERNEL_LANES (ported 1a0c78ac72): fault control of the
bitwise reference comparison in tests/kernels/test_dspark_markov_argmax.py
(8 simulated CPU devices, set before jax is imported)."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("jax")


def test_markov_lanes_fault_control():
    """The LANES kernel equals the reference, and the same comparison
    catches perturbed draft logits."""
    from tests.kernels import test_dspark_markov_argmax as t

    vs, rows = 4000, 3
    lg, w1, w2, p0 = t._inputs(rows, vs, seed=3, tie_heavy=False)
    out = t._run(lg, w1, w2, p0, vs, lanes=True)
    np.testing.assert_array_equal(out[0], t._reference(lg, w1, w2, p0, vs))
    lg_bad = lg + np.random.default_rng(1).integers(-3, 4, lg.shape)
    assert not np.array_equal(out[0], t._reference(lg_bad, w1, w2, p0, vs))
