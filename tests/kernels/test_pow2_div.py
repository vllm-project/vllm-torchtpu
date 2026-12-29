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
"""`pow2_div` must agree with `//` and `%` for every int32 sign."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import pow2_div

_X = np.concatenate(
    [
        np.arange(-1100, 1100),
        np.array([np.iinfo(np.int32).min, np.iinfo(np.int32).max]),
    ]
).astype(np.int32)


@pytest.mark.parametrize("d", [1, 2, 4, 128, 256, 1024, 3, 12, 1000])
def test_matches_floor_division_and_modulo(d):
    x = jnp.asarray(_X)
    np.testing.assert_array_equal(pow2_div.floor_div(x, d), _X // d)
    np.testing.assert_array_equal(pow2_div.floor_mod(x, d), _X % d)


@pytest.mark.parametrize("d", [0, -4])
def test_rejects_a_divisor_that_is_not_positive(d):
    with pytest.raises(ValueError, match="positive"):
        pow2_div.floor_div(jnp.int32(5), d)
