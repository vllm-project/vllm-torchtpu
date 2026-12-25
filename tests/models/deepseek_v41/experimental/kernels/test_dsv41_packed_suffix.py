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
"""extract_packed_suffix returns the last words of the packed buffer, unchanged."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.kernels.packed_suffix import (
    extract_packed_suffix,
)

pytestmark = pytest.mark.tpu_test


@pytest.mark.parametrize("num_words", [1, 127, 128, 300, 1024])
def test_suffix_equals_the_flat_tail(num_words):
    if jax.default_backend() != "tpu":
        pytest.skip("Pallas TPU kernel")
    rng = np.random.default_rng(num_words)
    packed = rng.integers(-(2**31), 2**31 - 1, (8, 256), dtype=np.int32)
    got = jax.jit(extract_packed_suffix, static_argnums=1)(
        jnp.asarray(packed), num_words
    )
    np.testing.assert_array_equal(
        np.asarray(got), packed.reshape(-1)[-num_words:][None]
    )
