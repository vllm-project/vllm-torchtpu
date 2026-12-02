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
"""The block-major scorer's paired head sums of a four-row sequence write the
bits of one butterfly a row (Pallas TPU interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_decode

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_paired_sums_write_the_butterflys_bits(seed):
    rng = np.random.default_rng(seed)
    scale = np.exp(rng.uniform(-20, 20, (4, 8, 128)))
    partials = (rng.standard_normal((4, 8, 128)) * scale).astype(np.float32)

    def kernel(partials_ref, butterfly_ref, paired_ref):
        rows = [partials_ref[r] for r in range(4)]
        butterfly_ref[...] = dsa_decode._butterfly([rows[r % 4] for r in range(8)])
        paired_ref[...] = dsa_decode._paired_sums(dsa_decode._pair_rows(rows))

    out = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    call = pl.pallas_call(kernel, out_shape=(out, out), interpret=True)
    butterfly, paired = call(jnp.asarray(partials))
    np.testing.assert_array_equal(
        np.asarray(paired).view(np.uint32), np.asarray(butterfly).view(np.uint32)
    )
