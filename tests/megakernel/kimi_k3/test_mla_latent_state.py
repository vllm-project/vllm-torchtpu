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
"""The stage MLA latent state write (prefill_stage.make_mla_latent_state_put,
Pallas TPU interpret mode on the CPU) leaves the family's bits as the
dynamic_update_slice of the latents at every slot."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh

from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_stage

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("slot", [0, 2])
@pytest.mark.parametrize("pieces", [3, 2 * prefill_stage.MLA_LATENT_STATE_DEPTH + 1])
def test_latent_state_put_matches_the_update_slice(slot, pieces):
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("k3_sp",))
    window = pieces * prefill_stage.MLA_LATENT_STATE_ROWS
    rng = np.random.default_rng(slot)
    family = jnp.asarray(rng.standard_normal((1, 3, window, 576)), jnp.bfloat16)
    latent = jnp.asarray(rng.standard_normal((1, window, 576)), jnp.bfloat16)
    put = prefill_stage.make_mla_latent_state_put(mesh, seq_len=window)
    with pltpu.force_tpu_interpret_mode():
        got = jax.jit(put)(family, latent, jnp.int32(slot))
    want = prefill_stage._put_state(family, latent, slot)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
    )
