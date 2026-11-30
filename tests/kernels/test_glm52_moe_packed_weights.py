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
"""Check both DMA tiles of the gate/up checkpoint against separate buffers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.glm52_moe.kernel import (
    FusedMoEBlockConfig,
    fused_ep_moe_v2,
)

pytestmark = [pytest.mark.tpu_test, pytest.mark.multichip]


def test_packed_gate_up_matches_separate_weights():
    devices = jax.devices()
    ep = 4
    if devices[0].platform != "tpu" or len(devices) < ep:
        pytest.skip("requires four TPU logical devices")
    mesh = jax.sharding.Mesh(np.array(devices[:ep]), ("ep",))
    tokens, experts, hidden, inter = ep * 24, 16, 512, 2048
    rng = np.random.default_rng(321)

    def values(shape, dtype):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32), dtype=dtype)

    rows = values((tokens, hidden), jnp.bfloat16)
    w13 = values((experts, hidden, 2 * inter), jnp.float8_e4m3fn)
    down = values((experts, inter, hidden), jnp.float8_e4m3fn)
    weights, ids = jax.lax.top_k(values((tokens, experts), jnp.float32), 8)
    kwargs = dict(
        rank=jnp.arange(ep, dtype=jnp.int32)[:, None],
        w1_scale=jnp.full((experts, 1, 1, inter), 0.02),
        w2_scale=jnp.full((experts, 1, 1, hidden), 0.03),
        w3_scale=jnp.full((experts, 1, 1, inter), 0.04),
        enable_act_quant=True,
        direct_scaled_dot=True,
        dp_axis_name="ep",
        block_config=FusedMoEBlockConfig(bt=24, bf=1024, btc=40, bse=512, bts=40),
    )
    gate, up = jnp.split(w13, 2, axis=-1)
    weights = jax.nn.softmax(weights)
    ref = fused_ep_moe_v2(mesh, rows, gate, down, up, weights, ids, 8, **kwargs)
    actual = fused_ep_moe_v2(mesh, rows, w13, down, None, weights, ids, 8, **kwargs)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(ref))
