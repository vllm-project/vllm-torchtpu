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
"""The combine kernel's landed variant (build arg ``landed=True``) gives the
default per-row DMA path's output bit for bit; ``landed`` defaults off.

Runs the Pallas kernels in TPU interpret mode on CPU.
"""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_moe.v2 import kernel


def test_landed_defaults_off():
    params = inspect.signature(kernel._build_combine_kernel).parameters
    assert params["landed"].default is False


@pytest.mark.parametrize("topk", [2, 4])
def test_landed_matches_the_row_dma_path(monkeypatch, topk):
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    t_local, hidden, lane_blocks, recv_rows = 256, 256, 2, 640
    rng = np.random.default_rng(topk)
    arrivals = jnp.asarray(
        rng.standard_normal((recv_rows, lane_blocks, 128)), dtype=jnp.float32
    )
    pos = jnp.asarray(rng.integers(0, recv_rows, (t_local, topk)), dtype=jnp.int32)
    coef = jnp.asarray(rng.standard_normal((t_local, topk)), dtype=jnp.float32)
    args = dict(
        t_local=t_local,
        topk=topk,
        hidden=hidden,
        lane_blocks=lane_blocks,
        wire_dtype=jnp.float32,
        out_dtype=jnp.bfloat16,
    )
    names = []
    pallas_call = kernel.pl.pallas_call

    def recording_pallas_call(*a, **kw):
        names.append(kw.get("name", ""))
        return pallas_call(*a, **kw)

    monkeypatch.setattr(kernel.pl, "pallas_call", recording_pallas_call)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        default = kernel._build_combine_kernel(**args)(arrivals, coef, pos)
        landed = kernel._build_combine_kernel(**args, landed=True)(arrivals, coef, pos)
        jax.block_until_ready((default, landed))
    # The landed build fits here, so it really ran its own kernel.
    assert any(n.startswith("moe_v2_combine_landed_") for n in names)
    np.testing.assert_array_equal(
        np.asarray(landed, dtype=np.float32), np.asarray(default, dtype=np.float32)
    )
    rows = np.asarray(arrivals).reshape(recv_rows, hidden)[np.asarray(pos)]
    expected = (rows * np.asarray(coef)[..., None]).sum(axis=1)
    np.testing.assert_allclose(
        np.asarray(default, dtype=np.float32), expected, rtol=1e-2, atol=1e-2
    )
