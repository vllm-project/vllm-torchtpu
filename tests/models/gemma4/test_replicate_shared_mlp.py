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
"""Unit tests for Gemma 4 26B replicated shared MLP gating and numerical parity."""

import jax.experimental.pallas.tpu as pltpu
import pytest
import torch
import torch.nn.functional as F

from vllm_torchtpu.models.gemma4 import patch as gemma4_patch


def test_should_replicate_gemma4_shared_mlp_gates_by_chip_and_regime():
    # TPU v6e: wins on both decode (B=64, 1.10x) and prefill (T=8192, 1.19x).
    assert gemma4_patch.should_replicate_gemma4_shared_mlp(
        64, pltpu.ChipVersion.TPU_V6E, intermediate_size=2112, tp_size=8
    )
    assert gemma4_patch.should_replicate_gemma4_shared_mlp(
        8192, pltpu.ChipVersion.TPU_V6E, intermediate_size=2112, tp_size=8
    )

    # TPU v7x: gated off on decode (B=64 regressed 0.895x), enabled on prefill.
    for decode_b in (1, 16, 64, 128, 255):
        assert not gemma4_patch.should_replicate_gemma4_shared_mlp(
            decode_b, pltpu.ChipVersion.TPU_7X, intermediate_size=2112, tp_size=8
        )
    for prefill_t in (256, 1024, 8192):
        assert gemma4_patch.should_replicate_gemma4_shared_mlp(
            prefill_t, pltpu.ChipVersion.TPU_7X, intermediate_size=2112, tp_size=8
        )

    # Large dense MLP (e.g. 31B F=21504), lane-aligned F=2048, TP=1, or v5p -> False.
    assert not gemma4_patch.should_replicate_gemma4_shared_mlp(
        8192, pltpu.ChipVersion.TPU_7X, intermediate_size=21504, tp_size=8
    )
    assert not gemma4_patch.should_replicate_gemma4_shared_mlp(
        8192, pltpu.ChipVersion.TPU_V6E, intermediate_size=2048, tp_size=8
    )
    assert not gemma4_patch.should_replicate_gemma4_shared_mlp(
        8192, pltpu.ChipVersion.TPU_V6E, intermediate_size=2112, tp_size=1
    )
    assert not gemma4_patch.should_replicate_gemma4_shared_mlp(
        8192, pltpu.ChipVersion.TPU_V5P, intermediate_size=2112, tp_size=8
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_replicated_shared_mlp_matches_tp_sharded_all_reduce(
    dtype: torch.dtype, tp_size: int
):
    gen = torch.Generator().manual_seed(17 + tp_size)
    batch, hidden, inter = 16, 64, 16 * tp_size
    x = torch.randn(batch, hidden, generator=gen, dtype=dtype) * 0.2
    w_gate = torch.randn(inter, hidden, generator=gen, dtype=dtype) * 0.1
    w_up = torch.randn(inter, hidden, generator=gen, dtype=dtype) * 0.1
    w_down = torch.randn(hidden, inter, generator=gen, dtype=dtype) * 0.1

    f_local = inter // tp_size
    gate_up_shards = []
    down_shards = []
    tp_partials = []
    for r in range(tp_size):
        s, e = r * f_local, (r + 1) * f_local
        gu_r = torch.cat([w_gate[s:e], w_up[s:e]], dim=0)
        dn_r = w_down[:, s:e]
        gate_up_shards.append(gu_r)
        down_shards.append(dn_r)
        g_r, u_r = F.linear(x, gu_r).chunk(2, dim=-1)
        tp_partials.append(F.linear(F.gelu(g_r, approximate="tanh") * u_r, dn_r))
    tp_ref = sum(tp_partials)

    gu_full, dn_full = gemma4_patch.gather_replicated_shared_mlp_weights(
        gate_up_shards, down_shards
    )
    got = gemma4_patch.replicated_gemma4_shared_mlp_forward(x, gu_full, dn_full)

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(got, tp_ref, atol=tol, rtol=tol)
