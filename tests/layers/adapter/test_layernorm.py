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
"""Load-time FP32 RMSNorm weights reproduce vLLM's norms bit for bit."""

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNormGated

from vllm_torchtpu.layers.adapter import layernorm as tpu_norm

HIDDEN = 256


@pytest.fixture(autouse=True)
def _vllm_config():
    # CustomOp.__init__ reads the compilation config to pick its forward.
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


@pytest.fixture
def bf16_default():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    yield
    torch.set_default_dtype(prev)


def _load(param: torch.nn.Parameter, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    param.data.copy_(0.3 * torch.randn(param.shape, generator=g))


def _inputs(*shapes: tuple[int, ...]) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    return [torch.randn(s, generator=g).to(torch.bfloat16) for s in shapes]


def test_oot_classes_registered():
    assert op_registry_oot["GemmaRMSNorm"] is tpu_norm.TpuGemmaRMSNorm
    assert op_registry_oot["RMSNormGated"] is tpu_norm.TpuRMSNormGated


@pytest.mark.usefixtures("bf16_default")
def test_gemma_rms_norm_matches_upstream():
    norm = GemmaRMSNorm(HIDDEN, eps=1e-6)
    assert isinstance(norm, tpu_norm.TpuGemmaRMSNorm)
    _load(norm.weight, seed=0)
    norm.process_weights_after_loading()
    assert norm.weight_plus_one.dtype == torch.float32

    x, residual = _inputs((8, HIDDEN), (8, HIDDEN))
    assert torch.equal(norm(x), GemmaRMSNorm.forward_native(norm, x))
    out, res = norm(x, residual)
    ref_out, ref_res = GemmaRMSNorm.forward_native(norm, x, residual)
    assert torch.equal(out, ref_out)
    assert torch.equal(res, ref_res)


@pytest.mark.usefixtures("bf16_default")
@pytest.mark.parametrize("norm_before_gate", [True, False])
def test_rms_norm_gated_matches_upstream(norm_before_gate: bool):
    norm = RMSNormGated(HIDDEN, eps=1e-6, norm_before_gate=norm_before_gate)
    assert isinstance(norm, tpu_norm.TpuRMSNormGated)
    _load(norm.weight, seed=0)
    norm.process_weights_after_loading()
    assert norm.weight_fp32.dtype == torch.float32

    x, z = _inputs((8, 4, HIDDEN), (8, 4, HIDDEN))
    assert torch.equal(norm(x, z), RMSNormGated.forward_native(norm, x, z))
    assert torch.equal(norm(x), RMSNormGated.forward_native(norm, x))


@pytest.mark.usefixtures("bf16_default")
def test_reload_refreshes_derived_weight():
    norm = GemmaRMSNorm(HIDDEN)
    gated = RMSNormGated(HIDDEN)
    for module in (norm, gated):
        _load(module.weight, seed=0)
        module.process_weights_after_loading()
        _load(module.weight, seed=2)
        module.process_weights_after_loading()
    assert torch.equal(norm.weight_plus_one, norm.weight.float() + 1.0)
    assert torch.equal(gated.weight_fp32, gated.weight.float())


def test_derived_weights_stay_out_of_state_dict():
    assert set(GemmaRMSNorm(HIDDEN).state_dict()) == {"weight"}
    assert set(RMSNormGated(HIDDEN).state_dict()) == {"weight"}
