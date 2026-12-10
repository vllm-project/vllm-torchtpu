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
"""TpuRMSNorm hands the providers a load-time FP32 weight, bit-equal to upstream."""

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.config.kernel import IrOpPriorityConfig
from vllm.model_executor.layers.layernorm import RMSNorm

from vllm_torchtpu.layers.adapter.layernorm import TpuRMSNorm
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

EPS = 1e-6
NATIVE = IrOpPriorityConfig.with_default(["native"])
# CustomOp.__init__ reads the compilation config to pick its forward.
_CONFIG = VllmConfig(device_config=DeviceConfig(device="cpu"))


@pytest.fixture
def tpu_priority():
    TpuPlatform.import_ir_kernels()
    return TpuPlatform.get_default_ir_op_priority(vllm_config=None)


def _norm(hidden: int = 256) -> TpuRMSNorm:
    # CustomOp.__new__ builds the registered OOT class for `RMSNorm(...)` too.
    with set_current_vllm_config(_CONFIG):
        norm = RMSNorm(hidden, EPS, dtype=torch.bfloat16)
    assert isinstance(norm, TpuRMSNorm)
    g = torch.Generator().manual_seed(0)
    norm.weight.data.copy_(1.0 + 0.3 * torch.randn(hidden, generator=g))
    return norm


def _upstream(norm: TpuRMSNorm, *args: torch.Tensor):
    return RMSNorm.forward_native(norm, *args)


def _inputs(hidden: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    x = torch.randn(16, hidden, generator=g).to(torch.bfloat16)
    residual = torch.randn(16, hidden, generator=g).to(torch.bfloat16)
    return x, residual


def test_fp32_weight_is_bit_equal_under_the_tpu_providers(tpu_priority):
    tpu = _norm()
    x, residual = _inputs()
    with tpu_priority.set_priority():
        tpu.process_weights_after_loading()
        assert tpu.weight_fp32.dtype == torch.float32
        assert torch.equal(tpu.weight_fp32, tpu.weight.float())
        assert torch.equal(tpu.forward_native(x), _upstream(tpu, x))
        out, res = tpu.forward_native(x.clone(), residual.clone())
        ref_out, ref_res = _upstream(tpu, x.clone(), residual.clone())
    assert torch.equal(out, ref_out) and torch.equal(res, ref_res)


def test_reload_rederives_the_fp32_weight(tpu_priority):
    tpu = _norm()
    with tpu_priority.set_priority():
        tpu.process_weights_after_loading()
        tpu.weight.data.mul_(2)
        tpu.process_weights_after_loading()
    assert torch.equal(tpu.weight_fp32, tpu.weight.float())


def test_native_provider_keeps_the_checkpoint_dtype_weight():
    tpu = _norm()
    x, _ = _inputs()
    with NATIVE.set_priority():
        tpu.process_weights_after_loading()
        assert tpu.weight_fp32 is None
        assert torch.equal(tpu.forward_native(x), _upstream(tpu, x))


def test_fp32_or_weightless_norms_derive_nothing(tpu_priority):
    with set_current_vllm_config(_CONFIG):
        fp32 = TpuRMSNorm(256, EPS, dtype=torch.float32)
        weightless = TpuRMSNorm(256, EPS, has_weight=False)
    with tpu_priority.set_priority():
        for norm in (fp32, weightless):
            norm.process_weights_after_loading()
            assert norm.weight_fp32 is None
    assert "weight_fp32" not in fp32.state_dict()
