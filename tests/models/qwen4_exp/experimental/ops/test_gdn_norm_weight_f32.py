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
"""VLLM_TPU_GDN_NORM_WEIGHT_F32: the GDN gated norm's weight becomes float32 at
load, the norm's output is unchanged, and the compile cache is keyed only when
the knob is on."""

import pytest
import torch
from vllm.model_executor.layers.layernorm import RMSNormGated

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.qwen4_exp.experimental.ops import gdn_attention_op as op

ENV = op.NORM_WEIGHT_F32_ENV


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    return monkeypatch


def _layer(hidden=256):
    layer = object.__new__(op.VllmGatedDeltaNetAttention)
    torch.nn.Module.__init__(layer)
    layer.conv1d = torch.nn.Module()
    layer.conv1d.weight = torch.nn.Parameter(
        torch.randn(hidden, 1, 4, dtype=torch.bfloat16), requires_grad=False
    )
    layer.norm = torch.nn.Module()
    layer.norm.weight = torch.nn.Parameter(
        torch.randn(hidden, dtype=torch.bfloat16), requires_grad=False
    )
    return layer


def test_parse(env):
    assert op.norm_weight_f32() is False
    for value, want in (("", False), ("0", False), ("1", True)):
        env.setenv(ENV, value)
        assert op.norm_weight_f32() is want
    env.setenv(ENV, "yes")
    with pytest.raises(ValueError):
        op.norm_weight_f32()


def test_off_keeps_the_loaded_dtype(env):
    layer = _layer()
    layer.process_weights_after_loading()
    assert layer.norm.weight.dtype == torch.bfloat16


def test_on_holds_float32_with_the_same_values(env):
    env.setenv(ENV, "1")
    layer = _layer()
    before = layer.norm.weight.detach().clone()
    layer.process_weights_after_loading()
    assert isinstance(layer.norm.weight, torch.nn.Parameter)
    assert layer.norm.weight.dtype == torch.float32
    assert torch.equal(layer.norm.weight.to(torch.bfloat16), before)


def test_norm_output_is_the_same(env):
    torch.manual_seed(0)
    x = torch.randn(8, 4, 128, dtype=torch.bfloat16)
    z = torch.randn(8, 4, 128, dtype=torch.bfloat16)
    w = torch.randn(128, dtype=torch.bfloat16)

    def norm(weight):
        return RMSNormGated.forward_static(
            x, z, weight, 1e-6, x.dtype, norm_before_gate=True, activation="silu"
        )

    out_bf16, out_f32 = norm(w), norm(w.float())
    assert out_f32.dtype == torch.bfloat16
    assert torch.equal(out_f32, out_bf16)


def test_compile_cache_key_only_when_on(env):
    for value in (None, "", "0"):
        if value is not None:
            env.setenv(ENV, value)
        assert ENV not in tpu_compiler._tpu_compile_env_factors()
    env.setenv(ENV, "1")
    assert tpu_compiler._tpu_compile_env_factors()[ENV] == "1"
