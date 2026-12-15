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
"""The TPU norms multiply by a prepared fp32 weight, bit-identical to upstream."""

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNormGated
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from vllm_torchtpu.layers.adapter.layernorm import (
    F32_WEIGHT_BUFFER,
    TpuGemmaRMSNorm,
    TpuRMSNormGated,
)

HIDDEN, GROUP, TOKENS = 256, 64, 16


@pytest.fixture(autouse=True)
def _host_vllm_config():
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


def _randn(*shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator).to(torch.bfloat16)


def _loaded(norm, seed=0):
    """Loads a random bf16 weight and finishes the load as vLLM's loaders do."""
    norm.weight.data.copy_(_randn(*norm.weight.shape, seed=seed) * 0.3)
    finalize_model_weights(torch.nn.Sequential(norm))
    return norm


def _gemma():
    return GemmaRMSNorm(HIDDEN, eps=1e-6).to(torch.bfloat16)


def _gated():
    return RMSNormGated(
        HIDDEN, eps=1e-6, group_size=GROUP, norm_before_gate=True, dtype=torch.bfloat16
    )


def test_upstream_norms_build_the_tpu_classes():
    gemma, gated = _gemma(), _gated()
    assert type(gemma) is TpuGemmaRMSNorm
    assert type(gated) is TpuRMSNormGated
    for norm in (gemma, gated):
        # The checkpoint and weight-sync manifests address the bf16 weight only.
        assert norm.weight.dtype == torch.bfloat16
        assert list(norm.state_dict()) == ["weight"]


@pytest.mark.parametrize("make_norm", [_gemma, _gated], ids=["gemma", "gated"])
def test_forward_before_load_raises(make_norm):
    norm = make_norm()
    with pytest.raises(RuntimeError, match="process_weights_after_loading"):
        norm.forward_native(_randn(TOKENS, HIDDEN, seed=1))


@pytest.mark.parametrize("with_residual", [False, True])
@torch.no_grad()
def test_gemma_matches_upstream_bitwise(with_residual):
    norm = _loaded(_gemma())
    prepared = getattr(norm, F32_WEIGHT_BUFFER)
    assert prepared.dtype == torch.float32
    assert torch.equal(prepared, norm.weight.float() + 1.0)
    args = [_randn(TOKENS, HIDDEN, seed=1)]
    if with_residual:
        args.append(_randn(TOKENS, HIDDEN, seed=2))
    out = norm.forward_native(*[a.clone() for a in args])
    ref = GemmaRMSNorm.forward_native(norm, *[a.clone() for a in args])
    for got, want in zip(*(t if with_residual else (t,) for t in (out, ref))):
        assert torch.equal(got, want)


@torch.no_grad()
def test_gated_matches_upstream_bitwise():
    norm = _loaded(_gated())
    assert torch.equal(getattr(norm, F32_WEIGHT_BUFFER), norm.weight.float())
    x, z = _randn(TOKENS, HIDDEN, seed=1), _randn(TOKENS, HIDDEN, seed=2)
    assert torch.equal(
        norm.forward_native(x, z), RMSNormGated.forward_native(norm, x, z)
    )


@torch.no_grad()
def test_weight_update_rebuilds_the_multiplier():
    norm = _loaded(_gemma(), seed=0)
    _loaded(norm, seed=3)
    assert torch.equal(getattr(norm, F32_WEIGHT_BUFFER), norm.weight.float() + 1.0)
