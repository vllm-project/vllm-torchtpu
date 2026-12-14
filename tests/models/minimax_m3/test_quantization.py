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
"""MiniMax M3's swigluoai_uninterleave MoE activation and its install patch."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.layers.adapter import fused_moe
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedFusedMoEMethod,
)
from vllm_torchtpu.models.minimax_m3 import patch
from vllm_torchtpu.models.minimax_m3.adapter import quantization

_SWIGLUOAI = {"swiglu_alpha": 1.702, "swiglu_limit": 7.0, "swiglu_beta": 1.0}


def _vllm_config(**additional_config):
    return SimpleNamespace(additional_config=additional_config)


@pytest.mark.parametrize("key", sorted(_SWIGLUOAI))
def test_resolve_tpu_activation_refuses_other_constants(key):
    method = VllmUnquantizedFusedMoEMethod.__new__(VllmUnquantizedFusedMoEMethod)
    config = SimpleNamespace(**{**_SWIGLUOAI, key: 2.0})
    layer = SimpleNamespace(activation="swigluoai_uninterleave", moe_config=config)
    with pytest.raises(NotImplementedError, match="swigluoai_uninterleave"):
        quantization.resolve_tpu_activation(method, layer)


def test_patch_installs_only_for_minimax_m3(monkeypatch):
    # Seed monkeypatch with the pristine (unpatched) class state so its
    # teardown restores exactly that, regardless of what the patch mutates.
    base_resolve = VllmUnquantizedFusedMoEMethod._resolve_tpu_activation
    base_pwal = VllmUnquantizedFusedMoEMethod.__dict__["process_weights_after_loading"]
    monkeypatch.setattr(
        VllmUnquantizedFusedMoEMethod, "_resolve_tpu_activation", base_resolve
    )
    monkeypatch.setattr(
        VllmUnquantizedFusedMoEMethod,
        "process_weights_after_loading",
        base_pwal,
    )
    monkeypatch.setattr(
        VllmUnquantizedFusedMoEMethod,
        patch._PATCHED_ATTR,
        False,
        raising=False,
    )
    monkeypatch.setattr(
        fused_moe, "get_current_vllm_config_or_none", lambda: _vllm_config()
    )

    assert patch.maybe_patch_swigluoai_uninterleave(None) is False
    other = SimpleNamespace(architecture="Qwen3MoeForCausalLM")
    assert patch.maybe_patch_swigluoai_uninterleave(other) is False
    assert VllmUnquantizedFusedMoEMethod._resolve_tpu_activation is base_resolve

    minimax = SimpleNamespace(architecture="MiniMaxM3SparseForCausalLM")
    assert patch.maybe_patch_swigluoai_uninterleave(minimax) is None
    assert (
        VllmUnquantizedFusedMoEMethod._resolve_tpu_activation
        is quantization.resolve_tpu_activation
    )
    assert (
        VllmUnquantizedFusedMoEMethod.process_weights_after_loading
        is quantization.process_weights_after_loading
    )
    # Idempotent: a second call does not re-wrap an already-patched class.
    assert patch.maybe_patch_swigluoai_uninterleave(minimax) is None

    method = VllmUnquantizedFusedMoEMethod.__new__(VllmUnquantizedFusedMoEMethod)
    layer = SimpleNamespace(
        activation="swigluoai_uninterleave", moe_config=SimpleNamespace(**_SWIGLUOAI)
    )
    assert method._set_tpu_activation(layer) == "swigluoai"
