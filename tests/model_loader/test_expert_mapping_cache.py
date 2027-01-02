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
"""Unit tests for patch_expert_mapping_cache in model_loader_patches.py."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from vllm.model_executor.layers.fused_moe import routed_experts

from vllm_torchtpu import model_loader_patches as mlp


class _FakeRoutedLayer:
    def __init__(
        self, *, mutate_on_second: bool = False, is_act_and_mul: bool = True
    ) -> None:
        self.layer_name = "layers.0.mlp.experts"
        self.ckpt_gate_proj_name = "gate_proj"
        self.ckpt_down_proj_name = "down_proj"
        self.ckpt_up_proj_name = "up_proj"
        self.lora_base_layer_prefix = None
        self.moe_config = SimpleNamespace(
            num_experts=4,
            num_logical_experts=4,
            is_act_and_mul=is_act_and_mul,
        )
        self.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0)
        self.build_calls = 0
        self.mutate_on_second = mutate_on_second


def test_patch_expert_mapping_cache_reuses_mapping_and_index(monkeypatch):
    cls = routed_experts.RoutedExperts
    orig_get = cls.get_expert_mapping
    orig_idx = routed_experts._index_expert_mapping

    index_calls = 0

    def fake_get(self, *args, **kwargs):
        self.build_calls += 1
        if self.mutate_on_second and self.build_calls > 1:
            return [("changed", "w", 0, "0")]
        return [(f"e{i}", f"w{i}", i, "0") for i in range(self.moe_config.num_experts)]

    def fake_index(mapping):
        nonlocal index_calls
        index_calls += 1
        return {m[0]: m for m in mapping}

    monkeypatch.setattr(cls, "get_expert_mapping", fake_get)
    monkeypatch.setattr(routed_experts, "_index_expert_mapping", fake_index)
    monkeypatch.setattr(cls, "_tpu_expert_mapping_cache_patch", False, raising=False)

    mlp.patch_expert_mapping_cache()
    assert getattr(cls, "_tpu_expert_mapping_cache_patch", False) is True
    # Idempotent: calling again keeps the same wrapper.
    wrapped = cls.get_expert_mapping
    mlp.patch_expert_mapping_cache()
    assert cls.get_expert_mapping is wrapped

    layer = _FakeRoutedLayer()
    m1 = cls.get_expert_mapping(layer)
    # First hit verifies against a fresh build (build_calls becomes 2).
    m2 = cls.get_expert_mapping(layer)
    # Subsequent hits reuse cache without rebuilding.
    m3 = cls.get_expert_mapping(layer)
    assert m1 is m2 is m3
    assert layer.build_calls == 2

    idx1 = routed_experts._index_expert_mapping(m1)
    idx2 = routed_experts._index_expert_mapping(m3)
    assert idx1 is idx2
    assert index_calls == 1

    # Changing is_act_and_mul busts the cache key rather than returning stale mapping.
    layer.moe_config.is_act_and_mul = False
    m4 = cls.get_expert_mapping(layer)
    assert m4 is not m1
    assert layer.build_calls == 3

    # Detecting a mismatch on first verification raises RuntimeError.
    bad = _FakeRoutedLayer(mutate_on_second=True)
    cls.get_expert_mapping(bad)
    with pytest.raises(RuntimeError, match="changed between calls"):
        cls.get_expert_mapping(bad)

    # Restore class methods explicitly so monkeypatch cleanup is clean.
    assert orig_get is not None and orig_idx is not None


def test_patch_expert_mapping_cache_real_upstream_and_fallback(monkeypatch):
    """Exercises real RoutedExperts.get_expert_mapping and _index_expert_mapping,
    including call arguments in the cache key and the plain-list fallback."""
    cls = routed_experts.RoutedExperts
    orig_get = cls.get_expert_mapping
    orig_idx = routed_experts._index_expert_mapping
    monkeypatch.setattr(cls, "get_expert_mapping", orig_get)
    monkeypatch.setattr(routed_experts, "_index_expert_mapping", orig_idx)
    monkeypatch.setattr(cls, "_tpu_expert_mapping_cache_patch", False, raising=False)

    layer = object.__new__(cls)
    layer.layer_name = "layers.0.mlp.experts"
    layer.ckpt_gate_proj_name = "gate_proj"
    layer.ckpt_down_proj_name = "down_proj"
    layer.ckpt_up_proj_name = "up_proj"
    layer.lora_base_layer_prefix = None
    layer.moe_config = SimpleNamespace(
        num_experts=4,
        num_logical_experts=4,
        is_act_and_mul=True,
    )
    layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0)

    expected_default = orig_get(layer)
    expected_fused = orig_get(layer, include_fused=True)
    expected_index = orig_idx(expected_default)

    mlp.patch_expert_mapping_cache()

    m1 = layer.get_expert_mapping()
    m2 = layer.get_expert_mapping()
    m3 = layer.get_expert_mapping()
    assert m1 is m2 is m3
    assert list(m1) == expected_default
    assert routed_experts._index_expert_mapping(m1) == expected_index
    assert routed_experts._index_expert_mapping(m1) is (
        routed_experts._index_expert_mapping(m3)
    )

    # Call arguments (kwargs) produce a separate cached entry.
    m_fused = layer.get_expert_mapping(include_fused=True)
    assert m_fused is not m1
    assert list(m_fused) == expected_fused

    # Plain list falls back to upstream _index_expert_mapping.
    plain_index = routed_experts._index_expert_mapping(list(m1))
    assert plain_index == expected_index
    assert plain_index is not routed_experts._index_expert_mapping(m1)
