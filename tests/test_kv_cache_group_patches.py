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
"""KV cache grouping patches behind default-off shared features."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core import kv_cache_planning
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_torchtpu import kv_cache_group_patches as patches
from vllm_torchtpu import model_features


def _spec(block_size: int) -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )


@pytest.fixture
def planning(monkeypatch):
    """Restore the patched module attributes after each test."""
    for name in ("get_kv_cache_groups", "_get_packed_kv_cache_groups"):
        monkeypatch.setattr(kv_cache_planning, name, getattr(kv_cache_planning, name))
    return monkeypatch


@pytest.mark.parametrize("on", [False, True])
def test_pages_ordered_largest_first_only_with_the_feature(planning, on):
    small, large = _spec(16), _spec(64)
    assert small.page_size_bytes < large.page_size_bytes
    group = KVCacheGroupSpec(
        ["small", "large"],
        UniformTypeKVCacheSpecs(
            block_size=16, kv_cache_specs={"small": small, "large": large}
        ),
    )
    planning.setattr(kv_cache_planning, "get_kv_cache_groups", lambda c, s: [group])
    planning.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(kv_pages_largest_first=on),
    )
    patches.patch_kv_page_order()
    (out,) = kv_cache_planning.get_kv_cache_groups(SimpleNamespace(), {})
    expected = ["large", "small"] if on else ["small", "large"]
    assert out.layer_names == expected
    assert list(out.kv_cache_spec.kv_cache_specs) == expected


def test_packed_state_group_anchor_builds_the_fix(planning):
    original = kv_cache_planning._get_packed_kv_cache_groups
    patches.patch_packed_state_group_anchor()
    patched = kv_cache_planning._get_packed_kv_cache_groups
    if patched is original:
        pytest.skip("the pinned vLLM already rounds the packed state-group cap")
    assert patched._tpu_state_group_anchor_patch
    patches.patch_packed_state_group_anchor()  # idempotent
    assert kv_cache_planning._get_packed_kv_cache_groups is patched


@pytest.mark.parametrize("on", [False, True])
def test_packed_state_group_anchor_runs_the_fix_only_with_the_feature(planning, on):
    """The patch rebuilds the function with the block-stride rounding and
    calls the rebuilt one only with the feature on."""

    def _get_packed_kv_cache_groups(vllm_config, kv_cache_spec):
        anchor_bytes = 100
        bucketed = []
        groups = []
        for spec, page_size_layers, balanced in bucketed:
            groups.append(spec)
        return anchor_bytes

    planning.setattr(
        kv_cache_planning, "_get_packed_kv_cache_groups", _get_packed_kv_cache_groups
    )
    planning.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(packed_state_group_anchor=on),
    )
    patches.patch_packed_state_group_anchor()
    spec = {"layer": SimpleNamespace(block_stride_alignment=64)}
    # The rebuilt function rounds the anchor up to the 64-byte stride.
    assert kv_cache_planning._get_packed_kv_cache_groups(None, spec) == (
        128 if on else 100
    )
