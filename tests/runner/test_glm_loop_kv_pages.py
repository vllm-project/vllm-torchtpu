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
"""Global SWA retention across GLM Loop PP4 stages with different layers."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.layers.adapter.attention import (
    PallasMLAttentionBackend,
    VllmTPUDeepseekV32IndexerBackend,
)
from vllm_torchtpu.models.vllm.glm_loop.layout import glm_loop_pp4_phases
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager


def _stage_specs(rank: int, count: int = 18):
    specs = {}
    window = range(54, 82) if count == 106 else range(10, 16)
    anchors = (
        {0, 1, 2, 4, 8, 16}
        if count == 18
        else {0, 1, *range(2, 54, 4), *range(82, 106, 4)}
    )
    for phase in glm_loop_pp4_phases(rank, count):
        for slot in phase:
            if slot in anchors:
                index = MLAAttentionSpec(
                    block_size=1024, num_kv_heads=1, head_size=129, dtype=torch.uint8
                )
                specs[f"index.{slot}"] = (
                    VllmTPUDeepseekV32IndexerBackend.customize_spec(index)
                )
            mla = dict(
                block_size=1024,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.float8_e4m3fn,
                cache_dtype_str="fp8",
            )
            specs[f"mla.{slot}"] = (
                SlidingWindowMLASpec(**mla, sliding_window=128)
                if slot in window
                else MLAAttentionSpec(**mla)
            )
    return specs


def _manager(folded: bool, swa: bool):
    config = SimpleNamespace(
        additional_config={"loop_kv_cache_swa": swa},
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC
        ),
    )
    return KVCacheManager(SimpleNamespace(vllm_config=config, _glm_loop_pp=folded))


@pytest.mark.parametrize(
    ("count", "window"), [(18, range(10, 16)), (106, range(54, 82))]
)
def test_pp4_global_planner_retains_window_layers(count: int, window: range) -> None:
    manager = _manager(folded=True, swa=True)
    merged = {}
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups", return_value=None
    ):
        for rank in range(4):
            merged.update(
                manager._pad_native_attention_regions(
                    _stage_specs(rank, count), PallasMLAttentionBackend
                )
            )
        groups = get_kv_cache_groups(manager.runner.vllm_config, merged)
    assert {
        name
        for g in groups
        if isinstance(g.kv_cache_spec, SlidingWindowMLASpec)
        for name in g.layer_names
    } == {f"mla.{i}" for i in window}
    expected = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        1024, 1, 576, torch.float8_e4m3fn
    ) + VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes(
        1024, 1, 129, torch.uint8
    )
    assert {spec.page_size_bytes for spec in merged.values()} == {expected}


@pytest.mark.parametrize(("folded", "swa"), [(False, True), (True, False)])
def test_non_folded_or_full_kv_keeps_native_pages(folded: bool, swa: bool) -> None:
    manager = _manager(folded, swa)
    specs = _stage_specs(0)
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups", return_value=None
    ):
        assert (
            manager._pad_native_attention_regions(specs, PallasMLAttentionBackend)
            == specs
        )


@pytest.mark.parametrize(
    ("count", "window", "loop_layers"),
    [(18, range(10, 16), 6), (106, range(54, 82), 28)],
)
def test_pp4_global_planner_uniform_sparse_pages_with_loop_sources(
    count: int, window: range, loop_layers: int
) -> None:
    """Folded PP4 middle stages with dual-bank ``loop_source_layer_name`` links
    must keep the exact same sparse-MLA + indexer page size as outer stages so
    global HMA planning retains SWA-128 without cross-stage page-size skew."""
    merged = {}
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups", return_value=None
    ):
        for rank in range(4):
            stage_specs = _stage_specs(rank, count)
            sparse_mla_layers = {
                name for name in stage_specs if name.startswith("mla.")
            }
            static_ctx = {
                name: SimpleNamespace(
                    loop_source_layer_name=(
                        f"mla.{int(name.split('.')[1]) - loop_layers}"
                        if name.startswith("mla.") and int(name.split(".")[1]) in window
                        else None
                    )
                )
                for name in stage_specs
            }
            manager = _manager(folded=True, swa=True)
            manager.runner.vllm_config.compilation_config = SimpleNamespace(
                static_forward_context=static_ctx
            )
            merged.update(
                manager._pad_native_attention_regions(
                    stage_specs,
                    PallasMLAttentionBackend,
                    sparse_mla_layers=sparse_mla_layers,
                )
            )
        groups = get_kv_cache_groups(manager.runner.vllm_config, merged)

    assert {
        name
        for g in groups
        if isinstance(g.kv_cache_spec, SlidingWindowMLASpec)
        for name in g.layer_names
    } == {f"mla.{i}" for i in window}
    sparse_mla_bytes = sum(
        math.prod(s.shape) * s.torch_dtype.itemsize
        for s in PallasMLAttentionBackend.get_sparse_kv_cache_specs(
            1, 1024, 576, torch.float8_e4m3fn
        )
    )
    indexer_bytes = VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes(
        1024, 1, 129, torch.uint8
    )
    assert {spec.page_size_bytes for spec in merged.values()} == {
        sparse_mla_bytes + indexer_bytes
    }
