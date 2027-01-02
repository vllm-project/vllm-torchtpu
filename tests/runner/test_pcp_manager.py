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
"""PCP manager config and layer validation, and KV workspace sizing."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MLAAttentionSpec

from vllm_torchtpu import envs
from vllm_torchtpu.layers.core.pcp_workspace import pcp_chunk_pages
from vllm_torchtpu.pcp_sharding_plan import PcpShardingPlanName
from vllm_torchtpu.platforms.pcp_validation import validate_pcp_manager_config
from vllm_torchtpu.runner.pcp.head_tail_sharding_plan import (
    HeadTailPcpShardingPlan,
    mla_kv_page_size,
)
from vllm_torchtpu.runner.pcp.manager import validate_pcp_manager_layers


def _manager(page_size, workspace_tokens=262144, dcp_size=8):
    return HeadTailPcpShardingPlan(
        pcp_size=4,
        pcp_rank=0,
        dcp_size=dcp_size,
        page_size=page_size,
        workspace_tokens=workspace_tokens,
        max_num_batched_tokens=4096,
        max_num_seqs=8,
    )


def _mla(block_size):
    return MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=576, dtype=torch.uint8
    )


def _config(*groups):
    """One KV cache group per argument: a spec for a one-layer group, or a
    `{layer_name: spec}` dict for a group of several layers."""
    kv_cache_groups = []
    for i, specs in enumerate(groups):
        if not isinstance(specs, dict):
            specs = {f"l{i}": specs}
        kv_cache_groups.append(
            KVCacheGroup.from_layers(
                {
                    name: FullAttentionManager.layer_config(spec)
                    for name, spec in specs.items()
                }
            )
        )
    return SimpleNamespace(kv_cache_groups=kv_cache_groups)


@pytest.mark.parametrize(
    "workspace_tokens, dcp_size", [(262144, 8), (1048576, 8), (1048576, 4), (8192, 8)]
)
def test_set_page_size_resizes_workspace(workspace_tokens, dcp_size):
    # `cache_config.block_size` (16) differs from the unified MLA page (1024).
    m = _manager(16, workspace_tokens, dcp_size)
    m.set_page_size(1024)
    assert m.page_size == 1024
    assert m.virtual_page_size == 1024 * dcp_size
    chunk_pages = pcp_chunk_pages(envs.TPU_PCP_KV_CHUNK_TOKENS, 1024, dcp_size)
    assert m.num_ws_pages % chunk_pages == 0
    # Covers the requested tokens, overshooting by less than one chunk.
    ws_tokens = m.num_ws_pages * m.virtual_page_size
    assert ws_tokens >= min(workspace_tokens, m.virtual_page_size)
    assert ws_tokens < max(workspace_tokens, m.virtual_page_size) + (
        chunk_pages * m.virtual_page_size
    )


def test_page_size_16_vs_1024_is_64x_workspace():
    # The pre-fix sizing: 262144 tokens at 16-token pages is 2048 workspace
    # pages, i.e. 16.7M tokens once each page really holds 1024 per rank.
    m = _manager(16)
    assert m.num_ws_pages == 2048
    m.set_page_size(1024)
    assert m.num_ws_pages == 32


def test_mla_kv_page_size_single_and_multi_layer_groups():
    assert mla_kv_page_size(_config(_mla(1024))) == 1024
    assert mla_kv_page_size(_config({"a": _mla(1024), "b": _mla(1024)})) == 1024
    # Non-MLA groups are ignored.
    full = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    assert mla_kv_page_size(_config(_mla(1024), full)) == 1024


@pytest.mark.parametrize("specs", [(), (_mla(1024), _mla(512))])
def test_mla_kv_page_size_requires_one_size(specs):
    with pytest.raises(ValueError, match="one MLA KV cache block size"):
        mla_kv_page_size(_config(*specs))


def _pcp_manager_config(max_model_len=8192, pcp_size=2, tp_size=4):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            use_mla=True,
            hf_text_config=SimpleNamespace(index_topk=2048),
            max_model_len=max_model_len,
            is_multimodal_model=False,
            runner_type="generate",
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=8,
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            is_moe_model=False,
            enable_expert_parallel=False,
            cp_kv_cache_interleave_size=4,
        ),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )


def test_max_model_len_must_fit_the_kv_workspace(monkeypatch):
    """One request's context must fit the workspace on its own; the runner
    chunks a step's split prefills to fit it otherwise."""
    monkeypatch.setattr(envs, "TPU_PCP_KV_WORKSPACE_TOKENS", 1 << 20)
    validate_pcp_manager_config(_pcp_manager_config(1 << 20))
    with pytest.raises(ValueError, match="TPU_PCP_KV_WORKSPACE_TOKENS"):
        validate_pcp_manager_config(_pcp_manager_config((1 << 20) + 1))


@pytest.mark.parametrize(
    "section, field, value, match",
    [
        ("model_config", "runner_type", "pooling", "pooling"),
        (None, "kv_transfer_config", object(), "KV connectors"),
        ("parallel_config", "cp_kv_cache_interleave_size", 1, "interleave"),
    ],
)
def test_pcp_manager_config_rejects(section, field, value, match):
    config = _pcp_manager_config()
    setattr(config if section is None else getattr(config, section), field, value)
    with pytest.raises((NotImplementedError, ValueError), match=match):
        validate_pcp_manager_config(config)


def test_pcp_manager_layers_must_opt_in():
    """An attention layer without `HEADTAIL` in `supported_pcp_sharding_plans`
    (e.g. DeepSeek V4's) would ignore `pcp_metadata`; any such layer fails."""

    class _Supported:
        supported_pcp_sharding_plans = frozenset({PcpShardingPlanName.HEADTAIL})

    class _Unsupported:
        pass

    validate_pcp_manager_layers(
        {"a": _Supported(), "b": _Supported()}, PcpShardingPlanName.HEADTAIL
    )
    with pytest.raises(NotImplementedError, match="_Unsupported"):
        validate_pcp_manager_layers(
            {"a": _Supported(), "b": _Unsupported()}, PcpShardingPlanName.HEADTAIL
        )


def test_glm_attention_layers_support_the_pcp_manager():
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUIndexerCache,
        VllmTPUMLAAttention,
    )

    assert PcpShardingPlanName.HEADTAIL in (
        VllmTPUMLAAttention.supported_pcp_sharding_plans
    )
    assert PcpShardingPlanName.HEADTAIL in (
        VllmTPUIndexerCache.supported_pcp_sharding_plans
    )


def test_pcp_manager_config_rejects_pcp_size_one():
    """Calling `validate_pcp_manager_config` with pcp_size == 1 fails the
    manager's config check."""
    with pytest.raises(NotImplementedError, match="pcp=1"):
        validate_pcp_manager_config(_pcp_manager_config(pcp_size=1, tp_size=8))
