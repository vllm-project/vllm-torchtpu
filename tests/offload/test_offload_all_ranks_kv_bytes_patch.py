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
"""Unit tests for _patch_vllm_offload_all_ranks_kv_bytes.

The patch records the sum of every worker's KV bytes per block, and every
worker's per-layer KV cache specs, where the per-worker KV cache configs pass
by: the engine core's scheduler-config
derivation and the worker wrapper's config hand-off.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.engine import core as engine_core_module
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.worker.worker_base import WorkerWrapperBase

from vllm_torchtpu import _patch_vllm_offload_all_ranks_kv_bytes
from vllm_torchtpu.core.kv_cache_compat import iter_leaf_entries
from vllm_torchtpu.offload import raiden_store


def _worker_config(bytes_per_block, num_blocks=2):
    layer = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=16,
            dtype=torch.bfloat16,
            page_size_padded=bytes_per_block,
        )
    )
    return SimpleNamespace(
        num_blocks=num_blocks,
        hisparse_host_num_blocks=None,
        kv_cache_tensors=[SimpleNamespace(size=bytes_per_block * num_blocks)],
        kv_cache_groups=[KVCacheGroup.from_layers({f"leaf-{bytes_per_block}": layer})],
    )


def _leaves(configs):
    return tuple(iter_leaf_entries(cfg.kv_cache_groups[0])[0] for cfg in configs)


def test_engine_core_records_before_deriving_the_scheduler_config():
    configs = [_worker_config(1024), _worker_config(3072)]
    with (
        patch.object(raiden_store, "_all_ranks_kv_bytes_per_block", None),
        patch.object(raiden_store, "_all_ranks_leaf_kv_cache_specs", None),
        patch.object(engine_core_module, "generate_scheduler_kv_cache_config") as orig,
    ):
        _patch_vllm_offload_all_ranks_kv_bytes()
        engine_core_module.generate_scheduler_kv_cache_config(configs)
        assert raiden_store.all_ranks_kv_bytes_per_block() == 4096
        assert raiden_store._require_all_ranks_leaf_kv_cache_specs() == _leaves(configs)
        orig.assert_called_once_with(configs)


def test_worker_wrapper_records_before_handing_over_its_config():
    _patch_vllm_offload_all_ranks_kv_bytes()
    configs = [_worker_config(1024), _worker_config(3072)]
    seen = []
    wrapper = WorkerWrapperBase.__new__(WorkerWrapperBase)
    wrapper.global_rank = 1
    wrapper.vllm_config = SimpleNamespace()
    wrapper.worker = SimpleNamespace(initialize_from_config=seen.append)
    with (
        patch.object(raiden_store, "_all_ranks_kv_bytes_per_block", None),
        patch.object(raiden_store, "_all_ranks_leaf_kv_cache_specs", None),
        patch("vllm.v1.worker.worker_base.set_current_vllm_config"),
    ):
        wrapper.initialize_from_config(configs)
        assert raiden_store.all_ranks_kv_bytes_per_block() == 4096
        assert raiden_store._require_all_ranks_leaf_kv_cache_specs() == _leaves(configs)
    assert seen == [configs[1]]


def test_engine_core_attaches_draft_kv_layer_names_from_layer_configs():
    spec = AttentionSpec(
        block_size=4, num_kv_heads=1, head_size=16, dtype=torch.bfloat16
    )
    raw_layers = {
        "target.sw": SlidingWindowManager.layer_config(spec, sliding_window=64),
        "draft.full": replace(FullAttentionManager.layer_config(spec), is_draft=True),
        "draft.sw.promoted": replace(
            SlidingWindowManager.layer_config(spec, sliding_window=64), is_draft=True
        ),
        "draft.sw.unpromoted": replace(
            SlidingWindowManager.layer_config(spec, sliding_window=64), is_draft=True
        ),
    }
    promoted_group = KVCacheGroup.from_layers(
        {
            name: FullAttentionManager.layer_config(spec)
            for name in ("target.sw", "draft.full", "draft.sw.promoted")
        }
    )
    sw_group = KVCacheGroup.from_layers(
        {"draft.sw.unpromoted": raw_layers["draft.sw.unpromoted"]}
    )
    returned_cfg = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[],
        kv_cache_groups=[promoted_group, sw_group],
    )

    def fake_get_kv_cache_configs(vllm_config, layer_configs, *args, **kwargs):
        # Simulate upstream in-place promotion overwriting the pre-promotion
        # SlidingWindowManager entry with FullAttentionManager.
        layer_configs[0]["draft.sw.promoted"] = FullAttentionManager.layer_config(spec)
        return [returned_cfg]

    with (
        patch.object(
            engine_core_module,
            "get_kv_cache_configs",
            side_effect=fake_get_kv_cache_configs,
        ) as orig,
        patch.object(kv_cache_planning, "get_kv_cache_configs", orig),
    ):
        _patch_vllm_offload_all_ranks_kv_bytes()
        assert (
            kv_cache_planning.get_kv_cache_configs
            is engine_core_module.get_kv_cache_configs
        )
        result = kv_cache_planning.get_kv_cache_configs(
            SimpleNamespace(), [raw_layers], [1024], [promoted_group, sw_group]
        )
        assert result == [returned_cfg]
        assert raiden_store.draft_kv_layer_names(returned_cfg) == {"draft.sw.promoted"}
        orig.assert_called_once()


def test_patch_applies_once():
    _patch_vllm_offload_all_ranks_kv_bytes()
    get_configs = engine_core_module.get_kv_cache_configs
    generate = engine_core_module.generate_scheduler_kv_cache_config
    initialize = WorkerWrapperBase.initialize_from_config
    _patch_vllm_offload_all_ranks_kv_bytes()
    assert engine_core_module.get_kv_cache_configs is get_configs
    assert engine_core_module.generate_scheduler_kv_cache_config is generate
    assert WorkerWrapperBase.initialize_from_config is initialize
