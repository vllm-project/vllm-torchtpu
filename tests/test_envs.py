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
"""USE_MOE_EP_KERNEL was deleted: setting it must now fail startup.

It is not aliased to USE_MOE_FUSED_EP_KERNEL, which would enable the kernel
under the recipes that still set the old name and change results they have
already recorded.
"""

from unittest.mock import MagicMock, patch

import pytest
from vllm.config import CacheConfig, VllmConfig
from vllm.config.aux_output import AuxOutputConfig

from vllm_torchtpu import envs, patch_registry
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

REMOVED = "USE_MOE_EP_KERNEL"


@pytest.fixture
def vllm_config():
    """A plain single-host config: nothing else in the check may reject it."""
    config = MagicMock(spec=VllmConfig)
    config.additional_config = {}
    config.model_config.is_hybrid = False
    config.cache_config = CacheConfig(enable_prefix_caching=False)
    config.compilation_config.compile_sizes = [16, 32]
    # Budget within the largest compile size, which the platform requires.
    config.scheduler_config.max_num_scheduled_tokens = None
    config.scheduler_config.max_num_batched_tokens = 32
    config.speculative_config = None
    config.lora_config = None
    config.aux_output_config = AuxOutputConfig()
    config.parallel_config.nnodes = 1
    config.parallel_config.data_parallel_size = 1
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.pipeline_parallel_size = 1
    config.kv_transfer_config = None
    return config


@pytest.mark.parametrize("value", ["1", "0", ""])
def test_startup_rejects_the_removed_knob(monkeypatch, vllm_config, value):
    """Including `0` and the empty string: what is wrong is naming the knob."""
    monkeypatch.setenv(REMOVED, value)

    with pytest.raises(ValueError, match="USE_MOE_FUSED_EP_KERNEL=1"):
        TpuPlatform.check_and_update_config(vllm_config)


@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_startup_accepts_the_knob_unset(
    mock_prepare_env, mock_apply_patches, monkeypatch, vllm_config
):
    monkeypatch.delenv(REMOVED, raising=False)

    TpuPlatform.check_and_update_config(vllm_config)


@pytest.mark.parametrize("value", ["1", "0", ""])
def test_startup_rejects_topk_weights_float32_env(monkeypatch, vllm_config, value):
    """The setting moved to additional_config; naming the old knob fails."""
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.setenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", value)

    with pytest.raises(ValueError, match='"tpu_moe_topk_weights_float32": true'):
        TpuPlatform.check_and_update_config(vllm_config)


@pytest.mark.parametrize(
    "key",
    [
        "tpu_moe_silu_bf16",
        "tpu_moe_topk_weights_float32",
        "tpu_rope_in_graph",
        "tpu_dense_sequence_parallel",
        "tpu_defer_kv_connector_init",
        "tpu_moe_remote_scatter",
        "tpu_attn_batched_rpa",
        "tpu_emit_placement",
    ],
)
def test_startup_rejects_non_bool_additional_config(monkeypatch, vllm_config, key):
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.delenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", raising=False)
    vllm_config.additional_config = {key: "true"}

    with pytest.raises(ValueError, match=key):
        TpuPlatform.check_and_update_config(vllm_config)


def test_startup_rejects_non_bool_emit_placement_after_its_patch_ran(
    monkeypatch, vllm_config
):
    """The registry runs the placement patch once per process; later configs skip it."""
    target = "vllm_torchtpu.telemetry.placement_hook:_patch_api_server_placement_hook"
    assert any(entry.target == target for entry in patch_registry.PATCHES)
    monkeypatch.setattr(patch_registry, "_applied", {*patch_registry._applied, target})
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.delenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", raising=False)
    vllm_config.additional_config = {"tpu_emit_placement": "true"}

    with pytest.raises(ValueError, match="tpu_emit_placement"):
        TpuPlatform.check_and_update_config(vllm_config)


@pytest.mark.parametrize(
    "fused_ep_env",
    [("USE_MOE_FUSED_EP_KERNEL", "1"), ("MOE_FUSED_EP_KERNEL_IMPL", "adaptive")],
)
def test_startup_rejects_routing_moe_with_fused_ep(
    monkeypatch, vllm_config, fused_ep_env
):
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.delenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", raising=False)
    monkeypatch.setenv("TPU_USE_ROUTING_MOE", "1")
    monkeypatch.setenv(*fused_ep_env)

    with pytest.raises(ValueError, match="TPU_USE_ROUTING_MOE is exclusive"):
        TpuPlatform.check_and_update_config(vllm_config)


def test_startup_rejects_an_unknown_decode_fast_path(monkeypatch, vllm_config):
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.delenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", raising=False)
    monkeypatch.setenv("TPU_DECODE_FAST_PATHS_OFF", "bogus")

    with pytest.raises(ValueError, match="names unknown path"):
        TpuPlatform.check_and_update_config(vllm_config)


@pytest.mark.parametrize(
    "env,skip",
    [
        ({}, False),
        ({"TPU_MOE_RAGGED_A2A": "1"}, True),
        ({"TPU_MOE_SKIP_PADDED_TOKENS": "1"}, True),
        ({"TPU_MOE_RAGGED_A2A": "1", "TPU_MOE_SKIP_PADDED_TOKENS": "0"}, False),
        ({"TPU_MOE_RAGGED_A2A": "1", "TPU_MOE_SKIP_PADDED_TOKENS": "1"}, True),
        ({"TPU_MOE_RAGGED_A2A": "1", "TPU_MOE_SKIP_PADDED_TOKENS": ""}, True),
        ({"TPU_MOE_SKIP_PADDED_TOKENS": "0"}, False),
    ],
)
def test_padded_tokens_are_skipped_by_default_with_the_exchange(monkeypatch, env, skip):
    for name in ("TPU_MOE_RAGGED_A2A", "TPU_MOE_SKIP_PADDED_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert envs.environment_variables["TPU_MOE_SKIP_PADDED_TOKENS"]() is skip


def test_startup_rejects_a_decode_fast_path_without_the_path_it_needs(
    monkeypatch, vllm_config
):
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.delenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", raising=False)
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    monkeypatch.setenv("TPU_DECODE_FAST_PATHS_OFF", "a2a_sorted_plan")

    with pytest.raises(ValueError, match="a2a_row_gather needs a2a_sorted_plan"):
        TpuPlatform.check_and_update_config(vllm_config)


def test_startup_rejects_an_invalid_verify_block(monkeypatch, vllm_config):
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.delenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", raising=False)
    monkeypatch.setenv("TPU_BATCHED_RPA_VERIFY_BLOCK", "windows")

    with pytest.raises(ValueError, match="TPU_BATCHED_RPA_VERIFY_BLOCK"):
        TpuPlatform.check_and_update_config(vllm_config)


@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
@pytest.mark.parametrize("weight_transfer", [False, True])
def test_startup_rejects_hidden_major_lm_head_with_weight_transfer(
    mock_prepare_env, mock_apply_patches, monkeypatch, vllm_config, weight_transfer
):
    """In-place weight updates write vLLM's [vocab shard, hidden] LM head."""
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.delenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", raising=False)
    monkeypatch.setenv("TPU_LM_HEAD_HIDDEN_MAJOR", "1")
    vllm_config.weight_transfer_config = MagicMock() if weight_transfer else None

    if weight_transfer:
        with pytest.raises(ValueError, match="TPU_LM_HEAD_HIDDEN_MAJOR"):
            TpuPlatform.check_and_update_config(vllm_config)
    else:
        TpuPlatform.check_and_update_config(vllm_config)
