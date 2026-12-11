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

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.config import CacheConfig, VllmConfig
from vllm.config.aux_output import AuxOutputConfig

from vllm_torchtpu import envs
from vllm_torchtpu.core.prefix_fork_scheduler import (
    SCHEDULER_CLS as FORK_SCHEDULER_CLS,
)
from vllm_torchtpu.platforms import tpu_platform
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform, _validate_fork_prefill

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
        "tpu_moe_remote_scatter",
        "tpu_fork_prefill",
    ],
)
def test_startup_rejects_non_bool_additional_config(monkeypatch, vllm_config, key):
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.delenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", raising=False)
    vllm_config.additional_config = {key: "true"}

    with pytest.raises(ValueError, match=key):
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


def _configure_valid_fork_config(vllm_config) -> None:
    vllm_config.additional_config = {"tpu_fork_prefill": True}
    vllm_config.parallel_config.nnodes = 1
    vllm_config.parallel_config.pipeline_parallel_size = 1
    vllm_config.parallel_config.prefill_context_parallel_size = 1
    vllm_config.parallel_config.decode_context_parallel_size = 1
    vllm_config.parallel_config.enable_expert_parallel = False
    vllm_config.parallel_config.data_parallel_size = 1
    vllm_config.parallel_config.use_sequence_parallel_moe = False
    vllm_config.lora_config = None
    vllm_config.speculative_config = None
    vllm_config.kv_transfer_config = None
    vllm_config.model_config.runner_type = "generate"
    vllm_config.model_config.max_model_len = 2048
    vllm_config.model_config.hf_config = SimpleNamespace(
        architectures=["Qwen3_5ForConditionalGeneration"],
        model_type="qwen3_5",
    )
    vllm_config.cache_config.enable_prefix_caching = False
    vllm_config.cache_config.kv_offloading_size = None
    vllm_config.cache_config.cache_dtype = "auto"
    vllm_config.scheduler_config.policy = "fcfs"
    vllm_config.scheduler_config.async_scheduling = True
    vllm_config.scheduler_config.max_num_batched_tokens = 2048
    vllm_config.compilation_config.compile_sizes = [16, 32, 512, 1024, 2048]


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda c: setattr(c.parallel_config, "nnodes", 2), "single-host"),
        (lambda c: setattr(c.parallel_config, "pipeline_parallel_size", 2), "pipeline"),
        (
            lambda c: setattr(c.parallel_config, "prefill_context_parallel_size", 2),
            "context parallelism",
        ),
        (
            lambda c: setattr(c.parallel_config, "decode_context_parallel_size", 2),
            "context parallelism",
        ),
        (
            lambda c: (
                setattr(c.parallel_config, "data_parallel_size", 2),
                setattr(c.parallel_config, "enable_expert_parallel", True),
            ),
            "EP/DP lockstep",
        ),
        (lambda c: setattr(c, "lora_config", object()), "LoRA"),
        (lambda c: setattr(c, "speculative_config", object()), "speculative"),
        (lambda c: setattr(c, "kv_transfer_config", object()), "KV transfer"),
        (
            lambda c: setattr(c.cache_config, "kv_offloading_size", 4.0),
            "KV offloading",
        ),
        (
            lambda c: setattr(c.cache_config, "cache_dtype", "fp8"),
            "FP8 KV cache",
        ),
        (
            lambda c: setattr(c.cache_config, "cache_dtype", "fp8_e5m2"),
            "FP8 KV cache",
        ),
        (
            lambda c: setattr(c.scheduler_config, "policy", "priority"),
            "FCFS scheduling policy",
        ),
        (
            lambda c: setattr(
                c.model_config.hf_config,
                "dual_chunk_attention_config",
                {"chunk_size": 4096},
            ),
            "dual_chunk_attention_config",
        ),
        (
            lambda c: setattr(
                c.model_config.hf_config,
                "text_config",
                SimpleNamespace(dual_chunk_attention_config={"chunk_size": 4096}),
            ),
            "dual_chunk_attention_config",
        ),
        (lambda c: setattr(c.model_config, "runner_type", "pooling"), "pooling"),
        (
            lambda c: setattr(c.scheduler_config, "async_scheduling", False),
            "async_scheduling",
        ),
        (
            lambda c: c.additional_config.update({"tpu_dense_sequence_parallel": True}),
            "tpu_dense_sequence_parallel",
        ),
        (
            lambda c: setattr(c.parallel_config, "use_sequence_parallel_moe", True),
            "sequence-parallel MoE",
        ),
        (
            lambda c: setattr(c, "aux_output_config", SimpleNamespace(enabled=True)),
            "aux_output_config",
        ),
        (
            lambda c: setattr(
                c.model_config,
                "hf_config",
                SimpleNamespace(
                    architectures=["DeepseekV3ForCausalLM"],
                    model_type="deepseek_v3",
                ),
            ),
            "SUPPORTED_FORK_ARCHITECTURES",
        ),
        (
            lambda c: setattr(
                c.model_config,
                "hf_config",
                SimpleNamespace(
                    architectures=["Qwen2VLForConditionalGeneration"],
                    model_type="qwen2",
                ),
            ),
            "SUPPORTED_FORK_ARCHITECTURES",
        ),
    ],
)
def test_validate_fork_prefill_rejects_unsupported_configs(vllm_config, mutator, match):
    _configure_valid_fork_config(vllm_config)
    # Unrequested async_scheduling starts as None in vLLM v0.34.0 before
    # VllmConfig.__post_init__ resolves it to True; must be accepted.
    vllm_config.scheduler_config.async_scheduling = None
    _validate_fork_prefill(vllm_config)

    vllm_config.scheduler_config.async_scheduling = True
    mutator(vllm_config)
    with pytest.raises(NotImplementedError, match=match):
        _validate_fork_prefill(vllm_config)


@pytest.mark.parametrize(
    "env_name",
    [
        "TPU_ATTN_MOE_OVERLAP",
        "TPU_MOE_SEQUENCE_PARALLEL",
        "TPU_MOE_SKIP_PADDED_TOKENS",
    ],
)
def test_validate_fork_prefill_rejects_incompatible_envs(
    monkeypatch, vllm_config, env_name
):
    _configure_valid_fork_config(vllm_config)
    monkeypatch.setattr(envs, env_name, True)
    with pytest.raises(NotImplementedError, match=env_name):
        _validate_fork_prefill(vllm_config)


def test_validate_fork_prefill_warns_when_prefix_caching_enabled(vllm_config):
    _configure_valid_fork_config(vllm_config)
    vllm_config.cache_config.enable_prefix_caching = True
    with patch.object(tpu_platform.logger, "warning_once") as warn_mock:
        tpu_platform._validate_fork_prefill(vllm_config)
    warn_mock.assert_called_once()

    vllm_config.cache_config.enable_prefix_caching = False
    with patch.object(tpu_platform.logger, "warning_once") as silent_mock:
        tpu_platform._validate_fork_prefill(vllm_config)
    silent_mock.assert_not_called()


@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_check_and_update_config_wires_fork_scheduler_and_validates_coalesce(
    mock_prepare_env, mock_apply_patches, monkeypatch, vllm_config
):
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.delenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", raising=False)
    _configure_valid_fork_config(vllm_config)
    vllm_config.scheduler_config.scheduler_cls = None

    # fork_coalesce_ms > 0 with tpu_fork_prefill off must fail fast.
    vllm_config.additional_config = {"fork_coalesce_ms": 5.0}
    with pytest.raises(ValueError, match="tpu_fork_prefill"):
        TpuPlatform.check_and_update_config(vllm_config)

    # PrefixForkScheduler with tpu_fork_prefill off must fail fast instead of
    # starting a worker with _fork_runner=None.
    vllm_config.additional_config = {}
    vllm_config.scheduler_config.scheduler_cls = FORK_SCHEDULER_CLS
    with pytest.raises(ValueError, match="tpu_fork_prefill"):
        TpuPlatform.check_and_update_config(vllm_config)

    # Reset and verify < 512 token budget fails fast at startup.
    vllm_config.scheduler_config.scheduler_cls = None
    vllm_config.additional_config = {"tpu_fork_prefill": True}
    vllm_config.scheduler_config.max_num_batched_tokens = 32
    vllm_config.compilation_config.compile_sizes = [16, 32]
    with pytest.raises(ValueError, match=">= 512"):
        TpuPlatform.check_and_update_config(vllm_config)

    # compile_sizes with no 512-multiple in [512, cap] fails fast at startup.
    vllm_config.scheduler_config.max_num_batched_tokens = 600
    vllm_config.compilation_config.compile_sizes = [16, 32, 256, 600]
    with pytest.raises(ValueError, match="compile_sizes"):
        TpuPlatform.check_and_update_config(vllm_config)

    # Enabling tpu_fork_prefill with valid buckets wires PrefixForkScheduler.
    _configure_valid_fork_config(vllm_config)
    vllm_config.scheduler_config.scheduler_cls = None
    vllm_config.additional_config = {"tpu_fork_prefill": True, "fork_coalesce_ms": 5.0}
    TpuPlatform.check_and_update_config(vllm_config)
    assert vllm_config.scheduler_config.scheduler_cls == FORK_SCHEDULER_CLS

    # Idempotent when PrefixForkScheduler is already configured.
    TpuPlatform.check_and_update_config(vllm_config)
    assert vllm_config.scheduler_config.scheduler_cls == FORK_SCHEDULER_CLS

    # Conflicting scheduler_cls must raise NotImplementedError.
    vllm_config.scheduler_config.scheduler_cls = (
        "vllm_torchtpu.core.tpu_scheduler.TpuDpScheduler"
    )
    with pytest.raises(NotImplementedError, match="PrefixForkScheduler"):
        TpuPlatform.check_and_update_config(vllm_config)
