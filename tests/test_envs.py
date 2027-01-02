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
    ],
)
def test_startup_rejects_non_bool_additional_config(monkeypatch, vllm_config, key):
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.delenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", raising=False)
    vllm_config.additional_config = {key: "true"}

    with pytest.raises(ValueError, match=key):
        TpuPlatform.check_and_update_config(vllm_config)


def test_freeze_reads_keeps_first_reads(monkeypatch):
    from vllm_torchtpu import envs

    name = "TPU_GC_COLLECT_EVERY"
    original = envs.__dict__["__getattr__"]
    try:
        monkeypatch.setenv(name, "7")
        assert envs.TPU_GC_COLLECT_EVERY == 7
        assert name not in envs.__dict__  # parsed on every read before the freeze
        envs.freeze_reads()
        frozen = envs.__dict__["__getattr__"]
        envs.freeze_reads()  # idempotent
        assert envs.__dict__["__getattr__"] is frozen
        assert name not in envs.__dict__  # nothing parsed at freeze time
        assert envs.TPU_GC_COLLECT_EVERY == 7
        monkeypatch.setenv(name, "9")
        assert envs.TPU_GC_COLLECT_EVERY == 7  # the first read is kept
        with pytest.raises(AttributeError):
            _ = envs.NOT_AN_ENV_VARIABLE
    finally:
        envs.__getattr__ = original
        envs.__dict__.pop(name, None)
