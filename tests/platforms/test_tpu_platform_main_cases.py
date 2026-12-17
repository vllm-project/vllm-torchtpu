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
"""Main's test cases for `test_tpu_platform.py` that the submitted version
of that file does not carry.

Kept beside it unchanged (both sides kept); the helpers and imports are main's.
"""

import copy
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import (
    LoadConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.model_executor.layers.attention import Attention

from vllm_torchtpu import patch_registry
from vllm_torchtpu.platforms.tpu_platform import (
    TpuPlatform,
)


def set_mock_attn_to_vllm_config(vllm_config, page_size, min_page_size):
    new_vllm_config = copy.copy(vllm_config)

    mock_impl = MagicMock()
    mock_impl.get_page_size.return_value = page_size
    mock_impl.get_min_page_size.return_value = min_page_size
    mock_impl.is_ssm.return_value = False
    mock_attn = MagicMock(spec=Attention)
    mock_attn.get_attn_backend.return_value = mock_impl
    new_vllm_config.compilation_config.static_forward_context = {"layer": mock_attn}
    return new_vllm_config, mock_impl


def test_register_tpu_weight_transfer_engines_is_idempotent():
    """Verify _register_tpu_weight_transfer_engines registers 'raiden' safely."""
    from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory

    from vllm_torchtpu.platforms.tpu_platform import (
        _register_tpu_weight_transfer_engines,
    )
    from vllm_torchtpu.weight_sync.raiden_worker_sync import (
        RaidenWeightTransferEngine,
    )

    _register_tpu_weight_transfer_engines()
    _register_tpu_weight_transfer_engines()

    assert "raiden" in WeightTransferEngineFactory._registry
    assert WeightTransferEngineFactory._registry["raiden"]() is (
        RaidenWeightTransferEngine
    )


def test_check_and_update_config_rejects_invalid_raiden_sync_config():
    """Bad tpu_raiden_rl_* values fail fast at startup before workers spawn."""
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
    from vllm_torchtpu.weight_sync.raiden_worker_sync import (
        RAIDEN_RL_PARALLELISM_KEY,
    )

    vllm_config = MagicMock()
    vllm_config.additional_config = {RAIDEN_RL_PARALLELISM_KEY: 0}
    with pytest.raises(ValueError, match=RAIDEN_RL_PARALLELISM_KEY):
        TpuPlatform.check_and_update_config(vllm_config)


def _device_left_unset():
    """Stop ``DeviceConfig`` building ``torch.device("tpu")`` off a TPU."""
    return patch.object(TpuPlatform, "uses_host_device_handling", return_value=True)


@pytest.fixture
def isolated_registry(monkeypatch):
    monkeypatch.setattr(patch_registry, "_applied", set())
    monkeypatch.setattr(patch_registry, "_applying", set())
    monkeypatch.setattr(patch_registry, "_active_stages", set())
    return patch_registry


def _make_ep_filter_vllm_config(
    *,
    is_moe: bool = True,
    enable_expert_parallel: bool = True,
    enable_ep_weight_filter: bool = False,
) -> VllmConfig:
    parallel_config = ParallelConfig(
        tensor_parallel_size=8 if enable_expert_parallel else 1,
        enable_expert_parallel=enable_expert_parallel,
        enable_ep_weight_filter=enable_ep_weight_filter,
    )
    with _device_left_unset():
        vllm_config = VllmConfig(parallel_config=parallel_config)
    model_config = MagicMock(spec=ModelConfig)
    model_config.is_moe = is_moe
    model_config.dtype = torch.bfloat16
    model_config.is_hybrid = False
    model_config.is_attention_free = False
    model_config.is_mla = False
    model_config.hf_config = None
    model_config.architectures = []
    model_config.runner_type = "generate"
    model_config.get_head_size.return_value = 128
    model_config.multimodal_config = None
    vllm_config.model_config = model_config
    return vllm_config


@pytest.fixture
def runai_default_env(monkeypatch):
    """Unset every env var the Run:AI ``memory_limit`` default depends on.

    Each name is set before it is deleted so that monkeypatch also restores
    the ``TORCH_TPU_DP_*`` values ``check_and_update_config`` writes for DP > 1.
    """
    for name in (
        "RUNAI_STREAMER_MEMORY_LIMIT",
        "TPU_MULTIHOST_BACKEND",
        "TORCH_TPU_DP_SIZE",
        "TORCH_TPU_DP_MASTER_ADDR",
        "TORCH_TPU_DP_MASTER_PORT",
    ):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def _runai_vllm_config(
    load_format: str, pc_kwargs: dict, extra_config: dict
) -> VllmConfig:
    with _device_left_unset():
        return VllmConfig(
            load_config=LoadConfig(
                load_format=load_format,
                model_loader_extra_config=dict(extra_config),
            ),
            parallel_config=ParallelConfig(**pc_kwargs),
        )
