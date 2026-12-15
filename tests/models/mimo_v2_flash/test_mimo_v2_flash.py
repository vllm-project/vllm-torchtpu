# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""CPU tests of the mimo_v2_flash model directory."""

import inspect
from types import SimpleNamespace

import pytest
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasAttentionBackendImpl,
    PallasBatchedRPAAttentionBackend,
)
from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.mimo_v2_flash.adapter.attention import (
    MiMoV2FlashAttentionBackend,
    MiMoV2FlashAttentionBackendImpl,
    flash_attn_backend,
)
from vllm_torchtpu.models.mimo_v2_flash.config import TPUMiMoV2FlashConfig
from vllm_torchtpu.moe_reference_parity import SILU_BF16_KEY

pytestmark = pytest.mark.usefixtures("cpu_model_tests")


def _config(backend, additional_config=None):
    return SimpleNamespace(
        attention_config=SimpleNamespace(backend=backend),
        additional_config=dict(additional_config or {}),
    )


def test_registers_model_and_config_hook():
    register_model_directories()
    assert MODELS_CONFIG_MAP["MiMoV2FlashForCausalLM"] is TPUMiMoV2FlashConfig
    assert "MiMoV2FlashForCausalLM" in ModelRegistry.get_supported_archs()


@pytest.mark.parametrize("backend", [None, AttentionBackendEnum.FLASH_ATTN])
def test_hook_selects_rpa_v3(backend):
    config = _config(backend)
    TPUMiMoV2FlashConfig.verify_and_update_config(config)
    assert config.attention_config.backend is AttentionBackendEnum.FLASH_ATTN


@pytest.mark.parametrize("value", [None, True, False])
def test_hook_defaults_moe_silu_bf16(value):
    config = _config(None, {} if value is None else {SILU_BF16_KEY: value})
    TPUMiMoV2FlashConfig.verify_and_update_config(config)
    # On by default; an explicit user value wins.
    assert config.additional_config[SILU_BF16_KEY] is (True if value is None else value)


def test_hook_refuses_batched_rpa():
    with pytest.raises(ValueError, match="attention sinks"):
        TPUMiMoV2FlashConfig.verify_and_update_config(
            _config(AttentionBackendEnum.CUSTOM)
        )


def test_backend_serves_narrower_v():
    backend = MiMoV2FlashAttentionBackend
    assert backend.supports_head_size_v(192, 128)
    assert backend.supports_head_size_v(128, 128)
    assert not backend.supports_head_size_v(128, 192)
    assert backend.get_impl_cls() is MiMoV2FlashAttentionBackendImpl
    # The shared backends keep main's answer.
    for shared in (PallasAttentionBackend, PallasBatchedRPAAttentionBackend):
        assert not shared.supports_head_size_v(192, 128)


def test_flash_attn_backend_is_scoped():
    flash_attn = AttentionBackendEnum.FLASH_ATTN
    assert flash_attn.get_class() is PallasAttentionBackend
    with flash_attn_backend():
        assert flash_attn.get_class() is MiMoV2FlashAttentionBackend
    assert flash_attn.get_class() is PallasAttentionBackend
    with pytest.raises(RuntimeError), flash_attn_backend():
        raise RuntimeError
    assert flash_attn.get_class() is PallasAttentionBackend


def test_kernel_entry_takes_the_shared_entry_arguments():
    # _build_rpa_kernel binds the same keyword arguments to either entry.
    assert inspect.signature(
        MiMoV2FlashAttentionBackendImpl._kernel_entry
    ) == inspect.signature(PallasAttentionBackendImpl._kernel_entry)
