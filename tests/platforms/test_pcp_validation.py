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

from types import SimpleNamespace
from unittest.mock import patch

import pytest

# Initialize vLLM's plugin registry before importing the plugin package.
import vllm  # noqa: F401
from vllm.config import DeviceConfig, ParallelConfig, VllmConfig

from vllm_torchtpu.gdn_pool_layout import QWEN_GDN_ARCHITECTURES
from vllm_torchtpu.platforms.pcp_validation import PcpStaticSupportValidator


def _vllm_config(
    *,
    pcp_size=4,
    tp_size=1,
    interleave_size=16,
    dcp_size=1,
    pipeline_parallel_size=1,
    data_parallel_size=1,
    async_scheduling=False,
    speculative_method=None,
    num_speculative_tokens=0,
    kv_role=None,
    is_moe_model=None,
    enable_expert_parallel=False,
    architecture="LlamaForCausalLM",
    use_mla=False,
    index_topk=None,
):
    hf_text_config = (
        SimpleNamespace()
        if index_topk is None
        else SimpleNamespace(index_topk=index_topk)
    )
    return SimpleNamespace(
        model_config=(
            None
            if architecture is None and not use_mla
            else SimpleNamespace(
                architecture=architecture or "LlamaForCausalLM",
                use_mla=use_mla,
                hf_text_config=hf_text_config,
                max_model_len=8192,
                is_multimodal_model=False,
                multimodal_config=None,
                runner_type="generate",
            )
        ),
        additional_config={},
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            tensor_parallel_size=tp_size,
            cp_kv_cache_interleave_size=interleave_size,
            decode_context_parallel_size=dcp_size,
            pipeline_parallel_size=pipeline_parallel_size,
            data_parallel_size=data_parallel_size,
            enable_expert_parallel=enable_expert_parallel,
            is_moe_model=is_moe_model,
        ),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        speculative_config=(
            None
            if speculative_method is None
            else SimpleNamespace(
                method=speculative_method,
                num_speculative_tokens=num_speculative_tokens,
            )
        ),
        lora_config=None,
        kv_transfer_config=(
            None
            if kv_role is None
            else SimpleNamespace(
                kv_role=kv_role,
                is_kv_producer=kv_role in ("kv_producer", "kv_both"),
            )
        ),
    )


def test_from_vllm_config_without_speculation():
    config = PcpStaticSupportValidator.from_vllm_config(
        _vllm_config(kv_role="kv_consumer")
    )

    assert config.enabled
    assert config.pcp_size == 4
    assert config.interleave_size == 16
    assert config.speculative_method is None
    assert config.num_speculative_tokens == 0


@pytest.mark.parametrize(
    ("config", "error_type", "message"),
    [
        (_vllm_config(dcp_size=2), NotImplementedError, "DCP"),
        (
            _vllm_config(
                speculative_method="eagle3",
                num_speculative_tokens=1,
                kv_role="kv_producer",
            ),
            NotImplementedError,
            "method=mtp",
        ),
        (
            _vllm_config(
                speculative_method="mtp",
                num_speculative_tokens=2,
                kv_role="kv_producer",
            ),
            NotImplementedError,
            "num_speculative_tokens=1",
        ),
        (
            _vllm_config(
                speculative_method="mtp", num_speculative_tokens=3, kv_role="kv_both"
            ),
            NotImplementedError,
            "num_speculative_tokens=1",
        ),
        (
            _vllm_config(interleave_size=0),
            ValueError,
            "cp_kv_cache_interleave_size > 0",
        ),
        (
            _vllm_config(interleave_size=1024),
            ValueError,
            "must divide 512",
        ),
        (
            _vllm_config(is_moe_model=True),
            NotImplementedError,
            "requires --enable-expert-parallel",
        ),
    ],
)
def test_static_validator_rejects_unsupported_platform_config(
    config, error_type, message
):
    with pytest.raises(error_type, match=message):
        PcpStaticSupportValidator.validate_platform_config(
            config,
            kv_cache_layout="NHD",
        )


def test_static_validator_accepts_supported_pcp_platform_config():
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(),
        kv_cache_layout="NHD",
    )

    assert config.enabled
    assert config.pcp_size == 4


def test_static_validator_accepts_pcp_inside_pipeline_stages():
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(pipeline_parallel_size=2, architecture="LlamaForCausalLM"),
        kv_cache_layout="NHD",
    )

    assert config.enabled
    assert config.pipeline_parallel_size == 2


def test_static_validator_headtail_rejects_pp_kv_transfer_and_mtp():
    base_ht = dict(
        pcp_size=2,
        tp_size=4,
        dcp_size=8,
        interleave_size=4,
        use_mla=True,
        index_topk=2048,
    )
    ok = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(**base_ht), kv_cache_layout="HND"
    )
    assert ok.enabled is True

    with pytest.raises(NotImplementedError, match="pipeline"):
        PcpStaticSupportValidator.validate_platform_config(
            _vllm_config(**base_ht, pipeline_parallel_size=2),
            kv_cache_layout="HND",
        )
    with pytest.raises(NotImplementedError, match="KV"):
        PcpStaticSupportValidator.validate_platform_config(
            _vllm_config(**base_ht, kv_role="kv_producer"),
            kv_cache_layout="HND",
        )
    with pytest.raises(NotImplementedError, match="speculative"):
        PcpStaticSupportValidator.validate_platform_config(
            _vllm_config(**base_ht, speculative_method="mtp", num_speculative_tokens=1),
            kv_cache_layout="HND",
        )


def test_static_validator_accepts_moe_pcp_with_expert_parallel():
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(is_moe_model=True, enable_expert_parallel=True),
        kv_cache_layout="NHD",
    )

    assert config.is_moe is True
    assert config.expert_parallel is True


def test_static_validator_ignores_expert_parallel_without_pcp():
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(pcp_size=1, is_moe_model=True),
        kv_cache_layout="NHD",
    )

    assert config.enabled is False


@pytest.mark.parametrize("is_moe_model", [None, False])
def test_static_validator_accepts_pcp_when_model_is_not_moe(is_moe_model):
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(is_moe_model=is_moe_model),
        kv_cache_layout="NHD",
    )

    assert config.is_moe is False


@pytest.mark.parametrize("nnodes", [2, 4])
def test_static_validator_accepts_multihost_pcp_platform_config(nnodes):
    vllm_config = _vllm_config()
    vllm_config.parallel_config.nnodes = nnodes
    config = PcpStaticSupportValidator.validate_platform_config(
        vllm_config,
        kv_cache_layout="NHD",
    )

    assert config.enabled
    assert config.pcp_size == 4


def test_static_validator_accepts_pcp_async_non_speculative_config():
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(async_scheduling=True),
        kv_cache_layout="NHD",
    )

    assert config.enabled
    assert config.async_scheduling is True


def test_pcp_hnd_accepts_aligned_pcp_config():
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(pcp_size=8, interleave_size=128),
        kv_cache_layout="HND",
    )

    assert config.enabled
    assert config.pcp_size == 8


def test_pcp_hnd_rejects_unaligned_interleave():
    with pytest.raises(ValueError, match="multiple of 128"):
        PcpStaticSupportValidator.validate_platform_config(
            _vllm_config(pcp_size=8, interleave_size=64),
            kv_cache_layout="HND",
        )


def test_hnd_without_pcp_remains_valid():
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(pcp_size=1, interleave_size=64),
        kv_cache_layout="HND",
    )

    assert not config.enabled


@pytest.mark.parametrize("value", ["0", "1"])
def test_removed_use_tpu_pcp_manager_env_raises(monkeypatch, value):
    monkeypatch.setenv("USE_TPU_PCP_MANAGER", value)
    with pytest.raises(ValueError, match="USE_TPU_PCP_MANAGER has been removed"):
        PcpStaticSupportValidator.validate_platform_config(
            _vllm_config(pcp_size=1),
            kv_cache_layout="NHD",
        )


@pytest.mark.parametrize("architecture", [None, "LlamaForCausalLM"])
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("kv_role", [None, "kv_producer", "kv_consumer", "kv_both"])
def test_static_validator_accepts_pcp_mtp_k1_for_any_kv_role(
    architecture, async_scheduling, kv_role
):
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(
            architecture=architecture,
            speculative_method="mtp",
            num_speculative_tokens=1,
            kv_role=kv_role,
            async_scheduling=async_scheduling,
        ),
        kv_cache_layout="NHD",
    )

    assert config.enabled is True
    assert config.speculative_enabled is True
    assert config.speculative_method == "mtp"
    assert config.num_speculative_tokens == 1
    assert config.async_scheduling is async_scheduling


def test_static_validator_does_not_restrict_non_pcp_mtp_k3_consumer():
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(
            pcp_size=1,
            speculative_method="mtp",
            num_speculative_tokens=3,
            kv_role="kv_consumer",
        ),
        kv_cache_layout="NHD",
    )

    assert config.enabled is False


@pytest.mark.parametrize("architecture", sorted(QWEN_GDN_ARCHITECTURES))
@pytest.mark.parametrize("interleave_size", [0, 1, 2, 4, 8, 15, 24])
def test_pooled_qwen_gdn_pcp_rejects_unaligned_interleave(
    monkeypatch, architecture, interleave_size
):
    monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
    with pytest.raises(ValueError, match="multiple of 16"):
        PcpStaticSupportValidator.validate_platform_config(
            _vllm_config(
                pcp_size=4,
                interleave_size=interleave_size,
                architecture=architecture,
            ),
            kv_cache_layout="NHD",
        )


@pytest.mark.parametrize("interleave_size", [16, 32, 64, 128, 256])
def test_pooled_qwen_gdn_pcp_accepts_aligned_interleave(monkeypatch, interleave_size):
    monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(
            pcp_size=4,
            interleave_size=interleave_size,
            architecture="Qwen3_5MoeForConditionalGeneration",
        ),
        kv_cache_layout="NHD",
    )

    assert config.enabled is True
    assert config.interleave_size == interleave_size


def test_qwen_gdn_sub16_interleave_allowed_without_pcp_or_unified_pool(monkeypatch):
    monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
    non_pcp = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(
            pcp_size=1,
            interleave_size=1,
            architecture="Qwen3_5MoeForConditionalGeneration",
        ),
        kv_cache_layout="NHD",
    )
    assert non_pcp.enabled is False

    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "0")
    unpooled = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(
            pcp_size=4,
            interleave_size=4,
            architecture="Qwen3_5MoeForConditionalGeneration",
        ),
        kv_cache_layout="NHD",
    )
    assert unpooled.enabled is True


@pytest.mark.parametrize(
    "architecture",
    ["DeepseekV4ForCausalLM", "KimiK3ForConditionalGeneration", "LlamaForCausalLM"],
)
def test_non_qwen_pcp_allows_sub16_interleave_under_nhd(monkeypatch, architecture):
    monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
    config = PcpStaticSupportValidator.validate_platform_config(
        _vllm_config(pcp_size=4, interleave_size=4, architecture=architecture),
        kv_cache_layout="NHD",
    )

    assert config.enabled is True


def test_static_validator_without_model_config_allows_headtail_dcp_and_checks_moe():
    with (
        patch("vllm_torchtpu.patch_registry.apply"),
        patch(
            "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
        ),
    ):
        headtail_parallel = VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            parallel_config=ParallelConfig(
                tensor_parallel_size=2,
                prefill_context_parallel_size=4,
                decode_context_parallel_size=8,
                cp_kv_cache_interleave_size=4,
            ),
        )
    assert headtail_parallel.parallel_config.prefill_context_parallel_size == 4
    assert headtail_parallel.parallel_config.decode_context_parallel_size == 8

    for layout in ("NHD", "HND"):
        ok = PcpStaticSupportValidator.validate_platform_config(
            _vllm_config(
                architecture=None,
                tp_size=2,
                pcp_size=4,
                dcp_size=8,
                interleave_size=4,
            ),
            kv_cache_layout=layout,
        )
        assert ok.enabled is True

    with pytest.raises(NotImplementedError, match="requires --enable-expert-parallel"):
        PcpStaticSupportValidator.validate_platform_config(
            _vllm_config(architecture=None, is_moe_model=True),
            kv_cache_layout="NHD",
        )
