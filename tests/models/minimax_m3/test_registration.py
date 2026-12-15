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
"""MiniMax M3 registers through its model directory at plugin load."""

from types import SimpleNamespace

import pytest
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP

from vllm_torchtpu.layers import register_layers
from vllm_torchtpu.layers.adapter.quantization import _MODEL_QUANT_CONFIGS
from vllm_torchtpu.models import minimax_m3
from vllm_torchtpu.models.minimax_m3.experimental import settings
from vllm_torchtpu.models.minimax_m3.experimental.dspark import (
    ARCHITECTURE,
    MiniMaxM3DSparkForCausalLM,
)
from vllm_torchtpu.models.minimax_m3.experimental.hooks import TPUMiniMaxM3Config
from vllm_torchtpu.models.minimax_m3.experimental.model import (
    MiniMaxM3SparseForCausalLM,
)
from vllm_torchtpu.models.minimax_m3.experimental.quant import MiniMaxM3QuantConfig
from vllm_torchtpu.runner import model_adapters

# register() needs `vllm_torchtpu.kv_cache_dtypes` (#3126).
pytest.importorskip(
    "vllm_torchtpu.kv_cache_dtypes", reason="needs kv_cache_dtypes from #3126"
)


def _register() -> None:
    """Plugin load, then the directory's own register() (MODEL_DIRECTORIES may
    not list it yet; registering twice is a no-op)."""
    register_layers()
    minimax_m3.register()


def test_minimax_m3_is_registered() -> None:
    _register()
    for arch in (
        "MiniMaxM3SparseForCausalLM",
        "MiniMaxM3SparseForConditionalGeneration",
    ):
        assert ModelRegistry.models[arch].load_model_cls() is (
            MiniMaxM3SparseForCausalLM
        )
        # A lazy hook class delegating to the experimental config hook.
        hook = MODELS_CONFIG_MAP[arch]
        assert hook.__name__ == "TPUMiniMaxM3ConfigHook"
        # The stock runner takes the experimental tier's hooks, with the
        # runtime registrations as its setup.
        assert arch in model_adapters._FACTORIES
        assert arch in model_adapters._SETUPS
    from vllm_torchtpu.models.minimax_m3.experimental.runner import MiniMaxM3Hooks

    runner = SimpleNamespace(model_config=SimpleNamespace(architecture=arch))
    assert isinstance(model_adapters.select_model_adapter(runner), MiniMaxM3Hooks)
    # The quant config registers from the model config hook (and the runner).
    hook.verify_and_update_model_config(None)
    assert _MODEL_QUANT_CONFIGS["mxfp8"] is MiniMaxM3QuantConfig


def test_dspark_is_registered() -> None:
    _register()
    entry = ModelRegistry.models[ARCHITECTURE]
    TPUMiniMaxM3Config.verify_and_update_model_config(None)
    assert entry.load_model_cls() is MiniMaxM3DSparkForCausalLM
    # The draft's MXFP8 linears resolve to the TPU MiniMax config.
    assert get_quantization_config("tpu-mxfp8") is MiniMaxM3QuantConfig


def test_experimental_flags_enter_the_compile_cache_key(monkeypatch) -> None:
    from vllm_torchtpu.models.minimax_m3.experimental import compile_key

    monkeypatch.delitem(settings.ACTIVE, "TPU_MINIMAX_M3_SP_MODE", raising=False)
    off = compile_key.env_factors()
    monkeypatch.setitem(settings.ACTIVE, "TPU_MINIMAX_M3_SP_MODE", "full")
    assert compile_key.env_factors() != off
    assert all(name not in off for name in compile_key.IGNORED)


def test_int4_kv_cache_dtype_is_registered() -> None:
    from types import SimpleNamespace

    import torch

    from vllm_torchtpu.layers.adapter.attention import TPU_STR_DTYPE_TO_TORCH_DTYPE
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    _register()
    for arch in ("MiniMaxM3SparseForCausalLM", ARCHITECTURE):
        cfg = SimpleNamespace(architectures=[arch])
        assert TpuPlatform.is_kv_cache_dtype_supported("int4_per_token_head", cfg)
    assert TPU_STR_DTYPE_TO_TORCH_DTYPE["int4_per_token_head"] is torch.float8_e4m3fn


def _plan_config(profile=None, architecture="MiniMaxM3SparseForCausalLM"):
    additional = {"model_plan": {"profile": profile}} if profile else {}
    return SimpleNamespace(
        model_config=SimpleNamespace(architecture=architecture),
        additional_config=additional,
    )


def test_shared_features_follow_the_reference_flags(monkeypatch) -> None:
    """Each field follows its reference flag in the profile's settings; the
    process's active settings are neither read nor changed."""
    from vllm_torchtpu import model_features

    assert minimax_m3.shared_features(_plan_config(architecture="Other")) == {}
    flags = minimax_m3._SHARED_FEATURE_FLAGS
    for flag in set(flags.values()):
        monkeypatch.setitem(settings.SERVED, flag, "0")
    # Active settings that say otherwise are not read.
    for flag in set(flags.values()):
        monkeypatch.setitem(settings.ACTIVE, flag, "1")
    active = dict(settings.ACTIVE)
    off = minimax_m3.shared_features(_plan_config())
    assert off.pop("sampler_top_p_only") is True  # always on, as served
    # compact_new_req_tokens_min is a size, read only with the feature on.
    assert off.pop("compact_new_req_tokens_min") == 4096
    assert not any(off.values())
    for field, flag in flags.items():
        monkeypatch.setitem(settings.SERVED, flag, "1")
        assert minimax_m3.shared_features(_plan_config())[field] is True
    monkeypatch.setitem(settings.SERVED, "TPU_COMPACT_NEW_REQ_TOKENS_MIN", "512")
    features = minimax_m3.shared_features(_plan_config())
    assert features["compact_new_req_tokens_min"] == 512
    assert features["subst_fresh_ids"] and features["subst_extract_fused"]
    assert active == settings.ACTIVE
    # Every name is a SharedFeatures field.
    model_features.SharedFeatures(**features)


def test_shared_features_match_the_tier_reads_for_every_profile() -> None:
    """For every profile, shared_features() returns what the tier's own
    reads (`envs`) give once that profile's settings are selected."""
    from vllm_torchtpu.models.minimax_m3.experimental import envs, profiles

    for name in profiles.PROFILES:
        features = minimax_m3.shared_features(_plan_config(name))
        settings.configure(name)
        expected = {
            field: getattr(envs, flag)
            for field, flag in minimax_m3._SHARED_FEATURE_FLAGS.items()
        }
        expected["compact_new_req_tokens_min"] = envs.TPU_COMPACT_NEW_REQ_TOKENS_MIN
        expected["sampler_top_p_only"] = True
        assert features == expected, name


def test_mxfp8_checkpoint_passes_quant_validation() -> None:
    """vLLM's ModelConfig runs the config hook (registered by register(),
    so at plugin load) before it validates the quant method: the hook
    registers the MXFP8 / NVFP4 config, so the checkpoint's ``mxfp8``
    validates on TPU, and the TPU model class serves both architectures
    instead of vLLM's own MiniMax M3 (CUDA-only kernels)."""
    import inspect

    from vllm.config.model import ModelConfig

    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    post_init = inspect.getsource(ModelConfig.__post_init__)
    assert post_init.index("self._try_verify_and_update_model_config()") < (
        post_init.index("self._verify_quantization()")
    )
    _register()
    for arch in (
        "MiniMaxM3SparseForCausalLM",
        "MiniMaxM3SparseForConditionalGeneration",
    ):
        MODELS_CONFIG_MAP[arch].verify_and_update_model_config(None)
        TpuPlatform.verify_quantization("mxfp8")
        cls = ModelRegistry.models[arch].load_model_cls()
        assert cls.__module__ == "vllm_torchtpu.models.minimax_m3.experimental.model"


def test_shared_features_follow_the_profile() -> None:
    """shared_features() runs before the runner setup selects the profile's
    settings, so it reads the profile its config names: agentx-c4 turns on
    what the served c4 config ran with, without selecting its settings."""
    c4 = minimax_m3.shared_features(_plan_config("agentx-c4"))
    assert c4["sampling_params_reuse"] and c4["subst_extract_fused"]
    assert c4["release_jax_caches"] is False
    r5 = minimax_m3.shared_features(_plan_config())
    assert r5["release_jax_caches"] and not r5["sampling_params_reuse"]
    assert settings.ACTIVE == {}
