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
"""The deepseek_v41 model directory registers the experimental model."""

from types import SimpleNamespace

import pytest
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP

import vllm_torchtpu.models.deepseek_v41 as model_dir
from vllm_torchtpu.models.deepseek_v41.experimental import plan
from vllm_torchtpu.runner import model_adapters

_EXPERIMENTAL = "vllm_torchtpu.models.deepseek_v41.experimental"
_ARCHS = ("DeepseekV41ForCausalLM", "DeepseekV41VLForCausalLM")


@pytest.fixture(autouse=True)
def _restore_registries(monkeypatch):
    """register() writes process-wide registries; undo it after each test."""
    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    monkeypatch.setitem(
        MODELS_CONFIG_MAP,
        "DeepseekV41ForCausalLM",
        MODELS_CONFIG_MAP.get("DeepseekV41ForCausalLM"),
    )
    for table in (model_adapters._FACTORIES, model_adapters._SETUPS):
        for arch in _ARCHS:
            if arch in table:
                monkeypatch.setitem(table, arch, table[arch])
            else:
                monkeypatch.delitem(table, arch, raising=False)
    yield
    for table in (model_adapters._FACTORIES, model_adapters._SETUPS):
        for arch in _ARCHS:
            table.pop(arch, None)


def test_registers_the_vision_wrapper_and_the_dspark_draft():
    model_dir.register()
    models = ModelRegistry.models
    assert models["DeepseekV41ForCausalLM"].module_name == f"{_EXPERIMENTAL}.v2.model"
    assert models["DeepseekV41ForCausalLM"].class_name == "DeepseekV41VLForCausalLM"
    assert models["DSparkV41DraftModel"].module_name == f"{_EXPERIMENTAL}.v2.dspark"
    assert models["DSparkV41DraftModel"].class_name == "DSparkDeepseekV41ForCausalLM"


def test_config_hook_keeps_vllms_model_config_hook(monkeypatch):
    calls = []
    monkeypatch.setattr(
        f"{_EXPERIMENTAL}.config.verify_and_update_config", calls.append
    )
    model_dir.register()
    hook = MODELS_CONFIG_MAP["DeepseekV41ForCausalLM"]
    hook.verify_and_update_config("cfg")
    assert calls == ["cfg"]
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="deepseek_v41", quantization_config={"quant_method": "fp8"}
        ),
        hf_text_config=SimpleNamespace(quantization_config=None),
    )
    hook.verify_and_update_model_config(model_config)
    assert model_config.hf_config.quantization_config["quant_method"] == (
        "deepseek_v4_fp8"
    )


def test_register_twice_keeps_one_hook_level():
    model_dir.register()
    first = MODELS_CONFIG_MAP["DeepseekV41ForCausalLM"]
    model_dir.register()
    second = MODELS_CONFIG_MAP["DeepseekV41ForCausalLM"]
    assert second.__base__ is first.__base__


def test_registers_the_runner_hooks():
    model_dir.register()
    runner = SimpleNamespace(
        model_config=SimpleNamespace(architecture="DeepseekV41ForCausalLM")
    )
    hooks = model_adapters.select_model_adapter(runner)
    assert type(hooks).__name__ == "DeepseekV41Hooks"


def test_shared_features_only_for_this_model():
    other = SimpleNamespace(
        model_config=SimpleNamespace(architectures=["OtherForCausalLM"]),
        additional_config={},
    )
    assert model_dir.shared_features(other) == {}
    mine = SimpleNamespace(
        model_config=SimpleNamespace(architectures=["DeepseekV41ForCausalLM"]),
        additional_config={"model_plan": {"profile": "agentx-dp8-ep-dspark"}},
    )
    assert model_dir.shared_features(mine)["segment_tokenize"] is True


def test_runner_setup_binds_the_plan_and_registers_the_key(monkeypatch):
    calls = {}
    monkeypatch.setattr(
        "vllm_torchtpu.compilation.tpu_compiler.register_compile_cache_key",
        lambda owner, **kw: calls.update(owner=owner, **kw),
    )
    monkeypatch.setattr(
        f"{_EXPERIMENTAL}.runner_hooks.setup_runner",
        lambda vllm_config: calls.update(setup=vllm_config),
    )
    config = SimpleNamespace(
        additional_config={"model_plan": {"profile": "agentx-dp8-ep-dspark"}}
    )
    try:
        model_dir._setup_runner(config)
        assert plan.bound_plan() == {"serving": "agentx-dp8-ep-dspark"}
        assert plan.value("MOE_FUSED_EP_V2_PLAN_KERNEL") is True
        assert calls["owner"] == "deepseek_v41"
        assert calls["env_factors"] is plan.compile_key_factors
        assert calls["setup"] is config
        factors = plan.compile_key_factors()
        assert factors["model_plan"] == {"serving": "agentx-dp8-ep-dspark"}
    finally:
        plan.unbind()
