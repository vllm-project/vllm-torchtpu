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
"""models/qwen4_exp/experimental register(): the experimental tier is its own
model directory and serves the Qwen4Exp architectures, registered by path."""

import dataclasses
from types import SimpleNamespace
from unittest import mock

import pytest
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP

import vllm_torchtpu.models.qwen4_exp.experimental as pkg
from vllm_torchtpu import model_features, models
from vllm_torchtpu.models.qwen4_exp.experimental import plan
from vllm_torchtpu.models.qwen4_exp.experimental.profiles import (
    DEFAULT_PROFILE,
    PROFILES,
)
from vllm_torchtpu.models.vllm import register_models
from vllm_torchtpu.runner import model_adapters

_ARCHS = ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")
_EXP = "vllm_torchtpu.models.qwen4_exp.experimental"


def test_register_serves_the_experimental_tier():
    with (
        mock.patch.object(ModelRegistry, "register_model") as register_model,
        mock.patch.dict(MODELS_CONFIG_MAP),
        mock.patch.dict(model_adapters._FACTORIES),
        mock.patch.dict(model_adapters._SETUPS),
    ):
        pkg.register()
        hooks = {arch: MODELS_CONFIG_MAP[arch] for arch in _ARCHS}
        factories = {arch: model_adapters._FACTORIES[arch] for arch in _ARCHS}
        setups = {arch: model_adapters._SETUPS[arch] for arch in _ARCHS}
    # At plugin load only the MTP draft; the model waits for a model plan.
    registered = {call.args[0]: call.args[1] for call in register_model.call_args_list}
    assert registered == {"Qwen4ExpMTP": f"{_EXP}.mtp:Qwen4ExpMTP"}
    assert {hook.__name__ for hook in hooks.values()} == {"TPUQwen4ExpConfigHook"}
    # The stock runner takes the tier's adapter and setup, imported on use.
    assert set(factories.values()) == {pkg._make_adapter}
    assert set(setups.values()) == {pkg._setup_runner}


def _config(arch: str, additional: dict, speculative=None) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(architecture=arch),
        additional_config=additional,
        speculative_config=speculative,
    )


_WITH_PLAN = {plan.PLAN_KEY: {"profile": DEFAULT_PROFILE}}


def test_plan_key_is_the_plans():
    assert pkg._PLAN_KEY == plan.PLAN_KEY


@pytest.mark.parametrize("arch", _ARCHS)
@pytest.mark.parametrize(
    ("additional", "served"),
    [({}, False), ({"other": 1}, False), (_WITH_PLAN, True)],
    ids=["no-additional-config", "no-model-plan", "model-plan"],
)
def test_serves_only_with_a_model_plan(arch, additional, served):
    assert pkg.serves(_config(arch, additional)) is served
    assert pkg.serves(_config("OtherModel", additional)) is False


@pytest.fixture
def _registries():
    with (
        mock.patch.dict(ModelRegistry.models),
        mock.patch.dict(MODELS_CONFIG_MAP),
        mock.patch.dict(model_adapters._FACTORIES),
        mock.patch.dict(model_adapters._SETUPS),
    ):
        register_models()
        pkg.register()
        yield


@pytest.mark.usefixtures("_registries")
@pytest.mark.parametrize("arch", _ARCHS)
def test_without_a_model_plan_core_serves_a_non_fp8_config(arch):
    # The core config hook accepts the tiny bf16 test model (the tier's
    # rejects any checkpoint but block128 FP8), and the core model stays.
    from tests.models.qwen4_exp.test_qwen4_exp import (
        _text_config,
        _vllm_config_for_checks,
    )
    from vllm_torchtpu.models.qwen4_exp.config import TPUQwen4ExpConfig
    from vllm_torchtpu.models.qwen4_exp.model import Qwen4ExpForCausalLM

    cfg = _vllm_config_for_checks(_text_config())
    cfg.model_config.architecture = arch
    cfg.additional_config = {}
    with (
        mock.patch(f"{_EXP}.config.TPUQwen4ExpConfig.verify_and_update_config") as exp,
        mock.patch.object(
            TPUQwen4ExpConfig,
            "verify_and_update_config",
            wraps=TPUQwen4ExpConfig.verify_and_update_config,
        ) as core,
    ):
        MODELS_CONFIG_MAP[arch].verify_and_update_config(cfg)
    exp.assert_not_called()
    # Core's config hook ran (its checks and normalization), not just core's model.
    core.assert_called_once_with(cfg)
    assert ModelRegistry.models[arch].load_model_cls() is Qwen4ExpForCausalLM


@pytest.mark.usefixtures("_registries")
@pytest.mark.parametrize("arch", _ARCHS)
def test_with_a_model_plan_the_tier_serves(arch):
    from vllm_torchtpu.models.qwen4_exp.experimental.model import (
        Qwen4ExpForCausalLM,
    )

    cfg = _config(arch, _WITH_PLAN)
    with (
        mock.patch(f"{_EXP}.config.TPUQwen4ExpConfig.verify_and_update_config") as exp,
        mock.patch(
            "vllm_torchtpu.models.qwen4_exp.config.TPUQwen4ExpConfig."
            "verify_and_update_config"
        ) as core,
    ):
        MODELS_CONFIG_MAP[arch].verify_and_update_config(cfg)
    exp.assert_called_once_with(cfg)
    core.assert_not_called()
    assert ModelRegistry.models[arch].load_model_cls() is Qwen4ExpForCausalLM


@pytest.mark.usefixtures("_registries")
@pytest.mark.parametrize("arch", _ARCHS)
def test_with_a_model_plan_speculative_decoding_is_rejected(arch):
    """No draft proposer feeds the tier's MTP draft its hc_count * H wide
    hidden state until the draft proposer hook (#3380, #3218), so a config
    with a model plan and a speculative config fails at the config hook,
    before the tier's model is registered."""
    from vllm_torchtpu.models.qwen4_exp.model import Qwen4ExpForCausalLM

    cfg = _config(arch, _WITH_PLAN, SimpleNamespace(method="mtp"))
    with (
        mock.patch(f"{_EXP}.config.TPUQwen4ExpConfig.verify_and_update_config") as exp,
        pytest.raises(NotImplementedError, match="speculative decoding"),
    ):
        MODELS_CONFIG_MAP[arch].verify_and_update_config(cfg)
    exp.assert_not_called()
    assert ModelRegistry.models[arch].load_model_cls() is Qwen4ExpForCausalLM


@pytest.mark.usefixtures("_registries")
@pytest.mark.parametrize("arch", _ARCHS)
def test_runner_hooks_only_with_a_model_plan(arch):
    from vllm_torchtpu.models.qwen4_exp.experimental.model import (
        Qwen4ExpForCausalLM,
    )

    plain = _config(arch, {})
    with mock.patch(f"{_EXP}.hooks.setup_runner") as setup:
        model_adapters.run_model_setup(plain)
    setup.assert_not_called()
    assert (
        model_adapters.select_model_adapter(
            SimpleNamespace(vllm_config=plain, model_config=plain.model_config)
        )
        is None
    )
    assert ModelRegistry.models[arch].load_model_cls() is not Qwen4ExpForCausalLM

    served = _config(arch, _WITH_PLAN)
    with mock.patch(f"{_EXP}.hooks.setup_runner") as setup:
        model_adapters.run_model_setup(served)
    setup.assert_called_once_with(served)
    # The worker serves the tier's model, registered before the model loads.
    assert ModelRegistry.models[arch].load_model_cls() is Qwen4ExpForCausalLM
    with mock.patch(f"{_EXP}.hooks.make_adapter", return_value=None) as make:
        runner = SimpleNamespace(vllm_config=served, model_config=served.model_config)
        model_adapters.select_model_adapter(runner)
    make.assert_called_once_with(runner)


@pytest.mark.usefixtures("_registries")
@pytest.mark.parametrize("arch", _ARCHS)
def test_a_config_without_a_plan_after_one_with_loads_core(arch):
    """The registry is process-wide: an engine without a model plan that
    follows one with a plan in the same process loads core's model, through
    the config hook and the worker's setup alike."""
    from vllm_torchtpu.models.qwen4_exp.experimental.model import (
        Qwen4ExpForCausalLM as TierModel,
    )
    from vllm_torchtpu.models.qwen4_exp.model import Qwen4ExpForCausalLM

    served, plain = _config(arch, _WITH_PLAN), _config(arch, {})
    for step in ("config", "setup"):
        with (
            mock.patch(f"{_EXP}.config.TPUQwen4ExpConfig.verify_and_update_config"),
            mock.patch(f"{_EXP}.hooks.setup_runner"),
        ):
            MODELS_CONFIG_MAP[arch].verify_and_update_config(served)
        assert ModelRegistry.models[arch].load_model_cls() is TierModel
        if step == "config":
            with mock.patch(
                "vllm_torchtpu.models.qwen4_exp.config.TPUQwen4ExpConfig."
                "verify_and_update_config"
            ):
                MODELS_CONFIG_MAP[arch].verify_and_update_config(plain)
        else:
            model_adapters.run_model_setup(plain)
        assert ModelRegistry.models[arch].load_model_cls() is Qwen4ExpForCausalLM


def test_tier_model_has_the_core_model_interfaces():
    # The config hook swaps the model class after vLLM inspected the core one
    # for the model config; only a field nothing reads may differ.
    from vllm.model_executor.models.registry import _ModelInfo

    from vllm_torchtpu.models.qwen4_exp.experimental.model import (
        Qwen4ExpForCausalLM as Tier,
    )
    from vllm_torchtpu.models.qwen4_exp.model import Qwen4ExpForCausalLM as Core

    core = dataclasses.asdict(_ModelInfo.from_model_cls(Core))
    tier = dataclasses.asdict(_ModelInfo.from_model_cls(Tier))
    assert {k for k in core if core[k] != tier[k]} <= {"requires_raw_input_tokens"}


def test_shared_features_is_empty_for_other_models():
    cfg = SimpleNamespace(model_config=SimpleNamespace(architecture="OtherModel"))
    with mock.patch(f"{_EXP}.plan.shared_features") as plan:
        assert pkg.shared_features(cfg) == {}
    plan.assert_not_called()


@pytest.mark.parametrize("arch", _ARCHS)
def test_shared_features_asks_the_plan_for_qwen4_exp(arch):
    cfg = _config(arch, _WITH_PLAN)
    with mock.patch(
        f"{_EXP}.plan.shared_features", return_value={"asked": True}
    ) as plan_features:
        assert pkg.shared_features(cfg) == {"asked": True}
    plan_features.assert_called_once_with(cfg)


def _served_config(arch: str, profile: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(architecture=arch),
        additional_config={plan.PLAN_KEY: {"profile": profile}},
    )


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_shared_features_are_shared_features_fields(profile):
    # model_features.configure() raises on a name SharedFeatures does not
    # define; every profile asks only for fields shared code has.
    fields = {field.name for field in dataclasses.fields(model_features.SharedFeatures)}
    asked = pkg.shared_features(_served_config(_ARCHS[0], profile))
    assert set(asked) <= fields, sorted(set(asked) - fields)


@pytest.fixture
def _fresh_features():
    model_features.reset()
    yield
    model_features.reset()


@pytest.mark.usefixtures("_fresh_features")
@pytest.mark.parametrize("arch", _ARCHS)
def test_configure_collects_the_tier_shared_features(arch, monkeypatch):
    # configure() over the listed tier, as at plugin load.
    monkeypatch.setattr(models, "MODEL_DIRECTORIES", ("qwen4_exp.experimental",))
    cfg = _served_config(arch, DEFAULT_PROFILE)
    model_features.configure(cfg)
    assert model_features.current() == model_features.SharedFeatures(
        **pkg.shared_features(cfg)
    )


@pytest.mark.parametrize("arch", _ARCHS)
def test_shared_features_are_empty_without_a_model_plan(arch):
    with mock.patch(f"{_EXP}.plan.shared_features") as plan_features:
        assert pkg.shared_features(_config(arch, {})) == {}
    plan_features.assert_not_called()
