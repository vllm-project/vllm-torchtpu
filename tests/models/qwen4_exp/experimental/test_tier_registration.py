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
    registered = {call.args[0]: call.args[1] for call in register_model.call_args_list}
    assert registered == {
        **{arch: f"{_EXP}.model:Qwen4ExpForCausalLM" for arch in _ARCHS},
        "Qwen4ExpMTP": f"{_EXP}.mtp:Qwen4ExpMTP",
    }
    # The stock runner takes the tier's adapter and setup, imported on use.
    assert set(factories.values()) == {pkg._make_adapter}
    assert set(setups.values()) == {pkg._setup_runner}
    # The config hook runs the experimental config hook.
    with mock.patch(
        f"{_EXP}.config.TPUQwen4ExpConfig.verify_and_update_config"
    ) as verify:
        hooks[_ARCHS[0]].verify_and_update_config("cfg")
    verify.assert_called_once_with("cfg")


def test_shared_features_is_empty_for_other_models():
    cfg = SimpleNamespace(model_config=SimpleNamespace(architecture="OtherModel"))
    with mock.patch(f"{_EXP}.plan.shared_features") as plan:
        assert pkg.shared_features(cfg) == {}
    plan.assert_not_called()


@pytest.mark.parametrize("arch", _ARCHS)
def test_shared_features_asks_the_plan_for_qwen4_exp(arch):
    cfg = SimpleNamespace(model_config=SimpleNamespace(architecture=arch))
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
    # configure() over the tier listed after qwen4_exp, as at plugin load.
    monkeypatch.setattr(
        models, "MODEL_DIRECTORIES", ("qwen4_exp", "qwen4_exp.experimental")
    )
    cfg = _served_config(arch, DEFAULT_PROFILE)
    model_features.configure(cfg)
    assert model_features.current() == model_features.SharedFeatures(
        **pkg.shared_features(cfg)
    )
