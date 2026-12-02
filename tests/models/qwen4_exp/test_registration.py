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
"""models/qwen4_exp register(): the experimental tier serves the Qwen4Exp
architectures, registered by path without importing it."""

from unittest import mock

from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP

import vllm_torchtpu.models.qwen4_exp as pkg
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


def test_register_models_leaves_qwen4_exp_to_its_directory():
    from vllm_torchtpu.models.vllm import register_models

    with (
        mock.patch.object(ModelRegistry, "register_model") as register_model,
        mock.patch.dict(MODELS_CONFIG_MAP),
    ):
        register_models()
    registered = {call.args[0] for call in register_model.call_args_list}
    assert not registered & set(_ARCHS)
