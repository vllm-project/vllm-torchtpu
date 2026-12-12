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
"""Core qwen4_exp registration: the central registration names the core model
and config by path; the qwen4_exp model directory's register() adds nothing."""

from unittest import mock

from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP

import vllm_torchtpu.models.qwen4_exp as pkg
from vllm_torchtpu import models
from vllm_torchtpu.models.qwen4_exp.config import TPUQwen4ExpConfig
from vllm_torchtpu.models.vllm import register_models

_ARCHS = ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")


def test_qwen4_exp_is_a_listed_model_directory() -> None:
    assert "qwen4_exp" in models.MODEL_DIRECTORIES


def test_register_adds_nothing() -> None:
    with (
        mock.patch.object(ModelRegistry, "register_model") as register_model,
        mock.patch.dict(MODELS_CONFIG_MAP, clear=True),
    ):
        pkg.register()
        assert dict(MODELS_CONFIG_MAP) == {}
    register_model.assert_not_called()


def test_register_models_names_the_core_model() -> None:
    with (
        mock.patch.object(ModelRegistry, "register_model") as register_model,
        mock.patch.dict(MODELS_CONFIG_MAP),
    ):
        register_models()
        hooks = {arch: MODELS_CONFIG_MAP[arch] for arch in _ARCHS}
    registered = {call.args[0]: call.args[1] for call in register_model.call_args_list}
    core = "vllm_torchtpu.models.qwen4_exp.model:Qwen4ExpForCausalLM"
    assert {arch: registered[arch] for arch in _ARCHS} == dict.fromkeys(_ARCHS, core)
    assert hooks == dict.fromkeys(_ARCHS, TPUQwen4ExpConfig)
