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
"""The listed qwen4_exp model directories."""

from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from vllm_torchtpu import model_features, models

_CORE_ARCHS = ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")
_TIER_ARCH = "Qwen4ExpExperimentalForCausalLM"
_PLAN = {"model_plan": {"profile": "agentx-c32"}}


def test_only_the_qwen4_exp_tier_is_a_listed_model_directory() -> None:
    names = models.MODEL_DIRECTORIES
    # The tier adds its own architecture; core qwen4_exp keeps the legacy
    # registration.
    assert "qwen4_exp.experimental" in names
    assert "qwen4_exp" not in names


@pytest.fixture
def _fresh_features() -> Iterator[None]:
    model_features.reset()
    yield
    model_features.reset()


def _config(arch: str, additional: dict) -> SimpleNamespace:
    # `architectures` too: a listed directory such as qwen3_5 reads it.
    return SimpleNamespace(
        model_config=SimpleNamespace(architecture=arch, architectures=[arch]),
        additional_config=additional,
    )


@pytest.mark.usefixtures("_fresh_features")
@pytest.mark.parametrize(
    ("arch", "additional"),
    [*((arch, {}) for arch in _CORE_ARCHS), (_TIER_ARCH, {}), (_TIER_ARCH, _PLAN)],
    ids=[*_CORE_ARCHS, "tier-no-plan", "tier-model-plan"],
)
def test_configure_accepts_the_qwen4_exp_shared_features(
    arch: str, additional: dict
) -> None:
    # configure() walks the listed directories as at plugin load; it raises
    # if a listed directory asks for a name SharedFeatures does not define.
    model_features.configure(_config(arch, additional))


@pytest.mark.usefixtures("_fresh_features")
@pytest.mark.parametrize("arch", _CORE_ARCHS)
def test_configure_rejects_a_model_plan_on_cores_architecture(arch: str) -> None:
    # Without --hf-overrides, core would serve the checkpoint and ignore the plan.
    with pytest.raises(ValueError, match="ignores model_plan"):
        model_features.configure(_config(arch, _PLAN))
