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
"""The DeepSeek-V4.1 model plan: profiles, features and shared features."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.model_features import SharedFeatures
from vllm_torchtpu.models.deepseek_v41.experimental import plan, variants


def _config(additional=None):
    return SimpleNamespace(additional_config=additional or {})


def test_no_profile_serves_the_defaults():
    assert plan.profile_name(_config()) == "reference"
    assert plan.features(plan.resolve_plan(_config())) == variants.DEFAULTS


def test_agentx_profile_serves_the_benchmark_values():
    config = _config({"model_plan": {"profile": "agentx-dp8-ep-dspark"}})
    feats = plan.features(plan.resolve_plan(config))
    assert feats["VLLM_TPU_SEGMENT_TOKENIZE"] is True
    assert feats["VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS"] == 64
    assert feats["MOE_FUSED_EP_V2_PLAN_KERNEL"] is True
    assert feats["TPU_GC_POLICY"] == "freeze"


@pytest.mark.parametrize(
    "additional",
    [{"model_plan": {"profile": "nope"}}, {"model_plan": {"other": 1}}],
)
def test_bad_plan_config_raises(additional):
    with pytest.raises(ValueError):
        plan.profile_name(_config(additional))


def test_override_and_unbind():
    with plan.override(TPU_DEEPSEEK_V41_ENGRAM_HBM="off"):
        assert plan.value("TPU_DEEPSEEK_V41_ENGRAM_HBM") == "off"
    assert plan.value("TPU_DEEPSEEK_V41_ENGRAM_HBM") == "auto"
    with pytest.raises(KeyError):
        plan.value("NOT_A_FEATURE")
    with pytest.raises(KeyError), plan.override(NOT_A_FEATURE=1):
        pass


@pytest.mark.parametrize("profile", ["reference", "agentx-dp8-ep-dspark"])
def test_shared_features_are_valid_fields(profile):
    config = _config({"model_plan": {"profile": profile}})
    SharedFeatures(**plan.shared_features(config))


def test_no_eligible_variant_raises(monkeypatch):
    never = variants.Variant({}, eligible=lambda vllm_config: False)
    monkeypatch.setitem(variants.VARIANTS, "serving", {"reference": never})
    with pytest.raises(ValueError, match="no eligible serving variant"):
        plan.resolve_plan(_config())
