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

from pathlib import Path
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


def test_graph_neutral_shared_features_stay_out_of_the_compile_key():
    from vllm_torchtpu import model_features

    neutral = plan.SHARED_FEATURES["detok_prime_suffix"]
    graph = plan.SHARED_FEATURES["onehot_table_lookup"]
    assert "detok_prime_suffix" in model_features.graph_neutral_fields()
    default = plan.compile_key_factors()
    assert neutral not in default["model_plan_features"]
    with plan.override(**{neutral: not plan.value(neutral)}):
        assert plan.compile_key_factors() == default
    with plan.override(**{graph: not plan.value(graph)}):
        assert plan.compile_key_factors() != default


def test_graph_neutral_plan_features_only_feed_shared_features():
    # compile_key_factors may leave these out only because no model code
    # reads them: they only turn on their shared field.
    from vllm_torchtpu import model_features

    names = [
        plan.SHARED_FEATURES[shared]
        for shared in model_features.graph_neutral_fields()
        if shared in plan.SHARED_FEATURES
    ]
    root = Path(plan.__file__).parent
    readers = [
        path.relative_to(root).as_posix()
        for path in sorted(root.rglob("*.py"))
        if path.name not in ("plan.py", "variants.py", "profiles.py")
        and any(name in path.read_text() for name in names)
    ]
    assert names and not readers
