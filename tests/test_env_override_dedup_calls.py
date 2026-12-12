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
"""The shared feature inline_deduplicated_calls adds its libtpu flag."""

import pytest

from vllm_torchtpu import env_override, model_features

_FLAG = "--xla_tpu_enable_deduplicated_calls"


@pytest.fixture
def features(monkeypatch):
    def turn_on(**values):
        monkeypatch.setattr(
            model_features, "_current", model_features.SharedFeatures(**values)
        )

    return turn_on


@pytest.mark.parametrize("on", [False, True])
def test_feature_controls_flag(monkeypatch, features, on):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "")
    features(inline_deduplicated_calls=on)
    # Off: patch_registry tries again at the next stage.
    assert env_override.apply_feature_libtpu_flags() is (None if on else False)
    args = env_override.experimental_libtpu_init_args()
    assert (f"{_FLAG}=false" in args) is on


def test_explicit_flag_wins(monkeypatch, features):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", f"{_FLAG}=true")
    features(inline_deduplicated_calls=True)
    env_override.apply_feature_libtpu_flags()
    args = env_override.experimental_libtpu_init_args()
    assert [a for a in args if a.startswith(_FLAG)] == [f"{_FLAG}=true"]
