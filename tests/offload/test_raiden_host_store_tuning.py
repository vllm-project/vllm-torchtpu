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
"""Raiden host-store tuning keys (`HostStoreTuning`): parsing."""

from dataclasses import dataclass

import pytest

from vllm_torchtpu.offload.raiden_store import HostStoreTuning


@dataclass(frozen=True)
class _SampleTuning(HostStoreTuning):
    sample_flag: bool = False
    sample_count: int = 0
    untouched_flag: bool = False


def test_defaults_are_off():
    tuning = HostStoreTuning.from_extra_config({})
    assert tuning == HostStoreTuning()
    assert tuning.non_default() == {}


def test_from_extra_config_parses_and_validates_fields():
    tuning = _SampleTuning.from_extra_config(
        {"sample_flag": "true", "sample_count": "8"}
    )
    assert tuning == _SampleTuning(sample_flag=True, sample_count=8)
    assert tuning.non_default() == {"sample_flag": True, "sample_count": 8}

    with pytest.raises(ValueError, match="sample_count"):
        _SampleTuning.from_extra_config({"sample_count": -1})

    with pytest.raises(ValueError, match="sample_count"):
        _SampleTuning.from_extra_config({"sample_count": True})
