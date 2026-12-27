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
"""VLLM_TPU_ENGINE_SWITCH_INTERVAL_US sets the engine core's GIL switch interval."""

import sys

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.core.engine_switch_interval import set_engine_switch_interval


@pytest.fixture
def restore_interval():
    saved = sys.getswitchinterval()
    yield
    sys.setswitchinterval(saved)


def test_off_leaves_interval(monkeypatch, restore_interval):
    monkeypatch.setattr(envs, "VLLM_TPU_ENGINE_SWITCH_INTERVAL_US", 0, raising=False)
    before = sys.getswitchinterval()
    assert set_engine_switch_interval() is False
    assert sys.getswitchinterval() == before


def test_on_sets_interval(monkeypatch, restore_interval):
    monkeypatch.setattr(envs, "VLLM_TPU_ENGINE_SWITCH_INTERVAL_US", 500, raising=False)
    assert set_engine_switch_interval() is True
    assert sys.getswitchinterval() == pytest.approx(500e-6)
