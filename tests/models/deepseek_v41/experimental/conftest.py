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
"""Every test starts and ends with the model plan unbound (its defaults)."""

import contextlib

import pytest

from tests.models.deepseek_v41.experimental.engram_test_utils import (
    install_cpu_engram_transfer,
)


@pytest.fixture(autouse=True)
def _unbound_model_plan():
    from vllm_torchtpu.models.deepseek_v41.experimental import plan

    plan.unbind()
    yield
    plan.unbind()


@pytest.fixture
def cpu_engram_transfer(monkeypatch):
    install_cpu_engram_transfer(monkeypatch)


@pytest.fixture
def plan_features():
    """Serve the given plan feature values until the test ends."""
    from vllm_torchtpu.models.deepseek_v41.experimental import plan

    with contextlib.ExitStack() as stack:
        yield lambda **values: stack.enter_context(plan.override(**values))
