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
"""Pytest configuration for the Qwen3.5 megakernel template's tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.megakernel.conftest import register_megakernel_cpu_plugin
from vllm_torchtpu.megakernel.adapter.testkit import route_lazy_loggers
from vllm_torchtpu.models.qwen3_5.megakernel import model

# The tests look profiles up by name; importing the folder registers nothing.
model.register()


def pytest_configure(config: pytest.Config) -> None:
    register_megakernel_cpu_plugin(config, root=Path(__file__).parent)


@pytest.fixture(autouse=True)
def _std_megakernel_loggers(monkeypatch: pytest.MonkeyPatch) -> None:
    route_lazy_loggers(monkeypatch, "vllm_torchtpu.models")
