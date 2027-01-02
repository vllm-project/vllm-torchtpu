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
"""Fixtures shared by the telemetry tests."""

from __future__ import annotations

import pytest
from prometheus_client import REGISTRY
from vllm.v1.metrics.prometheus import unregister_vllm_metrics

from vllm_torchtpu.telemetry import placement_emitter as emitter


@pytest.fixture
def published_series():
    """Reads a metric's series in the default registry; forgets them afterwards."""

    def series(name: str) -> list[tuple[dict[str, str], float]]:
        return [
            (sample.labels, sample.value)
            for metric in REGISTRY.collect()
            for sample in metric.samples
            if sample.name == name
        ]

    yield series
    unregister_vllm_metrics()
    emitter._parallel_config_gauge.cache_clear()
