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
"""CPU checks of the Apriel-1.6-15B-Thinker model directory."""

import json
from pathlib import Path

import pytest

from vllm_torchtpu.models.apriel_16_15b_thinker import model
from vllm_torchtpu.models.apriel_16_15b_thinker.plans import PLANS
from vllm_torchtpu.models.apriel_16_15b_thinker.variants import VARIANTS

SNAPSHOTS = Path(model.__file__).parent / "validation" / "plan_snapshots"


def test_every_plan_has_its_snapshot_and_back():
    assert {p.stem for p in SNAPSHOTS.glob("*.json")} == set(PLANS)


@pytest.mark.parametrize("name", sorted(PLANS))
def test_plan_matches_snapshot(name):
    snapshot = json.loads((SNAPSHOTS / f"{name}.json").read_text())
    assert snapshot.pop("plan") == name
    assert snapshot == PLANS[name]


@pytest.mark.parametrize("name", sorted(PLANS))
def test_plan_variant_is_supported(name):
    assert PLANS[name]["variant"] in VARIANTS


def test_tp8_serve_args():
    assert model.serve_args("tp8") == [
        "--tensor-parallel-size",
        "8",
        "--data-parallel-size",
        "1",
        "--pipeline-parallel-size",
        "1",
        "--language-model-only",
        "--kv-cache-dtype",
        "fp8",
    ]
