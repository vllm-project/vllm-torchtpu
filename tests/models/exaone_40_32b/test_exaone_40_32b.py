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
"""The exaone_40_32b plans match their reviewed snapshots."""

import json
from pathlib import Path

from vllm_torchtpu.models.exaone_40_32b import plans

_SNAPSHOTS = Path(plans.__file__).parent / "validation" / "plan_snapshots"


def test_every_plan_matches_its_snapshot():
    for name, plan in plans.PLANS.items():
        snapshot = json.loads((_SNAPSHOTS / f"{name}.json").read_text())
        assert snapshot == {"plan": name, **plan}, name


def test_every_snapshot_has_a_plan():
    assert {p.stem for p in _SNAPSHOTS.glob("*.json")} == set(plans.PLANS)
