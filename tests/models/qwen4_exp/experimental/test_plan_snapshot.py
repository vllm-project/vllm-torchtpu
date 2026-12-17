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
"""`validation/plan_snapshot.json` is the plan's record: it must match `profiles`."""

import json
from pathlib import Path

from vllm_torchtpu.models.qwen4_exp.experimental import profiles


def test_plan_snapshot_matches_profiles():
    path = Path(profiles.__file__).parent / "validation" / "plan_snapshot.json"
    snapshot = json.loads(path.read_text())
    assert snapshot == {
        "plans": {
            name: {slot: variants[0] for slot, variants in slots.items()}
            for name, slots in profiles.PROFILES.items()
        },
        "default": profiles.DEFAULT_PROFILE,
    }
