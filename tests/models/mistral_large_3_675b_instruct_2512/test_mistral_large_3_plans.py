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
"""Mistral Large 3's served plans equal their reviewed snapshots."""

import ast
import json
from pathlib import Path

import vllm_torchtpu

MODEL_DIR = (
    Path(vllm_torchtpu.__file__).resolve().parent
    / "models"
    / "mistral_large_3_675b_instruct_2512"
)


def _plans() -> dict:
    tree = ast.parse((MODEL_DIR / "plans.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PLANS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("plans.py defines no PLANS literal")


def test_every_plan_matches_its_snapshot():
    plans = _plans()
    snapshots = {
        p.stem: json.loads(p.read_text())
        for p in (MODEL_DIR / "validation" / "plan_snapshots").glob("*.json")
    }
    assert sorted(plans) == sorted(snapshots)
    for name, plan in plans.items():
        assert snapshots[name] == {"plan": name, **plan}, name
