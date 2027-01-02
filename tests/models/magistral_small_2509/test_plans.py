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
"""Each Magistral Small 2509 plan equals its reviewed snapshot."""

import ast
import json
from pathlib import Path

import pytest

import vllm_torchtpu.models

_MODEL_DIR = Path(vllm_torchtpu.models.__file__).parent / "magistral_small_2509"
_SNAPSHOTS = _MODEL_DIR / "validation" / "plan_snapshots"


def _plans() -> dict:
    tree = ast.parse((_MODEL_DIR / "plans.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and [t.id for t in node.targets] == ["PLANS"]:
            return ast.literal_eval(node.value)
    raise AssertionError("plans.py has no PLANS literal")


def test_every_snapshot_has_a_plan():
    assert sorted(p.stem for p in _SNAPSHOTS.glob("*.json")) == sorted(_plans())


@pytest.mark.parametrize("name", sorted(_plans()))
def test_plan_matches_snapshot(name):
    snapshot = json.loads((_SNAPSHOTS / f"{name}.json").read_text())
    assert snapshot.pop("plan") == name
    assert _plans()[name] == snapshot
