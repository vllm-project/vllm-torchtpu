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
"""Reads the Qwen3.5 entries for the tests: the production list in
models/qwen3_5/validation/ (the 1P1D accuracy gates and the two points whose
legs they run) and the other InferenceX AgentX submission points
(scripts/vllm/benchmark/inferencex/qwen3.5/agentx/), with a derived point
entry rendered from its base point as the AgentX README describes."""

from __future__ import annotations

import copy
import pathlib

import yaml

from vllm_torchtpu.models import qwen3_5

# The production list: the 1P1D accuracy gates and the points they name in
# base_point.
VALIDATION = pathlib.Path(qwen3_5.__file__).parent / "validation"
# The other submission points, beside the Qwen3.5 InferenceX scripts. Each
# derives its legs from a point in VALIDATION.
AGENTX = (
    pathlib.Path(__file__).resolve().parents[3]
    / "scripts"
    / "vllm"
    / "benchmark"
    / "inferencex"
    / "qwen3.5"
    / "agentx"
)
POINT_GLOB = "p[0-9][0-9]-*.yaml"
PRODUCTION_POINTS = sorted(VALIDATION.glob(POINT_GLOB))
AGENTX_POINTS = sorted(AGENTX.glob(POINT_GLOB))
# Every point, in point order whichever folder holds it.
POINTS = sorted(PRODUCTION_POINTS + AGENTX_POINTS, key=lambda p: p.name)
GATES = sorted(VALIDATION.glob("gate-*.yaml"))

# The keys a derived point entry's leg may set; everything else comes from
# the base point's leg.
DERIVED_LEG_KEYS = frozenset({"replicas", "from", "serve_args_override"})


def load(path: pathlib.Path) -> dict:
    """An entry as written."""
    with path.open() as f:
        return yaml.safe_load(f)


def point_path(number: int) -> pathlib.Path:
    (path,) = [p for p in POINTS if load(p)["point"] == number]
    return path


def override_serve_args(args: list[str], overrides: dict[str, str]) -> list[str]:
    """The serve arguments with each overridden flag's value replaced; every
    overridden flag must take a value in the base arguments."""
    out = list(args)
    for flag, value in overrides.items():
        assert out.count(flag) == 1, f"{flag} is not a base serve argument"
        out[out.index(flag) + 1] = value
    return out


def point(path: pathlib.Path) -> dict:
    """A point entry with whole legs: a derived entry (one with base_point)
    takes each leg of its base point, with its own replicas and serve
    argument overrides, and the base point's not_yet_supported."""
    entry = load(path)
    if "base_point" not in entry:
        return entry
    base = load(point_path(entry["base_point"]))
    assert "base_point" not in base, "a base point is a whole entry"
    assert "not_yet_supported" not in entry
    rendered = dict(entry)
    if "not_yet_supported" in base:
        rendered["not_yet_supported"] = copy.deepcopy(base["not_yet_supported"])
    rendered["legs"] = {}
    for name, leg in entry["legs"].items():
        assert set(leg) <= DERIVED_LEG_KEYS, f"{name}: {sorted(set(leg))}"
        whole = copy.deepcopy(base["legs"][name])
        whole["replicas"] = leg["replicas"]
        whole["serve_args"] = override_serve_args(
            whole["serve_args"], leg.get("serve_args_override", {})
        )
        rendered["legs"][name] = whole
    assert rendered["legs"].keys() == base["legs"].keys()
    return rendered
