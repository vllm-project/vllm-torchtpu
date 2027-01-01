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
"""CPU unit tests for VLLM_TPU_LAND_PACE (land_pace.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.qwen4_exp.experimental import land_pace as lp


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", None),
        ("0", None),
        (None, None),
        ("1:4", (1, 4)),
        ("512", (512, lp.DEFAULT_MAX_HOLD)),
        ("256:0", (256, 0)),
    ],
)
def test_parse_valid(raw, expected):
    assert lp.parse(raw) == expected


@pytest.mark.parametrize("raw", ["a", "1:2:3", "0:1", "-5", "10:-1"])
def test_parse_invalid_raises(raw):
    with pytest.raises(ValueError):
        lp.parse(raw)


def test_build_refuses_consumer_without_landx(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_LAND_PACE", "1:4")
    with pytest.raises(ValueError):
        lp.build(landx=False, producer=False, role="scheduler")
    # Producer ignores the consumer-only knob.
    assert lp.build(landx=False, producer=True, role="scheduler") is None
    # Consumer with landx enabled builds a LandPace instance.
    pace = lp.build(landx=True, producer=False, role="scheduler")
    assert isinstance(pace, lp.LandPace)
    assert (pace.budget, pace.max_hold) == (1, 4)


def _req(finished: bool = False):
    return SimpleNamespace(is_finished=lambda: finished)


def test_split_budget_carry_age_out_finished_and_non_held():
    pace = lp.LandPace(budget=100, max_hold=2)
    pace.note_alloc("r1", 60)
    pace.note_alloc("r2", 50)
    pace.note_alloc("r3", 20)
    # r4 has no alloc record -> falls back to full budget (100).
    held = {"r1", "r2", "r3", "r4", "fin"}
    loads = {k: _req(k == "fin") for k in held}

    # Build 1: non_held passes through; r1 fits (60); r2 would exceed 100 -> carried
    # (stop=True keeps strict age order so r3 is also carried); fin is named at once.
    named, carried = pace.split(["non_held", "r1", "r2", "r3", "fin"], held, loads)
    assert named == ["non_held", "r1", "fin"]
    assert carried == ["r2", "r3"]
    assert pace.age == {"r2": 1, "r3": 1}

    # Build 2: carried loads first, then r4. r2 (50) + r3 (20) <= 100 both fit;
    # r4 falls back to budget=100 -> carried.
    named2, carried2 = pace.split([*carried, "r4"], held, loads)
    assert named2 == ["r2", "r3"]
    assert carried2 == ["r4"]
    assert pace.age == {"r4": 1}

    # Build 3: r4 carried again behind a large r5 (budgeted=0 always names oldest).
    pace.note_alloc("r5", 200)
    held2 = {"r4", "r5"}
    loads2 = {"r4": _req(), "r5": _req()}
    named3, carried3 = pace.split(["r5", "r4"], held2, loads2)
    assert named3 == ["r5"]
    assert carried3 == ["r4"]
    assert pace.age == {"r4": 2}

    # Build 4: r4 reaches age == max_hold (2) -> forced out even behind r6.
    pace.note_alloc("r6", 100)
    held3 = {"r4", "r6"}
    loads3 = {"r4": _req(), "r6": _req()}
    named4, carried4 = pace.split(["r6", "r4"], held3, loads3)
    assert named4 == ["r6", "r4"]
    assert carried4 == []
    assert pace.counts["forced"] == 1


def test_split_max_hold_zero_never_carries():
    pace = lp.LandPace(budget=10, max_hold=0)
    pace.note_alloc("a", 50)
    pace.note_alloc("b", 50)
    named, carried = pace.split(["a", "b"], {"a", "b"}, {"a": _req(), "b": _req()})
    assert named == ["a", "b"]
    assert carried == []
    assert pace.counts["forced"] == 1
