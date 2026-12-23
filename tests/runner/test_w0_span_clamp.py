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
"""q38 W0's span-clamp lane (ex.meta row 0 lane 7, ``span_clamp_lane`` v1):
parsed from the sidecar, counted and logged on served and shadow steps and
never refused (runner/w0_program.py, runner/w0_check.py, runner/w0_step.py).
Each check carries a control that must read the other way."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.runner.test_w0_dual import _dual, _step
from tests.runner.test_w0_serve import MESH_ORDER, WORLD, _row, _w0
from vllm_torchtpu.runner import w0_check, w0_step
from vllm_torchtpu.runner import w0_program as wp

CLAMP_FORM = {
    "form": "span_clamp_lane",
    "lane": 7,
    "version": 1,
    "meaning": "requests whose landed slots passed the QSA span table's capacity",
}


def test_sidecar_span_clamp_lane_parsed_and_declared():
    """The combined keys' meta caps (dropped, timeout, marker, fill-over and
    span-clamp lanes) parse; lane 7 is a declared lane its writer must hold.
    Controls: version 2, two span-clamp lanes, and the form unknown to a
    reader without it refuse by name."""
    caps = [
        {"form": "dropped_lane", "lane": 3},
        {"form": "timeout_lane", "lane": 4},
        {"form": "marker_lane", "lane": 5, "value": 1447833687},
        {"form": "fill_over_lane", "lane": 6, "bits": {"requests": 1}},
        CLAMP_FORM,
    ]
    assert wp.span_clamp_of(caps) == 7
    assert wp.span_clamp_of(caps[:4]) is None
    # The lane forms are not cap forms: the cap test is the dropped lane's.
    assert wp.cap_refusal_of(caps).dropped_lane == 3
    prog = SimpleNamespace(span_clamp=7, side={})
    assert ("ex.meta", 7, "the span-clamp lane") in wp.declared_lanes(prog)
    assert wp.lanes_unwritten(prog, []) == [
        "the span-clamp lane (ex.meta lane 7): no writer named"
    ]
    with pytest.raises(wp.W0ProgramError, match="version 2"):
        wp.span_clamp_of([{**CLAMP_FORM, "version": 2}])
    with pytest.raises(wp.W0ProgramError, match="2 span-clamp lanes"):
        wp.span_clamp_of([CLAMP_FORM, {**CLAMP_FORM, "lane": 8}])
    with pytest.raises(wp.W0ProgramError, match="is not known"):
        wp.span_clamp_of([{"form": "span_clamp_lanes", "lane": 7}])


def _clamp_w0():
    w = _w0(0)
    w.watch.span_clamp = 7
    w.slots = 64
    return w


def test_served_summary_counts_a_clamp_and_refuses_nothing():
    """A served step whose rank 5 reads lane 7 = 3 and rank 2 = 1: no fault,
    one SPAN CLAMP line with the count by rank and the step's request slots,
    and the leg's counts. Control: the same rows with lane 7 at 0 log and
    count nothing; a program stating no span-clamp lane reads none."""
    w = _clamp_w0()
    off = w.plant_off
    sets = {5: [(7, 3)], 2: [(7, 1)]}
    rows = torch.stack(
        [
            _row(MESH_ORDER[m], 160, off, sets.get(MESH_ORDER[m], ()))
            for m in range(WORLD)
        ]
    ).numpy()
    faults, lines = w.summary_faults(9, rows, live=(40, 121892))
    assert faults == {}
    (line,) = [x for x in lines if x.startswith("SPAN CLAMP")]
    assert "served step 9: 4 requests x QSA layers" in line
    assert "2: 1" in line and "5: 3" in line
    assert "40 live of 64 request slots, largest context 121892" in line
    assert "not refused" in line
    assert (w.watch.span_clamp_steps, w.watch.span_clamp_total) == (1, 4)
    assert w.watch.span_clamp_max == 4
    assert "steps with clamped QSA spans 1 of 1 read, clamps 4" in (
        w.watch.span_clamp_line()
    )
    clean = torch.stack([_row(MESH_ORDER[m], 160, off) for m in range(WORLD)]).numpy()
    faults, lines = w.summary_faults(10, clean, live=(40, 1))
    assert faults == {} and not [x for x in lines if "SPAN CLAMP" in x]
    assert w.watch.span_clamp_steps == 1
    plain = _w0(0)
    faults, lines = plain.summary_faults(11, rows, live=(40, 1))
    assert faults == {} and not [x for x in lines if "SPAN CLAMP" in x]
    assert plain.watch.span_clamp_steps == 0
    assert plain.watch.span_clamp_line() == "the program states no span-clamp lane"


def test_served_step_report_carries_its_live_requests():
    """Through a 64-slot served step and rank 0's report: the step's live
    requests and largest context ride the report, and its summary's lane 7
    is counted when the report is read. Control: the next unserved step's
    report carries none."""
    d = _dual()
    big = d.big
    big.watch.span_clamp = 7
    row = torch.zeros(1, w0_step.SUMMARY_LANES, dtype=torch.int32)
    row[0, 0], row[0, 1], row[0, 5], row[0, 7] = 10, 100, 1447833687, 6
    big._step = lambda *a, **k: ("m", "s", "x", "sel", row)
    hit, _, rep = _step(d, 40, ("serve", 1, 64))
    assert hit and rep.live == (40, 100)
    w0rep = rep.finish()
    assert w0rep.faults == {} and any(
        "SPAN CLAMP served step 1: 6" in x for x in w0rep.lines
    )
    assert big.watch.span_clamp_steps == 1
    _, _, rep = _step(d, 40, None)
    assert rep.live is None


def test_shadow_drain_counts_a_clamp_without_disarming():
    """A shadow step's meta words with lane 7 = 2: the META line names the
    lane, a SPAN CLAMP line follows, nothing is seen that disarms. Control:
    lane 7 at 0 appends the lane and counts nothing."""
    w = w0_check.StepWatch(span_clamp=7)
    meta = np.zeros(128, np.int32)
    meta[0], meta[1], meta[7] = 10, 100, 2
    w.pending.append((1, "serving", ("a", "b"), 4, meta, None))
    lines = w.drain(lambda t: t)
    assert "span-clamp lane 7 = 2" in lines[0]
    assert any(x.startswith("SPAN CLAMP serving step 1: meta[7] = 2") for x in lines)
    assert w.seen is None and w.span_clamp_steps == 1
    w2 = w0_check.StepWatch(span_clamp=7)
    meta[7] = 0
    w2.pending.append((2, "serving", ("a",), 4, meta, None))
    lines = w2.drain(lambda t: t)
    assert "span-clamp lane 7 = 0" in lines[0] and len(lines) == 1
    assert w2.span_clamp_steps == 0
