# SPDX-License-Identifier: Apache-2.0
"""q38 W0: gate 3's classes of a shadow step's requests (Flash Ruling 213
L985; runner/w0_step.py ``_judge``, runner/w0_check.py ``both_nonfinite``).

A request with finite entry streams whose stock result and program result
are both non-finite has no finite stock result to compare with. It is left
out of the compare on both sides as "both non-finite", counted and named by
request, out of the pass and the fail counts, and refuses nothing: expected
in warm-up, logged as a served fault on a serving step. The shadow step runs
on CPU through test_w0_shadow.py's fixture."""

from types import SimpleNamespace

import numpy as np
import pytest
from vllm_torchtpu.runner.w0_check import Schedule

from tests.runner.test_w0_inputs import _lines, _nan_rows, _words
from tests.runner.test_w0_shadow import PAGES_OK, Fixture, W, _run, _verdict_spy, _w0
from vllm_torchtpu.runner import w0_check, w0_step

LIVE = 3


@pytest.fixture
def cpu(monkeypatch):
    """test_w0_shadow.py's ``cpu``: no device sync, tight region bounds."""
    import vllm.forward_context as fc

    import vllm_torchtpu.utils as vu

    monkeypatch.setattr(vu, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        w0_step.w0_check, "region_bounds", lambda regions: (1e-6,) * len(regions)
    )
    return fc


@pytest.fixture
def named(monkeypatch):
    """Shadow steps whose requests are named r0, r1, ..."""
    real = w0_step.Pending

    def pending(*a, **k):
        p = real(*a, **k)
        p.req_ids = tuple(f"r{j}" for j in range(p.num_reqs))
        return p

    monkeypatch.setattr(w0_step, "Pending", pending)


def _old_classes(inputs, rows):
    """The classification before L985: a request with a row non-finite on
    both sides stays judged, and its rows fail the compare."""
    return inputs


def _both_rows(w, rows):
    """The program's mixed rows and stock's mixed rows non-finite on
    ``rows``, the entry streams finite."""
    step, stock = w._step, w.stock_model

    def nan_step(*a, **k):
        mixed, *rest = step(*a, **k)
        return (_nan_rows(mixed, rows), *rest)

    def nan_stock(*a, **k):
        mixed, streams = stock(*a, **k)
        return _nan_rows(mixed, rows), streams

    w._step, w.stock_model = nan_step, nan_stock


# Units --------------------------------------------------------------------------


def test_both_nonfinite_leaves_out_the_requests_of_the_rows():
    s = w0_check.step_inputs(np.array([5]), 16, 4)
    got = w0_check.both_nonfinite(s, np.array([9, 14]))
    assert got.excluded.tolist() == [1]
    assert got.both.tolist() == [2, 3]
    assert got.judged.tolist() == [0, 1, 2, 3]
    assert got.left_out.tolist() == [1, 2, 3]
    assert not got.unjudged and not got.all_invalid
    every = w0_check.both_nonfinite(s, np.array([0, 9, 14]))
    assert every.unjudged and not every.all_invalid
    assert w0_check.step_inputs(np.arange(16), 16, 4).all_invalid


# Shadow steps ---------------------------------------------------------------------


def test_serving_both_nonfinite_request_is_left_out_and_logged_as_served_fault(
    monkeypatch, cpu, named
):
    """Request 2's row 9 non-finite in stock's mixed rows and the program's,
    its entry streams finite, under strict: no refusal; request 2 is left out
    of the compare on both sides, counted and named, and the step is judged on
    requests 0 and 1 and passes; a warning line the coordinator greps names
    it as a served fault. Control: the old classification judges request 2,
    and the step fails the compare (counted as a fail)."""
    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule(strict=1))
    _both_rows(w, [9])
    lines = _lines(monkeypatch)
    seen = _verdict_spy(monkeypatch)
    out = _run(f, w, monkeypatch, cpu)
    assert out is not None and w.strict_error is None and w.refusals == {}
    assert w.watch.disarmed is None
    assert w.verdicts == [(1, True, None)], seen["v"].reasons
    assert seen["v"].metrics["judged_rows"] == 2 * W
    (fault,) = [
        (lv, m)
        for lv, m in lines
        if m.startswith("q38 W0 SERVED FAULT both non-finite")
    ]
    assert fault == (
        "warning",
        "q38 W0 SERVED FAULT both non-finite (serving, shadow 1, program step 1, "
        "rank 0, live 3): 1 requests ['r2'] hold a row with finite entry streams "
        "whose stock result is non-finite, the program's too (rows 9); left out of "
        "the compare on both sides and of the pass and fail counts; no refusal",
    )
    assert not any(m.startswith("q38 W0 ROWS EXCLUDED") for _, m in lines)
    assert w.watch.both_requests == {"warmup": 0, "serving": 1}
    assert w.watch.both_names == {"r2": 1}
    assert w.watch.excluded_names == {}
    assert "serving requests both non-finite {'r2': 1}" in w.watch.inputs_line()

    # Control: the old classification fails the compare on request 2's row.
    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule(strict=1))
    _both_rows(w, [9])
    monkeypatch.setattr(w0_step.w0_check, "both_nonfinite", _old_classes)
    seen = _verdict_spy(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    assert w.verdicts == [(1, False, None)]
    assert "mixed row_max_rel inf > 0.375" in seen["v"].reasons


def test_warmup_both_nonfinite_request_is_expected(monkeypatch, cpu, named):
    """The same step in warm-up: logged at info as expected, no served
    fault, counted under warm-up, its name not kept."""
    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule(strict=1))
    _both_rows(w, [9])
    lines = _lines(monkeypatch)
    seen = _verdict_spy(monkeypatch)
    _run(f, w, monkeypatch, cpu, phase="warmup")
    assert seen["v"].passed, seen["v"].reasons
    assert not any("SERVED FAULT" in m for _, m in lines)
    (both,) = [(lv, m) for lv, m in lines if m.startswith("q38 W0 BOTH NON-FINITE")]
    assert both == (
        "info",
        "q38 W0 BOTH NON-FINITE (warmup, shadow 0, program step 1, rank 0, live 3): "
        "1 requests ['r2'] hold a row with finite entry streams non-finite on both "
        "stock's and the program's side (rows 9); left out of the compare on both "
        "sides and of the pass and fail counts; expected in warm-up (the pool is "
        "uninitialised past what the warm-up wrote)",
    )
    assert w.watch.both_requests == {"warmup": 1, "serving": 0}
    assert w.watch.both_names == {}


def test_step_with_every_request_both_nonfinite_is_not_judged(monkeypatch, cpu, named):
    """Every request both non-finite, ex.fin flagging every live row and this
    rank's meta lanes 0, 0, 0, under strict: no compare and no refusal (the
    all-rows-non-finite class and the counters' liveness are not read), the
    step is unjudged, every request named as a served fault. Control: the old
    classification refuses the step under all_rows_nonfinite."""
    rows = range(LIVE * W)
    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule(strict=1))
    _both_rows(w, rows)
    _words(f, w, fin_rows=rows)
    lines = _lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    assert w.strict_error is None and w.watch.disarmed is None
    assert w.verdicts == [] and w.refusals == {}
    text = [m for _, m in lines]
    assert (
        "q38 W0 SHADOW UNJUDGED (serving, shadow 1, 3 requests): gate 3 judged and "
        "equal 0, judged and different 0, inputs invalid 0, both non-finite 3; no "
        "request left to compare (0 inputs invalid, 3 both non-finite), no compare"
    ) in text
    (fault,) = [m for m in text if m.startswith("q38 W0 SERVED FAULT both")]
    assert "3 requests ['r0', 'r1', 'r2']" in fault
    assert not any("ALL ROWS NON-FINITE" in m or "META NOT LIVE" in m for m in text)
    assert not any(m.startswith("q38 W0 INPUTS INVALID") for m in text)
    assert w.watch.unjudged_steps == {"warmup": 0, "serving": 1}

    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule(strict=1))
    _both_rows(w, rows)
    _words(f, w, fin_rows=rows)
    monkeypatch.setattr(w0_step.w0_check, "both_nonfinite", _old_classes)
    with pytest.raises(RuntimeError, match="strict, refusal all_rows_nonfinite"):
        _run(f, w, monkeypatch, cpu)


def test_program_only_row_still_refuses_beside_a_both_request(monkeypatch, cpu, named):
    """Request 2 both non-finite and request 0's row 1 non-finite on the
    program's side alone: the program-only row refuses under strict, the
    both class does not shield it."""
    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule(strict=1))
    _both_rows(w, [9])
    step = w._step

    def nan_program(*a, **k):
        mixed, *rest = step(*a, **k)
        return (_nan_rows(mixed, [1]), *rest)

    w._step = nan_program
    with pytest.raises(RuntimeError, match="strict, refusal rows_program_only"):
        _run(f, w, monkeypatch, cpu)
    assert w.watch.both_requests["serving"] == 1


# Gate 3's four columns ---------------------------------------------------------------


def _shadow_lines(lines):
    """Each step's verdict line (not its SINK or TIMES lines)."""
    states = tuple(f"q38 W0 SHADOW {s}" for s in ("PASS", "FAIL", "PLANT", "UNJUDGED"))
    return [m for _, m in lines if m.startswith(states)]


def test_shadow_line_and_standing_readout_carry_four_columns(monkeypatch, cpu, named):
    """Request 1's entry row non-finite (inputs invalid), request 2 both
    non-finite, request 0 judged: the step passes and its line reads judged
    and equal 1, judged and different 0, inputs invalid 1, both non-finite 1;
    the standing readout sums the columns by phase. A step whose judged
    request differs reads FAIL, judged and different 1. Control: the old
    classification judges request 2 and the same passing step reads FAIL with
    judged and different 2, both non-finite 0."""
    f = Fixture(PAGES_OK, live=LIVE)
    f.x = _nan_rows(f.x, [W])
    w = _w0(f, Schedule())
    _both_rows(w, [9])
    lines = _lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    (line,) = _shadow_lines(lines)
    assert line.startswith(
        "q38 W0 SHADOW PASS (serving, shadow 1, 3 requests): gate 3 judged and "
        "equal 1, judged and different 0, inputs invalid 1, both non-finite 1; all "
        "within bounds; metrics "
    )
    # A second step, request 0's program row off by a finite amount.
    step = w._step

    def off(*a, **k):
        mixed, *rest = step(*a, **k)
        mixed = mixed.clone()
        mixed[0] += 10.0
        return (mixed, *rest)

    f.pool.copy_(f.pool0)
    w._step = off
    lines.clear()
    _run(f, w, monkeypatch, cpu)
    (line,) = _shadow_lines(lines)
    assert line.startswith(
        "q38 W0 SHADOW FAIL (serving, shadow 2, 3 requests): gate 3 judged and "
        "equal 0, judged and different 1, inputs invalid 1, both non-finite 1; "
        "mixed row_max_rel "
    )
    assert w.verdicts == [(1, True, None), (2, False, None)]
    assert w.watch.gate3 == {
        "warmup": dict.fromkeys(w0_check.GATE3_COLUMNS, 0),
        "serving": {
            "judged and equal": 1,
            "judged and different": 1,
            "inputs invalid": 2,
            "both non-finite": 2,
        },
    }
    assert w.watch.inputs_line().startswith(
        "gate 3 requests warmup (planted steps not counted): judged and equal 0, "
        "judged and different 0, inputs invalid 0, both non-finite 0; gate 3 "
        "requests serving (planted steps not counted): judged and equal 1, judged "
        "and different 1, inputs invalid 2, both non-finite 2; warmup: "
    )

    # Control: the old classification.
    f = Fixture(PAGES_OK, live=LIVE)
    f.x = _nan_rows(f.x, [W])
    w = _w0(f, Schedule())
    _both_rows(w, [9])
    monkeypatch.setattr(w0_step.w0_check, "both_nonfinite", _old_classes)
    lines = _lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    (line,) = _shadow_lines(lines)
    assert line.startswith(
        "q38 W0 SHADOW FAIL (serving, shadow 1, 3 requests): gate 3 judged and "
        "equal 0, judged and different 2, inputs invalid 1, both non-finite 0; "
    )


def test_planted_step_is_not_counted_in_the_standing_columns(monkeypatch, cpu, named):
    """A planted step's line carries its columns (its judged requests
    different: the plant caught); the standing columns leave it out."""
    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule(plant=1))
    lines = _lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    (line,) = _shadow_lines(lines)
    assert line.startswith(
        "q38 W0 SHADOW PLANT CAUGHT (operand) (serving, shadow 1, 3 requests): gate "
        "3 judged and equal 0, judged and different 3, inputs invalid 0, both "
        "non-finite 0; "
    )
    assert w.watch.gate3["serving"] == dict.fromkeys(w0_check.GATE3_COLUMNS, 0)


def test_gate3_counts_units():
    s = w0_check.both_nonfinite(w0_check.step_inputs(np.array([5]), 16, 4), [9])
    assert w0_check.gate3_counts(s, True) == {
        "judged and equal": 2,
        "judged and different": 0,
        "inputs invalid": 1,
        "both non-finite": 1,
    }
    assert w0_check.gate3_counts(s, False)["judged and different"] == 2
    assert w0_check.gate3_counts(s, None)["judged and equal"] == 0
    assert w0_check.gate3_text(w0_check.gate3_counts(s, None)) == (
        "judged and equal 0, judged and different 0, inputs invalid 1, both "
        "non-finite 1"
    )


# The liveness marker (Flash Ruling 213 L985 (ii)) -------------------------------------

MARKER = {"form": "marker_lane", "lane": 5, "value": 1447833687}
NOT_MARKER = "meta not live at serving step 1: lane 5 = 0, not the marker 1447833687"


def test_marker_from_the_sidecar():
    """Compare's form ({"form": "marker_lane", "lane": 5, "value":
    0x564C3057}) beside the cap form and the timeout lane: read as (5,
    1447833687), declared as an ex.meta lane that needs a writer, and not
    taken for a cap form."""
    from vllm_torchtpu.runner import w0_program as wp

    forms = [
        {"form": "dropped_lane", "lane": 3},
        {"form": "timeout_lane", "lane": 4},
        MARKER,
    ]
    assert wp.marker_of(None) is None
    assert wp.marker_of(forms) == (5, 0x564C3057) == (5, 1447833687)
    assert wp.timeout_lane_of(forms) == 4
    assert wp.cap_refusal_of(forms) == w0_check.CapRefusal(dropped_lane=3)
    assert wp.cap_refusal_of([MARKER]) is None
    with pytest.raises(RuntimeError, match="2 marker lanes"):
        wp.marker_of([MARKER, MARKER])
    program = SimpleNamespace(
        cap_refusal=None, timeout_lane=4, fin_live=None, marker=wp.marker_of(forms)
    )
    assert wp.declared_lanes(program) == [
        ("ex.meta", 4, "the timeout lane"),
        ("ex.meta", 5, "the marker lane"),
    ]
    assert wp.lanes_unwritten(SimpleNamespace(**vars(program), side={}), []) == [
        "the timeout lane (ex.meta lane 4): no writer named",
        "the marker lane (ex.meta lane 5): no writer named",
    ]
    # The bind hands the program's marker to the watch.
    import inspect

    src = inspect.getsource(w0_step.W0._bind_and_warmup)
    assert "self.watch.marker = program.marker" in src


def _drain(judged, lanes, marker_value=None, marker=(5, 1447833687)):
    """One shadow step's meta words read by a watch with ``marker`` (None:
    no marker declared): lanes 0-2 ``lanes``, lane 5 ``marker_value``."""
    watch = w0_check.StepWatch(marker=marker)
    meta = np.zeros((8, 128), np.int32)
    meta[0, :3] = lanes
    if marker_value is not None:
        meta[0, 5] = marker_value
    watch.push(1, "serving", tuple(range(64)), W, meta, None)
    watch.judge(1, "serving", tuple(range(64)), W, judged)
    lines = watch.drain(np.asarray)
    return watch.seen, lines


def test_marker_reads_liveness_instead_of_the_lower_bound():
    """With the marker declared, liveness is the marker on every step: a step
    of 200 judged rows whose lanes 0 and 1 read 0 is live when lane 5 holds
    the marker (control, no marker: the lower bound refuses it); one of 64
    judged rows with lane 5 at 0 is not live (control, no marker: fewer
    than 129 judged rows, nothing read); an unjudged step reads the marker
    alone (control, no marker: liveness not read); the upper bounds stay."""
    seen, lines = _drain(np.arange(200), (0, 0, 0), 1447833687)
    assert seen is None
    assert lines == [
        "META serving step 1: lanes 0-2 = 0, 0, 0 (most entries, most sorted rows, "
        "list1 tile overflow OR; lane 2 refuses nothing); marker lane 5 = "
        "1447833687 (live 1447833687)"
    ]
    seen, _ = _drain(np.arange(200), (0, 0, 0), 1447833687, marker=None)
    assert seen == (
        "meta not live at serving step 1: lane 0 = 0 outside 1-142; lane 1 = 0 "
        "outside 1-3760"
    )

    seen, lines = _drain(np.arange(64), (10, 100, 0), 0)
    assert seen == NOT_MARKER
    assert lines[1] == (
        "META NOT LIVE serving step 1: lane 5 = 0, not the marker 1447833687; the "
        "program is disarmed for the rest of the run"
    )
    seen, _ = _drain(np.arange(64), (10, 100, 0), 0, marker=None)
    assert seen is None

    seen, lines = _drain(np.zeros(0, np.int64), (0, 0, 0), 0)
    assert seen == NOT_MARKER
    assert lines[0].endswith(
        "marker lane 5 = 0 (live 1447833687); the step is not judged: liveness read "
        "from the marker alone"
    )
    seen, _ = _drain(np.zeros(0, np.int64), (0, 0, 0), 1447833687)
    assert seen is None
    seen, _ = _drain(np.zeros(0, np.int64), (0, 0, 0), 0, marker=None)
    assert seen is None

    seen, _ = _drain(np.arange(200), (200, 10, 0), 1447833687)
    assert seen == "meta not live at serving step 1: lane 0 = 200 outside 0-142"
