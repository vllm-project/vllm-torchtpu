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
"""q38 W0: a shadow step is judged on the requests whose live rows all have
finite entry streams (Flash Ruling 210 L968; runner/w0_step.py ``_judge``,
runner/w0_check.py ``step_inputs``, ``StepWatch.judge``).

A live row whose entry stream (the stock front's, which both sides take) is
non-finite has invalid inputs: its request's rows and written state are left
out of the compare on both sides, counted and named. A step with no judged
row is logged "inputs invalid" and not judged: the program runs and the
read-back, page 0 and the timeout lane are read, but neither the compare,
the counters' liveness nor the all-rows-non-finite class. On a judged step a
judged row non-finite on the program's side alone or on stock's alone
refuses. The shadow step runs on CPU through test_w0_shadow.py's fixture."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.runner.test_w0_shadow import (
    KV_ROWS,
    PAGES_OK,
    ROWS,
    Fixture,
    KvFixture,
    T,
    W,
    _kv,
    _kv_word,
    _run,
    _verdict_spy,
    _w0,
)
from vllm_torchtpu.runner import w0_check, w0_step
from vllm_torchtpu.runner.w0_check import Schedule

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


def _lines(monkeypatch):
    got = []
    for level in ("info", "warning", "error"):
        real = getattr(w0_step.logger, level)

        def spy(fmt, *a, real=real, level=level):
            got.append((level, fmt % a))
            return real(fmt, *a)

        monkeypatch.setattr(w0_step.logger, level, spy)
    return got


def _nan_rows(t: torch.Tensor, rows) -> torch.Tensor:
    t = t.clone()
    t[list(rows)] = float("nan")
    return t


def _words(f, w, meta_lanes=(0, 0, 0), fin_rows=None, timeout=0):
    """The program's step returning a meta row (lanes 0-2 ``meta_lanes``,
    lane 4 ``timeout``) and an ex.fin flag a row (``fin_rows`` flagged)."""
    w.other_roles = ["meta", "rowfinite"]
    step = w._step
    meta = torch.zeros(8, 128, dtype=torch.int32)
    meta[0, :3] = torch.tensor(meta_lanes)
    meta[0, 4] = timeout
    fin = torch.zeros(T, 128, dtype=torch.int32)
    if fin_rows is not None:
        fin[list(fin_rows), 0] = 1

    def with_words(*a, **k):
        *outs, _ = step(*a, **k)
        return (*outs, meta, fin)

    w._step = with_words


def _every_row_judged(invalid, live_rows, window):
    """The reading before L968: every live row judged."""
    return w0_check.StepInputs(
        live_rows,
        window,
        np.asarray(invalid, np.int64),
        np.zeros(0, np.int64),
        np.arange(live_rows),
    )


def _judge_every_row(monkeypatch):
    """The reading before L968 and L985: every live row judged, a row
    non-finite on both sides among them."""
    monkeypatch.setattr(w0_step.w0_check, "step_inputs", _every_row_judged)
    monkeypatch.setattr(w0_step.w0_check, "both_nonfinite", lambda inputs, rows: inputs)


# Units --------------------------------------------------------------------------


def test_step_inputs_leave_out_each_request_with_an_invalid_row():
    s = w0_check.step_inputs(np.array([5, 6, 11]), 16, 4)
    assert s.excluded.tolist() == [1, 2]
    assert s.judged.tolist() == [0, 1, 2, 3, 12, 13, 14, 15]
    assert not s.unjudged
    assert w0_check.step_inputs(np.arange(8), 8, 4).unjudged
    assert w0_check.step_inputs(np.zeros(0), 8, 4).judged.tolist() == list(range(8))


def test_judged_sides_split_program_only_stock_only_and_both():
    bad = {
        "entry streams": np.array([4]),
        "stock mixed": np.array([1, 4]),
        "stock streams": np.array([2]),
        "program mixed": np.array([2, 4]),
        "program streams": np.zeros(0, np.int64),
        "program ex.fin": np.array([3, 4]),
    }
    judged = np.array([0, 1, 2, 3, 8])
    program_only, stock_only, both = w0_check.judged_sides(bad, judged)
    assert program_only.tolist() == [3]
    assert stock_only.tolist() == [1]
    assert both.tolist() == [2]


def test_all_rows_nonfinite_reads_the_judged_rows():
    fin = np.zeros((16, 128), np.int32)
    fin[[0, 1, 2, 3, 8, 9, 10, 11], 0] = 1
    judged = np.array([0, 1, 2, 3, 8, 9, 10, 11])
    assert w0_check.all_rows_nonfinite(fin, 12, judged)
    assert not w0_check.all_rows_nonfinite(fin, 12)
    fin[9, 0] = 0
    assert not w0_check.all_rows_nonfinite(fin, 12, judged)
    assert not w0_check.all_rows_nonfinite(fin, 12, np.zeros(0, np.int64))


def test_meta_lower_bound_read_from_as_many_judged_rows_as_an_e_step():
    """On a judged step with requests left out, the meta words' upper bounds
    are read always and the lower bound when the judged rows number at least
    ``META_FLOOR_ROWS`` (129, the fewest live rows of an E step); a step with
    no judged row reads neither, its lanes logged."""

    def drain(judged, lanes):
        watch = w0_check.StepWatch()
        meta = np.zeros((8, 128), np.int32)
        meta[0, :3] = lanes
        watch.push(1, "serving", tuple(range(64)), W, meta, None)
        watch.judge(1, "serving", tuple(range(64)), W, judged)
        lines = watch.drain(np.asarray)
        return watch.seen, lines

    seen, lines = drain(np.arange(128), (0, 0, 0))
    assert seen is None
    assert lines == [
        (
            "META serving step 1: lanes 0-2 = 0, 0, 0 (most entries, most sorted rows, "
            "list1 tile overflow OR; lane 2 refuses nothing); 128 judged rows, fewer "
            "than 129: lower bound not read"
        )
    ]
    seen, _ = drain(np.arange(128), (200, 10, 0))
    assert seen == "meta not live at serving step 1: lane 0 = 200 outside 0-142"
    seen, _ = drain(np.arange(129), (0, 0, 0))
    assert seen.startswith("meta not live at serving step 1: lane 0 = 0 outside 1-142")
    seen, lines = drain(np.zeros(0, np.int64), (0, 0, 0))
    assert seen is None and lines[0].endswith(
        "the step is not judged: liveness not read"
    )


# Shadow steps ---------------------------------------------------------------------


def test_step_with_every_input_invalid_is_unjudged_and_does_not_refuse(
    monkeypatch, cpu, named
):
    """Every live request's entry rows non-finite (a TPU run's warm-up step:
    entry streams 132 of 132), ex.fin flagging every live row and this
    rank's meta lanes 0, 0, 0 (the router put every pick elsewhere): under
    strict the step does not refuse, the "inputs invalid" line carries the
    FINITE counts, no verdict is taken, and the read-back and page 0 are
    still read. The control (every row judged, as before L968) refuses the
    same step under all_rows_nonfinite."""
    f = Fixture(PAGES_OK, live=LIVE)
    f.x = _nan_rows(f.x, range(LIVE * W))
    w = _w0(f, Schedule(strict=1))
    _words(f, w, fin_rows=range(LIVE * W))
    lines = _lines(monkeypatch)
    out = _run(f, w, monkeypatch, cpu)
    assert out is not None and w.watch.disarmed is None and w.strict_error is None
    assert w.verdicts == [] and w.refusals == {}
    text = [m for _, m in lines]
    (invalid,) = [m for m in text if m.startswith("q38 W0 INPUTS INVALID")]
    assert invalid.startswith(
        "q38 W0 INPUTS INVALID (serving, shadow 1, program step 1, rank 0, live 3): "
        "every live request holds a row whose entry stream is non-finite (entry "
        "streams 12 (rows 0-11), stock mixed 12 (rows 0-11)"
    )
    assert "program ex.fin 12 (rows 0-11) of 12 live rows non-finite; reading: " in (
        invalid
    )
    assert invalid.endswith(
        "reading: entry streams); the step is not judged: no compare, no counters' "
        "liveness, no all-rows-non-finite class; the read-back, page 0 and the "
        "timeout lane are read"
    )
    assert any(
        m.startswith("q38 W0 READBACK PASS (serving, shadow step 1)") for m in text
    )
    assert any(m.startswith("q38 W0 PAGE0 (serving, shadow 1") for m in text)
    assert (
        "q38 W0 SHADOW UNJUDGED (serving, shadow 1, 3 requests): gate 3 judged and "
        "equal 0, judged and different 0, inputs invalid 3, both non-finite 0; "
        "inputs invalid, no compare"
    ) in text
    assert not any("ALL ROWS NON-FINITE" in m or "META NOT LIVE" in m for m in text)
    assert w.watch.unjudged_steps == {"warmup": 0, "serving": 1}
    assert w.watch.invalid_rows["serving"] == LIVE * W
    assert w.watch.excluded_names == {"r0": 1, "r1": 1, "r2": 1}

    # Control: the same step with every row judged refuses.
    f = Fixture(PAGES_OK, live=LIVE)
    f.x = _nan_rows(f.x, range(LIVE * W))
    w = _w0(f, Schedule(strict=1))
    _words(f, w, fin_rows=range(LIVE * W))
    _judge_every_row(monkeypatch)
    with pytest.raises(RuntimeError, match="strict, refusal all_rows_nonfinite"):
        _run(f, w, monkeypatch, cpu)


def test_unjudged_step_still_reads_the_timeout_lane(monkeypatch, cpu, named):
    f = Fixture(PAGES_OK, live=LIVE)
    f.x = _nan_rows(f.x, range(LIVE * W))
    w = _w0(f, Schedule(strict=1))
    w.watch.timeout_lane = 4
    _words(f, w, meta_lanes=(10, 100, 0), timeout=2)
    with pytest.raises(RuntimeError, match="strict, refusal watch: timed-out polls"):
        _run(f, w, monkeypatch, cpu)


def test_step_with_some_inputs_invalid_is_judged_on_the_rest(monkeypatch, cpu, named):
    """Request 1's first entry row non-finite: request 1's rows and its GDN
    state (non-finite on both sides) are left out, named, and the step is
    judged on requests 0 and 2 and passes. Control: every row judged, the
    same step fails the compare."""
    f = Fixture(PAGES_OK, live=LIVE)
    f.x = _nan_rows(f.x, [W])
    w = _w0(f, Schedule(strict=1))
    lines = _lines(monkeypatch)
    seen = _verdict_spy(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    assert w.verdicts == [(1, True, None)], seen["v"].reasons
    assert seen["v"].metrics["judged_rows"] == 2 * W
    assert seen["v"].metrics["live_rows"] == LIVE * W
    (excluded,) = [m for _, m in lines if m.startswith("q38 W0 ROWS EXCLUDED")]
    assert excluded == (
        "q38 W0 ROWS EXCLUDED (serving, shadow 1, program step 1, rank 0, live 3): "
        "1 live rows hold a non-finite entry stream (rows 4), in 1 requests ['r1']; "
        "their 4 rows and their written state are left out of the compare on both "
        "sides; judged on 8 rows of 2 requests"
    )
    assert w.watch.excluded_steps["serving"] == 1
    assert "serving requests left out {'r1': 1}" in w.watch.inputs_line()

    f = Fixture(PAGES_OK, live=LIVE)
    f.x = _nan_rows(f.x, [W])
    w = _w0(f, Schedule())
    _judge_every_row(monkeypatch)
    seen = _verdict_spy(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    v = seen["v"]
    assert not v.passed
    assert "mixed row_max_rel inf > 0.375" in v.reasons
    assert any(r.startswith("written gdn region") for r in v.reasons)


def test_program_only_row_among_the_judged_ones_refuses(monkeypatch, cpu, named):
    """Request 1 left out as above; row 9 (request 2, judged) non-finite in
    the program's mixed rows alone: under strict the step refuses under
    rows_program_only, the line naming the row and its request, and the
    left-out request is still named."""
    f = Fixture(PAGES_OK, live=LIVE)
    f.x = _nan_rows(f.x, [W])
    w = _w0(f, Schedule(strict=1))
    step = w._step

    def nan_program(*a, **k):
        mixed, *rest = step(*a, **k)
        return (_nan_rows(mixed, [9]), *rest)

    w._step = nan_program
    lines = _lines(monkeypatch)
    with pytest.raises(
        RuntimeError, match="strict, refusal rows_program_only: 1 judged"
    ):
        _run(f, w, monkeypatch, cpu)
    text = [m for _, m in lines]
    assert any(m.startswith("q38 W0 ROWS EXCLUDED") and "['r1']" in m for m in text)
    assert (
        "q38 W0 PROGRAM ONLY serving step 1: 1 judged rows (rows 9, requests ['r2']) "
        "non-finite on the program's side alone (entry streams and stock finite); "
        "the program is disarmed for the rest of the run (rank 0)"
    ) in text
    assert w.watch.program_only_steps == 1


def test_stock_only_row_refuses(monkeypatch, cpu, named):
    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule(strict=1))
    stock = w.stock_model

    def nan_stock(*a, **k):
        mixed, streams = stock(*a, **k)
        return _nan_rows(mixed, [0]), streams

    w.stock_model = nan_stock
    with pytest.raises(RuntimeError, match="strict, refusal rows_stock_only: 1 judged"):
        _run(f, w, monkeypatch, cpu)
    assert w.watch.stock_only_steps == 1
    # Not strict: the same step disarms W0 under the class.
    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule())
    w.stock_model = nan_stock
    _run(f, w, monkeypatch, cpu)
    assert w.refusals == {"rows_stock_only": 1}
    assert w.watch.disarmed.startswith("1 judged rows non-finite on stock's side")


class _KvOneRow(KvFixture):
    """The KV fixture with the program's third row (page 35, request 1's)
    two codes off; the other rows bit-equal."""

    def write_kv(self, off):
        for i, row in enumerate(KV_ROWS[: self.n]):
            page, r = divmod(row, ROWS)
            word = _kv_word(i) + ((off if i == 2 else 0) << 16)
            self.pool[page, r, :] = int(np.int64(word).astype(np.int32))


def test_left_out_requests_kv_rows_are_not_compared(monkeypatch, cpu, named):
    """Request 1 left out: its KV row (page 35, by the owner tables) is not
    compared, so the program's row two codes off there does not fail the
    step; requests 0 and 2 share page 33, which stays compared. Control: the
    same step with no page left out fails the KV plane."""
    tables = {
        "pair_tables": np.array([[[33, 0], [35, 0], [33, 0], [0, 0]]], np.int32),
        "key_tables": np.zeros((1, 4, 1), np.int32),
        "ring_tables": np.zeros((1, 4, 1), np.int32),
    }
    f = _KvOneRow(PAGES_OK, kv_off=2)
    f.x = _nan_rows(f.x, [W])
    w = _kv(_w0(f, Schedule()), f)
    w.owners = SimpleNamespace(read=lambda md: tables)
    seen = _verdict_spy(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    assert seen["v"].passed, seen["v"].reasons
    planes = {e["plane"]: e for e in seen["v"].metrics["written_qsa_kv"]}
    assert planes["odd.K"]["unequal_bytes"] == 0

    f = _KvOneRow(PAGES_OK, kv_off=2)
    f.x = _nan_rows(f.x, [W])
    w = _kv(_w0(f, Schedule()), f)
    w.owners = SimpleNamespace(read=lambda md: tables)
    monkeypatch.setattr(
        w0_step.W0, "_left_out_pages", lambda self, d, inputs: np.zeros(0, np.int64)
    )
    seen = _verdict_spy(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    v = seen["v"]
    assert not v.passed and any("odd.K: 2 code steps" in r for r in v.reasons)
