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
"""Decode megakernel adapter: the exit gate.

Every admitted step's exit rows are reduced on the device to each row's count
of finite elements, copied to the host behind the step and checked with the
flags at the step's host read; a live row holding a NaN or an infinity stops
the engine (MK_NONFINITE, naming the bucket and the live count). Padded rows
are counted, not fatal. Each bucket's warm-up runs the reduction's control.
CPU only, with a fake step program.
"""

import json
import logging

import pytest
import torch

from vllm_torchtpu.runner import mk_engine
from vllm_torchtpu.runner import mk_tables as MT
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState

BUCKET, HIDDEN = 16, 32


class FakeEvent:
    def __init__(self):
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1

    def query(self):
        return True


def copy_state():
    return AsyncTPUCopyState(
        chunks_cpu=[torch.zeros(4, dtype=torch.int32)],
        chunk_real_lens=[4],
        copy_ready_event=FakeEvent(),
    )


def engine(exit_rows, live):
    """An engine with one 16-row bucket, no flags, whose step returns
    `exit_rows` (a float [16, HIDDEN] exit) at `live` requests."""
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rank, eng.ops, eng.calls = 0, {}, {}
    eng.readback_left, eng.readback_at = 0, set()
    eng._pending_reqs, eng.scratch = live, []
    eng.flag_check, eng._flag_reads = False, []
    eng.steps = {BUCKET: lambda ids, pos, scratch: exit_rows}
    return eng


def exit_with(rows=(), value=float("nan")):
    x = torch.randn(BUCKET, HIDDEN, dtype=torch.bfloat16)
    for r in rows:
        x[r, 3] = value
    return x


def step(eng):
    ids = torch.ones(BUCKET, dtype=torch.int32)
    return eng._mk_step(None, BUCKET, ids, ids, None)


def records(caplog, tag):
    return [
        json.loads(r.getMessage().split(" ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith(tag + " ")
    ]


def test_a_planted_nan_live_row_stops_the_engine_by_name(caplog):
    """A NaN in live row 5 of a 3-live step (12 live rows): the step returns
    its exit untouched, nothing is read before the copy's wait, and the
    release raises naming the bucket, the live count and the row."""
    x = exit_with([5])
    eng = engine(x, live=3)
    assert step(eng) is x
    assert len(eng._finite_reads) == 1
    cs = copy_state()
    eng.attach_host_read(cs)
    assert eng._finite_reads == [] and len(cs.before_release) == 1
    cs.wait()
    with (
        caplog.at_level(logging.ERROR, logger=mk_engine.logger.name),
        pytest.raises(MT.NonFiniteExit) as e,
    ):
        cs.release()
    assert isinstance(e.value, MT.StepFlagRaised)
    msg = str(e.value)
    assert "b16 step at 3 live (12 live rows, call 1)" in msg
    assert "1 live rows" in msg and "rows [5]" in msg and "1 of 32 elements" in msg
    (rec,) = records(caplog, "MK_NONFINITE")
    assert rec["bucket"] == 16 and rec["live"] == 3 and rec["live_rows"] == 12
    assert rec["rows"] == {"5": 1} and rec["pad_rows_nonfinite"] == 0
    # (the check ran once; a second release does not repeat it)
    cs.release()


def test_a_nan_exit_on_every_row_names_every_live_row():
    """The 3-live defect's form: every row NaN, live and padded."""
    x = torch.full((BUCKET, HIDDEN), float("nan"), dtype=torch.bfloat16)
    eng = engine(x, live=3)
    step(eng)
    cs = copy_state()
    eng.attach_host_read(cs)
    with pytest.raises(MT.NonFiniteExit) as e:
        cs.release()
    msg = str(e.value)
    assert "12 live rows of the exit" in msg and "32 of 32 elements" in msg
    assert f"rows {list(range(12))}" in msg


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_an_infinity_in_a_live_row_stops_too(value):
    eng = engine(exit_with([0], value), live=4)
    step(eng)
    cs = copy_state()
    eng.attach_host_read(cs)
    with pytest.raises(MT.NonFiniteExit, match=r"b16 step at 4 live .*rows \[0\]"):
        cs.release()


def test_non_finite_padded_rows_alone_are_counted_not_fatal(caplog):
    """Rows 12-15 of a 3-live step are padding: their NaN stops nothing, is
    counted in status and logged once."""
    eng = engine(exit_with([12, 15]), live=3)
    with caplog.at_level(logging.WARNING, logger=mk_engine.logger.name):
        for _ in range(2):
            step(eng)
            cs = copy_state()
            eng.attach_host_read(cs)
            cs.release()
    assert eng.finite_time["pad_nonfinite_steps"] == 2
    (rec,) = records(caplog, "MK_NONFINITE_PAD")
    assert rec["rows"] == {"12": 1, "15": 1} and rec["live_rows_nonfinite"] == 0
    assert not records(caplog, "MK_NONFINITE")


def test_a_finite_exit_stops_nothing_and_its_host_time_is_kept():
    eng = engine(exit_with(), live=4)
    for _ in range(3):
        step(eng)
        cs = copy_state()
        eng.attach_host_read(cs)
        cs.release()
    ft = eng.finite_time
    assert ft["steps"] == 3 and ft["host_ns"] > 0 and ft["pad_nonfinite_steps"] == 0
    assert ft["max_ns"] <= ft["host_ns"]


def test_an_exit_no_host_read_took_is_checked_at_the_next_step(monkeypatch):
    """A step whose exit no sampled-token copy took: the next begin_step
    synchronizes and checks it."""
    import vllm_torchtpu.utils as U

    synced = []
    monkeypatch.setattr(U, "synchronize_tensors", lambda *a, **k: synced.append(a))
    eng = engine(exit_with([2]), live=1)
    step(eng)
    with pytest.raises(MT.NonFiniteExit, match="b16 step at 1 live"):
        eng.begin_step(None, None, 1)
    assert synced and eng._finite_reads == []


def test_the_flags_are_checked_before_the_exit(monkeypatch):
    """A step with both reads: the flags' check runs first, so a raised flag
    names its own cause before the exit's NaN."""
    eng = engine(exit_with([1]), live=2)
    seen = []

    def flags_check(reads, sink=None):
        seen.append("flags")
        raise MT.UnionOverflow("union skipped requests")

    monkeypatch.setattr(eng, "_flags_check", flags_check)
    step(eng)
    eng._flag_reads = ["read"]
    cs = copy_state()
    eng.attach_host_read(cs)
    with pytest.raises(MT.UnionOverflow):
        cs.release()
    assert seen == ["flags"]


def test_an_integer_exit_is_not_read():
    eng = engine(torch.ones(BUCKET, dtype=torch.int32), live=4)
    step(eng)
    assert not eng._finite_reads and eng.finite_time is None


def test_warm_up_control_passes_and_prices_the_reduction(monkeypatch, caplog):
    """The warm-up control at the bucket's exit shape: a zero exit reads every
    row full, a NaN in row 0 and an infinity in row 15 read those two rows
    short; the record carries the times. A second warm-up of the bucket (the
    replay) runs nothing."""
    import vllm_torchtpu.utils as U

    monkeypatch.setattr(U, "synchronize_tensors", lambda *a, **k: None)
    eng = engine(exit_with(), live=4)
    eng.warm = {}
    eng._exit_like = {BUCKET: ((BUCKET, HIDDEN), torch.bfloat16, torch.device("cpu"))}
    with caplog.at_level(logging.INFO, logger=mk_engine.logger.name):
        eng._finite_warm(BUCKET)
    rec = eng.warm["b16_finite"]
    assert rec["pass"] and rec["clean_short"] == [] and rec["planted_short"] == [0, 15]
    assert rec["width"] == HIDDEN and rec["calls"] == mk_engine.FINITE_WARM_CALLS
    assert rec["us_a_call"] >= rec["host_us_a_call"] > 0
    assert records(caplog, "MK_FINITE_CTL") == [rec]
    eng._exit_like[BUCKET] = ((BUCKET, HIDDEN), torch.bfloat16, torch.device("cpu"))
    eng._finite_warm(BUCKET)
    assert not eng._exit_like and len(records(caplog, "MK_FINITE_CTL")) == 1


def test_a_warm_up_control_that_reads_no_plant_stops_the_start(monkeypatch):
    """A reduction that misses the planted rows: the bucket's warm-up raises
    naming the control."""
    import vllm_torchtpu.utils as U

    monkeypatch.setattr(U, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        mk_engine,
        "finite_counts",
        lambda x: torch.full((x.shape[0],), x[0].numel(), dtype=torch.int32),
    )
    eng = engine(exit_with(), live=4)
    eng.warm = {}
    eng._exit_like = {BUCKET: ((BUCKET, HIDDEN), torch.bfloat16, torch.device("cpu"))}
    with pytest.raises(MT.NonFiniteExit, match="b16: the exit gate's control failed"):
        eng._finite_warm(BUCKET)
    assert not eng.warm["b16_finite"]["pass"]


def test_finite_counts_counts_each_rows_finite_elements():
    x = torch.zeros(3, 4, dtype=torch.float32)
    x[1, 0] = float("nan")
    x[1, 2] = float("inf")
    x[2, 3] = float("-inf")
    got = mk_engine.finite_counts(x)
    assert got.dtype == torch.int32 and got.tolist() == [4, 2, 3]
