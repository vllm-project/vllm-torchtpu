# SPDX-License-Identifier: Apache-2.0
"""q38 SVGAP-3 VERIFY-ASYNC (VLLM_TPU_VERIFY_ASYNC) on CPU, b1 form: run with Q38_FORM=b1.

V1 The b1 verify refactor (each check = rows + read-back + ``*_result``) keeps
   today's results: the four verify tests of tests/runner/test_qwen4_exp_pd_staging.py
   run against the b1 module (their helpers rebound to it).
V2 Key off: repack and repack_planned call ``_run_verify`` once when the load is
   due; ``_run_verify`` runs both checks in order, and a failing check logs
   'failed to run' while the other still runs.
V3 Key on: the launch only launches (no line before the read-back completes),
   then the verify thread logs the same lines (text and level) and keeps the
   same totals as the inline check, for split keys and packed main KV, clean
   and corrupted.
V4 The paired main-KV owner rotation is counted at launch: three launches before
   any finish check the same owners as three inline checks.
V5 DeviceRowRead waits for its event once and trims / concatenates the chunks
   as ``_read_rows_device`` does, then drops its device references.
V6 A full queue makes the launch wait (counted); a read that raises logs
   'failed to run' and the next job still finishes; the stats line.
V7 Key parsing, the bind line and the consumer wiring (default off).

Consumers, loads and landings come from the existing staging tests (credited).
"""

import importlib.util
import inspect
import pathlib
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")

from vllm_torchtpu.models.vllm.qwen4_exp import pd_staging as st  # noqa: E402
from vllm_torchtpu.models.vllm.qwen4_exp import verify_async as va  # noqa: E402

_HELPERS = pathlib.Path(__file__).with_name("test_qwen4_exp_pd_staging.py")
_spec = importlib.util.spec_from_file_location("q38_svgap3_pd_staging_helpers", _HELPERS)
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
H.st = st  # the helpers and the four verify tests below build b1-form consumers


def test_b1_form_is_the_one_under_test():
    for mod in (st, va):
        assert "/_forms/b1/" in mod.__file__.replace("\\", "/"), mod.__file__
    assert st.verify_async is va and H.st is st


# --- helpers ------------------------------------------------------------------------


class Recorder:
    """Stands in for pd_staging's logger: (level, formatted line), thread-safe."""

    def __init__(self):
        self.lines = []
        self._lock = threading.Lock()

    def _add(self, level, fmt, *args, **kwargs):
        with self._lock:
            self.lines.append((level, fmt % args if args else fmt))

    def info(self, fmt, *args, **kwargs):
        self._add("info", fmt, *args)

    def warning(self, fmt, *args, **kwargs):
        self._add("warning", fmt, *args)

    def exception(self, fmt, *args, **kwargs):
        self._add("exception", fmt, *args)


class FakeRead:
    """A launched read-back: the arrays the gather produced at launch time;
    ``result`` blocks on ``gate`` (the device still busy) when one is given."""

    def __init__(self, arrays, gate=None):
        self.arrays = arrays
        self.gate = gate

    def result(self):
        if self.gate is not None:
            assert self.gate.wait(30), "gate never opened"
        return self.arrays


def _split_case(corrupt=False):
    """A split compressed-key load on rank 6, landed by the real repack (CPU JAX)."""
    n, skip, r = 2600, 1024, 6
    staging, staged, first, split_table, _, stale = H._split_load(n, skip, 7)

    def consumer():
        c = H._split_consumer(r)
        c.route, c.src_merged = None, False
        c.reservations, c.skips = {9: staged}, {9: (skip, first)}
        c._main_pairs, c._src_split = {}, frozenset()
        return c

    c0 = consumer()
    _, _, cs, cd, _, _ = c0.indices(staged, [split_table], n, skip, first)
    pool = H.flat_rows(H._run_copies(stale, staging, cs, cd))
    if corrupt:
        pool = pool.copy()
        pool[c0.split_key_check_rows(9, [split_table], n)[1][2][3]] ^= 1
    stage = H.flat_rows(staging)
    return consumer, (9, [split_table], n), (lambda s, d: (stage[s], pool[d]))


def _pack_case(corrupt=False):
    """A packed main-KV load (5 layers, 2 paired owners) on rank 6, landed by the real repack."""
    layers = H._PACK_LAYERS[:5]
    pairs = H._pack_pairs(layers)
    n, skip, r = 2600, 1024, 6
    staging, staged, first, tables = H._main_load(n, skip, layers, np.random.default_rng(11))

    def consumer():
        c = H._pack_consumer(r, layers, pairs)
        c.route, c._src_split, c.src_merged = None, frozenset(), False
        c.reservations, c.skips = {9: staged}, {9: (skip, [first] * 5)}
        return c

    c0 = consumer()
    pool = H.flat_rows(H._land(c0, H.carrier(400, H._SPLIT_B), staging,
                               c0.indices(staged, tables, n, skip, [first] * 5)))
    if corrupt:
        pool = pool.copy()
        pool[c0.main_pair_check_rows(9, tables, n)[1][3][5], 3, 17] ^= 1
    stage = H.flat_rows(staging)
    return consumer, (9, tables, n), (lambda s, d: (stage[s], pool[d]))


def _inline(rec, consumer, args, reader, times=1):
    c = consumer()
    c._read_rows_device = reader
    for _ in range(times):
        c._run_verify(*args)
    lines = list(rec.lines)
    rec.lines.clear()
    return c, lines


def _async(rec, consumer, args, reader, times=1):
    c = consumer()
    c._verify_async = True
    gate = threading.Event()
    reads = []

    def launch(s, d):
        reads.append(FakeRead(reader(s, d), gate))
        return reads[-1]

    c._read_rows_launch = launch
    for _ in range(times):
        c._run_verify(*args)
    before = list(rec.lines)
    gate.set()
    assert c._verify_runner_obj.drain(60)
    return c, before, list(rec.lines), reads


# --- V1 ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", [
    "test_verify_split_keys_reads_zero_mismatches_and_catches_a_wrong_row",
    "test_verify_main_pairs_reads_zero_mismatches_and_catches_a_wrong_slot",
    "test_verify_main_pairs_reports_a_rank_without_rows",
    "test_verify_split_keys_of_a_rank_without_pairs_reports_zero",
])
def test_b1_inline_verify_keeps_todays_results(name):
    assert H.st is st
    getattr(H, name)()


# --- V2 ---------------------------------------------------------------------------


def test_key_off_run_verify_runs_both_checks_in_order(monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(st, "logger", rec)
    c = object.__new__(st.StagedConsumer)
    c.rank = SimpleNamespace(tp_rank=3)
    calls = []

    def split_check(*a):
        calls.append(("split",) + a)
        raise RuntimeError("boom")

    def main_check(*a):
        calls.append(("main",) + a)
        return {}

    c.verify_split_keys, c.verify_main_pairs = split_check, main_check
    assert c._verify_async is False, "off for a consumer assembled without __init__"
    c._run_verify(5, "T", 100)
    assert calls == [("split", 5, "T", 100), ("main", 5, "T", 100)]
    assert rec.lines == [("exception", "Qwen PD landing verify rank3: split_check failed to run")]
    assert "_verify_runner_obj" not in c.__dict__, "no verify thread with the key off"


def test_repack_and_repack_planned_call_run_verify_when_due():
    c = object.__new__(st.StagedConsumer)
    seen = []
    c.plan_repack = lambda uuid, t, n: "plan"
    c.run_repack = lambda plan: seen.append(("run", plan))
    c._count_draft = lambda *a: None
    c.skips = {5: (0, None)}
    c._verify_due = lambda skip: True
    c._run_verify = lambda *a: seen.append(("verify",) + a)
    c.repack(5, "T", 100)
    assert seen == [("run", "plan"), ("verify", 5, "T", 100)]
    seen.clear()
    planned = st.PlannedRepack(plan="p2", skip=0, zero_end=0, draft_rows=st._ROWS_UNSET)
    c.repack_planned(5, "T", 100, planned)
    assert seen == [("run", "p2"), ("verify", 5, "T", 100)]
    seen.clear()
    c._verify_due = lambda skip: False
    c.repack(5, "T", 100)
    c.repack_planned(5, "T", 100, planned)
    assert seen == [("run", "plan"), ("run", "p2")]


# --- V3 / V4 -------------------------------------------------------------------------


@pytest.mark.parametrize("corrupt", [False, True], ids=["clean", "corrupt"])
def test_async_split_key_lines_equal_the_inline_check(monkeypatch, corrupt):
    rec = Recorder()
    monkeypatch.setattr(st, "logger", rec)
    consumer, args, reader = _split_case(corrupt)
    c1, inline = _inline(rec, consumer, args, reader)
    assert len(inline) == 1 and inline[0][0] == ("warning" if corrupt else "info"), inline
    assert inline[0][1].startswith("Qwen PD split-key verify rank6 uuid 9 tokens 2600 skip 1024: pairs ")
    assert (" mismatched 1 " in inline[0][1]) == corrupt
    c2, before, after, reads = _async(rec, consumer, args, reader)
    assert before == [] and len(reads) == 1, "the launch compares nothing"
    assert after == inline
    assert c2._verify_total == c1._verify_total
    counts = c2._verify_runner_obj.counts
    assert counts["launched"] == counts["finished"] == 1 and counts["failed"] == 0


@pytest.mark.parametrize("corrupt", [False, True], ids=["clean", "corrupt"])
def test_async_packed_main_lines_equal_the_inline_check(monkeypatch, corrupt):
    rec = Recorder()
    monkeypatch.setattr(st, "logger", rec)
    consumer, args, reader = _pack_case(corrupt)
    c1, inline = _inline(rec, consumer, args, reader)
    assert len(inline) == 1 and "packed-main verify rank6 uuid 9" in inline[0][1], inline
    assert inline[0][0] == ("warning" if corrupt else "info")
    c2, before, after, reads = _async(rec, consumer, args, reader)
    assert before == [] and len(reads) == 1
    assert after == inline
    assert c2._verify_main_total == c1._verify_main_total


def test_async_main_pair_owner_rotation_is_counted_at_launch(monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(st, "logger", rec)
    consumer, args, reader = _pack_case()
    _, inline = _inline(rec, consumer, args, reader, times=3)
    owners = [line.split(" owner ")[1].split(":")[0] for _, line in inline]
    assert len(owners) == 3 and owners[0] == owners[2] != owners[1], owners
    c2, before, after, reads = _async(rec, consumer, args, reader, times=3)
    assert before == [] and len(reads) == 3, "three launches before any finish"
    assert after == inline
    assert c2._verify_runner_obj.main_launched == 3


# --- V5 ---------------------------------------------------------------------------


class FakeEvent:
    def __init__(self):
        self.waits = 0

    def synchronize(self):
        self.waits += 1


def test_device_row_read_waits_once_and_trims_like_the_sync_read():
    rng = np.random.default_rng(3)
    parts, want_s, want_p = [], [], []
    for k in (64, 5):
        s_dev = torch.from_numpy(rng.integers(0, 256, (64, 4, 256), dtype=np.uint8))
        p_dev = torch.from_numpy(rng.integers(0, 256, (64, 4, 256), dtype=np.uint8))
        parts.append((s_dev, p_dev, s_dev.to("cpu", non_blocking=True),
                      p_dev.to("cpu", non_blocking=True), k))
        want_s.append(s_dev.cpu().numpy()[:k])  # _read_rows_device's per-chunk read
        want_p.append(p_dev.cpu().numpy()[:k])
    ev = FakeEvent()
    read = va.DeviceRowRead(parts, ev)
    stage, pool = read.result()
    assert ev.waits == 1
    assert stage.shape == (69, 4, 256) and stage.dtype == np.uint8
    assert np.array_equal(stage, np.concatenate(want_s)) and np.array_equal(pool, np.concatenate(want_p))
    assert read._parts is None and read._event is None, "device references dropped"


def test_read_rows_launch_is_read_rows_device_without_the_wait():
    src = inspect.getsource(st.StagedConsumer._read_rows_launch)
    dev = inspect.getsource(st.StagedConsumer._read_rows_device)
    for line in ("_pad(v[i : i + k], VERIFY_CHUNK_ROWS), dtype=np.int32)",
                 "stage_rows, pool_rows = self._verify_op(self.pool, self.staging, s, d)"):
        assert line in src and line in dev
    assert ".cpu()" not in src and src.count('.to("cpu", non_blocking=True)') == 2
    assert "event = torch.tpu.Event()" in src and "event.record()" in src


# --- V6 ---------------------------------------------------------------------------


def _job(u):
    return (time.perf_counter_ns(), u, 10, 0, [("verify_split_keys", [], None)])


def test_full_queue_makes_the_launch_wait(monkeypatch):
    monkeypatch.setattr(va, "MAX_PENDING", 1)
    gate = threading.Event()
    done = []

    def finish(job):
        assert gate.wait(30)
        done.append(job[1])
        return 0

    runner = va.VerifyRunner((0, 1, 8, 123), finish)
    runner.submit(_job(1))
    end = time.monotonic() + 10
    while runner._q.qsize() and time.monotonic() < end:  # the thread takes job 1
        time.sleep(0.01)
    runner.submit(_job(2))  # fills the queue
    th = threading.Thread(target=runner.submit, args=(_job(3),))
    th.start()
    time.sleep(0.3)
    assert th.is_alive(), "the third launch waits for room"
    gate.set()
    th.join(10)
    assert not th.is_alive()
    assert runner.drain(10)
    assert done == [1, 2, 3]
    assert runner.counts["waited_full"] == 1 and runner.counts["finished"] == 3


def test_a_read_that_raises_logs_and_the_next_job_finishes(monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(st, "logger", rec)
    consumer, args, reader = _split_case()
    c = consumer()
    c._verify_async = True

    class Bad:
        def result(self):
            raise RuntimeError("read failed")

    calls = []

    def launch(s, d):
        calls.append(1)
        return Bad() if len(calls) == 1 else FakeRead(reader(s, d))

    c._read_rows_launch = launch
    c._run_verify(*args)
    c._run_verify(*args)
    assert c._verify_runner_obj.drain(60)
    assert rec.lines[0] == ("exception", "Qwen PD landing verify rank6: verify_split_keys failed to run")
    assert len(rec.lines) == 2 and rec.lines[1][1].startswith("Qwen PD split-key verify rank6 uuid 9")
    counts = c._verify_runner_obj.counts
    assert counts["failed"] == 1 and counts["finished"] == 2


def test_stats_line_every_n_finished_jobs(monkeypatch):
    lines = []
    monkeypatch.setattr(va.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    monkeypatch.setattr(va, "STATS_EVERY", 2)
    runner = va.VerifyRunner((5, 1, 8, 42), lambda job: 0)
    for u in range(4):
        runner.submit(_job(u))
    assert runner.drain(10)
    assert len(lines) == 2, lines
    assert lines[0].startswith("q38 VERIFY_ASYNC rank=5 tp_rank=1 tp_size=8 pid=42 launched=")
    assert " finished=2 checks=2 failed=0 " in lines[0] and " finished=4 checks=4 failed=0 " in lines[1]


# --- V7 ---------------------------------------------------------------------------


def test_key_parsing_bind_line_and_wiring(monkeypatch, capsys):
    monkeypatch.delenv("VLLM_TPU_VERIFY_ASYNC", raising=False)
    assert va.enabled() is False and not va.key_set()
    monkeypatch.setenv("VLLM_TPU_VERIFY_ASYNC", "1")
    assert va.enabled() is True and va.key_set()
    line = va.bind_line((2, 1, 8, 77), True, True)
    assert line == (
        "q38 VERIFY_ASYNC bind rank=2 tp_rank=1 tp_size=8 pid=77 key='1' async=1 verify=1 "
        "max_pending=32"
    )
    assert line in capsys.readouterr().out
    monkeypatch.setenv("VLLM_TPU_VERIFY_ASYNC", "maybe")
    with pytest.raises(ValueError):
        va.enabled()
    assert st.StagedConsumer._verify_async is False
    init = inspect.getsource(st.StagedConsumer.__init__)
    assert "self._verify_async = verify_async.enabled() and verify_split_keys_enabled()" in init
    assert "verify_async.bind_line(" in init
