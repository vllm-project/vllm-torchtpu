# SPDX-License-Identifier: Apache-2.0
"""Placement hook (VLLM_TPU_AFFINITY_*): key parsing, socket-thread discovery and
affinity on planted threads, the control line, and a worker process created on its own
CPUs.

Run with Q38_FORM=b1 (the hook exists only in _forms/b1); skipped otherwise.
"""

import ctypes
import multiprocessing
import os
import threading

import pytest

from vllm_torchtpu.worker import cpu_pinning

pytestmark = pytest.mark.skipif(
    not hasattr(cpu_pinning, "ThreadPlacement"),
    reason="needs Q38_FORM=b1 (placement hook)",
)

ALLOWED = sorted(os.sched_getaffinity(0))
needs4 = pytest.mark.skipif(len(ALLOWED) < 4, reason="needs 4 allowed CPUs")


def test_parse_keys():
    assert cpu_pinning.parse_cpus("24-26+136") == {24, 25, 26, 136}
    assert cpu_pinning.parse_rank_cpus("") is None
    per = cpu_pinning.parse_rank_cpus("0-1+4;2-3+5")
    assert per == [{0, 1, 4}, {2, 3, 5}]
    assert cpu_pinning.cpus_for(per, 1, "K") == {2, 3, 5}
    with pytest.raises(cpu_pinning.SlicePinError):
        cpu_pinning.cpus_for(per, 2, "K")
    one = cpu_pinning.parse_rank_cpus("88-111+200-223")
    assert cpu_pinning.cpus_for(one, 7, "K") == set(range(88, 112)) | set(
        range(200, 224)
    )
    assert (
        cpu_pinning.cpus_text({16, 17, 18, 55, 128, 129, 167}) == "16-18+55+128-129+167"
    )
    with pytest.raises(ValueError):
        cpu_pinning.parse_cpus("+")


def test_config_reads_and_checks_env(monkeypatch):
    for key in cpu_pinning.AFFINITY_KEYS:
        monkeypatch.delenv(key, raising=False)
    assert cpu_pinning.affinity_config() is None
    pod = set(range(224))
    monkeypatch.setenv("VLLM_TPU_AFFINITY_RAIDEN", "16-55+128-167")
    aff = cpu_pinning.affinity_config(allowed=pod)
    assert (
        aff.raiden == [set(range(16, 56)) | set(range(128, 168))] and aff.main is None
    )
    monkeypatch.setenv("VLLM_TPU_AFFINITY_ENGINE", "104-111+216-223")
    with pytest.raises(cpu_pinning.SlicePinError, match="need VLLM_TPU_AFFINITY_MAIN"):
        cpu_pinning.affinity_config(allowed=pod)
    monkeypatch.setenv("VLLM_TPU_AFFINITY_MAIN", "56-61+168-173;62-67+174-179")
    assert cpu_pinning.affinity_config(allowed=pod).engine == set(
        range(104, 112)
    ) | set(range(216, 224))
    with pytest.raises(cpu_pinning.SlicePinError, match="outside the pod"):
        cpu_pinning.affinity_config(allowed=set(range(196)))


class _Planted:
    """Threads held on a barrier; ``rename`` gives one a comm of its own."""

    def __init__(self, n, rename=None):
        self.ready = threading.Barrier(n + 1)
        self.stop = threading.Event()
        self.threads = [
            threading.Thread(target=self._run, args=(i == rename,), daemon=True)
            for i in range(n)
        ]
        for t in self.threads:
            t.start()
        self.ready.wait()

    def _run(self, rename):
        if rename:
            ctypes.CDLL(None).prctl(15, b"named-helper", 0, 0, 0)  # PR_SET_NAME
        self.ready.wait()
        self.stop.wait()

    def tids(self):
        return [t.native_id for t in self.threads]

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join()


@needs4
def test_scan_finds_new_unnamed_threads_and_pins_them():
    main_tid = threading.main_thread().native_id
    comm = cpu_pinning._read(f"/proc/self/task/{main_tid}/comm")
    helpers = set(ALLOWED)
    raiden = set(ALLOWED[1:3])
    old = _Planted(2)  # exist at the pin: never socket threads
    tracker = cpu_pinning.ThreadPlacement(
        comm=comm,
        main_tid=main_tid,
        snapshot=cpu_pinning._tids(),
        helpers=helpers,
        raiden=raiden,
    )
    new = _Planted(4, rename=0)  # created after the pin; one renamed
    try:
        named = new.tids()[0]
        python_side = new.tids()[1]  # stands for a Python thread: excluded by id
        sockets = new.tids()[2:]
        added = tracker.scan(python_tids={python_side})
        assert added == 2 and tracker.raiden_tids == set(sockets)
        for tid in sockets:
            assert os.sched_getaffinity(tid) == raiden
        for tid in old.tids() + [named, python_side]:
            assert os.sched_getaffinity(tid) == helpers
        assert tracker.scan(python_tids={python_side}) == 0  # nothing new
        line = tracker.control_line(0, "pin+60s")
        assert f"raiden=2 [{cpu_pinning.cpus_text(raiden)} x2]" in line
        assert f"main={cpu_pinning.cpus_text(os.sched_getaffinity(main_tid))}" in line
        # A socket thread moved by someone else is put back and counted.
        os.sched_setaffinity(sockets[0], helpers)
        assert "raiden_reset=1" in tracker.control_line(0, "pin+660s")
        assert os.sched_getaffinity(sockets[0]) == raiden
    finally:
        new.close()
        old.close()


@needs4
def test_new_threads_that_inherit_the_step_mask_go_back_to_helpers():
    main_tid = threading.main_thread().native_id
    comm = cpu_pinning._read(f"/proc/self/task/{main_tid}/comm")
    helpers, step = set(ALLOWED), {ALLOWED[0]}
    tracker = cpu_pinning.ThreadPlacement(
        comm=comm,
        main_tid=main_tid,
        snapshot=cpu_pinning._tids(),
        helpers=helpers,
        step=step,
    )
    os.sched_setaffinity(0, step)  # threads started now inherit the step mask
    try:
        new = _Planted(2)
    finally:
        os.sched_setaffinity(0, helpers)
    try:
        assert all(os.sched_getaffinity(t) == step for t in new.tids())
        tracker.scan(python_tids=set(new.tids()))
        assert all(os.sched_getaffinity(t) == helpers for t in new.tids())
        assert tracker.helpers_fixed == 2 and not tracker.raiden_tids
    finally:
        new.close()


def _report_mask(q):
    q.put(sorted(os.sched_getaffinity(0)))


@needs4
def test_spawn_wrapper_creates_the_worker_on_its_cpus(monkeypatch):
    import sys
    import types

    want = set(ALLOWED[2:4])
    before = os.sched_getaffinity(0)
    ctx = multiprocessing.get_context("fork")
    q = ctx.Queue()

    class WorkerProc:
        @staticmethod
        def make_worker_process(vllm_config, local_rank, rank, *args, **kwargs):
            p = ctx.Process(target=_report_mask, args=(q,))
            p.start()
            p.join()
            return p

    mod = types.ModuleType("vllm.v1.executor.multiproc_executor")
    mod.WorkerProc = WorkerProc
    monkeypatch.setitem(sys.modules, "vllm.v1.executor.multiproc_executor", mod)
    for key in cpu_pinning.AFFINITY_KEYS:
        monkeypatch.delenv(key, raising=False)
    other = cpu_pinning.cpus_text(set(ALLOWED[:2]))
    monkeypatch.setenv(
        "VLLM_TPU_AFFINITY_MAIN", f"{other};{cpu_pinning.cpus_text(want)}"
    )
    cpu_pinning.patch_worker_spawn_affinity()
    WorkerProc.make_worker_process(None, local_rank=1, rank=1)
    assert set(q.get(timeout=30)) == want
    assert os.sched_getaffinity(0) == before
