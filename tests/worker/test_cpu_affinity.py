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
"""Placement hook (VLLM_TPU_AFFINITY_*): key parsing, socket-thread discovery and
affinity on planted threads, the control line, and a worker process created on its own
CPUs, and the keys' registration.
"""

import ctypes
import multiprocessing
import os
import threading

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.worker import cpu_pinning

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


NODES = [
    set(range(56)) | set(range(112, 168)),
    set(range(56, 112)) | set(range(168, 224)),
]
TOPO = "0-55+112-167;56-111+168-223"
ALL_KEYS = cpu_pinning.AFFINITY_KEYS + (
    "VLLM_TPU_AFFINITY_TOPOLOGY",
    "VLLM_TPU_AFFINITY_POOL_WIDTH",
)


def _clear(monkeypatch):
    for key in ALL_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_config_reads_and_checks_env(monkeypatch):
    _clear(monkeypatch)
    assert cpu_pinning.affinity_config() is None
    pod = set(range(224))
    monkeypatch.setenv("VLLM_TPU_AFFINITY_RAIDEN", "16-55+128-167")
    with pytest.raises(cpu_pinning.SlicePinError, match="TOPOLOGY"):
        cpu_pinning.affinity_config(allowed=pod, nodes=NODES)
    monkeypatch.setenv("VLLM_TPU_AFFINITY_TOPOLOGY", TOPO)
    aff = cpu_pinning.affinity_config(allowed=pod, nodes=NODES)
    assert (
        aff.raiden == [set(range(16, 56)) | set(range(128, 168))] and aff.main is None
    )
    monkeypatch.setenv("VLLM_TPU_AFFINITY_ENGINE", "104-111+216-223")
    with pytest.raises(cpu_pinning.SlicePinError, match="need VLLM_TPU_AFFINITY_MAIN"):
        cpu_pinning.affinity_config(allowed=pod, nodes=NODES)
    monkeypatch.setenv("VLLM_TPU_AFFINITY_MAIN", "56-61+168-173;62-67+174-179")
    aff = cpu_pinning.affinity_config(allowed=pod, nodes=NODES)
    assert aff.engine == set(range(104, 112)) | set(range(216, 224))
    assert aff.pool_width is None
    monkeypatch.setenv("VLLM_TPU_AFFINITY_POOL_WIDTH", "12")
    assert cpu_pinning.affinity_config(allowed=pod, nodes=NODES).pool_width == 12
    monkeypatch.setenv("VLLM_TPU_AFFINITY_POOL_WIDTH", "13")
    with pytest.raises(cpu_pinning.SlicePinError, match="POOL_WIDTH"):
        cpu_pinning.affinity_config(allowed=pod, nodes=NODES)


def test_other_host_falls_back_with_a_log_line(monkeypatch, caplog):
    _clear(monkeypatch)
    monkeypatch.setenv("VLLM_TPU_AFFINITY_TOPOLOGY", TOPO)
    monkeypatch.setenv("VLLM_TPU_AFFINITY_RAIDEN", "16-55+128-167")
    monkeypatch.setattr(cpu_pinning, "_OFF_LOGGED", [])
    seen = []
    monkeypatch.setattr(
        cpu_pinning.logger, "warning", lambda msg, *a: seen.append(msg % a)
    )
    # a 196-CPU host (two nodes of 49 cores) and a host with the same CPUs but one node
    exos = [
        set(range(49)) | set(range(98, 147)),
        set(range(49, 98)) | set(range(147, 196)),
    ]
    assert cpu_pinning.affinity_config(allowed=set(range(196)), nodes=exos) is None
    one = [set(range(224))]
    assert cpu_pinning.affinity_config(allowed=set(range(224)), nodes=one) is None
    assert len(seen) == 2 and all(
        m.startswith("AFFINITY off: host nodes") for m in seen
    )
    # same topology, a pod cpuset that does not hold the sets: off as well
    assert cpu_pinning.affinity_config(allowed=set(range(100)), nodes=NODES) is None
    assert "outside the pod" in seen[-1]
    # logged once per reason
    cpu_pinning.affinity_config(allowed=set(range(196)), nodes=exos)
    assert len(seen) == 3


def test_pool_cpus_take_whole_cores_first(monkeypatch):
    sib = {c: (c % 112, c % 112 + 112) for c in range(224)}
    monkeypatch.setattr(
        cpu_pinning,
        "_read",
        lambda path: "{},{}".format(*sib[int(path.split("/cpu")[2].split("/")[0])]),
    )
    main = set(range(56, 62)) | set(range(168, 174))
    assert cpu_pinning.pool_cpus(main, 12) == main
    assert cpu_pinning.pool_cpus(main, None) == main
    assert cpu_pinning.pool_cpus(main, 4) == {56, 57, 168, 169}


def test_pools_line_counts_threads_by_name():
    stop = threading.Event()
    ts = [threading.Thread(target=stop.wait, daemon=True) for _ in range(3)]
    for t in ts:
        t.start()
    try:
        total, names = cpu_pinning.pool_widths()
        assert total == len(os.listdir("/proc/self/task"))
        assert sum(c for _, c in names) == total
        line = cpu_pinning.pools_line(0, "pin")
        assert line.startswith(f"AFFINITY pools: rank=0 at=pin threads={total} ")
    finally:
        stop.set()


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
    _clear(monkeypatch)
    other = cpu_pinning.cpus_text(set(ALLOWED[:2]))
    monkeypatch.setenv(
        "VLLM_TPU_AFFINITY_MAIN", f"{other};{cpu_pinning.cpus_text(want)}"
    )
    monkeypatch.setenv(
        "VLLM_TPU_AFFINITY_TOPOLOGY",
        ";".join(cpu_pinning.cpus_text(n) for n in cpu_pinning.host_nodes()),
    )
    cpu_pinning.patch_worker_spawn_affinity()
    WorkerProc.make_worker_process(None, local_rank=1, rank=1)
    assert set(q.get(timeout=30)) == want
    assert os.sched_getaffinity(0) == before


@needs4
def test_spawn_wrapper_uses_the_pool_width(monkeypatch):
    import sys
    import types

    want = set(ALLOWED[2:4])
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
    _clear(monkeypatch)
    monkeypatch.setenv("VLLM_TPU_AFFINITY_MAIN", cpu_pinning.cpus_text(want))
    monkeypatch.setenv("VLLM_TPU_AFFINITY_POOL_WIDTH", "1")
    monkeypatch.setenv(
        "VLLM_TPU_AFFINITY_TOPOLOGY",
        ";".join(cpu_pinning.cpus_text(n) for n in cpu_pinning.host_nodes()),
    )
    cpu_pinning.patch_worker_spawn_affinity()
    WorkerProc.make_worker_process(None, local_rank=0, rank=0)
    got = set(q.get(timeout=30))
    assert len(got) == 1 and got <= want


def test_keys_are_registered_and_out_of_the_compile_key(monkeypatch):
    from vllm_torchtpu.compilation import tpu_compiler

    _clear(monkeypatch)
    assert all(key in envs.environment_variables for key in ALL_KEYS)
    assert set(ALL_KEYS) <= tpu_compiler._TPU_COMPILE_ENV_IGNORED
    off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv("VLLM_TPU_AFFINITY_MAIN", "0-1")
    monkeypatch.setenv("VLLM_TPU_AFFINITY_TOPOLOGY", "0-1")
    assert tpu_compiler._tpu_compile_env_factors() == off


def test_unset_keys_leave_the_cpu_pin_plan(monkeypatch):
    _clear(monkeypatch)
    calls = []
    monkeypatch.setattr(cpu_pinning, "_apply_mode", lambda *a: calls.append(a))
    monkeypatch.setattr(
        cpu_pinning, "start_placement", lambda *a: calls.append(("placement",))
    )
    assert not cpu_pinning.affinity_requested()
    cpu_pinning.apply(0, 0, mode="slice")
    assert calls == [(0, 0, "slice")]


def test_main_replaces_the_cpu_pin_plan(monkeypatch):
    _clear(monkeypatch)
    calls = []
    monkeypatch.setenv("VLLM_TPU_AFFINITY_MAIN", "0")
    monkeypatch.setenv("VLLM_TPU_AFFINITY_TOPOLOGY", TOPO)
    monkeypatch.setattr(cpu_pinning, "host_nodes", lambda: NODES)
    monkeypatch.setattr(cpu_pinning, "pod_cpus", lambda: set(range(224)))
    monkeypatch.setattr(cpu_pinning, "_apply_mode", lambda *a: calls.append(a))
    monkeypatch.setattr(
        cpu_pinning, "_pin_main", lambda r, lr, aff, mode: calls.append(("main", mode))
    )
    monkeypatch.setattr(
        cpu_pinning, "start_placement", lambda *a: calls.append(("placement",))
    )
    assert cpu_pinning.affinity_requested()
    cpu_pinning.apply(0, 0, mode="slice")
    assert calls == [("main", "slice"), ("placement",)]


def test_engine_key_pins_the_engine_core_at_start(monkeypatch):
    _clear(monkeypatch)
    pinned = []
    monkeypatch.setenv("VLLM_TPU_AFFINITY_MAIN", "0")
    monkeypatch.setenv("VLLM_TPU_AFFINITY_ENGINE", "104-111+216-223")
    monkeypatch.setenv("VLLM_TPU_AFFINITY_TOPOLOGY", TOPO)
    monkeypatch.setattr(cpu_pinning, "host_nodes", lambda: NODES)
    monkeypatch.setattr(cpu_pinning, "pod_cpus", lambda: set(range(224)))
    monkeypatch.setattr(
        cpu_pinning,
        "pin_engine_process",
        lambda role, cpus: pinned.append((role, cpus)),
    )
    monkeypatch.setattr(
        cpu_pinning,
        "engine_target",
        lambda: pytest.fail("VLLM_TPU_CPU_PIN_ENGINE path taken"),
    )
    cpu_pinning.patch_engine_core_cpu_pin()
    assert pinned == [("engine_core", set(range(104, 112)) | set(range(216, 224)))]
