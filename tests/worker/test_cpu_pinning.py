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

import errno
import logging
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from vllm_torchtpu.worker import cpu_pinning


@pytest.fixture
def capture_pin_logs():
    records: list[logging.LogRecord] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _ListHandler(level=logging.WARNING)
    cpu_pinning.logger.addHandler(handler)
    try:
        yield records
    finally:
        cpu_pinning.logger.removeHandler(handler)


def _config(**additional_config):
    return SimpleNamespace(additional_config=dict(additional_config))


def test_pinning_is_off_by_default_and_validated():
    assert not cpu_pinning.enabled(_config())
    assert cpu_pinning.enabled(_config(**{cpu_pinning.KEY: True}))
    assert not cpu_pinning.enabled(_config(**{cpu_pinning.KEY: False}))
    with pytest.raises(ValueError, match=cpu_pinning.KEY):
        cpu_pinning.enabled(_config(**{cpu_pinning.KEY: "true"}))


def test_a_model_default_keeps_the_user_setting():
    """A model directory's `verify_and_update_config` turns pinning on with
    `setdefault`, so an explicit user value wins."""
    model_default = _config()
    model_default.additional_config.setdefault(cpu_pinning.KEY, True)
    assert cpu_pinning.enabled(model_default)
    user_off = _config(**{cpu_pinning.KEY: False})
    user_off.additional_config.setdefault(cpu_pinning.KEY, True)
    assert not cpu_pinning.enabled(user_off)


def test_cpu_pinning_imports_no_framework():
    """A model directory can import the module where frameworks are blocked
    (an import-free register(), or its config hook)."""
    code = (
        "import sys\n"
        "for m in ('torch', 'torch_tpu', 'jax', 'jaxlib', 'vllm', 'numpy'):\n"
        "    sys.modules[m] = None\n"
        "from types import SimpleNamespace\n"
        "from vllm_torchtpu.worker import cpu_pinning\n"
        "cfg = SimpleNamespace(additional_config={})\n"
        "cfg.additional_config.setdefault(cpu_pinning.KEY, True)\n"
        "assert cpu_pinning.enabled(cfg)\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert res.returncode == 0, res.stderr[-3000:]


def test_chip_device_discovery_from_vfio_and_iommu(monkeypatch, tmp_path):
    iommu = tmp_path / "iommu_groups"
    for group, node, pci, vendor in (
        ("12", "0", "0000:01:00.0", "0x1ae0"),
        ("15", "1", "0000:81:00.0", "0x1ae0"),
        # A non-TPU passthrough device does not count for this worker.
        ("16", "0", "0000:02:00.0", "0x10de"),
    ):
        dev_dir = iommu / group / "devices" / pci
        dev_dir.mkdir(parents=True)
        (dev_dir / "numa_node").write_text(f"{node}\n")
        (dev_dir / "vendor").write_text(f"{vendor}\n")

    fd_dir = tmp_path / "fd"
    fd_dir.mkdir()
    os.symlink("/dev/vfio/15", fd_dir / "7")
    os.symlink("/dev/vfio/16", fd_dir / "10")
    os.symlink("/dev/vfio/vfio", fd_dir / "8")
    os.symlink("/dev/null", fd_dir / "9")

    orig_glob = cpu_pinning.glob.glob

    def fake_glob(pattern: str):
        if pattern.startswith("/sys/kernel/iommu_groups/"):
            rel = pattern.removeprefix("/sys/kernel/iommu_groups/")
            return orig_glob(str(iommu / rel))
        if pattern == "/proc/self/fd/*":
            return orig_glob(str(fd_dir / "*"))
        return orig_glob(pattern)

    monkeypatch.setattr(cpu_pinning.glob, "glob", fake_glob)

    # The non-TPU device in group 16 is open too, but does not count.
    assert cpu_pinning.my_chip_devices() == [(1, "0000:81:00.0")]


def test_pin_all_threads_ignores_exited_and_warns_on_oserror(
    monkeypatch, capture_pin_logs
):
    monkeypatch.setattr(cpu_pinning.os, "listdir", lambda _p: ["101", "102", "103"])
    monkeypatch.setattr(cpu_pinning.os, "sched_getaffinity", lambda _tid: set(range(8)))
    calls: list[tuple[int, set[int]]] = []

    def fake_setaffinity(tid: int, cpus: set[int]) -> None:
        calls.append((tid, set(cpus)))
        if tid == 102:
            raise ProcessLookupError(errno.ESRCH, "No such process")
        if tid == 103:
            raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(cpu_pinning.os, "sched_setaffinity", fake_setaffinity)

    pinned = cpu_pinning.pin_all_threads({2, 3})
    assert pinned == 1
    assert [tid for tid, _ in calls] == [101, 102, 103]
    assert len(capture_pin_logs) == 1
    assert "CPU pin failed on 1 thread(s)" in capture_pin_logs[0].getMessage()


def test_pin_all_threads_keeps_each_thread_within_its_own_mask(monkeypatch):
    """A thread a library bound to fewer CPUs is narrowed, never widened."""
    masks = {201: set(range(16)), 202: {3, 12}, 203: {12, 13}}
    monkeypatch.setattr(
        cpu_pinning.os, "listdir", lambda _p: [str(t) for t in sorted(masks)]
    )
    monkeypatch.setattr(cpu_pinning.os, "sched_getaffinity", lambda tid: masks[tid])
    calls: dict[int, set[int]] = {}
    monkeypatch.setattr(
        cpu_pinning.os,
        "sched_setaffinity",
        lambda tid, cpus: calls.__setitem__(tid, set(cpus)),
    )

    pinned = cpu_pinning.pin_all_threads(set(range(8)))
    assert pinned == 2
    # 203 has no CPU of the node: left as it is.
    assert calls == {201: set(range(8)), 202: {3}}


def _pin_on_node0(monkeypatch, allowed):
    monkeypatch.setattr(cpu_pinning, "my_chip_devices", lambda: [(0, "0000:01:00.0")])
    monkeypatch.setattr(cpu_pinning, "node_cpus", lambda node: set(range(8)))
    monkeypatch.setattr(cpu_pinning.os, "sched_getaffinity", lambda _pid: allowed)
    pinned: list[set[int]] = []
    monkeypatch.setattr(
        cpu_pinning, "pin_all_threads", lambda cpus: pinned.append(set(cpus)) or 4
    )
    return pinned


def test_apply_pins_to_the_chip_node(monkeypatch):
    pinned = _pin_on_node0(monkeypatch, allowed=set(range(16)))
    infos: list[str] = []

    class _RecordingLogger:
        def info(self, msg: str, *args: object) -> None:
            infos.append(msg % args)

        def warning(self, msg: str, *args: object) -> None:
            raise AssertionError(msg % args)

    monkeypatch.setattr(cpu_pinning, "logger", _RecordingLogger())
    cpu_pinning.apply(rank=5, local_rank=3)
    assert pinned == [set(range(8))]
    # The per-rank line that a TPU run prints once per worker after warmup.
    assert infos == [
        f"CPU pin: rank 5 local_rank 3 node 0 cpus {list(range(8))} (4 threads)"
    ]


def test_apply_never_widens_the_allowed_cpus(monkeypatch):
    """Started under taskset/numactl on part of the node: pin within it."""
    pinned = _pin_on_node0(monkeypatch, allowed={2, 3, 12})
    cpu_pinning.apply(rank=5, local_rank=3)
    assert pinned == [{2, 3}]


def test_apply_skips_when_the_node_is_outside_the_allowed_cpus(
    monkeypatch, capture_pin_logs
):
    pinned = _pin_on_node0(monkeypatch, allowed={12, 13})
    cpu_pinning.apply(rank=5, local_rank=3)
    assert pinned == []
    assert any("outside the allowed set" in r.getMessage() for r in capture_pin_logs)


def test_apply_skips_when_the_node_cpus_cannot_be_read(monkeypatch, capture_pin_logs):
    pinned = _pin_on_node0(monkeypatch, allowed=set(range(16)))

    def unreadable(node):
        raise OSError(errno.ENOENT, "No such file")

    monkeypatch.setattr(cpu_pinning, "node_cpus", unreadable)
    cpu_pinning.apply(rank=5, local_rank=3)
    assert pinned == []
    assert any("cannot read node 0 CPUs" in r.getMessage() for r in capture_pin_logs)


@pytest.mark.parametrize(
    "mine",
    [
        [],
        [(-1, "0000:01:00.0")],
        [(0, "0000:01:00.0"), (1, "0000:81:00.0")],
    ],
)
def test_apply_skips_with_warning_on_ambiguous_or_negative_node(
    monkeypatch, capture_pin_logs, mine
):
    monkeypatch.setattr(cpu_pinning, "my_chip_devices", lambda: mine)
    called = False

    def fail_if_called(_cpus):
        nonlocal called
        called = True
        return 0

    monkeypatch.setattr(cpu_pinning, "pin_all_threads", fail_if_called)

    cpu_pinning.apply(rank=0, local_rank=0)
    assert not called
    assert any("CPU pin skipped" in r.getMessage() for r in capture_pin_logs)


def test_serving_core_key_is_off_by_default_and_validated():
    assert not cpu_pinning.serving_core_enabled(_config())
    assert cpu_pinning.serving_core_enabled(
        _config(**{cpu_pinning.SERVING_CORE_KEY: True})
    )
    with pytest.raises(ValueError, match=cpu_pinning.SERVING_CORE_KEY):
        cpu_pinning.serving_core_enabled(_config(**{cpu_pinning.SERVING_CORE_KEY: 1}))


def _two_way_smt(monkeypatch, ncores: int) -> None:
    """CPUs c and c + ncores are the two SMT siblings of core c."""

    def core_of(cpu: int) -> frozenset[int]:
        return frozenset({cpu % ncores, cpu % ncores + ncores})

    monkeypatch.setattr(cpu_pinning, "core_of", core_of)


def test_serving_cores_are_the_last_whole_cores(monkeypatch):
    _two_way_smt(monkeypatch, ncores=8)
    cpus = set(range(4)) | set(range(8, 12)) | {6}  # 4 whole cores and half of core 6
    assert cpu_pinning.serving_cores(cpus, 2) == [
        frozenset({2, 10}),
        frozenset({3, 11}),
    ]
    # No whole core would be left for the other threads.
    assert cpu_pinning.serving_cores(cpus, 4) == []


def _fake_threads(monkeypatch, masks, fail=()):
    me = cpu_pinning.threading.get_native_id()
    masks = {me if tid is None else tid: m for tid, m in masks.items()}
    monkeypatch.setattr(
        cpu_pinning.os, "listdir", lambda _p: [str(t) for t in sorted(masks)]
    )
    monkeypatch.setattr(
        cpu_pinning.os, "sched_getaffinity", lambda tid: masks[tid or me]
    )
    calls: dict[int, set[int]] = {}

    def setaffinity(tid, cpus):
        if tid in fail:
            raise OSError(errno.EINVAL, "Invalid argument")
        calls[tid or me] = set(cpus)

    monkeypatch.setattr(cpu_pinning.os, "sched_setaffinity", setaffinity)
    guards: list[tuple] = []

    class _Thread:
        def __init__(self, target, args, name, daemon):
            assert target is cpu_pinning._guard_serving_core and daemon
            guards.append(args)

        def start(self):
            pass

    monkeypatch.setattr(cpu_pinning.threading, "Thread", _Thread)
    calls["guards"] = guards
    return me, calls


def test_isolate_serving_thread_splits_the_cpus(monkeypatch):
    _two_way_smt(monkeypatch, ncores=8)
    me, calls = _fake_threads(
        monkeypatch,
        {None: set(range(16)), 301: set(range(16)), 302: {7, 15}, 303: {0, 3}},
    )
    # Cores 6 and 7 serve workers 0 and 1; worker 1 is the caller.
    assert cpu_pinning.isolate_serving_thread(set(range(16)), 1, 2) == {7, 15}
    rest = set(range(16)) - {6, 7, 14, 15}
    # 302 has no CPU outside the serving cores: it keeps its mask.
    assert calls.pop("guards") == [
        (
            {me, 301, 302, 303},
            {6, 7, 14, 15},
            rest,
            cpu_pinning.SERVING_CORE_GUARD_INTERVAL_S,
        )
    ]
    assert calls == {301: rest, me: {7, 15}}  # 303 is off the serving cores already


def test_isolate_serving_thread_warns_and_skips(monkeypatch, capture_pin_logs):
    _two_way_smt(monkeypatch, ncores=8)
    _me, calls = _fake_threads(monkeypatch, {None: set(range(16)), 301: set(range(16))})
    # Too few whole cores to leave any for the other threads.
    assert cpu_pinning.isolate_serving_thread({0, 8, 1, 9}, 0, 2) == set()
    # A worker index outside the host's worker count.
    assert cpu_pinning.isolate_serving_thread(set(range(16)), 2, 2) == set()

    def unreadable(cpu):
        raise OSError(errno.ENOENT, "No such file")

    monkeypatch.setattr(cpu_pinning, "core_of", unreadable)
    assert cpu_pinning.isolate_serving_thread(set(range(16)), 0, 2) == set()
    assert calls == {"guards": []}
    assert [r.getMessage().split(":")[0] for r in capture_pin_logs] == [
        "Serving core skipped"
    ] * 3


def test_isolate_serving_thread_counts_threads_it_cannot_move(
    monkeypatch, capture_pin_logs
):
    _two_way_smt(monkeypatch, ncores=8)
    me, calls = _fake_threads(
        monkeypatch,
        {None: set(range(16)), 301: set(range(16)), 302: set(range(16))},
        fail=(302,),
    )
    assert cpu_pinning.isolate_serving_thread(set(range(16)), 0, 2) == {6, 14}
    assert set(calls) == {"guards", 301, me}
    assert "could not move 1 thread(s)" in capture_pin_logs[0].getMessage()


def test_guard_moves_new_threads_off_the_serving_core(monkeypatch):
    """A thread started after isolation inherits its creator's mask: the
    serving thread's children move off its core, other new threads keep
    theirs."""
    masks = {1: {7, 15}, 2: {0, 1}, 3: {7, 15}, 4: {0, 1}}
    monkeypatch.setattr(
        cpu_pinning.os, "listdir", lambda _p: [str(t) for t in sorted(masks)]
    )
    monkeypatch.setattr(cpu_pinning.os, "sched_getaffinity", lambda tid: masks[tid])
    calls: dict[int, set[int]] = {}
    monkeypatch.setattr(
        cpu_pinning.os,
        "sched_setaffinity",
        lambda tid, cpus: calls.__setitem__(tid, set(cpus)),
    )
    counts = iter([2, 4])  # first wake: no change; second: two new threads
    monkeypatch.setattr(cpu_pinning, "_num_threads", lambda: next(counts))

    class _Stop(Exception):
        pass

    sleeps = []

    def sleep(s):
        if len(sleeps) == 2:
            raise _Stop
        sleeps.append(s)

    monkeypatch.setattr(cpu_pinning.time, "sleep", sleep)
    with pytest.raises(_Stop):
        cpu_pinning._guard_serving_core({1, 2}, {7, 15}, {0, 1, 2}, 0.5)
    # The guard runs off the core (tid 0: itself); thread 3 moves, 4 stays.
    assert calls == {0: {0, 1, 2}, 3: {0, 1, 2}}
    assert sleeps == [0.5, 0.5]


def test_apply_isolates_the_serving_thread_when_asked(monkeypatch):
    _pin_on_node0(monkeypatch, allowed=set(range(16)))
    isolated: list[tuple[set[int], int, int]] = []
    monkeypatch.setattr(
        cpu_pinning,
        "isolate_serving_thread",
        lambda cpus, i, n: isolated.append((set(cpus), i, n)) or {7},
    )
    cpu_pinning.apply(rank=5, local_rank=1)
    assert isolated == []
    cpu_pinning.apply(rank=5, local_rank=1, serving_core=(3, 4))
    assert isolated == [(set(range(8)), 3, 4)]


def _thread_masks() -> dict[int, set[int]]:
    masks = {}
    for task in os.listdir("/proc/self/task"):
        try:
            masks[int(task)] = os.sched_getaffinity(int(task))
        except ProcessLookupError:
            continue
    return masks


@pytest.mark.tpu_test
def test_apply_pins_to_the_chip_node_on_tpu(monkeypatch):
    """On a chip: the open vfio group gives one TPU node, and `apply` limits
    every thread to that node's CPUs within the allowed set, with the per-rank
    `CPU pin:` line."""
    import torch

    torch.ones(8).to("tpu").cpu()  # opens the chip
    mine = cpu_pinning.my_chip_devices()
    assert mine, "no TPU vfio device is open after a TPU op"
    nodes = {node for node, _ in mine}
    assert len(nodes) == 1 and min(nodes) >= 0, mine
    node = min(nodes)
    cpus = cpu_pinning.node_cpus(node) & os.sched_getaffinity(0)
    assert cpus

    infos: list[str] = []

    class _RecordingLogger:
        def info(self, msg: str, *args: object) -> None:
            infos.append(msg % args)

        def warning(self, msg: str, *args: object) -> None:
            raise AssertionError(msg % args)

    monkeypatch.setattr(cpu_pinning, "logger", _RecordingLogger())
    before = _thread_masks()
    try:
        cpu_pinning.apply(rank=0, local_rank=0)
        after = _thread_masks()
    finally:
        # Give the rest of the test process its CPUs back.
        for tid, mask in before.items():
            try:
                os.sched_setaffinity(tid, mask)
            except OSError:
                continue
    assert len(infos) == 1, infos
    assert infos[0].startswith(
        f"CPU pin: rank 0 local_rank 0 node {node} cpus {sorted(cpus)} ("
    ), infos[0]
    for tid, mask in after.items():
        if tid in before and before[tid] & cpus:
            assert mask == before[tid] & cpus, (tid, mask)
