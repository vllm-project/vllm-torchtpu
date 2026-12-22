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

import base64
import errno
import gzip
import hashlib
import logging
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.distributed.tpu_test_utils import run_in_isolated_process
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
    monkeypatch.setattr(cpu_pinning, "_INITIAL_CPUS", None)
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


@pytest.mark.parametrize("mode", ["numa", "slice"])
def test_apply_skips_when_the_node_is_outside_the_allowed_cpus(
    monkeypatch, capture_pin_logs, mode
):
    pinned = _pin_on_node0(monkeypatch, allowed={12, 13})
    cpu_pinning.apply(rank=5, local_rank=3, mode=mode)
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


def _thread_masks() -> dict[int, set[int]]:
    masks = {}
    for task in os.listdir("/proc/self/task"):
        try:
            masks[int(task)] = os.sched_getaffinity(int(task))
        except ProcessLookupError:
            continue
    return masks


def _apply_pins_to_the_chip_node_on_tpu() -> None:
    import torch
    import torch_tpu  # noqa: F401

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

    with mock.patch.object(cpu_pinning, "logger", _RecordingLogger()):
        before = _thread_masks()
        cpu_pinning.apply(rank=0, local_rank=0)
        after = _thread_masks()

    assert len(infos) == 1, infos
    assert infos[0].startswith(
        f"CPU pin: rank 0 local_rank 0 node {node} cpus {sorted(cpus)} ("
    ), infos[0]
    for tid, mask in after.items():
        if tid in before and before[tid] & cpus:
            assert mask == before[tid] & cpus, (tid, mask)


@pytest.mark.multichip
@pytest.mark.spawns_tpu_workers
def test_apply_pins_to_the_chip_node_on_tpu(monkeypatch):
    """On a multi-NUMA 4-chip host: a single-chip worker's open vfio group
    gives one TPU node, and `apply` limits every thread to that node's CPUs
    within the allowed set, with the per-rank `CPU pin:` line."""
    for key in (
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_TOPOLOGY",
        "TORCH_TPU_XPROF_SESSION_ID",
        "TPU_CHIPS_PER_HOST_BOUNDS",
        "TPU_HOST_BOUNDS",
        "TPU_TOPOLOGY",
        "TPU_VISIBLE_DEVICE_PATHS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TPU_VISIBLE_CHIPS", "0")
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "0")

    run_in_isolated_process(_apply_pins_to_the_chip_node_on_tpu, timeout=180)


CORES = 56  # one node: CPUs 0-55 with SMT siblings 112-167
SLOTS, RESERVE = 4, 4


def test_cpulist_parses_ranges_and_singles():
    assert cpu_pinning._parse_cpulist("0-2,5,112-113") == [0, 1, 2, 5, 112, 113]


def _node0(monkeypatch, cores=CORES):
    monkeypatch.setattr(
        cpu_pinning,
        "physical_cores",
        lambda node: [(c, c + 112) for c in range(cores)],
    )
    monkeypatch.setattr(
        cpu_pinning,
        "node_cpus",
        lambda node: set(range(cores)) | set(range(112, 112 + cores)),
    )


def test_slices_are_disjoint_whole_cores_and_keep_the_reserve(monkeypatch):
    _node0(monkeypatch)
    slices = [
        cpu_pinning.slice_plan(0, slot, 4, reserve=2, skip=set()) for slot in range(4)
    ]
    assert all(len(s) == 26 for s in slices)  # 13 cores with their SMT siblings
    union = set().union(*slices)
    assert len(union) == 4 * 26
    assert all((c + 112 in s) == (c in s) for s in slices for c in range(56))
    assert not union & {54, 55, 166, 167}  # the reserved last two cores


def test_physical_cores_intersects_initial_cpuset(monkeypatch):
    sysfs = {
        "/sys/devices/system/node/node0/cpulist": "0-3,8-11",
        "/sys/devices/system/cpu/cpu0/topology/thread_siblings_list": "0,8",
        "/sys/devices/system/cpu/cpu1/topology/thread_siblings_list": "1,9",
        "/sys/devices/system/cpu/cpu2/topology/thread_siblings_list": "2,10",
        "/sys/devices/system/cpu/cpu3/topology/thread_siblings_list": "3,11",
        "/sys/devices/system/cpu/cpu8/topology/thread_siblings_list": "0,8",
        "/sys/devices/system/cpu/cpu9/topology/thread_siblings_list": "1,9",
        "/sys/devices/system/cpu/cpu10/topology/thread_siblings_list": "2,10",
        "/sys/devices/system/cpu/cpu11/topology/thread_siblings_list": "3,11",
    }
    monkeypatch.setattr(cpu_pinning, "_INITIAL_CPUS", None)
    monkeypatch.setattr(cpu_pinning, "_read", lambda p: sysfs[p])
    monkeypatch.setattr(cpu_pinning, "allowed_cpus", lambda: {2, 3, 10})
    assert cpu_pinning.physical_cores(0) == [(2, 10), (3,)]


def _mock_subhost_pci(monkeypatch, slice_idx: int, allowed: set[int]):
    # 8-chip host: node 1 has 8 TPU PCI functions (0000:80..87); each 4-chip
    # sub-host slice sees 4 VFIO functions on node 1 (80..83 or 84..87).
    all_bdfs = [f"0000:8{i}:00.0" for i in range(8)]
    my_bdfs = all_bdfs[slice_idx * 4 : (slice_idx + 1) * 4]
    sysfs = {"/sys/devices/system/node/node1/cpulist": "60-119,180-239"}
    for bdf in all_bdfs:
        base = f"/sys/bus/pci/devices/{bdf}"
        sysfs[f"{base}/vendor"] = "0x1ae0"
        sysfs[f"{base}/device"] = "0x007e"
        sysfs[f"{base}/numa_node"] = "1"
    for c in range(60, 120):
        sib = f"{c},{c + 120}"
        sysfs[f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"] = sib
        sysfs[f"/sys/devices/system/cpu/cpu{c + 120}/topology/thread_siblings_list"] = (
            sib
        )

    monkeypatch.setattr(cpu_pinning, "_INITIAL_CPUS", None)
    monkeypatch.setattr(cpu_pinning, "_read", lambda p: sysfs[p])
    monkeypatch.setattr(cpu_pinning, "allowed_cpus", lambda: set(allowed))
    monkeypatch.setattr(
        cpu_pinning, "all_chip_devices", lambda: [(1, bdf) for bdf in my_bdfs]
    )
    monkeypatch.setattr(
        cpu_pinning.glob,
        "glob",
        lambda pat: (
            [f"/sys/bus/pci/devices/{bdf}" for bdf in all_bdfs]
            if pat == "/sys/bus/pci/devices/*"
            else []
        ),
    )
    return my_bdfs


def test_subhost_shared_cpus_offsets_slots_across_co_tenants(monkeypatch):
    full_host_cpus = set(range(240))
    bdfs_a = _mock_subhost_pci(monkeypatch, slice_idx=0, allowed=full_host_cpus)
    peers_a = cpu_pinning.node_peers(1)
    slots_a = len(peers_a)
    slices_a = [
        cpu_pinning.slice_plan(
            1, peers_a.index((1, bdf)), slots_a, reserve=4, skip=set()
        )
        for bdf in bdfs_a
    ]

    bdfs_b = _mock_subhost_pci(monkeypatch, slice_idx=1, allowed=full_host_cpus)
    peers_b = cpu_pinning.node_peers(1)
    slots_b = len(peers_b)
    slices_b = [
        cpu_pinning.slice_plan(
            1, peers_b.index((1, bdf)), slots_b, reserve=4, skip=set()
        )
        for bdf in bdfs_b
    ]

    assert slots_a == 8 and slots_b == 8
    union_a = set().union(*slices_a)
    union_b = set().union(*slices_b)
    assert not (union_a & union_b)


def test_subhost_isolated_cpuset_uses_local_vfio_slots(monkeypatch):
    # Container B already has a private cpuset on node 1 (90..119, 210..239).
    private_cpus = set(range(90, 120)) | set(range(210, 240))
    bdfs_b = _mock_subhost_pci(monkeypatch, slice_idx=1, allowed=private_cpus)
    peers_b = cpu_pinning.node_peers(1)
    assert peers_b == [(1, bdf) for bdf in bdfs_b]
    slices_b = [
        cpu_pinning.slice_plan(1, slot, len(peers_b), reserve=2, skip=set())
        for slot in range(len(peers_b))
    ]
    assert all(s <= private_cpus for s in slices_b)
    assert all(len(s) == 14 for s in slices_b)


def test_empty_skip_is_the_old_plan(monkeypatch):
    _node0(monkeypatch)
    for slot in range(SLOTS):
        new = cpu_pinning.slice_plan(0, slot, SLOTS, RESERVE, skip=set())
        old = {
            c
            for core in [(c, c + 112) for c in range(slot * 13, slot * 13 + 13)]
            for c in core
        }
        assert new == old
    assert 0 in cpu_pinning.slice_plan(0, 0, SLOTS, RESERVE, skip=set())
    assert cpu_pinning.reserved_cpus(0, SLOTS, RESERVE, skip=set()) == {
        52,
        53,
        54,
        55,
        164,
        165,
        166,
        167,
    }


def test_skip_cpu0_shifts_slices_keeps_size_and_frees_the_core(monkeypatch):
    _node0(monkeypatch)
    skip = {0, 112}
    slices = [
        cpu_pinning.slice_plan(0, s, SLOTS, RESERVE, skip=skip) for s in range(SLOTS)
    ]
    assert all(len(s) == 26 for s in slices)  # 13 cores with SMT siblings, unchanged
    union = set().union(*slices)
    assert len(union) == SLOTS * 26  # disjoint
    assert not union & skip
    assert slices[0] == set(range(1, 14)) | {c + 112 for c in range(1, 14)}
    reserve = cpu_pinning.reserved_cpus(0, SLOTS, RESERVE, skip=skip)
    assert reserve == {53, 54, 55, 165, 166, 167}
    assert not reserve & skip and not reserve & union


def test_skip_reads_the_env(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", "0,112")
    assert cpu_pinning.skip_cpus() == {0, 112}
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", "")
    assert cpu_pinning.skip_cpus() == set()
    monkeypatch.delenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", raising=False)
    assert cpu_pinning.skip_cpus() == set()


def test_skip_that_leaves_too_few_cores_refuses(monkeypatch):
    _node0(monkeypatch)
    skip = set(range(0, 5))  # 5 cores gone: 51 < 4 slots x 13
    with pytest.raises(cpu_pinning.SlicePinError, match="too few physical cores"):
        cpu_pinning.slice_plan(0, 0, SLOTS, RESERVE, skip=skip)


def test_skip_range_list_parses(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", "0-23,112-135")
    assert cpu_pinning.skip_cpus() == set(range(24)) | set(range(112, 136))
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", "0-23")
    assert cpu_pinning.skip_cpus() == set(range(24))


def test_skip_without_siblings_drops_the_whole_core(monkeypatch):
    _node0(monkeypatch)
    for slot in range(SLOTS):
        assert cpu_pinning.slice_plan(
            0, slot, SLOTS, 2, skip={0}
        ) == cpu_pinning.slice_plan(0, slot, SLOTS, 2, skip={0, 112})
    assert cpu_pinning.slice_plan(0, 0, SLOTS, 2, skip={0}) == set(range(1, 14)) | set(
        range(113, 126)
    )


def test_arm_c_reserve24_skip_0_23_gives_eight_core_slices(monkeypatch):
    _node0(monkeypatch)
    want = [
        set(range(24 + 8 * s, 32 + 8 * s)) | set(range(136 + 8 * s, 144 + 8 * s))
        for s in range(SLOTS)
    ]
    for skip in (set(range(24)), set(range(24)) | set(range(112, 136))):
        assert [
            cpu_pinning.slice_plan(0, s, SLOTS, 24, skip=skip) for s in range(SLOTS)
        ] == want
        assert cpu_pinning.reserved_cpus(0, SLOTS, 24, skip=skip) == set()


def test_irq_dump_lines_round_trip(tmp_path):
    a = tmp_path / "interrupts"
    b = tmp_path / "softirqs"
    a.write_bytes(
        (
            "CPU0 CPU1\n" + "".join(f" {i}: {i * 7} {i * 11} x\n" for i in range(3000))
        ).encode()
    )
    b.write_bytes(b"NET_RX: 5 6\n")
    lines = cpu_pinning.irq_dump_lines(
        0, 3, paths=(str(a), str(b)), chunk=500, now=12.5
    )
    for p in (a, b):
        mine = [x for x in lines if f" src={p} " in x]
        n = int(mine[0].split(" part=1/")[1].split()[0])
        assert len(mine) == n
        assert all(
            x.startswith("CPU IRQ DUMP rank=0 seq=3 t=12.500 src=") for x in mine
        )
        raw = gzip.decompress(
            base64.b64decode("".join(x.split(" b64=", 1)[1] for x in mine))
        )
        assert raw == p.read_bytes()
        assert f"md5={hashlib.md5(raw).hexdigest()}" in mine[0]
        assert all(len(x.split(" b64=", 1)[1]) <= 500 for x in mine)
    assert len([x for x in lines if f" src={a} " in x]) > 1  # chunked
    missing = cpu_pinning.irq_dump_lines(0, 0, paths=(str(tmp_path / "nope"),))
    assert len(missing) == 1 and "UNREADABLE" in missing[0]


def test_engine_target_off_and_validation(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_CPU_PIN_ENGINE", raising=False)
    monkeypatch.delenv("VLLM_TPU_CPU_PIN", raising=False)
    assert cpu_pinning.engine_target() is None
    # Patches are complete no-ops when off.
    cpu_pinning.patch_engine_core_cpu_pin()
    cpu_pinning.patch_api_server_cpu_pin()

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "reserved")
    monkeypatch.setenv("VLLM_TPU_CPU_PIN", "numa")
    with pytest.raises(cpu_pinning.SlicePinError, match="VLLM_TPU_CPU_PIN=slice"):
        cpu_pinning.engine_target()

    monkeypatch.setenv("VLLM_TPU_CPU_PIN", "slice")
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "bogus")
    with pytest.raises(cpu_pinning.SlicePinError, match="expected off, reserved"):
        cpu_pinning.engine_target()


def test_engine_target_computes_reserved_cpus(monkeypatch):
    _node0(monkeypatch)
    monkeypatch.setenv("VLLM_TPU_CPU_PIN", "slice")
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_RESERVE", "4")
    monkeypatch.delenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", raising=False)
    monkeypatch.setattr(
        cpu_pinning,
        "all_chip_devices",
        lambda: [(0, f"0000:0{i}:00.0") for i in range(SLOTS)],
    )
    monkeypatch.setattr(
        cpu_pinning,
        "node_peers",
        lambda node: [(0, f"0000:0{i}:00.0") for i in range(SLOTS)]
        if node == 0
        else [],
    )
    expected = cpu_pinning.reserved_cpus(0, SLOTS, 4)
    assert expected == set(range(52, 56)) | set(range(164, 168))

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "reserved")
    assert cpu_pinning.engine_target() == expected

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "reserved:0")
    assert cpu_pinning.engine_target() == expected

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "reserved:1")
    with pytest.raises(cpu_pinning.SlicePinError, match="node 1 has no TPU devices"):
        cpu_pinning.engine_target()


def test_pin_exact_and_engine_core_patch(monkeypatch):
    masks = {101: {0, 1, 2, 3}, 102: {0, 1, 2, 3}}
    orig_listdir = os.listdir
    monkeypatch.setattr(
        cpu_pinning.os,
        "listdir",
        lambda p: ["101", "102"] if p == "/proc/self/task" else orig_listdir(p),
    )
    monkeypatch.setattr(
        cpu_pinning.os,
        "sched_getaffinity",
        lambda tid: {0, 1, 2, 3} if tid == 0 else set(masks[tid]),
    )
    monkeypatch.setattr(
        cpu_pinning.os,
        "sched_setaffinity",
        lambda tid, cpus: masks.__setitem__(tid, set(cpus)),
    )
    assert cpu_pinning.pin_exact({2, 3}) == 2
    assert masks == {101: {2, 3}, 102: {2, 3}}

    # Read-back mismatch raises SlicePinError.
    masks = {101: {0, 1, 2, 3}, 102: {0, 1, 2, 3}}
    monkeypatch.setattr(
        cpu_pinning.os,
        "sched_setaffinity",
        lambda tid, cpus: masks.__setitem__(tid, {2}),
    )
    with pytest.raises(cpu_pinning.SlicePinError, match="read back a mask"):
        cpu_pinning.pin_exact({2, 3}, passes=1)

    # EngineCore patch pins once after the real EngineCore.__init__.
    masks = {101: {0, 1, 2, 3}, 102: {0, 1, 2, 3}}
    monkeypatch.setattr(
        cpu_pinning.os,
        "sched_setaffinity",
        lambda tid, cpus: masks.__setitem__(tid, set(cpus)),
    )
    monkeypatch.setattr(cpu_pinning, "engine_target", lambda: {2, 3})
    monkeypatch.setattr(cpu_pinning, "_ENGINE_DONE", {})

    order: list[str] = []

    from vllm.v1.engine.core import EngineCore

    def _stub_init(self, x):
        order.append(f"init:{x}")

    monkeypatch.setattr(EngineCore, "__init__", _stub_init)
    monkeypatch.delattr(EngineCore, cpu_pinning._ENGINE_PATCH_FLAG, raising=False)
    try:
        cpu_pinning.patch_engine_core_cpu_pin()
        EngineCore(7)  # type: ignore[call-arg]
    finally:
        if hasattr(EngineCore, cpu_pinning._ENGINE_PATCH_FLAG):
            delattr(EngineCore, cpu_pinning._ENGINE_PATCH_FLAG)
    assert order == ["init:7"]
    assert masks == {101: {2, 3}, 102: {2, 3}}
    assert "engine_core" in cpu_pinning._ENGINE_DONE


def test_validate_config_rejects_uni_executor_and_bad_env(monkeypatch):
    def _cfg(backend="mp"):
        return SimpleNamespace(
            additional_config={},
            parallel_config=SimpleNamespace(distributed_executor_backend=backend),
        )

    monkeypatch.setattr(cpu_pinning, "_INITIAL_CPUS", None)
    monkeypatch.setattr(
        cpu_pinning, "allowed_cpus", lambda: set(range(6)) | set(range(112, 118))
    )
    monkeypatch.setenv("VLLM_TPU_CPU_PIN", "slice")
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "reserved")
    monkeypatch.delenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", raising=False)
    monkeypatch.delenv("VLLM_TPU_CPU_PIN_RESERVE", raising=False)
    cpu_pinning.validate_config(_cfg("mp"))
    with pytest.raises(cpu_pinning.SlicePinError, match="uni"):
        cpu_pinning.validate_config(_cfg("uni"))

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "off")
    monkeypatch.setenv("VLLM_TPU_CPU_PIN", "slic")
    with pytest.raises(ValueError, match="VLLM_TPU_CPU_PIN"):
        cpu_pinning.validate_config(_cfg("mp"))

    monkeypatch.setenv("VLLM_TPU_CPU_PIN", "slice")
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_RESERVE", "-1")
    with pytest.raises(ValueError, match="VLLM_TPU_CPU_PIN_RESERVE"):
        cpu_pinning.validate_config(_cfg("mp"))

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_RESERVE", "2")
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", "0-")
    with pytest.raises(ValueError, match="VLLM_TPU_CPU_PIN_SKIP_CPUS"):
        cpu_pinning.validate_config(_cfg("mp"))

    # Slice mode validates per-node physical core counts at startup.
    _node0(monkeypatch, cores=6)
    peers = [(0, f"0000:0{i}:00.0") for i in range(4)]
    monkeypatch.setattr(cpu_pinning, "all_chip_devices", lambda: peers)
    monkeypatch.setattr(cpu_pinning, "node_peers", lambda _node: peers)
    monkeypatch.delenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", raising=False)
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_RESERVE", "2")
    cpu_pinning.validate_config(_cfg("mp"))
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_RESERVE", "4")
    with pytest.raises(cpu_pinning.SlicePinError, match="too few physical cores"):
        cpu_pinning.validate_config(_cfg("mp"))


def test_validate_config_skips_disjoint_node_in_restricted_cpuset(monkeypatch):
    cfg = SimpleNamespace(
        additional_config={},
        parallel_config=SimpleNamespace(distributed_executor_backend="mp"),
    )
    sysfs = {
        "/sys/devices/system/node/node0/cpulist": "0-5,112-117",
        "/sys/devices/system/node/node1/cpulist": "56-61,168-173",
    }
    for c in range(6):
        sib = f"{c},{c + 112}"
        sysfs[f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"] = sib
        sysfs[f"/sys/devices/system/cpu/cpu{c + 112}/topology/thread_siblings_list"] = (
            sib
        )
    node0_cpus = set(range(6)) | set(range(112, 118))
    node0_peers = [(0, f"0000:0{i}:00.0") for i in range(4)]
    node1_peers = [(1, f"0000:8{i}:00.0") for i in range(4)]

    monkeypatch.setattr(cpu_pinning, "_INITIAL_CPUS", None)
    monkeypatch.setattr(cpu_pinning, "_read", lambda p: sysfs[p])
    monkeypatch.setattr(cpu_pinning, "allowed_cpus", lambda: set(node0_cpus))
    monkeypatch.setattr(
        cpu_pinning, "all_chip_devices", lambda: node0_peers + node1_peers
    )
    monkeypatch.setattr(
        cpu_pinning,
        "node_peers",
        lambda node: node0_peers if node == 0 else node1_peers,
    )
    monkeypatch.setenv("VLLM_TPU_CPU_PIN", "slice")
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_RESERVE", "2")
    monkeypatch.delenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", raising=False)

    monkeypatch.delenv("VLLM_TPU_CPU_PIN_ENGINE", raising=False)
    cpu_pinning.validate_config(cfg)

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_RESERVE", "3")
    with pytest.raises(cpu_pinning.SlicePinError, match="node 0"):
        cpu_pinning.validate_config(cfg)

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_RESERVE", "2")
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "reserved")
    cpu_pinning.validate_config(cfg)
    assert cpu_pinning.engine_target() == {4, 5, 116, 117}

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "reserved:0")
    cpu_pinning.validate_config(cfg)

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "reserved:1")
    with pytest.raises(cpu_pinning.SlicePinError, match="node 1 has 0 physical cores"):
        cpu_pinning.validate_config(cfg)


def test_apply_slice_multi_device_and_core_count_check(monkeypatch):
    _node0(monkeypatch, cores=10)
    peers = [(0, f"0000:0{i}:00.0") for i in range(4)]
    monkeypatch.setattr(cpu_pinning, "_INITIAL_CPUS", None)
    monkeypatch.setattr(cpu_pinning, "my_chip_devices", lambda: peers[:2])
    monkeypatch.setattr(cpu_pinning, "node_peers", lambda node: peers)
    monkeypatch.setattr(cpu_pinning, "allowed_cpus", lambda: set(range(200)))
    monkeypatch.setattr(
        cpu_pinning.os, "sched_getaffinity", lambda _tid: set(range(200))
    )
    pinned: list[set[int]] = []
    monkeypatch.setattr(
        cpu_pinning, "pin_all_threads", lambda cpus: (pinned.append(set(cpus)), 1)[1]
    )
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_RESERVE", "2")
    monkeypatch.delenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", raising=False)
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_MIGRATE", "0")
    monkeypatch.setenv("VLLM_TPU_CPU_PROBE_S", "0")
    monkeypatch.setenv("VLLM_TPU_CPU_IRQ_DUMP_S", "0")

    cpu_pinning.apply(rank=0, local_rank=0, mode="slice")
    # 10 cores - 2 reserve = 8 cores / 4 slots = 2 cores/slot; owns slots 0, 1.
    assert pinned == [{0, 1, 2, 3, 112, 113, 114, 115}]

    # Malformed VLLM_TPU_CPU_PIN_SKIP_CPUS raises instead of logging skipped.
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", "cpu0")
    with pytest.raises(ValueError, match="VLLM_TPU_CPU_PIN_SKIP_CPUS"):
        cpu_pinning.apply(rank=0, local_rank=0, mode="slice")

    # Too few physical cores raises SlicePinError even without SKIP_CPUS.
    monkeypatch.delenv("VLLM_TPU_CPU_PIN_SKIP_CPUS", raising=False)
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_RESERVE", "8")
    with pytest.raises(cpu_pinning.SlicePinError, match="too few physical cores"):
        cpu_pinning.apply(rank=0, local_rank=0, mode="slice")


def test_apply_core_pins_step_thread_ancestors_and_skips_short_cpuset(
    monkeypatch, capture_pin_logs
):
    _node0(monkeypatch, cores=6)
    peers = [(0, f"0000:0{i}:00.0") for i in range(4)]
    monkeypatch.setattr(cpu_pinning, "_INITIAL_CPUS", None)
    monkeypatch.setattr(cpu_pinning, "my_chip_devices", lambda: [peers[0]])
    monkeypatch.setattr(cpu_pinning, "node_peers", lambda node: peers)
    monkeypatch.setattr(cpu_pinning, "all_chip_devices", lambda: peers)
    monkeypatch.setattr(cpu_pinning, "allowed_cpus", lambda: set(range(200)))
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_MIGRATE", "0")
    monkeypatch.setenv("VLLM_TPU_CPU_PROBE_S", "0")
    monkeypatch.setenv("VLLM_TPU_CPU_IRQ_DUMP_S", "0")

    pinned_other: list[set[int]] = []
    step_masks: list[tuple[int, set[int]]] = []
    ancestor_pins: list[tuple[int, set[int]]] = []
    started_threads: list[tuple[str, tuple]] = []

    monkeypatch.setattr(
        cpu_pinning,
        "pin_all_threads",
        lambda cpus: (pinned_other.append(set(cpus)), 3)[1],
    )
    monkeypatch.setattr(
        cpu_pinning.os,
        "sched_setaffinity",
        lambda tid, cpus: step_masks.append((tid, set(cpus))),
    )
    monkeypatch.setattr(cpu_pinning, "_vllm_ancestors", lambda: [42])
    monkeypatch.setattr(
        cpu_pinning,
        "_pin_process",
        lambda pid, cpus: (ancestor_pins.append((pid, set(cpus))), 2)[1],
    )

    class _FakeThread:
        def __init__(self, target, args, name, daemon):
            started_threads.append((name, args))

        def start(self):
            pass

    monkeypatch.setattr(cpu_pinning.threading, "Thread", _FakeThread)
    monkeypatch.setattr(cpu_pinning.glob, "glob", lambda _p: [])

    cpu_pinning.apply(rank=0, local_rank=0, mode="core")
    # step_cores(0, 4) skips core 0 -> cores 1..4 -> slot 0 is (1, 113) -> cpu 1.
    assert step_masks == [(0, {1})]
    assert pinned_other == [{0, 5, 112, 117}]
    assert ancestor_pins and ancestor_pins[0][0] == 42
    assert not (ancestor_pins[0][1] & {1, 2, 3, 4, 113, 114, 115, 116})
    assert started_threads and started_threads[0][0] == "cpu-repin"

    # Fewer usable physical cores than peers warns and skips instead of IndexError.
    _node0(monkeypatch, cores=3)
    monkeypatch.setattr(cpu_pinning, "my_chip_devices", lambda: [peers[3]])
    step_masks.clear()
    cpu_pinning.apply(rank=3, local_rank=3, mode="core")
    assert step_masks == []
    assert any("CPU pin core skipped" in r.getMessage() for r in capture_pin_logs)


def test_vllm_ancestors_matches_uppercase_engine_core(monkeypatch):
    monkeypatch.setattr(cpu_pinning.os, "getppid", lambda: 200)
    cmdlines = {
        "/proc/200/cmdline": "VLLM::EngineCore\x00",
        "/proc/100/cmdline": "/usr/bin/python3\x00-m\x00vllm\x00",
    }
    parents = {200: 100, 100: 1}
    monkeypatch.setattr(cpu_pinning, "_read", lambda p: cmdlines[p])
    monkeypatch.setattr(cpu_pinning, "_parent_pid", lambda pid: parents[pid])
    assert cpu_pinning._vllm_ancestors() == [200, 100]


def test_repin_new_threads_moves_self_off_step_core(monkeypatch):
    calls: list[tuple[int, set[int]]] = []
    monkeypatch.setattr(
        cpu_pinning.os,
        "sched_setaffinity",
        lambda tid, cpus: calls.append((tid, set(cpus))),
    )
    monkeypatch.setattr(cpu_pinning.os, "listdir", lambda _p: ["10"])

    def _stop(_period):
        raise StopIteration

    monkeypatch.setattr(cpu_pinning.time, "sleep", _stop)
    with pytest.raises(StopIteration):
        cpu_pinning._repin_new_threads(main_tid=1, others={4, 5}, period=1.0)
    assert calls == [(0, {4, 5})]


def test_host_chip_devices_excludes_sriov_pf_and_mgmt_vfs(monkeypatch, tmp_path):
    pci = tmp_path / "pci"
    pf = pci / "0000:01:00.0"
    vf0 = pci / "0000:01:00.1"
    vf1 = pci / "0000:01:00.2"
    vf2 = pci / "0000:01:00.3"
    for d in (pf, vf0, vf1, vf2):
        d.mkdir(parents=True)
        (d / "vendor").write_text("0x1ae0\n")
        (d / "device").write_text("0x0076\n")
        (d / "numa_node").write_text("0\n")
    (pf / "virtfn0").symlink_to(vf0)
    (pf / "virtfn1").symlink_to(vf1)
    (pf / "virtfn2").symlink_to(vf2)
    for vf in (vf0, vf1, vf2):
        (vf / "physfn").symlink_to(pf)

    orig_read = cpu_pinning._read

    def _read(path: str) -> str:
        if path.startswith("/sys/bus/pci/devices/"):
            rel = path[len("/sys/bus/pci/devices/") :]
            return orig_read(str(pci / rel))
        return orig_read(path)

    monkeypatch.setattr(cpu_pinning, "_read", _read)
    monkeypatch.setattr(
        cpu_pinning.glob,
        "glob",
        lambda pat: [str(p) for p in sorted(pci.iterdir())]
        if pat == "/sys/bus/pci/devices/*"
        else [],
    )
    got = cpu_pinning.host_chip_devices(visible=[(0, "0000:01:00.1")])
    assert got == [(0, "0000:01:00.1"), (0, "0000:01:00.2")]


def test_group_devices_excludes_sriov_pf_and_mgmt_vfs(monkeypatch, tmp_path):
    iommu = tmp_path / "iommu_groups"
    pf = iommu / "20" / "devices" / "0000:01:00.0"
    vf0 = iommu / "21" / "devices" / "0000:01:00.1"
    vf1 = iommu / "22" / "devices" / "0000:01:00.2"
    vf2 = iommu / "23" / "devices" / "0000:01:00.3"
    for d in (pf, vf0, vf1, vf2):
        d.mkdir(parents=True)
        (d / "vendor").write_text("0x1ae0\n")
        (d / "device").write_text("0x0076\n")
        (d / "numa_node").write_text("0\n")
    (pf / "virtfn0").symlink_to(vf0)
    (pf / "virtfn1").symlink_to(vf1)
    (pf / "virtfn2").symlink_to(vf2)
    for vf in (vf0, vf1, vf2):
        (vf / "physfn").symlink_to(pf)

    vfio = tmp_path / "vfio"
    vfio.mkdir()
    for group in ("20", "21", "22", "23"):
        (vfio / group).write_text("")

    orig_glob = cpu_pinning.glob.glob

    def fake_glob(pattern: str):
        if pattern.startswith("/sys/kernel/iommu_groups/"):
            rel = pattern.removeprefix("/sys/kernel/iommu_groups/")
            return orig_glob(str(iommu / rel))
        if pattern == "/dev/vfio/[0-9]*":
            return orig_glob(str(vfio / "[0-9]*"))
        return orig_glob(pattern)

    monkeypatch.setattr(cpu_pinning.glob, "glob", fake_glob)

    assert cpu_pinning.all_chip_devices() == [
        (0, "0000:01:00.1"),
        (0, "0000:01:00.2"),
    ]


def test_migrate_to_node_branches(monkeypatch):
    import platform

    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert cpu_pinning.migrate_to_node(0) == "skipped (not x86_64)"

    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        cpu_pinning.glob,
        "glob",
        lambda _p: ["/sys/devices/system/node/node0"],
    )
    assert cpu_pinning.migrate_to_node(0) == "skipped (one node)"


def test_patch_api_server_cpu_pin_lifespan(monkeypatch):
    import asyncio
    import contextlib
    from types import ModuleType

    pinned: list[tuple[str, set[int]]] = []
    monkeypatch.setenv("VLLM_TPU_CPU_PIN", "slice")
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "reserved")
    monkeypatch.setattr(cpu_pinning, "engine_target", lambda: {2, 3})
    monkeypatch.setattr(cpu_pinning.os, "sched_getaffinity", lambda _tid: {0, 1, 2, 3})
    monkeypatch.setattr(
        cpu_pinning,
        "pin_engine_process",
        lambda role, cpus: pinned.append((role, set(cpus))),
    )

    # Without any API-server launcher module loaded, return False before
    # touching engine_target() or os.sched_getaffinity(0) (e.g. worker_init).
    for mod_name in (
        "vllm.entrypoints.launchers.api_server.entry",
        "vllm.entrypoints.launchers.app",
        "vllm.entrypoints.openai.api_server",
    ):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(
        cpu_pinning,
        "engine_target",
        lambda: (_ for _ in ()).throw(AssertionError("should not be called")),
    )
    assert cpu_pinning.patch_api_server_cpu_pin() is False

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "off")
    assert cpu_pinning.patch_api_server_cpu_pin() is None

    monkeypatch.setenv("VLLM_TPU_CPU_PIN_ENGINE", "reserved")
    monkeypatch.setattr(cpu_pinning, "engine_target", lambda: {2, 3})

    entered: list[str] = []

    @contextlib.asynccontextmanager
    async def _inner_lifespan(_app):
        entered.append("inner")
        yield {"ok": True}

    def _fake_build_app(*_a, **_kw):
        return SimpleNamespace(router=SimpleNamespace(lifespan_context=_inner_lifespan))

    fake_mod = ModuleType("vllm.entrypoints.openai.api_server")
    fake_mod.build_app = _fake_build_app  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.openai.api_server", fake_mod)
    for other in (
        "vllm.entrypoints.launchers.api_server.entry",
        "vllm.entrypoints.launchers.app",
    ):
        monkeypatch.delitem(sys.modules, other, raising=False)

    assert cpu_pinning.patch_api_server_cpu_pin() is None
    app = fake_mod.build_app()

    async def _run():
        async with app.router.lifespan_context(app) as state:
            assert state == {"ok": True}

    asyncio.run(_run())
    assert pinned == [("api_server", {2, 3})]
    assert entered == ["inner"]
