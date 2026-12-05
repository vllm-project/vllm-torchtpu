# SPDX-License-Identifier: Apache-2.0
import base64
import gzip
import hashlib
import os

import pytest

from vllm_torchtpu.worker import cpu_pinning

CORES = 56  # one node: CPUs 0-55 with SMT siblings 112-167
SLOTS, RESERVE = 4, 4


def test_cpulist_parses_ranges_and_singles():
    assert cpu_pinning._cpulist("0-2,5,112-113") == [0, 1, 2, 5, 112, 113]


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


def test_numa_mode_gives_the_whole_node(monkeypatch):
    _node0(monkeypatch)
    assert len(cpu_pinning.plan("numa", 0, 1, 4, reserve=2)) == 112


def test_slices_are_disjoint_whole_cores_and_keep_the_reserve(monkeypatch):
    _node0(monkeypatch)
    slices = [cpu_pinning.plan("slice", 0, slot, 4, reserve=2) for slot in range(4)]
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
        cpu_pinning.plan("slice", 1, peers_a.index((1, bdf)), slots_a, reserve=4)
        for bdf in bdfs_a
    ]

    bdfs_b = _mock_subhost_pci(monkeypatch, slice_idx=1, allowed=full_host_cpus)
    peers_b = cpu_pinning.node_peers(1)
    slots_b = len(peers_b)
    slices_b = [
        cpu_pinning.plan("slice", 1, peers_b.index((1, bdf)), slots_b, reserve=4)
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
        cpu_pinning.plan("slice", 1, slot, len(peers_b), reserve=2)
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
    with pytest.raises(cpu_pinning.SlicePinError, match="R3"):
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

    # EngineCore patch pins once after __init__.
    masks = {101: {0, 1, 2, 3}, 102: {0, 1, 2, 3}}
    monkeypatch.setattr(
        cpu_pinning.os,
        "sched_setaffinity",
        lambda tid, cpus: masks.__setitem__(tid, set(cpus)),
    )
    monkeypatch.setattr(cpu_pinning, "engine_target", lambda: {2, 3})
    monkeypatch.setattr(cpu_pinning, "_ENGINE_DONE", {})

    order: list[str] = []

    class _FakeEngineCore:
        def __init__(self, x):
            order.append(f"init:{x}")

    import vllm.v1.engine.core as engine_core_mod

    monkeypatch.setattr(engine_core_mod, "EngineCore", _FakeEngineCore)
    cpu_pinning.patch_engine_core_cpu_pin()
    _FakeEngineCore(7)
    assert order == ["init:7"]
    assert masks == {101: {2, 3}, 102: {2, 3}}
    assert "engine_core" in cpu_pinning._ENGINE_DONE
