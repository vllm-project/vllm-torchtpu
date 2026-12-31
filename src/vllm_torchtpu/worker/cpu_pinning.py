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
"""Pin a TPU worker's host threads near its chip after warmup (VLLM_TPU_CPU_PIN).

A tpu7x 2x2x1 host has two NUMA nodes with two chips (four TensorCore PCI
functions) on each. Unpinned, the kernel runs a worker's threads on any CPU:
on the far socket, or on the SMT sibling of another busy thread. At small
decode batches every step is a collective over all workers, so the step waits
for the slowest worker's host loop, and which worker is slow changes as the
kernel moves threads around.

  ``numa``  every thread of the worker may use the CPUs of its chip's node.
  ``core``  the worker's step thread (the thread that ran warmup and runs
            every step) runs alone on one physical core of its chip's node,
            whose SMT sibling nothing is pinned to; the worker's other
            threads, and the engine core and API server processes, use the
            node's remaining CPUs (all other CPUs, for those two processes).

The chip's node comes from the worker's open /dev/vfio/<group> files. A pin
never widens the CPU set the process was started with (taskset, numactl, a
cgroup cpuset). Pinning runs after warmup, so the warmup's parallel compiles
keep every CPU.
"""

import glob
import os
import re
import threading
import time

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# PCI vendor ID of Google TPU chips.
_TPU_PCI_VENDOR = "0x1ae0"


def _read(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


def parse_cpulist(text: str) -> list[int]:
    """CPUs of a sysfs list such as ``0-3,8,10-11``."""
    cpus: list[int] = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            cpus.extend(range(int(lo), int(hi) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def parse_exclude_cpulist(text: str) -> set[int]:
    """Parse a user-supplied CPU exclusion list such as ``0-15,112-127`` or
    ``0-15;112-127``.

    Raises ``ValueError`` on negative, reversed, or non-integer entries.
    """
    stripped = text.strip()
    if not stripped:
        return set()
    excluded: set[int] = set()
    for raw_part in re.split(r"[,;]", stripped):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"Empty entry in CPU exclusion list: {text!r}")
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2 or not bounds[0].strip() or not bounds[1].strip():
                raise ValueError(f"Invalid CPU range {part!r} in {text!r}")
            lo, hi = int(bounds[0]), int(bounds[1])
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid CPU range {part!r} in {text!r}")
            excluded.update(range(lo, hi + 1))
        else:
            cpu = int(part)
            if cpu < 0:
                raise ValueError(f"Negative CPU id {cpu} in {text!r}")
            excluded.add(cpu)
    return excluded


def _usable_cores(
    cores: list[tuple[int, ...]],
    slots: int,
    excluded: set[int],
) -> list[tuple[int, ...]]:
    """Drop physical cores overlapping ``excluded`` if enough remain for ``slots``."""
    if not excluded:
        return cores
    kept = [core for core in cores if not any(cpu in excluded for cpu in core)]
    if len(kept) >= slots:
        return kept
    logger.warning(
        "CPU pin: exclude_cpus leaves %d physical cores for %d step slots; "
        "keeping unfiltered cores",
        len(kept),
        slots,
    )
    return cores


def _group_devices(group: str) -> list[tuple[int, str]]:
    """(NUMA node, PCI address) of the TPU devices in an IOMMU group."""
    out = []
    for dev in sorted(glob.glob(f"/sys/kernel/iommu_groups/{group}/devices/*")):
        if _read(f"{dev}/vendor") == _TPU_PCI_VENDOR:
            out.append((int(_read(f"{dev}/numa_node")), os.path.basename(dev)))
    return out


def my_chip_devices() -> list[tuple[int, str]]:
    """(node, PCI address) behind this process's open /dev/vfio/<group> files."""
    devices = set()
    for fd in glob.glob("/proc/self/fd/*"):
        try:
            target = os.readlink(fd)
        except FileNotFoundError:  # an fd closed while we list them
            continue
        group = os.path.basename(target)
        if target.startswith("/dev/vfio/") and group.isdigit():
            devices.update(_group_devices(group))
    return sorted(devices)


def all_chip_devices() -> list[tuple[int, str]]:
    """(node, PCI address) of every TPU vfio group on the host."""
    devices = set()
    for path in glob.glob("/dev/vfio/[0-9]*"):
        devices.update(_group_devices(os.path.basename(path)))
    return sorted(devices)


def physical_cores(node: int) -> list[tuple[int, ...]]:
    """The node's physical cores in CPU order, each as its SMT sibling tuple."""
    cores: list[tuple[int, ...]] = []
    for cpu in parse_cpulist(_read(f"/sys/devices/system/node/node{node}/cpulist")):
        siblings = tuple(
            parse_cpulist(
                _read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            )
        )
        if siblings not in cores:
            cores.append(siblings)
    return cores


def step_cores(cores: list[tuple[int, ...]], slots: int) -> list[tuple[int, ...]]:
    """The cores of a node's ``slots`` step threads: its cores 1..slots, or
    0..slots-1 when the node has no spare core (core 0 takes most of the
    kernel's housekeeping)."""
    first = 1 if len(cores) > slots + 1 else 0
    if len(cores) - first < slots:
        raise ValueError(f"{len(cores)} physical cores for {slots} step threads")
    return cores[first : first + slots]


def _workers_per_node() -> dict[int, list[tuple[int, str]]]:
    per_node: dict[int, list[tuple[int, str]]] = {}
    for node, address in all_chip_devices():
        per_node.setdefault(node, []).append((node, address))
    return per_node


def all_step_cpus(
    per_node: dict[int, list[tuple[int, str]]],
    excluded: set[int] | None = None,
) -> set[int]:
    """Every CPU, SMT siblings included, of every node's step cores."""
    excl = excluded or set()
    return {
        cpu
        for node, devices in per_node.items()
        for core in step_cores(
            _usable_cores(physical_cores(node), len(devices), excl), len(devices)
        )
        for cpu in core
    }


def _thread_ids(pid: int | str) -> list[int]:
    return [int(task) for task in os.listdir(f"/proc/{pid}/task")]


def _pin_threads(pid: int | str, cpus: set[int]) -> int:
    """Limit every thread of process ``pid`` to the CPUs of ``cpus`` its own
    mask allows; returns how many threads were pinned."""
    try:
        tids = _thread_ids(pid)
    except (FileNotFoundError, ProcessLookupError):
        if pid == "self":
            raise
        return 0
    pinned = 0
    for tid in tids:
        try:
            mask = cpus & os.sched_getaffinity(tid)
            if mask:
                os.sched_setaffinity(tid, mask)
                pinned += 1
        except ProcessLookupError:  # the thread exited
            continue
    return pinned


def _engine_processes() -> list[int]:
    """The engine core and the API server: this worker's parent and
    grandparent, while they are Python processes."""
    out = []
    pid = os.getppid()
    for _ in range(2):
        if pid <= 1:
            break
        try:
            # vLLM retitles EngineCore, which overwrites cmdline but not exe.
            name = os.path.basename(os.readlink(f"/proc/{pid}/exe"))
        except OSError:
            try:
                name = _read(f"/proc/{pid}/cmdline")
            except OSError:
                break
        if "python" not in name.lower():
            break
        try:
            parent = int(_read(f"/proc/{pid}/stat").rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
        out.append(pid)
        pid = parent
    return out


def _repin_new_threads(step_tid: int, others: set[int], period_s: float) -> None:
    """Threads the step thread starts after pinning inherit its single CPU;
    move them to ``others``."""
    seen = set(_thread_ids("self"))
    while True:
        time.sleep(period_s)
        now = set(_thread_ids("self"))
        for tid in now - seen - {step_tid}:
            try:
                if os.sched_getaffinity(tid) != others:
                    os.sched_setaffinity(tid, others)
            except ProcessLookupError:
                continue
        seen = now


def _start_repin_watcher(step_tid: int, others: set[int]) -> None:
    threading.Thread(
        target=_repin_new_threads,
        args=(step_tid, others, 10.0),
        name="cpu-pin-repin",
        daemon=True,
    ).start()


def apply(mode: str, rank: int, exclude_cpus: str = "") -> None:
    """Pin the calling worker (its step thread calls this) per ``mode``."""
    if mode == "off":
        return
    excluded = parse_exclude_cpulist(exclude_cpus)
    mine = my_chip_devices()
    nodes = {node for node, _ in mine}
    if len(mine) != 1 or nodes == {-1}:
        raise RuntimeError(
            f"VLLM_TPU_CPU_PIN={mode}: rank {rank} must hold one TPU device "
            f"with a NUMA node, holds {mine}"
        )
    node = mine[0][0]
    cores = physical_cores(node)
    node_cpus = {cpu for core in cores for cpu in core} & os.sched_getaffinity(0)
    if mode == "numa":
        target_cpus = node_cpus - excluded if excluded else node_cpus
        if excluded and not target_cpus:
            logger.warning(
                "CPU pin: rank %d node %d exclude_cpus=%r leaves no allowed "
                "CPUs; keeping full node cpuset",
                rank,
                node,
                exclude_cpus,
            )
            target_cpus = node_cpus
        n = _pin_threads("self", target_cpus)
        engine = []
        if excluded and rank == 0:
            engine_cpus = set(range(os.cpu_count() or 1)) - excluded
            engine = [
                (pid, _pin_threads(pid, engine_cpus)) for pid in _engine_processes()
            ]
        if engine:
            logger.info(
                "CPU pin: rank %d mode numa node %d: %d threads -> cpus %s; "
                "engine processes (pid, threads) %s",
                rank,
                node,
                n,
                sorted(target_cpus),
                engine,
            )
        else:
            logger.info(
                "CPU pin: rank %d mode numa node %d: %d threads -> cpus %s",
                rank,
                node,
                n,
                sorted(target_cpus),
            )
        return
    assert mode == "core", mode
    per_node = _workers_per_node()
    slot = per_node[node].index(mine[0])
    usable = _usable_cores(cores, len(per_node[node]), excluded)
    step_cpu = step_cores(usable, len(per_node[node]))[slot][0]
    reserved = all_step_cpus(per_node, excluded)
    base_others = node_cpus - reserved
    others = (base_others - excluded) if excluded else base_others
    if excluded and not others:
        logger.warning(
            "CPU pin: rank %d mode core node %d exclude_cpus=%r leaves no "
            "other CPUs; keeping unfiltered node remainder",
            rank,
            node,
            exclude_cpus,
        )
        others = base_others
    n = _pin_threads("self", others)
    step_tid = threading.get_native_id()
    os.sched_setaffinity(0, {step_cpu})
    _start_repin_watcher(step_tid, others)
    engine = []
    if slot == 0 and node == min(per_node):
        base_rest = set(range(os.cpu_count() or 1)) - reserved
        rest = (base_rest - excluded) if excluded else base_rest
        engine = [(pid, _pin_threads(pid, rest)) for pid in _engine_processes()]
    logger.info(
        "CPU pin: rank %d mode core node %d slot %d: step thread %d -> cpu %d; "
        "%d other threads -> %d cpus; engine processes (pid, threads) %s",
        rank,
        node,
        slot,
        step_tid,
        step_cpu,
        n,
        len(others),
        engine,
    )
