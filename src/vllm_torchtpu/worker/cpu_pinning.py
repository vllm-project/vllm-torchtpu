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
            whose SMT sibling no worker thread is pinned to; the worker's
            other threads use the node's CPUs outside every worker's step
            core.

The chip's node comes from the worker's open /dev/vfio/<group> files. A pin
never widens the CPU set the process was started with (taskset, numactl, a
cgroup cpuset); when no placement fits, the worker logs a warning and stays
unpinned. Pinning runs after warmup, so the warmup's parallel compiles keep
every CPU (upstream's --numa-bind binds the worker process at start, before
the chip is open, and takes precedence when set).
"""

import glob
import os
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


def all_step_cpus(per_node: dict[int, list[tuple[int, str]]]) -> set[int]:
    """Every CPU, SMT siblings included, of every node's step cores."""
    return {
        cpu
        for node, devices in per_node.items()
        for core in step_cores(physical_cores(node), len(devices))
        for cpu in core
    }


def _thread_ids(pid: int | str) -> list[int]:
    return [int(task) for task in os.listdir(f"/proc/{pid}/task")]


def _pin_threads(pid: int | str, cpus: set[int]) -> int:
    """Limit every thread of process ``pid`` to the CPUs of ``cpus`` its own
    mask allows; returns how many threads were pinned."""
    pinned = 0
    for tid in _thread_ids(pid):
        try:
            mask = cpus & os.sched_getaffinity(tid)
            if mask:
                os.sched_setaffinity(tid, mask)
                pinned += 1
        except ProcessLookupError:  # the thread exited
            continue
    return pinned


def _repin_new_threads(
    step_tid: int, step_cpu: int, others: set[int], period_s: float
) -> None:
    """Threads the step thread starts after pinning inherit its single CPU;
    move them to ``others``. A thread shares the step CPU until the next poll,
    and one that ends before it is never moved."""
    seen = set(_thread_ids("self"))
    while True:
        time.sleep(period_s)
        now = set(_thread_ids("self"))
        for tid in now - seen - {step_tid}:
            try:
                if os.sched_getaffinity(tid) == {step_cpu}:
                    os.sched_setaffinity(tid, others)
            except OSError:  # the thread exited
                continue
        seen = now


def _start_repin_watcher(step_tid: int, step_cpu: int, others: set[int]) -> None:
    threading.Thread(
        target=_repin_new_threads,
        args=(step_tid, step_cpu, others, 1.0),
        name="cpu-pin-repin",
        daemon=True,
    ).start()


def _plan(mode: str) -> tuple[int, set[int], int | None, set[int]]:
    """(node, node CPUs, step CPU or None, other CPUs) for the calling worker;
    raises ValueError (or OSError from sysfs) when no placement fits."""
    mine = my_chip_devices()
    if len(mine) != 1 or mine[0][0] < 0:
        raise ValueError(f"holds TPU devices {mine}, not one with a NUMA node")
    node = mine[0][0]
    cores = physical_cores(node)
    allowed = os.sched_getaffinity(0)
    node_cpus = {cpu for core in cores for cpu in core} & allowed
    if not node_cpus:
        raise ValueError(f"node {node} CPUs are outside the allowed set")
    if mode == "numa":
        return node, node_cpus, None, node_cpus
    per_node = _workers_per_node()
    slot = per_node.get(node, []).index(mine[0])
    step_cpu = step_cores(cores, len(per_node[node]))[slot][0]
    others = node_cpus - all_step_cpus(per_node)
    if step_cpu not in allowed or not others:
        raise ValueError(
            f"step cpu {step_cpu} or node {node}'s other cpus are outside the "
            f"allowed set"
        )
    return node, node_cpus, step_cpu, others


def apply(mode: str, rank: int) -> None:
    """Pin the calling worker (its step thread calls this) per ``mode``; warn
    and leave the threads as they are when no placement fits."""
    if mode == "off":
        return
    assert mode in ("numa", "core"), mode
    try:
        node, node_cpus, step_cpu, others = _plan(mode)
        n = _pin_threads("self", others)
        if step_cpu is not None:
            step_tid = threading.get_native_id()
            # Started before the step thread narrows, so it runs on `others`.
            _start_repin_watcher(step_tid, step_cpu, others)
            os.sched_setaffinity(0, {step_cpu})
    except (OSError, ValueError) as err:
        logger.warning("VLLM_TPU_CPU_PIN=%s skipped: rank %d %s", mode, rank, err)
        return
    if step_cpu is None:
        logger.info(
            "CPU pin: rank %d mode numa node %d: %d threads -> cpus %s",
            rank,
            node,
            n,
            sorted(node_cpus),
        )
        return
    logger.info(
        "CPU pin: rank %d mode core node %d: step thread %d -> cpu %d; "
        "%d other threads -> %d cpus",
        rank,
        node,
        step_tid,
        step_cpu,
        n,
        len(others),
    )
