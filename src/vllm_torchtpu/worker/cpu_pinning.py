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
"""Pin a TPU worker's threads to the host CPUs of its chip's NUMA node.

Off by default: `--additional-config '{"tpu_cpu_pinning": true}'` (`KEY`)
turns it on. A model directory turns it on by default for its architectures
with `vllm_config.additional_config.setdefault(KEY, True)` in its
`verify_and_update_config` hook, so a user can still set it to false.

Why a per-model default although the reason is the host: the only A/B so
far is one model on tpu7x 2x2x1 (32 clients: +0.2% output throughput, -2.3%
TPOT). TODO(DRZDONG): default the key to true for every architecture once
A/Bs on the other served models show no regression.

A tpu7x 2x2x1 host has two NUMA nodes; two chips (four TensorCore PCI
functions) hang off each. Without pinning, the kernel runs a worker's host
threads anywhere, so a worker can drive its chip from the far socket. After
warmup, each thread of the worker is limited to the CPUs of its chip's node
that the thread may already use (`os.sched_getaffinity` of that thread), so
a `taskset`/`numactl` or cgroup CPU set chosen by the user, or a narrower
mask that a library gave one of its threads, is never widened.

The chip's node comes from the worker's open /dev/vfio/<group> file, so the
binding follows whatever device libtpu opened.

Why not upstream's ``--numa-bind``: it binds the worker subprocess to a node
(CPUs and memory) when the process starts, before libtpu has opened the chip,
and for the whole lifetime, including warmup. Pinning here runs after warmup,
so the warmup's many parallel compiles keep every CPU of the host, and it
leaves memory placement alone. When ``--numa-bind`` is set, the worker skips
this pinning so the two never fight; setting the key to false also turns it
off.
"""

import glob
import os
import threading
import time
from typing import TYPE_CHECKING, Any, cast

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def _read(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


# PCI vendor ID of Google TPU chips.
_TPU_PCI_VENDOR = "0x1ae0"


def _group_devices(group: str) -> list[tuple[int, str]]:
    """(NUMA node, PCI address) of the TPU devices in an IOMMU group.

    Other vfio passthrough devices (another vendor) are left out, so they
    cannot decide this worker's node.
    """
    out = []
    for dev in sorted(glob.glob(f"/sys/kernel/iommu_groups/{group}/devices/*")):
        try:
            if _read(f"{dev}/vendor") != _TPU_PCI_VENDOR:
                continue
            out.append((int(_read(f"{dev}/numa_node")), os.path.basename(dev)))
        except (OSError, ValueError):
            continue
    return out


def my_chip_devices() -> list[tuple[int, str]]:
    """(node, PCI address) behind this process's open /dev/vfio/<group> files."""
    devices = set()
    for fd in glob.glob("/proc/self/fd/*"):
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        group = os.path.basename(target)
        if target.startswith("/dev/vfio/") and group.isdigit():
            devices.update(_group_devices(group))
    return sorted(devices)


def _cpulist(text: str) -> list[int]:
    cpus: list[int] = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            cpus.extend(range(int(lo), int(hi) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def all_chip_devices() -> list[tuple[int, str]]:
    """(node, PCI address) of every TPU vfio group on the host."""
    devices = set()
    for path in glob.glob("/dev/vfio/[0-9]*"):
        devices.update(_group_devices(os.path.basename(path)))
    return sorted(devices)


def physical_cores(node: int) -> list[tuple[int, ...]]:
    """The node's physical cores, each as its sorted SMT sibling tuple."""
    cores = []
    for cpu in _cpulist(_read(f"/sys/devices/system/node/node{node}/cpulist")):
        sib = tuple(
            _cpulist(
                _read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            )
        )
        if sib not in cores:
            cores.append(sib)
    return sorted(cores)


def plan(
    mode: str,
    node: int,
    slot: int,
    slots: int,
    reserve: int,
) -> set[int]:
    """CPUs for the ``slot``-th of ``slots`` workers on ``node``."""
    cores = physical_cores(node)
    if mode == "numa":
        return {cpu for core in cores for cpu in core}
    usable = cores[: max(slots, len(cores) - reserve)]
    per = max(1, len(usable) // slots)
    mine = usable[slot * per : (slot + 1) * per]
    return {cpu for core in mine for cpu in core}


def _probe(interval: float, rank: int) -> None:
    last: dict[int, tuple[int, int]] = {}
    while True:
        time.sleep(interval)
        busy = []
        migrated = 0
        for task in os.listdir("/proc/self/task"):
            try:
                stat = _read(f"/proc/self/task/{task}/stat").rsplit(")", 1)[1].split()
                status = _read(f"/proc/self/task/{task}/status")
            except OSError:
                continue
            cpu, ticks = int(stat[36]), int(stat[11]) + int(stat[12])
            nvcsw = int(status.rsplit("nonvoluntary_ctxt_switches:", 1)[1].split()[0])
            prev = last.get(int(task))
            last[int(task)] = (cpu, ticks)
            if prev is not None:
                migrated += prev[0] != cpu
                if ticks - prev[1] > 0:
                    busy.append((ticks - prev[1], int(task), cpu, nvcsw))
        busy.sort(reverse=True)
        logger.info(
            "CPUPROBE rank=%d threads=%d migrated=%d top(ticks,tid,cpu,nvcsw)=%s",
            rank,
            len(last),
            migrated,
            busy[:6],
        )


def node_cpus(node: int) -> set[int]:
    """Every CPU (SMT siblings included) of NUMA node ``node``."""
    # Imported here so that a model directory can import this module while
    # frameworks are blocked (an import-free register()).
    from vllm.utils.cpu_resource_utils import parse_id_list

    return set(parse_id_list(_read(f"/sys/devices/system/node/node{node}/cpulist")))


def pin_all_threads(cpus: set[int]) -> int:
    """Limit every existing thread to ``cpus``; new ones inherit the mask.

    Each thread keeps only the CPUs of ``cpus`` that its own mask already
    allows, so a thread that a library bound to fewer CPUs is never widened.
    A thread whose mask does not overlap ``cpus`` is left as it is.
    """
    pinned = 0
    failed = 0
    first_err: OSError | None = None
    for task in os.listdir("/proc/self/task"):
        tid = int(task)
        try:
            mask = cpus & os.sched_getaffinity(tid)
            if not mask:
                continue
            os.sched_setaffinity(tid, mask)
            pinned += 1
        except ProcessLookupError:
            continue
        except OSError as err:
            failed += 1
            if first_err is None:
                first_err = err
    if failed:
        logger.warning(
            "CPU pin failed on %d thread(s) for cpus %s: %s",
            failed,
            sorted(cpus),
            first_err,
        )
    return pinned


# `--additional-config` key: pin each worker near its chip after warmup.
# Pinning does not change any compiled graph, so the key is left out of the
# compile cache key (`HASH_IGNORED_ADDITIONAL_CONFIG_KEYS`).
KEY = "tpu_cpu_pinning"


def enabled(vllm_config: "VllmConfig") -> bool:
    """The `KEY` setting (default False); a non-bool value raises."""
    additional_config = cast("dict[str, Any]", vllm_config.additional_config)
    value = additional_config.get(KEY, False)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{KEY!r}] must be a bool, got {value!r}")
    return value


def apply(rank: int, local_rank: int, mode: str | None = None) -> None:
    """Pin this worker's threads to its chip's node (or a core slice on it);
    warns and skips when it cannot."""
    from vllm_torchtpu import envs

    if envs.VLLM_TPU_CPU_PROBE_S > 0:
        threading.Thread(
            target=_probe,
            args=(envs.VLLM_TPU_CPU_PROBE_S, rank),
            name="cpu-probe",
            daemon=True,
        ).start()
    if mode is None:
        env_mode = envs.VLLM_TPU_CPU_PIN
        mode = env_mode if env_mode != "off" else "numa"
    if mode == "off":
        return
    if mode not in ("numa", "slice"):
        raise ValueError(f"VLLM_TPU_CPU_PIN={mode!r}: expected off, numa or slice")
    mine = my_chip_devices()
    nodes = {node for node, _ in mine}
    if not mine:
        reason = "no TPU vfio device is open in this process"
    elif len(nodes) != 1:
        reason = "its TPU devices are on several NUMA nodes"
    elif min(nodes) < 0:
        reason = "its TPU devices report no NUMA node (-1)"
    else:
        reason = None
    if reason is not None:
        logger.warning(
            "CPU pin skipped: rank %d: %s (chip devices %s)", rank, reason, mine
        )
        return
    node = nodes.pop()
    slot = 0
    slots = 1
    try:
        if mode == "slice":
            # Slot = this worker's device(s) among the node's TPU devices, so
            # workers sharing a node split its cores whatever their local ranks.
            # When a worker owns multiple devices on the node, union their slices.
            peers = [d for d in all_chip_devices() if d[0] == node]
            slots = max(1, len(peers))
            owned_slots = [peers.index(d) for d in mine if d in peers]
            if not owned_slots:
                owned_slots = [local_rank % slots]
            slot = owned_slots[0]
            on_node = set().union(
                *(
                    plan(mode, node, s, slots, envs.VLLM_TPU_CPU_PIN_RESERVE)
                    for s in owned_slots
                )
            )
        else:
            on_node = node_cpus(node)
    except (OSError, ValueError) as err:
        logger.warning(
            "CPU pin skipped: rank %d: cannot read node %d CPUs: %s", rank, node, err
        )
        return
    # Never widen the CPU set the process was started with (taskset, numactl,
    # a cgroup cpuset): pin only within it. pin_all_threads also keeps each
    # thread within its own mask.
    allowed = os.sched_getaffinity(0)
    cpus = on_node & allowed
    if not cpus:
        logger.warning(
            "CPU pin skipped: rank %d: node %d CPUs are outside the allowed set %s",
            rank,
            node,
            sorted(allowed),
        )
        return
    n = pin_all_threads(cpus)
    if mode == "slice":
        logger.info(
            "CPU pin: rank %d local_rank %d node %d mode %s "
            "slot %d/%d cpus %s (%d threads)",
            rank,
            local_rank,
            node,
            mode,
            slot,
            slots,
            sorted(cpus),
            n,
        )
    else:
        logger.info(
            "CPU pin: rank %d local_rank %d node %d cpus %s (%d threads)",
            rank,
            local_rank,
            node,
            sorted(cpus),
            n,
        )
