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
"""Whole CPU cores for each TPU worker on a host (VLLM_TPU_WORKER_CPU_CORES).

On a host that also runs the API servers and engine cores, a TPU worker's
serving thread shares cores, their SMT siblings and caches with them and
migrates across the host. With N > 0, every vLLM process on the host derives
the same split from sysfs: on each NUMA node, N whole cores (both SMT
threads) per TPU device attached to that node, taken from the top of the
node's core list, belong to the TPU workers; everything else is left to the
other vLLM processes (not processes started outside vLLM, such as a Ray
head or raylet). A worker takes the next free block on the node of the TPU
device it opened; any other vLLM process restricts itself to the rest.

Inside a block the worker's threads float. A thread that shares the serving
thread's core (its SMT sibling) slows it down, and a KV-transfer receive
thread copying bytes off the network does so for as long as the bytes flow.
With VLLM_TPU_WORKER_SERVING_CORE the serving thread takes one whole core of
the block for itself (`isolate_serving_thread`) and every other thread runs
on the rest.
"""

from __future__ import annotations

import contextlib
import fcntl
import glob
import os
import threading

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_SLOT_PREFIX = "/dev/shm/vllm_tpu_worker_cpu_slot_"


def _read(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


def _cpu_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if part:
            lo, _, hi = part.partition("-")
            out += range(int(lo), int(hi or lo) + 1)
    return out


def _device_node(group: str) -> int:
    """NUMA node of the PCI device behind /dev/vfio/<group>; -1 if unknown."""
    nodes = {
        int(_read(p))
        for p in glob.glob(f"/sys/kernel/iommu_groups/{group}/devices/*/numa_node")
    }
    return nodes.pop() if len(nodes) == 1 else -1


def _tpu_groups() -> list[str]:
    return sorted((os.path.basename(p) for p in glob.glob("/dev/vfio/[0-9]*")), key=int)


def _host_cpus() -> set[int]:
    """The CPUs this container may use, whatever this process's own mask."""
    for path in (
        "/sys/fs/cgroup/cpuset.cpus.effective",  # cgroup v2
        "/sys/fs/cgroup/cpuset/cpuset.effective_cpus",  # cgroup v1
        "/sys/fs/cgroup/cpuset/cpuset.cpus",
        "/sys/devices/system/cpu/online",
    ):
        if os.path.exists(path) and _read(path):
            return set(_cpu_list(_read(path)))
    raise ValueError("VLLM_TPU_WORKER_CPU_CORES: cannot read the host's CPU list")


def worker_blocks(cores_per_device: int) -> dict[int, list[list[int]]]:
    """The TPU workers' CPU blocks of this host, per NUMA node (-1: node not
    known), each block a list of logical CPUs (whole cores)."""
    groups = _tpu_groups()
    if not groups:
        raise ValueError(
            "VLLM_TPU_WORKER_CPU_CORES is set but this host shows no TPU "
            "devices under /dev/vfio"
        )
    allowed = _host_cpus()
    node_cpus = {
        int(os.path.basename(d)[4:]): set(_cpu_list(_read(f"{d}/cpulist")))
        for d in glob.glob("/sys/devices/system/node/node[0-9]*")
    }
    devices_on: dict[int, int] = {}
    for g in groups:
        node = _device_node(g)
        node = node if node in node_cpus else -1
        devices_on[node] = devices_on.get(node, 0) + 1
    if -1 in devices_on:  # place every device on one pool of the host's cores
        devices_on = {-1: len(groups)}
        node_cpus = {-1: set(allowed)}
    blocks: dict[int, list[list[int]]] = {}
    for node, count in devices_on.items():
        cores: dict[int, list[int]] = {}
        for cpu in sorted(node_cpus[node] & allowed):
            siblings = _cpu_list(
                _read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            )
            if set(siblings) <= allowed:
                cores.setdefault(min(siblings), siblings)
        top = sorted(cores, reverse=True)[: count * cores_per_device]
        if len(top) < count * cores_per_device:
            raise ValueError(
                f"VLLM_TPU_WORKER_CPU_CORES={cores_per_device}: NUMA node {node} "
                f"has {len(cores)} whole cores for {count} TPU devices"
            )
        top.sort()  # one block of neighbouring cores (shared caches) per device
        n = cores_per_device
        blocks[node] = [
            sorted(c for core in top[i * n : (i + 1) * n] for c in cores[core])
            for i in range(count)
        ]
    return blocks


def _set_all_threads(cpus: set[int] | list[int]) -> None:
    # sched_setaffinity(0) sets the calling thread only.
    for tid in os.listdir("/proc/self/task"):
        with contextlib.suppress(ProcessLookupError):  # exited after the listing
            os.sched_setaffinity(int(tid), cpus)


def restrict_host_process(cores_per_device: int) -> None:
    """Keep this (non-worker) process, its threads and the threads and
    processes it starts later off the TPU workers' cores."""
    reserved = {
        c for node in worker_blocks(cores_per_device).values() for b in node for c in b
    }
    rest = os.sched_getaffinity(0) - reserved
    if not rest:
        raise ValueError(
            f"VLLM_TPU_WORKER_CPU_CORES={cores_per_device} leaves pid {os.getpid()} "
            "no CPU outside the TPU workers' cores"
        )
    _set_all_threads(rest)
    logger.info(
        "VLLM_TPU_WORKER_CPU_CORES=%d: pid %d keeps %d CPUs off the TPU workers' %d",
        cores_per_device,
        os.getpid(),
        len(rest),
        len(reserved),
    )


_held_slot = None  # this worker's slot lock, held for the life of the process


def pin_worker(cores_per_device: int) -> list[int]:
    """Pin every thread of this TPU worker to a free CPU block on the NUMA
    node of the TPU device it opened (one device per worker). Call after the
    device is open."""
    global _held_slot
    links = (
        _safe_readlink(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd")
    )
    opened = {
        os.path.basename(link) for link in links if link.startswith("/dev/vfio/")
    } - {"vfio"}
    blocks = worker_blocks(cores_per_device)
    nodes = {_device_node(g) for g in opened} & set(blocks)
    if len(nodes) > 1:
        raise ValueError(
            "VLLM_TPU_WORKER_CPU_CORES assumes one TPU device per worker; pid "
            f"{os.getpid()} opened /dev/vfio groups {sorted(opened)} on nodes "
            f"{sorted(nodes)}"
        )
    # Without a visible device fd (the runtime closed it, or opened an iommufd
    # cdev), any free block on any node will do.
    candidates = [nodes.pop()] if nodes else list(blocks)
    # A slot is one lock file: the kernel frees it when its worker exits.
    for node, slot in ((n, i) for n in candidates for i in range(len(blocks[n]))):
        f = open(f"{_SLOT_PREFIX}{node}_{slot}", "a")  # noqa: SIM115
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            continue
        _held_slot = f
        break
    else:
        raise ValueError(
            "VLLM_TPU_WORKER_CPU_CORES: every CPU block of NUMA node(s) "
            f"{candidates} is held by another worker (pid {os.getpid()}, devices "
            f"{sorted(opened)}): more TPU workers than TPU devices on this host"
        )
    cpus = blocks[node][slot]
    _set_all_threads(cpus)
    logger.info(
        "VLLM_TPU_WORKER_CPU_CORES=%d: TPU worker pid %d (devices %s, node %d) "
        "pinned to CPUs %s",
        cores_per_device,
        os.getpid(),
        sorted(opened),
        node,
        cpus,
    )
    return cpus


# (the serving thread's CPUs, every other thread's CPUs) once the serving
# thread is isolated
_serving_split: tuple[set[int], set[int]] | None = None


def isolate_serving_thread() -> None:
    """Give the calling thread, the TPU worker's serving thread, one whole core
    of its pinned block, and move every other thread of the process to the
    rest of the block. Call on the serving thread after the worker's helper
    threads exist (they keep the CPUs they get here, and so do the threads
    they start). A thread the serving thread starts later inherits its core:
    such a thread calls `leave_serving_core` first."""
    global _serving_split
    if _serving_split is not None:
        return
    block = sorted(os.sched_getaffinity(0))
    path = f"/sys/devices/system/cpu/cpu{block[0]}/topology/thread_siblings_list"
    core = set(_cpu_list(_read(path))) & set(block)
    rest = set(block) - core
    if not rest:
        raise ValueError(
            "VLLM_TPU_WORKER_SERVING_CORE needs a block of at least two cores; "
            f"pid {os.getpid()} is pinned to CPUs {block}"
        )
    me = threading.get_native_id()
    moved: set[int] = set()
    # A second pass catches threads started while the first one ran.
    for _ in range(3):
        tids = {int(t) for t in os.listdir("/proc/self/task")} - moved - {me}
        if not tids:
            break
        for tid in tids:
            with contextlib.suppress(ProcessLookupError):  # exited after the listing
                os.sched_setaffinity(tid, rest)
        moved |= tids
    os.sched_setaffinity(0, core)
    _serving_split = (core, rest)
    logger.info(
        "VLLM_TPU_WORKER_SERVING_CORE: serving thread %d of pid %d on CPUs %s; "
        "%d other threads on CPUs %s",
        me,
        os.getpid(),
        sorted(core),
        len(moved),
        sorted(rest),
    )


def leave_serving_core() -> None:
    """Move the calling thread off the serving thread's core, if it is
    isolated: for helper threads the serving thread starts afterwards."""
    if _serving_split is not None:
        os.sched_setaffinity(0, _serving_split[1])


def apply_host_split() -> None:
    """Platform activation: with VLLM_TPU_WORKER_CPU_CORES set, keep this
    process off the TPU workers' cores (a TPU worker re-pins itself to its own
    block once its device is open, `pin_worker`)."""
    from vllm_torchtpu import envs

    if envs.VLLM_TPU_WORKER_CPU_CORES > 0:
        restrict_host_process(envs.VLLM_TPU_WORKER_CPU_CORES)


def _safe_readlink(path: str) -> str:
    try:
        return os.readlink(path)
    except OSError:  # the fd closed between listing and reading
        return ""
