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
threads anywhere, so a worker can drive its chip from the far socket, and
the heap its serving loop reads can sit on the far node too. Before the
model loads, the loading thread is limited to its chip's node, so what it
allocates from then on is placed there; threads it starts afterwards
inherit that mask (weight loading and warmup then run on that node's
CPUs). After warmup, each thread of the worker is limited to
the CPUs of its chip's node that the thread may already use
(`os.sched_getaffinity` of that thread), so a `taskset`/`numactl` or cgroup
CPU set chosen by the user, or a narrower mask that a library gave one of
its threads, is never widened.

The chip's node comes from the worker's open /dev/vfio/<group> file, so the
binding follows whatever device libtpu opened.

Why not upstream's ``--numa-bind``: it binds the worker subprocess to a node
(CPUs and memory) when the process starts, before libtpu has opened the chip,
and for the whole lifetime, including warmup. Here the threads that exist
when the model starts loading (libtpu's, among them) keep every CPU of the
host until warmup ends, and memory follows the first touch rather than a
strict binding. When ``--numa-bind`` is set, the worker skips
this pinning so the two never fight; setting the key to false also turns it
off.
"""

import glob
import os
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


# `--additional-config` key: pin each worker near its chip (its loading thread
# at model load, every thread after warmup).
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


def _chip_node_cpus(rank: int, stage: str) -> tuple[int, set[int]] | None:
    """(node, CPUs of the allowed set on it) of this worker's chip; warns and
    returns None when it cannot tell."""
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
            "CPU pin skipped (%s): rank %d: %s (chip devices %s)",
            stage,
            rank,
            reason,
            mine,
        )
        return None
    node = nodes.pop()
    try:
        on_node = node_cpus(node)
    except (OSError, ValueError) as err:
        logger.warning(
            "CPU pin skipped (%s): rank %d: cannot read node %d CPUs: %s",
            stage,
            rank,
            node,
            err,
        )
        return None
    # Never widen the CPU set the process was started with (taskset, numactl,
    # a cgroup cpuset): pin only within it. pin_all_threads also keeps each
    # thread within its own mask.
    allowed = os.sched_getaffinity(0)
    cpus = on_node & allowed
    if not cpus:
        logger.warning(
            "CPU pin skipped (%s): rank %d: node %d CPUs are outside the "
            "allowed set %s",
            stage,
            rank,
            node,
            sorted(allowed),
        )
        return None
    return node, cpus


def pin_this_thread(rank: int, local_rank: int) -> None:
    """Pin the calling thread to its chip's node before the model loads.

    The objects the serving loop reads are then allocated on that node. The
    threads this one starts afterwards (weight-loading pools, lazily created
    torch pools, compile pools started during warmup) inherit the one-node
    mask, which can lengthen loading and warmup on a host with no CPU quota.
    `apply` pins every thread after warmup."""
    found = _chip_node_cpus(rank, "model load")
    if found is None:
        return
    node, cpus = found
    try:
        # pid 0: the calling thread only.
        os.sched_setaffinity(0, cpus)
    except OSError as err:
        logger.warning("CPU pin skipped (model load): rank %d: %s", rank, err)
        return
    logger.info(
        "CPU pin (loading thread): rank %d local_rank %d node %d",
        rank,
        local_rank,
        node,
    )


def apply(rank: int, local_rank: int) -> None:
    """Pin this worker's threads to its chip's node; warns and skips when it cannot."""
    found = _chip_node_cpus(rank, "after warmup")
    if found is None:
        return
    node, cpus = found
    n = pin_all_threads(cpus)
    logger.info(
        "CPU pin: rank %d local_rank %d node %d cpus %s (%d threads)",
        rank,
        local_rank,
        node,
        sorted(cpus),
        n,
    )
