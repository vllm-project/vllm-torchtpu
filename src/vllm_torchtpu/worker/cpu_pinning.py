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

Within the node a worker's threads float, so another busy thread can share
the serving thread's physical core (its SMT sibling) for seconds at a time.
With `SERVING_CORE_KEY` on as well, the last whole cores of the CPU set are
set aside, one per TPU worker of the host: each worker's serving thread (the
one that runs warmup and every step) takes the core of its index among the
host's workers and every other thread of the worker runs on the rest. The key
does nothing unless pinning is on.
"""

import glob
import os
import threading
import time
from typing import TYPE_CHECKING

from vllm_torchtpu.additional_config_flags import additional_config_bool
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


def core_of(cpu: int) -> frozenset[int]:
    """The CPUs of ``cpu``'s physical core: ``cpu`` and its SMT siblings."""
    from vllm.utils.cpu_resource_utils import parse_id_list

    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    return frozenset(parse_id_list(_read(path)))


def serving_cores(cpus: set[int], count: int) -> list[frozenset[int]]:
    """The last ``count`` whole cores of ``cpus``, in order (empty when ``cpus``
    has too few cores to leave any for the other threads).

    Every worker sets aside one core per TPU worker of the host, also those
    whose chip is on the other node: a worker cannot see where the others
    are, and a core per worker is a small share of a node."""
    whole = sorted({core for core in map(core_of, cpus) if core <= cpus}, key=min)
    if len(whole) <= count:
        return []
    return whole[-count:]


def _num_threads() -> int:
    # Field 20 of /proc/self/stat; the command name (field 2) may hold spaces.
    with open("/proc/self/stat") as f:
        return int(f.read().rsplit(")", 1)[1].split()[17])


def _move_off_core(
    tids: set[int], core: set[int], fallback: set[int] | None
) -> tuple[list[int], int]:
    """Move each thread of ``tids`` that may run on ``core`` to the rest of its
    mask, or to ``fallback`` when its mask is all on ``core`` (left as it is
    when ``fallback`` is None). Returns the moved thread ids and the number of
    threads the kernel refused to move."""
    moved, failed = [], 0
    for tid in tids:
        try:
            mask = os.sched_getaffinity(tid)
            target = (mask - core) or fallback
            if mask & core and target:
                os.sched_setaffinity(tid, target)
                moved.append(tid)
        except ProcessLookupError:  # exited after the listing
            continue
        except OSError:
            failed += 1
    return moved, failed


def _thread_name(tid: int) -> str:
    try:
        return _read(f"/proc/self/task/{tid}/comm")
    except OSError:
        return "?"


def _guard_serving_core(
    known: set[int], core: set[int], rest: set[int], interval_s: float
) -> None:
    """Keep threads started after isolation off the serving cores (``core``,
    every worker's): a thread inherits its creator's mask, so one the serving
    thread starts lands on its core. Wakes every ``interval_s`` and reads the
    thread count; lists the threads only when it changed. ``known``: the
    threads at isolation."""
    os.sched_setaffinity(0, rest)
    count = len(known)
    reports = 0
    while True:
        time.sleep(interval_s)
        if _num_threads() == count:
            continue
        tids = {int(t) for t in os.listdir("/proc/self/task")}
        # A thread inherits its creator's mask: the serving thread's children
        # get its core, and move to the rest of the node.
        moved, failed = _move_off_core(tids - known, core, rest)
        known, count = tids, len(tids)
        if (moved or failed) and reports < 5:
            reports += 1
            logger.info(
                "Serving core: moved %d new thread(s) off cpus %s: %s "
                "(%d could not be moved)",
                len(moved),
                sorted(core),
                sorted({_thread_name(t) for t in moved}),
                failed,
            )


def isolate_serving_thread(cpus: set[int], index: int, count: int) -> set[int]:
    """Give the calling thread core ``index`` of the ``count`` serving cores of
    ``cpus`` and move every other thread of the process, within its own mask,
    to the CPUs of ``cpus`` outside all serving cores; a daemon thread keeps
    threads started later off the core (`_guard_serving_core`). Returns the
    calling thread's CPUs, or an empty set when it was left as it was (too few
    cores, or the topology cannot be read)."""
    try:
        reserved = serving_cores(cpus, count)
    except (OSError, ValueError) as err:
        logger.warning("Serving core skipped: cannot read the CPU topology: %s", err)
        return set()
    if not reserved:
        logger.warning(
            "Serving core skipped: cpus %s have no more than %d whole cores",
            sorted(cpus),
            count,
        )
        return set()
    if not 0 <= index < count:
        logger.warning("Serving core skipped: worker %d of %d", index, count)
        return set()
    mine = set(reserved[index])
    every_core = set().union(*reserved)
    rest = cpus - every_core
    try:
        os.sched_setaffinity(0, mine)
    except OSError as err:
        logger.warning(
            "Serving core skipped: cannot pin to cpus %s: %s", sorted(mine), err
        )
        return set()
    known = {int(t) for t in os.listdir("/proc/self/task")}
    # A thread that a library confined to serving cores keeps its mask.
    _, failed = _move_off_core(known - {threading.get_native_id()}, every_core, None)
    if failed:
        logger.warning(
            "Serving core: could not move %d thread(s) off cpus %s",
            failed,
            sorted(every_core),
        )
    threading.Thread(
        target=_guard_serving_core,
        args=(known, every_core, rest, SERVING_CORE_GUARD_INTERVAL_S),
        name="serving-core-guard",
        daemon=True,
    ).start()
    return mine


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


# `--additional-config` keys: pin each worker near its chip after warmup, and
# (with it) give each worker's serving thread a core of its own. Pinning does
# not change any compiled graph, so both keys are left out of the compile
# cache key (`HASH_IGNORED_ADDITIONAL_CONFIG_KEYS`).
KEY = "tpu_cpu_pinning"
SERVING_CORE_KEY = "tpu_serving_core"
# How often the serving-core guard checks for new threads.
SERVING_CORE_GUARD_INTERVAL_S = 0.5


def enabled(vllm_config: "VllmConfig") -> bool:
    """The `KEY` setting (default False); a non-bool value raises."""
    return additional_config_bool(vllm_config, KEY)


def serving_core_enabled(vllm_config: "VllmConfig") -> bool:
    """The `SERVING_CORE_KEY` setting (default False; only read with `KEY` on);
    a non-bool value raises."""
    return additional_config_bool(vllm_config, SERVING_CORE_KEY)


def apply(
    rank: int, local_rank: int, serving_core: tuple[int, int] | None = None
) -> None:
    """Pin this worker's threads to its chip's node; warns and skips when it
    cannot. With ``serving_core`` = (this worker's index among the host's TPU
    workers, their count), also isolate the calling (serving) thread on a
    core of its own (`isolate_serving_thread`)."""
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
    try:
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
    logger.info(
        "CPU pin: rank %d local_rank %d node %d cpus %s (%d threads)",
        rank,
        local_rank,
        node,
        sorted(cpus),
        n,
    )
    if serving_core is None:
        return
    mine = isolate_serving_thread(cpus, *serving_core)
    if mine:
        logger.info("CPU pin: rank %d serving thread on cpus %s", rank, sorted(mine))
