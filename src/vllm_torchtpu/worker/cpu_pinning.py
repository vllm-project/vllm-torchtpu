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

Off by default: ``VLLM_TPU_CPU_PIN`` (``numa``, ``slice``, ``core``) or
``--additional-config '{"tpu_cpu_pinning": true}'`` (``KEY``) turns it on.
A model directory turns it on by default for its architectures with
``vllm_config.additional_config.setdefault(KEY, True)`` in its
``verify_and_update_config`` hook, so a user can still set it to false.

Why a per-model default although the reason is the host: the only A/B so
far is one model on tpu7x 2x2x1 (32 clients: +0.2% output throughput, -2.3%
TPOT). TODO: default the key to true for every architecture once
A/Bs on the other served models show no regression.

Modes:
  ``numa``   pin all threads of the worker to its chip's NUMA node CPUs.
  ``slice``  each worker gets its own physical cores (with their SMT siblings)
             on its chip's node; the node's last ``VLLM_TPU_CPU_PIN_RESERVE``
             cores stay free for the engine core, API server and the kernel.
             ``VLLM_TPU_CPU_PIN_SKIP_CPUS`` drops physical cores holding any
             listed CPU after cores-per-slot is fixed, shifting slices past
             those cores while keeping slice sizes unchanged.
  ``core``   the step thread (the thread that runs warmup and every step)
             alone on one physical core of its node: it runs on the core's
             first CPU and nothing is pinned to the SMT sibling. Every other
             thread of the worker may use the node's remaining CPUs; the
             local-rank-0 worker also keeps the engine core and API server
             processes off all workers' step cores. A watcher re-pins threads
             the step thread spawns later (they inherit its single CPU).

``physical_cores`` intersects the node's ``cpulist`` with the process's initial
CPU affinity mask (``os.sched_getaffinity(0)``) so container cpuset limits are
honored. On multi-tenant sub-host TPU slices whose containers share host NUMA
node CPUs without cpuset partitioning, ``node_peers`` indexes slots across all
host TPU PCI functions on that NUMA node so co-located slices select disjoint
CPU slices and step cores.

``VLLM_TPU_CPU_PIN_MIGRATE=1`` also moves the worker's private pages to its
node (``migrate_pages``) and prefers the node for the step thread's new
allocations. ``VLLM_TPU_CPU_IRQ_DUMP_S=N`` logs ``/proc/interrupts`` and
``/proc/softirqs`` (read-only, gzip+base64) on rank 0 every N seconds.
``VLLM_TPU_CPU_PROBE_S=N`` logs each worker's thread CPU placement every N s.

The chip's node comes from the worker's open ``/dev/vfio/<group>`` file, so the
binding follows whatever device libtpu opened.

VLLM_TPU_AFFINITY_* (placement hook, all unset by default; see affinity_config):
explicit CPU lists for each worker's main thread and helpers, its step thread,
raiden's socket threads, the EngineCore and the API server. MAIN takes effect
when the worker process is created and again at the end of warmup, in place of
the VLLM_TPU_CPU_PIN plan.
"""

import collections
import glob
import os
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

_INITIAL_CPUS: set[int] | None = None

# PCI vendor ID of Google TPU chips.
_TPU_PCI_VENDOR = "0x1ae0"


def _read(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


def _cpulist(text: str) -> list[int]:
    cpus: list[int] = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            cpus.extend(range(int(lo), int(hi) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def allowed_cpus() -> set[int] | None:
    """Initial CPU affinity mask of this process before worker pinning."""
    if _INITIAL_CPUS is not None:
        return _INITIAL_CPUS
    try:
        return os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return None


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


def all_chip_devices() -> list[tuple[int, str]]:
    """(node, PCI address) of every TPU vfio group visible to this container."""
    devices = set()
    for path in glob.glob("/dev/vfio/[0-9]*"):
        devices.update(_group_devices(os.path.basename(path)))
    return sorted(devices)


def host_chip_devices(
    visible: list[tuple[int, str]] | None = None,
) -> list[tuple[int, str]]:
    """(node, PCI address) of every host PCI function matching visible TPUs."""
    base = all_chip_devices() if visible is None else visible
    ids: set[tuple[str, str]] = set()
    for _, bdf in base:
        try:
            ids.add(
                (
                    _read(f"/sys/bus/pci/devices/{bdf}/vendor"),
                    _read(f"/sys/bus/pci/devices/{bdf}/device"),
                )
            )
        except OSError:
            continue
    if not ids:
        return base
    devices = set(base)
    for dev in glob.glob("/sys/bus/pci/devices/*"):
        try:
            key = (_read(f"{dev}/vendor"), _read(f"{dev}/device"))
            if key in ids:
                devices.add((int(_read(f"{dev}/numa_node")), os.path.basename(dev)))
        except (OSError, ValueError):
            continue
    return sorted(devices)


def node_peers(node: int) -> list[tuple[int, str]]:
    """Peer TPU devices sharing ``node``'s usable CPU pool with this worker."""
    visible = all_chip_devices()
    vfio_peers = [d for d in visible if d[0] == node]
    try:
        raw_node_cpus = set(
            _cpulist(_read(f"/sys/devices/system/node/node{node}/cpulist"))
        )
    except (OSError, ValueError):
        return vfio_peers
    allowed = allowed_cpus()
    if allowed is not None and raw_node_cpus and not (raw_node_cpus <= allowed):
        return vfio_peers
    host_peers = [d for d in host_chip_devices(visible) if d[0] == node]
    return host_peers if len(host_peers) > len(vfio_peers) else vfio_peers


def physical_cores(node: int) -> list[tuple[int, ...]]:
    """The node's usable physical cores, each as its sorted SMT sibling tuple."""
    cpus_on_node = _cpulist(_read(f"/sys/devices/system/node/node{node}/cpulist"))
    allowed = allowed_cpus()
    if allowed is not None:
        cpus_on_node = [cpu for cpu in cpus_on_node if cpu in allowed]
    cores: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for cpu in cpus_on_node:
        sib = tuple(
            c
            for c in _cpulist(
                _read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            )
            if allowed is None or c in allowed
        )
        if sib and sib not in seen:
            seen.add(sib)
            cores.append(sib)
    return sorted(cores)


def node_cpus(node: int) -> set[int]:
    """Every CPU (SMT siblings included) of NUMA node ``node``."""
    # Imported here so that a model directory can import this module while
    # frameworks are blocked (an import-free register()).
    from vllm.utils.cpu_resource_utils import parse_id_list

    return set(parse_id_list(_read(f"/sys/devices/system/node/node{node}/cpulist")))


class SlicePinError(RuntimeError):
    """VLLM_TPU_CPU_PIN=slice refused to pin."""


def skip_cpus() -> set[int]:
    """CPUs named by VLLM_TPU_CPU_PIN_SKIP_CPUS (empty when unset)."""
    from vllm_torchtpu import envs

    text = envs.VLLM_TPU_CPU_PIN_SKIP_CPUS.strip()
    return set(_cpulist(text)) if text else set()


def slice_cores(
    node: int, slots: int, reserve: int, skip: set[int] | None = None
) -> tuple[list[tuple[int, ...]], int]:
    """The node's physical cores and the cores per slot, checking R3 and R4.

    A physical core holding any CPU in ``skip`` (default:
    ``VLLM_TPU_CPU_PIN_SKIP_CPUS``) is removed AFTER the cores per slot are
    fixed, so every slot keeps its size; the node's slices shift past the
    skipped core and the remainder (the engine reserve) shrinks by it. No slice
    or reserve holds a skipped core. Empty ``skip`` (the default) changes
    nothing.
    """
    cores = physical_cores(node)
    inside = node_cpus(node)
    for core in cores:
        if not set(core) <= inside:  # R4
            raise SlicePinError(
                f"R4: node {node} core {core} has SMT siblings outside the "
                "node's cpulist"
            )
    if slots < 1 or len(cores) - reserve < slots:  # R3
        raise SlicePinError(
            f"R3: node {node} has {len(cores)} physical cores for {slots} "
            f"slots + VLLM_TPU_CPU_PIN_RESERVE={reserve}"
        )
    per = (len(cores) - reserve) // slots
    if per < 1:  # R3
        raise SlicePinError(f"R3: node {node} gives {per} cores per slot")
    skip = skip_cpus() if skip is None else skip
    if skip:
        cores = [core for core in cores if not set(core) & skip]
        if len(cores) < slots * per:  # R3 after the skip
            raise SlicePinError(
                f"R3: node {node} keeps {len(cores)} physical cores after "
                f"VLLM_TPU_CPU_PIN_SKIP_CPUS for {slots} slots of {per}"
            )
    return cores, per


def slice_plan(
    node: int, slot: int, slots: int, reserve: int, skip: set[int] | None = None
) -> set[int]:
    """The ``slot``-th worker's CPUs under the checks; equal to plan("slice", ...)
    when no CPU is skipped."""
    cores, per = slice_cores(node, slots, reserve, skip)
    mine = cores[slot * per : (slot + 1) * per]
    return {cpu for core in mine for cpu in core}


def reserved_cpus(
    node: int, slots: int, reserve: int, skip: set[int] | None = None
) -> set[int]:
    """The node's CPUs that no worker slice takes (the reserve and the remainder),
    minus any skipped core."""
    cores, per = slice_cores(node, slots, reserve, skip)
    return {cpu for core in cores[slots * per :] for cpu in core}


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


def step_cores(node: int, slots: int) -> list[tuple[int, ...]]:
    """The physical cores reserved for the step threads of a node's workers:
    cores 1..slots (core 0 takes most device interrupts and housekeeping)."""
    cores = physical_cores(node)
    first = 1 if len(cores) > slots + 1 else 0
    return cores[first : first + slots]


def _all_step_cpus() -> set[int]:
    """Every CPU (with SMT siblings) of every active node's step cores."""
    nodes = sorted({node for node, _ in all_chip_devices() if node >= 0})
    return {
        cpu
        for node in nodes
        for core in step_cores(node, max(1, len(node_peers(node))))
        for cpu in core
    }


def _pin_process(pid: int, cpus: set[int]) -> int:
    """Set the affinity of every thread of another process (same user)."""
    pinned = 0
    try:
        tasks = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return 0
    for task in tasks:
        try:
            os.sched_setaffinity(int(task), cpus)
            pinned += 1
        except OSError:
            continue
    return pinned


def _parent_pid(pid: int) -> int:
    try:
        return int(_read(f"/proc/{pid}/stat").rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return 0


def _vllm_ancestors() -> list[int]:
    """The engine core and API server: this worker's parent and grandparent,
    while they look like vLLM / Python processes."""
    out = []
    pid = os.getppid()
    for _ in range(2):
        if pid <= 1:
            break
        try:
            cmd = _read(f"/proc/{pid}/cmdline").replace("\x00", " ")
        except OSError:
            break
        if "python" not in cmd and "vllm" not in cmd:
            break
        out.append(pid)
        pid = _parent_pid(pid)
    return out


def _repin_new_threads(main_tid: int, others: set[int], period: float) -> None:
    """Threads the step thread starts after pinning inherit its single CPU;
    move them to ``others``. Only unseen thread ids are touched."""
    seen = set(os.listdir("/proc/self/task"))
    while True:
        time.sleep(period)
        try:
            now = set(os.listdir("/proc/self/task"))
        except OSError:
            continue
        for task in now - seen:
            tid = int(task)
            if tid == main_tid:
                continue
            try:
                if os.sched_getaffinity(tid) != others:
                    os.sched_setaffinity(tid, others)
            except OSError:
                continue
        seen = now


_MPOL_PREFERRED = 1
_SYS_SET_MEMPOLICY = 238  # x86_64
_SYS_MIGRATE_PAGES = 256  # x86_64


def migrate_to_node(node: int) -> str:
    """Move this process's private pages to ``node`` and prefer ``node`` for
    the calling thread's new allocations. Returns a short status string."""
    import ctypes
    import platform

    if platform.machine() != "x86_64":
        return "skipped (not x86_64)"
    nodes = sorted(
        int(os.path.basename(p)[4:])
        for p in glob.glob("/sys/devices/system/node/node[0-9]*")
    )
    others = [n for n in nodes if n != node]
    if not others:
        return "skipped (one node)"
    maxnode = max(nodes) + 2
    words = (maxnode + 63) // 64
    mask_t = ctypes.c_ulong * words

    def mask(ns):
        m = mask_t()
        for n in ns:
            m[n // 64] |= 1 << (n % 64)
        return m

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    t = time.monotonic()
    left = libc.syscall(
        ctypes.c_long(_SYS_MIGRATE_PAGES),
        ctypes.c_long(0),
        ctypes.c_ulong(maxnode),
        mask(others),
        mask([node]),
    )
    err = ctypes.get_errno() if left < 0 else 0
    pref = libc.syscall(
        ctypes.c_long(_SYS_SET_MEMPOLICY),
        ctypes.c_int(_MPOL_PREFERRED),
        mask([node]),
        ctypes.c_ulong(maxnode),
    )
    return (
        f"migrate_pages={left} errno={err} set_mempolicy={pref} "
        f"took {time.monotonic() - t:.1f}s"
    )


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


# Read-only, log-only IRQ/softirq snapshot (VLLM_TPU_CPU_IRQ_DUMP_S).
IRQ_DUMP_FILES = ("/proc/interrupts", "/proc/softirqs")
IRQ_DUMP_CHUNK = 4000


def irq_dump_lines(
    rank: int,
    seq: int,
    paths: tuple[str, ...] = IRQ_DUMP_FILES,
    chunk: int = IRQ_DUMP_CHUNK,
    now: float | None = None,
) -> list[str]:
    """'CPU IRQ DUMP' log lines for one snapshot of each file: the raw bytes,
    gzip-compressed (mtime 0) and base64-encoded, split into parts of at most
    ``chunk`` characters, each part tagged with seq / time / source / part i/n /
    raw byte count / raw md5. Reads the files only; an unreadable file gives one
    UNREADABLE line."""
    import base64
    import gzip
    import hashlib

    t = time.time() if now is None else now
    out = []
    for path in paths:
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except OSError as exc:
            out.append(
                f"CPU IRQ DUMP rank={rank} seq={seq} t={t:.3f} src={path} "
                f"UNREADABLE {exc}"
            )
            continue
        b64 = base64.b64encode(gzip.compress(raw, 6, mtime=0)).decode()
        parts = [b64[i : i + chunk] for i in range(0, len(b64), chunk)] or [""]
        md5 = hashlib.md5(raw).hexdigest()
        for i, part in enumerate(parts):
            out.append(
                f"CPU IRQ DUMP rank={rank} seq={seq} t={t:.3f} src={path} "
                f"part={i + 1}/{len(parts)} bytes={len(raw)} md5={md5} b64={part}"
            )
    return out


def _irq_dump(interval: float, rank: int) -> None:
    seq = 0
    while True:
        for line in irq_dump_lines(rank, seq):
            logger.info("%s", line)
        seq += 1
        time.sleep(interval)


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


def _apply_core(rank: int, local_rank: int, node: int, slot: int, slots: int) -> None:
    mine = step_cores(node, slots)[slot]
    reserved = _all_step_cpus()
    usable_node_cpus = {cpu for core in physical_cores(node) for cpu in core}
    others = usable_node_cpus - reserved
    n = pin_all_threads(others)
    main_tid = threading.get_native_id()
    try:
        os.sched_setaffinity(0, {mine[0]})
    except OSError as e:
        logger.warning("CPU pin core: rank %d cannot use cpu %d (%s)", rank, mine[0], e)
        return
    threading.Thread(
        target=_repin_new_threads,
        args=(main_tid, others, 10.0),
        name="cpu-repin",
        daemon=True,
    ).start()
    ancestors = []
    if local_rank == 0:
        allowed = allowed_cpus()
        everything = (
            set(allowed) if allowed is not None else set(range(os.cpu_count() or 1))
        )
        try:
            host_all = {
                cpu
                for p in glob.glob("/sys/devices/system/node/node[0-9]*")
                for cpu in _cpulist(_read(f"{p}/cpulist"))
            }
            if host_all:
                everything = host_all if allowed is None else (host_all & allowed)
        except OSError:
            pass
        rest = everything - reserved
        for pid in _vllm_ancestors():
            ancestors.append((pid, _pin_process(pid, rest)))
    logger.info(
        "CPU pin: rank %d local_rank %d node %d mode core slot %d/%d step thread "
        "%d -> cpu %d (core %s); %d other threads -> %d cpus; ancestors %s",
        rank,
        local_rank,
        node,
        slot,
        slots,
        main_tid,
        mine[0],
        mine,
        n,
        len(others),
        ancestors,
    )


def apply(rank: int, local_rank: int, mode: str | None = None) -> None:
    """Pin this worker's threads to its chip's node (or a core slice/step core);
    warns and skips when it cannot."""
    from vllm_torchtpu import envs

    global _INITIAL_CPUS
    if envs.VLLM_TPU_CPU_PROBE_S > 0:
        threading.Thread(
            target=_probe,
            args=(envs.VLLM_TPU_CPU_PROBE_S, rank),
            name="cpu-probe",
            daemon=True,
        ).start()
    if envs.VLLM_TPU_CPU_IRQ_DUMP_S > 0 and rank == 0:
        threading.Thread(
            target=_irq_dump,
            args=(envs.VLLM_TPU_CPU_IRQ_DUMP_S, rank),
            name="cpu-irq-dump",
            daemon=True,
        ).start()
    if mode is None:
        env_mode = envs.VLLM_TPU_CPU_PIN
        mode = env_mode if env_mode != "off" else "numa"
    aff = affinity_config()
    if aff is not None and aff.main is not None:
        _pin_main(rank, local_rank, aff, mode)
    else:
        _apply_mode(rank, local_rank, mode)
    if aff is not None:
        start_placement(rank, local_rank, aff)


def _apply_mode(rank: int, local_rank: int, mode: str) -> None:
    """Pins this worker by the VLLM_TPU_CPU_PIN mode."""
    from vllm_torchtpu import envs

    global _INITIAL_CPUS
    if mode == "off":
        return
    if mode not in ("numa", "slice", "core"):
        raise ValueError(
            f"VLLM_TPU_CPU_PIN={mode!r}: expected off, numa, slice or core"
        )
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
    if _INITIAL_CPUS is None:
        _INITIAL_CPUS = allowed_cpus()
    node = nodes.pop()
    slot = 0
    slots = 1
    if mode == "core":
        peers = node_peers(node)
        slots = max(1, len(peers))
        slot = peers.index(mine[0]) if mine[0] in peers else local_rank % slots
        _apply_core(rank, local_rank, node, slot, slots)
    else:
        skipped: set[int] = set()
        try:
            if mode == "slice":
                # Slot = this worker's device(s) among the node's peer TPU devices,
                # so workers sharing a node split its usable cores whatever their
                # local ranks. When a worker owns multiple devices on the node,
                # union their slices.
                peers = node_peers(node)
                slots = max(1, len(peers))
                owned_slots = [peers.index(d) for d in mine if d in peers]
                if not owned_slots:
                    owned_slots = [local_rank % slots]
                slot = owned_slots[0]
                skipped = skip_cpus()
                if skipped:
                    on_node = set().union(
                        *(
                            slice_plan(
                                node,
                                s,
                                slots,
                                envs.VLLM_TPU_CPU_PIN_RESERVE,
                                skip=skipped,
                            )
                            for s in owned_slots
                        )
                    )
                else:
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
                "CPU pin skipped: rank %d: cannot read node %d CPUs: %s",
                rank,
                node,
                err,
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
        if skipped:
            logger.info(
                "CPU pin skip: rank %d node %d VLLM_TPU_CPU_PIN_SKIP_CPUS=%s; "
                "plan holds none of them: %s",
                rank,
                node,
                sorted(skipped),
                not (cpus & skipped),
            )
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
    if envs.VLLM_TPU_CPU_PIN_MIGRATE:
        logger.info(
            "CPU pin: rank %d pages -> node %d: %s",
            rank,
            node,
            migrate_to_node(node),
        )


def pin_exact(cpus: set[int], passes: int = 3) -> int:
    """Pin every thread of this process to ``cpus`` and verify the read-back.

    Threads created while walking are caught on the next pass. Any refused
    ``sched_setaffinity`` or read-back mismatch after the final pass raises
    ``SlicePinError``.
    """
    want = set(cpus)
    bad: list[tuple[int, list[int]]] = []
    for _ in range(passes):
        for task in os.listdir("/proc/self/task"):
            tid = int(task)
            try:
                if os.sched_getaffinity(tid) != want:
                    os.sched_setaffinity(tid, want)
            except ProcessLookupError:
                continue
            except OSError as exc:
                raise SlicePinError(f"sched_setaffinity({tid}) failed: {exc}") from exc
        bad, seen = [], 0
        for task in os.listdir("/proc/self/task"):
            try:
                got = os.sched_getaffinity(int(task))
            except ProcessLookupError:
                continue
            seen += 1
            if got != want:
                bad.append((int(task), sorted(got)[:8]))
        if not bad:
            return seen
    raise SlicePinError(
        f"{len(bad)} threads read back a mask other than the plan, e.g. {bad[:3]}"
    )


def engine_target() -> set[int] | None:
    """The reserved CPU set for ``VLLM_TPU_CPU_PIN_ENGINE``, or None when off."""
    from vllm_torchtpu import envs

    value = (envs.VLLM_TPU_CPU_PIN_ENGINE or "off").strip()
    if value in ("", "off"):
        return None
    if envs.VLLM_TPU_CPU_PIN != "slice":
        raise SlicePinError(
            f"VLLM_TPU_CPU_PIN_ENGINE={value!r} needs VLLM_TPU_CPU_PIN=slice "
            f"(got {envs.VLLM_TPU_CPU_PIN!r})"
        )
    if value == "reserved":
        want: int | None = None
    elif value.startswith("reserved:") and value[len("reserved:") :].isdigit():
        want = int(value[len("reserved:") :])
    else:
        raise SlicePinError(
            f"VLLM_TPU_CPU_PIN_ENGINE={value!r}: expected off, reserved or "
            "reserved:<node>"
        )
    nodes = sorted({node for node, _ in all_chip_devices() if node >= 0})
    if want is not None and want not in nodes:
        raise SlicePinError(
            f"VLLM_TPU_CPU_PIN_ENGINE: node {want} has no TPU devices ({nodes})"
        )
    targets = nodes if want is None else [want]
    if not targets:
        raise SlicePinError("VLLM_TPU_CPU_PIN_ENGINE: no TPU devices on this host")
    reserve = envs.VLLM_TPU_CPU_PIN_RESERVE
    cpus: set[int] = set()
    for node in targets:
        slots = max(1, len(node_peers(node)))
        free = reserved_cpus(node, slots, reserve)
        if not free:
            raise SlicePinError(
                f"VLLM_TPU_CPU_PIN_ENGINE: node {node} has no reserved cores"
            )
        if not free <= node_cpus(node):
            raise SlicePinError(
                f"VLLM_TPU_CPU_PIN_ENGINE: reserved {sorted(free)} not on node {node}"
            )
        cpus |= free
    return cpus


_ENGINE_PINNED = threading.Lock()
_ENGINE_DONE: dict[str, int] = {}
_ENGINE_PATCH_FLAG = "_q38_cpu_pin_engine"
_API_PATCH_FLAG = "_q38_cpu_pin_api"


def pin_engine_process(role: str, cpus: set[int]) -> None:
    """Pin every thread of this process to ``cpus`` once per ``role``."""
    with _ENGINE_PINNED:
        if role in _ENGINE_DONE:
            return
        allowed = os.sched_getaffinity(0)
        if not cpus <= allowed:
            raise SlicePinError(
                f"{role} target {sorted(cpus)} is not inside the allowed CPUs"
            )
        n = pin_exact(cpus)
        _ENGINE_DONE[role] = os.getpid()
    logger.info(
        "CPU pin engine: role=%s pid=%d cpus %s (%d threads read back)",
        role,
        os.getpid(),
        sorted(cpus),
        n,
    )


def patch_engine_core_cpu_pin() -> None:
    """engine_core stage: pin EngineCore once its executor and workers are up."""
    # VLLM_TPU_AFFINITY_ENGINE pins the process now, at engine-core start: each
    # worker it spawns is created on its own VLLM_TPU_AFFINITY_MAIN CPUs, so none
    # inherits it.
    aff = affinity_config()
    if aff is not None and aff.engine is not None:
        pin_engine_process("engine_core", aff.engine)
        return
    target = engine_target()
    if target is None:
        return
    if not target <= os.sched_getaffinity(0):
        raise SlicePinError(
            f"engine_core target {sorted(target)} is not inside the allowed CPUs"
        )
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, _ENGINE_PATCH_FLAG, False):
        return
    orig_init = EngineCore.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        pin_engine_process("engine_core", target)

    EngineCore.__init__ = __init__  # type: ignore[method-assign]
    setattr(EngineCore, _ENGINE_PATCH_FLAG, True)
    logger.info(
        "VLLM_TPU_CPU_PIN_ENGINE: patched EngineCore.__init__ (target %s)",
        sorted(target),
    )


def patch_api_server_cpu_pin() -> None:
    """Pin each API-server process on its first chat or completion request."""
    target = engine_target()
    if target is None:
        return
    if not target <= os.sched_getaffinity(0):
        raise SlicePinError(
            f"api_server target {sorted(target)} is not inside the allowed CPUs"
        )
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion

    for cls, name in (
        (OpenAIServingChat, "create_chat_completion"),
        (OpenAIServingCompletion, "create_completion"),
    ):
        orig = getattr(cls, name)
        if getattr(orig, _API_PATCH_FLAG, False):
            continue

        def _make(orig_fn: Any = orig) -> Any:
            async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
                if "api_server" not in _ENGINE_DONE:
                    pin_engine_process("api_server", target)
                return await orig_fn(self, *args, **kwargs)

            setattr(wrapped, _API_PATCH_FLAG, True)
            wrapped.__dict__["__wrapped__"] = orig_fn
            return wrapped

        setattr(cls, name, _make())
    logger.info(
        "VLLM_TPU_CPU_PIN_ENGINE: patched OpenAIServingChat.create_chat_completion "
        "and OpenAIServingCompletion.create_completion (target %s)",
        sorted(target),
    )


# ---------------------------------------------------------------------------
# Placement hook (VLLM_TPU_AFFINITY_*).
#
# A CPU set is a cpulist whose ranges are joined by "+" (recipe env lists cannot carry
# commas), e.g. "24-31+136-143". A per-rank key holds one set per local rank, joined by
# ";", or a single set that every rank takes.
#
#   MAIN    per rank: every thread of the worker except raiden's socket threads.
#           Applied when the engine core creates the worker process (the child
#           inherits the forking thread's mask, so its heap is first touched there),
#           again at the top of TPUWorker.__init__, and at the end of warmup in place
#           of the VLLM_TPU_CPU_PIN plan.
#   STEP    per rank: the step (main) thread alone, set at the end of warmup after
#           the main/helper pin.
#   RAIDEN  per rank: raiden's socket threads (see ThreadPlacement).
#   ENGINE  the EngineCore process, pinned at engine-core start.
#   API     the API-server process, pinned at platform activation.
#   TOPOLOGY  the host's NUMA node CPU lists the sets were written for, node 0 first,
#           joined by ";". Required with any set above. On a host whose node lists
#           differ, or whose pod cpuset does not hold the sets, the hook logs one line
#           and stays off, so the VLLM_TPU_CPU_PIN plan (today's slices) applies.
#   POOL_WIDTH  the number of CPUs each worker is created on (the first whole cores of
#           its MAIN set), which sizes the thread pools that libtpu and XLA create from
#           the CPU mask; MAIN replaces it at the end of warmup. Needs MAIN.
#
# (each key is VLLM_TPU_AFFINITY_<name>). ENGINE and API need MAIN: without it the
# workers would start on the engine's CPUs.
# ---------------------------------------------------------------------------

AFFINITY_KEYS = (
    "VLLM_TPU_AFFINITY_MAIN",
    "VLLM_TPU_AFFINITY_STEP",
    "VLLM_TPU_AFFINITY_RAIDEN",
    "VLLM_TPU_AFFINITY_ENGINE",
    "VLLM_TPU_AFFINITY_API",
)
# The keys that place worker threads; any of them makes the worker run the hook.
WORKER_AFFINITY_KEYS = AFFINITY_KEYS[:3]
_SPAWN_PATCH_FLAG = "_q38_affinity_spawn"
# Thread names (comm, 15 characters) printed with their counts on the pools line.
POOL_LINE_TOP = 12
# Thread-count check period of the socket-thread scan, and the control-line schedule
# (seconds after the warmup-end pin, then every period; plus one a delay after the first
# socket threads are found).
SCAN_S = 2.0
CONTROL_DELAY_S = 60.0
CONTROL_PERIOD_S = 600.0


def affinity_requested() -> bool:
    """Whether any VLLM_TPU_AFFINITY_* key that places worker threads is set."""
    from vllm_torchtpu import envs

    return any((getattr(envs, key) or "").strip() for key in WORKER_AFFINITY_KEYS)


def parse_cpus(text: str) -> set[int]:
    """Parses one CPU set ("24-31+136-143"); empty or malformed text raises."""
    cpus = set(_cpulist(text.strip().replace("+", ",")))
    if not cpus:
        raise ValueError(f"empty CPU set {text!r}")
    return cpus


def parse_rank_cpus(text: str) -> list[set[int]] | None:
    """Parses a per-rank key: sets joined by ";" by local rank, or one set for all."""
    text = (text or "").strip()
    if not text:
        return None
    return [parse_cpus(part) for part in text.split(";")]


def cpus_for(per_rank: list[set[int]], local_rank: int, key: str) -> set[int]:
    """The set a local rank takes from a parsed per-rank key."""
    if len(per_rank) == 1:
        return per_rank[0]
    if not 0 <= local_rank < len(per_rank):
        raise SlicePinError(
            f"{key}: {len(per_rank)} sets, none for local rank {local_rank}"
        )
    return per_rank[local_rank]


def cpus_text(cpus) -> str:
    """Formats a CPU set as ranges joined by "+" (the key syntax)."""
    out: list[str] = []
    run: list[int] = []
    for cpu in sorted(cpus):
        if run and cpu == run[-1] + 1:
            run.append(cpu)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [cpu]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return "+".join(out)


def pod_cpus() -> set[int]:
    """CPUs the container may use (cgroup v2, then v1 cpuset; else every CPU)."""
    for path in (
        "/sys/fs/cgroup/cpuset.cpus.effective",
        "/sys/fs/cgroup/cpuset/cpuset.effective_cpus",
    ):
        try:
            cpus = set(_cpulist(_read(path)))
        except (OSError, ValueError):
            continue
        if cpus:
            return cpus
    return set(range(os.cpu_count() or 1))


def host_nodes() -> list[set[int]]:
    """The host's NUMA node CPU lists in node order."""
    out = []
    paths = glob.glob("/sys/devices/system/node/node[0-9]*/cpulist")
    for path in sorted(paths, key=lambda q: int(q.split("/node")[-1].split("/")[0])):
        try:
            out.append(set(_cpulist(_read(path))))
        except (OSError, ValueError):
            continue
    return out


@dataclass(frozen=True)
class Affinity:
    main: list[set[int]] | None
    step: list[set[int]] | None
    raiden: list[set[int]] | None
    engine: set[int] | None
    api: set[int] | None
    pool_width: int | None = None


_OFF_LOGGED: list[str] = []


def _off(reason: str) -> None:
    """Logs once per process why the hook stays off on this host."""
    if reason not in _OFF_LOGGED:
        _OFF_LOGGED.append(reason)
        logger.warning(
            "AFFINITY off: %s; the VLLM_TPU_CPU_PIN plan applies (pid %d)",
            reason,
            os.getpid(),
        )


def affinity_config(
    allowed: set[int] | None = None, nodes: list[set[int]] | None = None
) -> Affinity | None:
    """Parsed VLLM_TPU_AFFINITY_* keys; None when all are unset or the host differs."""
    from vllm_torchtpu import envs

    raw = {key: (getattr(envs, key) or "").strip() for key in AFFINITY_KEYS}
    if not any(raw.values()):
        return None
    topo_text = (envs.VLLM_TPU_AFFINITY_TOPOLOGY or "").strip()
    width_text = (envs.VLLM_TPU_AFFINITY_POOL_WIDTH or "").strip()
    try:
        main = parse_rank_cpus(raw["VLLM_TPU_AFFINITY_MAIN"])
        step = parse_rank_cpus(raw["VLLM_TPU_AFFINITY_STEP"])
        raiden = parse_rank_cpus(raw["VLLM_TPU_AFFINITY_RAIDEN"])
        engine = (
            parse_cpus(raw["VLLM_TPU_AFFINITY_ENGINE"])
            if raw["VLLM_TPU_AFFINITY_ENGINE"]
            else None
        )
        api = (
            parse_cpus(raw["VLLM_TPU_AFFINITY_API"])
            if raw["VLLM_TPU_AFFINITY_API"]
            else None
        )
        topo = parse_rank_cpus(topo_text)
        width = int(width_text) if width_text else None
    except ValueError as exc:
        raise SlicePinError(f"VLLM_TPU_AFFINITY_*: {exc}") from exc
    if topo is None:
        raise SlicePinError(
            "VLLM_TPU_AFFINITY_TOPOLOGY must name the node CPU lists the sets were "
            "written for"
        )
    if width is not None:
        if main is None:
            raise SlicePinError(
                "VLLM_TPU_AFFINITY_POOL_WIDTH needs VLLM_TPU_AFFINITY_MAIN"
            )
        if width < 1 or any(width > len(cpus) for cpus in main):
            raise SlicePinError(
                f"VLLM_TPU_AFFINITY_POOL_WIDTH={width}: must be 1..the size of every "
                "MAIN set"
            )
    if (engine is not None or api is not None) and main is None:
        raise SlicePinError(
            "VLLM_TPU_AFFINITY_ENGINE / _API need VLLM_TPU_AFFINITY_MAIN"
        )
    if (engine is not None or api is not None) and (
        envs.VLLM_TPU_CPU_PIN_ENGINE or "off"
    ).strip() not in ("", "off"):
        raise SlicePinError(
            "VLLM_TPU_AFFINITY_ENGINE / _API and VLLM_TPU_CPU_PIN_ENGINE are both set"
        )
    nodes = host_nodes() if nodes is None else nodes
    if nodes != topo:
        _off(
            "host nodes "
            + ";".join(cpus_text(x) for x in nodes)
            + " differ from VLLM_TPU_AFFINITY_TOPOLOGY "
            + ";".join(cpus_text(x) for x in topo)
        )
        return None
    allowed = pod_cpus() if allowed is None else allowed
    for key, sets in (
        ("VLLM_TPU_AFFINITY_MAIN", main),
        ("VLLM_TPU_AFFINITY_STEP", step),
        ("VLLM_TPU_AFFINITY_RAIDEN", raiden),
        ("VLLM_TPU_AFFINITY_ENGINE", [engine] if engine else None),
        ("VLLM_TPU_AFFINITY_API", [api] if api else None),
    ):
        for cpus in sets or ():
            if not cpus <= allowed:
                outside = cpus_text(cpus - allowed)
                _off(f"{key} CPUs {outside} are outside the pod's {cpus_text(allowed)}")
                return None
    return Affinity(main, step, raiden, engine, api, width)


def pool_cpus(main: set[int], width: int | None) -> set[int]:
    """The CPUs a worker is created on: ``main``'s first whole cores, ``width`` CPUs."""
    if width is None or width >= len(main):
        return set(main)
    order = []
    for cpu in sorted(main):
        try:
            sib = _cpulist(
                _read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            )
        except (OSError, ValueError):
            sib = [cpu]
        order.append((min(sib), cpu))
    return {cpu for _, cpu in sorted(order)[:width]}


def pool_widths(task_dir: str = "/proc/self/task") -> tuple[int, list[tuple[str, int]]]:
    """Thread count of this process and its threads per name, most first."""
    names: collections.Counter = collections.Counter()
    for tid in _tids(task_dir):
        try:
            names[_read(f"{task_dir}/{tid}/comm")] += 1
        except OSError:
            continue
    return sum(names.values()), names.most_common()


def pools_line(rank: int, at: str, task_dir: str = "/proc/self/task") -> str:
    total, names = pool_widths(task_dir)
    shown = " ".join(f"{nm}={c}" for nm, c in names[:POOL_LINE_TOP])
    return f"AFFINITY pools: rank={rank} at={at} threads={total} {shown}"


def _tids(task_dir: str = "/proc/self/task") -> list[int]:
    return [int(t) for t in os.listdir(task_dir)]


def _num_threads() -> int:
    return int(_read("/proc/self/stat").rsplit(")", 1)[1].split()[17])


def _last_cpu(tid: int, task_dir: str = "/proc/self/task") -> int:
    try:
        return int(_read(f"{task_dir}/{tid}/stat").rsplit(")", 1)[1].split()[36])
    except (OSError, IndexError, ValueError):
        return -1


def python_thread_ids() -> set[int]:
    """Native ids of the threads the threading module started.

    A native thread that once called into Python shows up as a _DummyThread and does
    not count."""
    dummy = threading._DummyThread  # type: ignore[attr-defined]
    return {
        t.native_id
        for t in threading.enumerate()
        if t.native_id is not None and not isinstance(t, dummy)
    }


def patch_worker_spawn_affinity() -> None:
    """engine_core stage: creates each worker process on its MAIN CPUs.

    The forking thread takes the rank's set for the length of make_worker_process and
    gets its own mask back after, so the child starts on those CPUs and first-touches
    its heap there. Off by default: nothing is imported or patched."""
    aff = affinity_config()
    if aff is None or aff.main is None:
        return
    from vllm.v1.executor.multiproc_executor import WorkerProc

    if getattr(WorkerProc, _SPAWN_PATCH_FLAG, False):
        return
    orig = WorkerProc.make_worker_process
    main = aff.main
    width = aff.pool_width
    logged: list[int] = []

    def wrapped(vllm_config, local_rank, rank, *args, **kwargs):
        want = pool_cpus(cpus_for(main, local_rank, "VLLM_TPU_AFFINITY_MAIN"), width)
        before = os.sched_getaffinity(0)
        if not logged:
            # Lines from the engine_core stage do not reach the log, so the engine's own
            # mask is stated again here, read back from this thread.
            logged.append(1)
            logger.info(
                "CPU pin engine: role=engine_core pid=%d cpus %s "
                "(read back at worker spawn)",
                os.getpid(),
                sorted(before),
            )
        os.sched_setaffinity(0, want)
        try:
            return orig(vllm_config, local_rank, rank, *args, **kwargs)
        finally:
            os.sched_setaffinity(0, before)

    WorkerProc.make_worker_process = staticmethod(wrapped)
    setattr(WorkerProc, _SPAWN_PATCH_FLAG, True)
    logger.info(
        "VLLM_TPU_AFFINITY_MAIN: workers are created on their own CPUs (%d sets)",
        len(main),
    )


def patch_api_server_affinity() -> None:
    """platform_activation stage: pins the API server to VLLM_TPU_AFFINITY_API.

    This runs before the API server starts the engine core, and only in the root
    process: processes started through multiprocessing (engine core, workers) are left
    alone. Off by default."""
    aff = affinity_config()
    if aff is None or aff.api is None:
        return
    import multiprocessing

    if multiprocessing.parent_process() is not None:
        return
    pin_engine_process("api_server", aff.api)


def affinity_at_start(rank: int, local_rank: int) -> None:
    """TPUWorker.__init__: checks the keys and pins the worker to its MAIN CPUs.

    It logs the mask the worker was created with. The check here makes a key that does
    not fit the host fail at startup rather than at the end of warmup."""
    aff = affinity_config()
    if aff is None:
        return
    for key, sets in (
        ("VLLM_TPU_AFFINITY_MAIN", aff.main),
        ("VLLM_TPU_AFFINITY_STEP", aff.step),
        ("VLLM_TPU_AFFINITY_RAIDEN", aff.raiden),
    ):
        if sets is not None:
            cpus_for(sets, local_rank, key)
    inherited = os.sched_getaffinity(0)
    nodes = []
    for path in sorted(glob.glob("/sys/devices/system/node/node[0-9]*/cpulist")):
        try:
            nodes.append(cpus_text(_cpulist(_read(path))))
        except (OSError, ValueError):
            continue
    want = (
        pool_cpus(
            cpus_for(aff.main, local_rank, "VLLM_TPU_AFFINITY_MAIN"), aff.pool_width
        )
        if aff.main is not None
        else None
    )
    n = pin_exact(want) if want is not None else 0
    logger.info(
        "AFFINITY start: rank %d local_rank %d created on %s; until warmup ends %s "
        "(%d threads read back; pool width %s); nodes %s",
        rank,
        local_rank,
        cpus_text(inherited),
        cpus_text(want) if want is not None else "unchanged",
        n,
        len(want) if want is not None else "-",
        " / ".join(nodes),
    )


def _pin_main(rank: int, local_rank: int, aff: Affinity, mode: str) -> None:
    assert aff.main is not None
    want = cpus_for(aff.main, local_rank, "VLLM_TPU_AFFINITY_MAIN")
    n = pin_exact(want)
    logger.info(
        "CPU pin: rank %d local_rank %d mode affinity cpus %s (%d threads read back); "
        "VLLM_TPU_AFFINITY_MAIN in place of VLLM_TPU_CPU_PIN=%s",
        rank,
        local_rank,
        sorted(want),
        n,
        mode,
    )


class ThreadPlacement:
    """Finds raiden's socket threads in a worker and keeps them on their CPUs.

    A socket thread is one raiden's listener spawned per accepted connection
    (RawBufferTransport::ConnectionWorker). It has no name of its own, so it carries
    the comm the worker had when the listener started. The rule: a thread that did
    not exist at the warmup-end pin (``snapshot``), whose comm equals the main
    thread's, and that is neither the main thread nor a Python thread. New threads
    that are not socket threads and inherited the narrower step mask go back to the
    helper set.
    """

    def __init__(
        self,
        comm: str,
        main_tid: int,
        snapshot,
        helpers: set[int],
        raiden: set[int] | None = None,
        step: set[int] | None = None,
        task_dir: str = "/proc/self/task",
    ):
        self.comm = comm
        self.main_tid = main_tid
        self.known = set(snapshot)
        self.snapshot_size = len(self.known)
        self.helpers = set(helpers)
        self.raiden = None if raiden is None else set(raiden)
        self.step = None if step is None else set(step)
        self.task_dir = task_dir
        self.raiden_tids: set[int] = set()
        self.raiden_seen = 0
        self.helpers_fixed = 0
        self.first_raiden_t: float | None = None

    def is_socket_thread(self, tid: int, python_tids: set[int]) -> bool:
        if tid == self.main_tid or tid in python_tids:
            return False
        try:
            return _read(f"{self.task_dir}/{tid}/comm") == self.comm
        except OSError:
            return False

    def scan(self, python_tids: set[int] | None = None) -> int:
        """Classifies threads new since the last scan; returns new socket threads."""
        tids = _tids(self.task_dir)
        if python_tids is None:
            python_tids = python_thread_ids()
        new = [tid for tid in tids if tid not in self.known]
        self.known = set(tids)
        added = 0
        for tid in new:
            if self.is_socket_thread(tid, python_tids):
                if self.raiden is not None:
                    try:
                        os.sched_setaffinity(tid, self.raiden)
                    except OSError:
                        continue
                self.raiden_tids.add(tid)
                added += 1
            elif self.step is not None:
                try:
                    if os.sched_getaffinity(tid) == self.step:
                        os.sched_setaffinity(tid, self.helpers)
                        self.helpers_fixed += 1
                except OSError:
                    continue
        self.raiden_tids &= self.known
        self.raiden_seen += added
        if added and self.first_raiden_t is None:
            self.first_raiden_t = time.monotonic()
        return added

    def control_line(self, rank: int, at: str) -> str:
        """The AFFINITY line: the main thread's mask and thread counts per mask."""
        main_mask = os.sched_getaffinity(self.main_tid)
        raiden_sets: collections.Counter = collections.Counter()
        reset = 0
        for tid in sorted(self.raiden_tids):
            try:
                mask = os.sched_getaffinity(tid)
                if self.raiden is not None and mask != self.raiden:
                    os.sched_setaffinity(tid, self.raiden)
                    reset += 1
                    mask = self.raiden
            except OSError:
                continue
            raiden_sets[frozenset(mask)] += 1
        others: collections.Counter = collections.Counter()
        for i, tid in enumerate(_tids(self.task_dir)):
            if tid == self.main_tid or tid in self.raiden_tids:
                continue
            if i % 64 == 63:
                time.sleep(0)
            try:
                others[frozenset(os.sched_getaffinity(tid))] += 1
            except OSError:
                continue

        def tally(counter: collections.Counter, top: int) -> str:
            return (
                "["
                + " ".join(f"{cpus_text(s)} x{n}" for s, n in counter.most_common(top))
                + "]"
            )

        main_cpu = _last_cpu(self.main_tid, self.task_dir)
        return (
            f"AFFINITY rank={rank} at={at} main={cpus_text(main_mask)} "
            f"main_cpu={main_cpu} raiden={sum(raiden_sets.values())} "
            f"{tally(raiden_sets, 4)} raiden_seen={self.raiden_seen} "
            f"raiden_reset={reset} others={sum(others.values())} {tally(others, 4)} "
            f"helpers_fixed={self.helpers_fixed} snapshot={self.snapshot_size} "
            f"comm={self.comm}"
        )


def start_placement(rank: int, local_rank: int, aff: Affinity) -> ThreadPlacement:
    """End of warmup, after the main pin: narrows the step thread, starts the scan."""
    main_tid = threading.main_thread().native_id or os.getpid()
    helpers = os.sched_getaffinity(main_tid)
    step = (
        cpus_for(aff.step, local_rank, "VLLM_TPU_AFFINITY_STEP") if aff.step else None
    )
    raiden = (
        cpus_for(aff.raiden, local_rank, "VLLM_TPU_AFFINITY_RAIDEN")
        if aff.raiden
        else None
    )
    tracker = ThreadPlacement(
        comm=_read(f"/proc/self/task/{main_tid}/comm"),
        main_tid=main_tid,
        snapshot=_tids(),
        helpers=helpers,
        raiden=raiden,
        step=step,
    )
    # Started before the step thread narrows, so the scan thread keeps the helper mask.
    threading.Thread(
        target=_placement_loop,
        args=(tracker, rank, time.monotonic()),
        name="affinity-scan",
        daemon=True,
    ).start()
    if step is not None:
        os.sched_setaffinity(main_tid, step)
    logger.info("%s", pools_line(rank, "pin"))
    logger.info(
        "AFFINITY placement: rank %d local_rank %d main+helpers %s step %s raiden %s; "
        "comm %r, %d threads at the pin",
        rank,
        local_rank,
        cpus_text(helpers),
        cpus_text(step) if step else "-",
        cpus_text(raiden) if raiden else "-",
        tracker.comm,
        tracker.snapshot_size,
    )
    return tracker


def _placement_loop(tracker: ThreadPlacement, rank: int, t_pin: float) -> None:
    os.sched_setaffinity(0, tracker.helpers)
    next_periodic = t_pin + CONTROL_DELAY_S
    load_due: float | None = None
    last_n = -1
    failed = False
    i = 0
    while True:
        time.sleep(SCAN_S)
        i += 1
        try:
            n = _num_threads()
            # An unchanged thread count can hide a new thread beside an exit, so every
            # 15th pass scans anyway.
            if n != last_n or i % 15 == 0:
                last_n = n
                added = tracker.scan()
                if added:
                    if load_due is None and tracker.first_raiden_t is not None:
                        load_due = tracker.first_raiden_t + CONTROL_DELAY_S
                    logger.info(
                        "AFFINITY rank=%d socket threads +%d (%d alive) -> %s",
                        rank,
                        added,
                        len(tracker.raiden_tids),
                        cpus_text(tracker.raiden)
                        if tracker.raiden is not None
                        else "unchanged",
                    )
            now = time.monotonic()
            if load_due is not None and now >= load_due:
                load_due = float("inf")
                since = now - (tracker.first_raiden_t or now)
                logger.info("%s", tracker.control_line(rank, f"load+{since:.0f}s"))
                logger.info("%s", pools_line(rank, f"load+{since:.0f}s"))
            if now >= next_periodic:
                at = f"pin+{now - t_pin:.0f}s"
                logger.info("%s", tracker.control_line(rank, at))
                next_periodic += CONTROL_PERIOD_S
        except Exception:
            if not failed:
                logger.exception("AFFINITY rank=%d scan failed; it keeps running", rank)
                failed = True
