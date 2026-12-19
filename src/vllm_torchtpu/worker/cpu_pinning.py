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

Why not upstream's ``--numa-bind``: it binds the worker subprocess to a node
(CPUs and memory) when the process starts, before libtpu has opened the chip,
and for the whole lifetime, including warmup. Pinning here runs after warmup,
so the warmup's many parallel compiles keep every CPU of the host, and by
default leaves memory placement alone (unless ``VLLM_TPU_CPU_PIN_MIGRATE=1``).
When ``--numa-bind`` is set, the worker skips this pinning so the two never
fight; setting the key to false also turns it off.
"""

import contextlib
import glob
import os
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Literal, cast

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tpu_vfio import (
    TPU_PCI_VENDOR_ID,
    _classify_tpu_pci_function,
    _VfioGroupKind,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

_INITIAL_CPUS: set[int] | None = None


def _read(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


def _parse_cpulist(text: str) -> list[int]:
    # Imported here so that a model directory can import this module while
    # frameworks are blocked (an import-free register()).
    from vllm.utils.cpu_resource_utils import parse_id_list

    return parse_id_list(text)


def allowed_cpus() -> set[int] | None:
    """Initial CPU affinity mask of this process before worker pinning."""
    if _INITIAL_CPUS is not None:
        return _INITIAL_CPUS
    try:
        return os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return None


def _group_devices(group: str) -> list[tuple[int, str]]:
    """(NUMA node, PCI address) of the TPU compute devices in an IOMMU group.

    Other vfio passthrough devices (another vendor) and excluded SR-IOV PFs /
    management VFs are left out, so they cannot decide this worker's node or
    inflate peer counts.
    """
    out = []
    for dev in sorted(glob.glob(f"/sys/kernel/iommu_groups/{group}/devices/*")):
        try:
            if _read(f"{dev}/vendor").lower() != TPU_PCI_VENDOR_ID:
                continue
            bdf = os.path.basename(dev)
            try:
                device_id = _read(f"{dev}/device").lower()
            except OSError:
                device_id = ""
            if (
                _classify_tpu_pci_function(dev, bdf, device_id)
                is _VfioGroupKind.TPU_EXCLUDED
            ):
                continue
            out.append((int(_read(f"{dev}/numa_node")), bdf))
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
                    _read(f"/sys/bus/pci/devices/{bdf}/vendor").lower(),
                    _read(f"/sys/bus/pci/devices/{bdf}/device").lower(),
                )
            )
        except OSError:
            continue
    if not ids:
        return base
    devices = set(base)
    for dev in glob.glob("/sys/bus/pci/devices/*"):
        try:
            vendor = _read(f"{dev}/vendor").lower()
            device_id = _read(f"{dev}/device").lower()
            if (vendor, device_id) in ids:
                bdf = os.path.basename(dev)
                if (
                    _classify_tpu_pci_function(dev, bdf, device_id)
                    is _VfioGroupKind.TPU_EXCLUDED
                ):
                    continue
                devices.add((int(_read(f"{dev}/numa_node")), bdf))
        except (OSError, ValueError):
            continue
    return sorted(devices)


def node_peers(node: int) -> list[tuple[int, str]]:
    """Peer TPU devices sharing ``node``'s usable CPU pool with this worker."""
    visible = all_chip_devices()
    vfio_peers = [d for d in visible if d[0] == node]
    try:
        raw_node_cpus = set(
            _parse_cpulist(_read(f"/sys/devices/system/node/node{node}/cpulist"))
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
    cpus_on_node = _parse_cpulist(_read(f"/sys/devices/system/node/node{node}/cpulist"))
    allowed = allowed_cpus()
    if allowed is not None:
        cpus_on_node = [cpu for cpu in cpus_on_node if cpu in allowed]
    cores: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for cpu in cpus_on_node:
        sib = tuple(
            c
            for c in _parse_cpulist(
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
    return set(_parse_cpulist(_read(f"/sys/devices/system/node/node{node}/cpulist")))


def _node_allowed(node: int, allowed: set[int] | None) -> bool:
    """Whether ``node`` overlaps ``allowed`` (or no affinity limit is known)."""
    return allowed is None or bool(node_cpus(node) & allowed)


class SlicePinError(RuntimeError):
    """VLLM_TPU_CPU_PIN=slice refused to pin."""


def skip_cpus() -> set[int]:
    """CPUs named by VLLM_TPU_CPU_PIN_SKIP_CPUS (empty when unset)."""
    from vllm_torchtpu import envs

    text = envs.VLLM_TPU_CPU_PIN_SKIP_CPUS.strip()
    if not text:
        return set()
    try:
        return set(_parse_cpulist(text))
    except ValueError as err:
        raise ValueError(f"Invalid VLLM_TPU_CPU_PIN_SKIP_CPUS={text!r}: {err}") from err


def slice_cores(
    node: int, slots: int, reserve: int, skip: set[int] | None = None
) -> tuple[list[tuple[int, ...]], int]:
    """The node's physical cores and the cores per slot, validating core counts
    and SMT sibling locality.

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
        if not set(core) <= inside:
            raise SlicePinError(
                f"SMT siblings outside node {node} cpulist for core {core}"
            )
    if slots < 1 or len(cores) - reserve < slots:
        raise SlicePinError(
            f"too few physical cores: node {node} has {len(cores)} physical cores "
            f"for {slots} slots + VLLM_TPU_CPU_PIN_RESERVE={reserve}"
        )
    per = (len(cores) - reserve) // slots
    if per < 1:
        raise SlicePinError(
            f"too few physical cores: node {node} gives {per} cores per slot"
        )
    skip = skip_cpus() if skip is None else skip
    if skip:
        cores = [core for core in cores if not set(core) & skip]
        if len(cores) < slots * per:
            raise SlicePinError(
                f"too few physical cores: node {node} keeps {len(cores)} physical "
                f"cores after VLLM_TPU_CPU_PIN_SKIP_CPUS for {slots} slots of {per}"
            )
    return cores, per


def slice_plan(
    node: int, slot: int, slots: int, reserve: int, skip: set[int] | None = None
) -> set[int]:
    """The ``slot``-th worker's CPUs under the slice core-count and SMT checks."""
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
        cmd_lower = cmd.lower()
        if "python" not in cmd_lower and "vllm" not in cmd_lower:
            break
        out.append(pid)
        pid = _parent_pid(pid)
    return out


def _repin_new_threads(main_tid: int, others: set[int], period: float) -> None:
    """Threads the step thread starts after pinning inherit its single CPU;
    move them to ``others``. Only unseen thread ids are touched."""
    with contextlib.suppress(OSError):
        os.sched_setaffinity(0, others)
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


def _engine_node() -> int | None | Literal["off"]:
    """Parse and validate ``VLLM_TPU_CPU_PIN_ENGINE`` against ``VLLM_TPU_CPU_PIN``.

    Returns ``"off"`` when disabled, ``None`` for ``"reserved"`` (all TPU
    nodes), or the target NUMA node for ``"reserved:<node>"``.
    """
    from vllm_torchtpu import envs

    value = (envs.VLLM_TPU_CPU_PIN_ENGINE or "off").strip()
    if value in ("", "off"):
        return "off"
    if envs.VLLM_TPU_CPU_PIN != "slice":
        raise SlicePinError(
            f"VLLM_TPU_CPU_PIN_ENGINE={value!r} needs VLLM_TPU_CPU_PIN=slice "
            f"(got {envs.VLLM_TPU_CPU_PIN!r})"
        )
    if value == "reserved":
        return None
    if value.startswith("reserved:") and value[len("reserved:") :].isdigit():
        return int(value[len("reserved:") :])
    raise SlicePinError(
        f"VLLM_TPU_CPU_PIN_ENGINE={value!r}: expected off, reserved or reserved:<node>"
    )


def validate_config(vllm_config: "VllmConfig") -> None:
    """Validate CPU pinning env knobs and executor compatibility at startup."""
    from vllm_torchtpu import envs

    enabled(vllm_config)
    pin_mode = envs.VLLM_TPU_CPU_PIN
    reserve = envs.VLLM_TPU_CPU_PIN_RESERVE
    _ = envs.VLLM_TPU_CPU_PIN_MIGRATE
    _ = envs.VLLM_TPU_CPU_IRQ_DUMP_S
    _ = envs.VLLM_TPU_CPU_PROBE_S
    skipped = skip_cpus()
    engine = _engine_node()
    if pin_mode == "slice":
        allowed = allowed_cpus()
        nodes = sorted({node for node, _ in all_chip_devices() if node >= 0})
        for node in nodes:
            if node != engine and not _node_allowed(node, allowed):
                continue
            slots = max(1, len(node_peers(node)))
            slice_cores(node, slots, reserve, skip=skipped)
    if engine != "off":
        backend = vllm_config.parallel_config.distributed_executor_backend
        if backend == "uni":
            raise SlicePinError(
                f"VLLM_TPU_CPU_PIN_ENGINE={envs.VLLM_TPU_CPU_PIN_ENGINE.strip()!r} "
                "is unsupported with the 'uni' executor because the worker runs "
                "inside EngineCore"
            )


def _apply_core(rank: int, local_rank: int, node: int, slot: int, slots: int) -> None:
    cores = step_cores(node, slots)
    if slot >= len(cores):
        logger.warning(
            "CPU pin core skipped: rank %d node %d has only %d usable physical "
            "core(s) for slot %d/%d",
            rank,
            node,
            len(cores),
            slot,
            slots,
        )
        return
    mine = cores[slot]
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
                for cpu in _parse_cpulist(_read(f"{p}/cpulist"))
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
    """Pin this worker's threads to its chip's node (or a core slice/step core).

    Warns and skips when chip topology or CPU affinity is unavailable; raises
    ``ValueError`` or ``SlicePinError`` on invalid config or insufficient cores
    in ``slice`` mode.
    """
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
        skipped = skip_cpus() if mode == "slice" else set()
        try:
            if mode == "slice":
                allowed = allowed_cpus()
                if not _node_allowed(node, allowed):
                    logger.warning(
                        "CPU pin skipped: rank %d: node %d CPUs are outside "
                        "the allowed set %s",
                        rank,
                        node,
                        sorted(allowed) if allowed is not None else [],
                    )
                    return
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

    want = _engine_node()
    if want == "off":
        return None
    nodes = sorted({node for node, _ in all_chip_devices() if node >= 0})
    if want is not None and want not in nodes:
        raise SlicePinError(
            f"VLLM_TPU_CPU_PIN_ENGINE: node {want} has no TPU devices ({nodes})"
        )
    if want is None:
        allowed = allowed_cpus()
        targets = [n for n in nodes if _node_allowed(n, allowed)] or nodes
    else:
        targets = [want]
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


def patch_api_server_cpu_pin() -> bool | None:
    """Pin each API-server process at FastAPI lifespan startup."""
    if _engine_node() == "off":
        return None
    from vllm_torchtpu.platforms.build_app_patch import (
        _BUILD_APP_MODULES,
        wrap_build_app,
    )

    if not any(name in sys.modules for name in _BUILD_APP_MODULES):
        return False
    target = engine_target()
    assert target is not None
    if not target <= os.sched_getaffinity(0):
        raise SlicePinError(
            f"api_server target {sorted(target)} is not inside the allowed CPUs"
        )

    def _with_pin(build_app: Any) -> Any:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            app = build_app(*args, **kwargs)
            inner = app.router.lifespan_context

            @contextlib.asynccontextmanager
            async def lifespan_with_pin(app_: Any) -> Any:
                pin_engine_process("api_server", target)
                async with inner(app_) as state:
                    yield state

            app.router.lifespan_context = lifespan_with_pin
            return app

        return wrapped

    if not wrap_build_app(_API_PATCH_FLAG, _with_pin):
        return False
    logger.info(
        "VLLM_TPU_CPU_PIN_ENGINE: patched build_app lifespan (target %s)",
        sorted(target),
    )
    return None
