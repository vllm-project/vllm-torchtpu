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
"""Pin TPU worker, EngineCore, and API-server threads to host CPUs.

Why not upstream's ``--numa-bind``: it binds workers at process start (before
libtpu opens the chip) and during warmup compiles, and forces memory binding.
Pinning here runs after warmup so parallel compiles keep every host CPU; when
``--numa-bind`` is set, worker pinning is skipped. See
``docs/user_guide/parallelism.md`` (section 6) for modes and options.

TODO: default ``tpu_cpu_pinning`` on for every architecture once A/Bs on the
other served models show no regression.
"""

import contextlib
import dataclasses
import glob
import os
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Literal

from vllm_torchtpu import config_section
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tpu_vfio import (
    TPU_PCI_VENDOR_ID,
    _classify_tpu_pci_function,
    _VfioGroupKind,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# `--additional-config` key: pin each worker near its chip after warmup.
# Pinning does not change any compiled graph, so the key is left out of the
# compile cache key (`HASH_IGNORED_ADDITIONAL_CONFIG_KEYS`).
KEY = "tpu_cpu_pinning"
_VALID_MODES = ("off", "numa", "slice", "core")

_INITIAL_CPUS: set[int] | None = None


@dataclasses.dataclass(frozen=True)
class CpuPinningOptions:
    """``additional_config["tpu_cpu_pinning"]`` options."""

    mode: str = "off"
    reserve: int = 2
    engine: str = "off"
    migrate: bool = False
    skip_cpus: str = ""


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
    """(node, PCI address) of the TPU vfio groups this process has open."""
    devices = set()
    for fd in glob.glob("/proc/self/fd/*"):
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith("/dev/vfio/"):
            group = target.removeprefix("/dev/vfio/")
            if group.isdigit():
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
    """CPU slice/engine pinning refused to pin."""


def skip_cpus(text: str = "") -> set[int]:
    """Parse a ``skip_cpus`` CPU list string (empty -> empty set)."""
    stripped = text.strip()
    if not stripped:
        return set()
    try:
        return set(_parse_cpulist(stripped))
    except ValueError as err:
        raise ValueError(
            f"Invalid additional_config.{KEY}.skip_cpus={stripped!r}: {err}"
        ) from err


def slice_cores(
    node: int, slots: int, reserve: int, skip: set[int] | None = None
) -> tuple[list[tuple[int, ...]], int]:
    """Return usable physical cores and cores-per-slot for ``node`` after
    validating SMT locality, core counts, and any skipped CPUs."""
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
            f"for {slots} slots + reserve={reserve}"
        )
    per = (len(cores) - reserve) // slots
    if per < 1:
        raise SlicePinError(
            f"too few physical cores: node {node} gives {per} cores per slot"
        )
    if skip:
        cores = [core for core in cores if not set(core) & skip]
        if len(cores) < slots * per:
            raise SlicePinError(
                f"too few physical cores: node {node} keeps {len(cores)} physical "
                f"cores after skip_cpus for {slots} slots of {per}"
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


def migrate_to_node(node: int) -> str:
    """Move this process's private pages to ``node`` and prefer ``node`` for
    the calling thread's new allocations via libnuma."""
    import ctypes

    from vllm.utils.numa_utils import get_libnuma

    nodes = sorted(
        int(os.path.basename(p)[4:])
        for p in glob.glob("/sys/devices/system/node/node[0-9]*")
    )
    others = [n for n in nodes if n != node]
    if not others:
        return "skipped (one node)"
    libnuma = get_libnuma()
    if libnuma is None:
        return "skipped (no libnuma)"
    if isinstance(libnuma, ctypes.CDLL):
        libnuma.numa_available.restype = ctypes.c_int
        libnuma.numa_allocate_nodemask.restype = ctypes.c_void_p
        libnuma.numa_bitmask_setbit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        libnuma.numa_bitmask_setbit.restype = ctypes.c_void_p
        libnuma.numa_bitmask_free.argtypes = [ctypes.c_void_p]
        libnuma.numa_bitmask_free.restype = None
        libnuma.numa_migrate_pages.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        libnuma.numa_migrate_pages.restype = ctypes.c_int
        libnuma.numa_set_preferred.argtypes = [ctypes.c_int]
        libnuma.numa_set_preferred.restype = None
    if libnuma.numa_available() < 0:
        return "skipped (numa unavailable)"
    from_mask = libnuma.numa_allocate_nodemask()
    to_mask = libnuma.numa_allocate_nodemask()
    if not from_mask or not to_mask:
        if from_mask:
            libnuma.numa_bitmask_free(from_mask)
        if to_mask:
            libnuma.numa_bitmask_free(to_mask)
        return "skipped (nodemask allocation failed)"
    try:
        for n in others:
            libnuma.numa_bitmask_setbit(from_mask, n)
        libnuma.numa_bitmask_setbit(to_mask, node)
        t = time.monotonic()
        left = libnuma.numa_migrate_pages(0, from_mask, to_mask)
        libnuma.numa_set_preferred(node)
    finally:
        libnuma.numa_bitmask_free(from_mask)
        libnuma.numa_bitmask_free(to_mask)
    return f"numa_migrate_pages={left} took {time.monotonic() - t:.1f}s"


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


def _engine_node(opts: CpuPinningOptions) -> int | None | Literal["off"]:
    """Parse and validate ``opts.engine`` against ``opts.mode``.

    Returns ``"off"`` when disabled, ``None`` for ``"reserved"`` (all TPU
    nodes), or the target NUMA node for ``"reserved:<node>"``.
    """
    value = opts.engine.strip()
    if value in ("", "off"):
        return "off"
    if opts.mode != "slice":
        raise SlicePinError(
            f"additional_config.{KEY}.engine={value!r} needs mode='slice' "
            f"(got {opts.mode!r})"
        )
    if value == "reserved":
        return None
    if value.startswith("reserved:") and value[len("reserved:") :].isdigit():
        return int(value[len("reserved:") :])
    raise SlicePinError(
        f"additional_config.{KEY}.engine={value!r}: "
        "expected off, reserved or reserved:<node>"
    )


def options(vllm_config: "VllmConfig | None") -> CpuPinningOptions:
    """Parse and validate ``additional_config["tpu_cpu_pinning"]``.

    Accepts a bool (``True`` -> ``mode="numa"``, ``False`` -> ``mode="off"``)
    or a JSON object with ``CpuPinningOptions`` fields.
    """
    if vllm_config is None:
        return CpuPinningOptions()
    additional = vllm_config.additional_config
    if isinstance(additional, dict):
        raw = additional.get(KEY)
        if isinstance(raw, bool):
            return CpuPinningOptions(mode="numa" if raw else "off")
    opts = config_section.get(CpuPinningOptions, KEY, vllm_config)
    if opts.mode not in _VALID_MODES:
        raise ValueError(
            f"additional_config.{KEY}.mode must be one of {list(_VALID_MODES)}, "
            f"got {opts.mode!r}"
        )
    if opts.reserve < 0:
        raise ValueError(
            f"additional_config.{KEY}.reserve must be >= 0, got {opts.reserve!r}"
        )
    skip_cpus(opts.skip_cpus)
    _engine_node(opts)
    return opts


def enabled(vllm_config: "VllmConfig") -> bool:
    """Whether ``additional_config["tpu_cpu_pinning"]`` enables pinning."""
    return options(vllm_config).mode != "off"


def validate_config(vllm_config: "VllmConfig") -> None:
    """Validate CPU pinning config and executor compatibility at startup."""
    if _ENGINE_DONE:
        return
    opts = options(vllm_config)
    skipped = skip_cpus(opts.skip_cpus)
    engine = _engine_node(opts)
    if opts.mode == "slice":
        allowed = allowed_cpus()
        nodes = sorted({node for node, _ in all_chip_devices() if node >= 0})
        for node in nodes:
            if node != engine and not _node_allowed(node, allowed):
                continue
            slots = max(1, len(node_peers(node)))
            slice_cores(node, slots, opts.reserve, skip=skipped)
    if engine != "off":
        backend = vllm_config.parallel_config.distributed_executor_backend
        # Only TpuMultiprocExecutor and RayDistributedExecutorV2 pin EngineCore
        # (pin_engine_core); these executors run the worker inside it.
        if backend in ("uni", "external_launcher"):
            raise SlicePinError(
                f"additional_config.{KEY}.engine={opts.engine.strip()!r} "
                f"is unsupported with the {backend!r} executor because the "
                "worker runs inside EngineCore"
            )
        engine_target(opts)


def _apply_core(rank: int, local_rank: int, node: int, slot: int, slots: int) -> bool:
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
        return False
    mine = cores[slot]
    reserved = _all_step_cpus()
    usable_node_cpus = {cpu for core in physical_cores(node) for cpu in core}
    others = usable_node_cpus - reserved
    if not others:
        logger.warning(
            "CPU pin core skipped: rank %d node %d has no remaining CPUs "
            "outside step cores for slot %d/%d",
            rank,
            node,
            slot,
            slots,
        )
        return False
    n = pin_all_threads(others)
    main_tid = threading.get_native_id()
    try:
        os.sched_setaffinity(0, {mine[0]})
    except OSError as e:
        logger.warning("CPU pin core: rank %d cannot use cpu %d (%s)", rank, mine[0], e)
        return False
    threading.Thread(
        target=_repin_new_threads,
        args=(main_tid, others, 10.0),
        name="cpu-repin",
        daemon=True,
    ).start()
    logger.info(
        "CPU pin: rank %d local_rank %d node %d mode core slot %d/%d step thread "
        "%d -> cpu %d (core %s); %d other threads -> %d cpus",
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
    )
    return True


def apply(rank: int, local_rank: int, options: CpuPinningOptions | None = None) -> None:
    """Pin this worker's threads to its chip's node (or a core slice/step core).

    Warns and skips when chip topology or CPU affinity is unavailable; raises
    ``ValueError`` or ``SlicePinError`` on invalid config or insufficient cores
    in ``slice`` mode.
    """
    global _INITIAL_CPUS
    opts = options if options is not None else CpuPinningOptions(mode="numa")
    mode = opts.mode
    if mode == "off":
        return
    if mode not in _VALID_MODES:
        raise ValueError(
            f"additional_config.{KEY}.mode={mode!r}: expected off, numa, slice or core"
        )
    mine = my_chip_devices()
    nodes = {node for node, _ in mine}
    if not mine:
        reason = "no open TPU vfio device"
    elif len(nodes) > 1:
        reason = f"chip devices span nodes {sorted(nodes)}"
    elif next(iter(nodes)) < 0:
        reason = "chip NUMA node is unknown (-1)"
    else:
        reason = ""
    if reason:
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
        try:
            peers = node_peers(node)
            slots = max(1, len(peers))
            slot = peers.index(mine[0]) if mine[0] in peers else local_rank % slots
            if not _apply_core(rank, local_rank, node, slot, slots):
                return
        except (OSError, ValueError) as err:
            logger.warning(
                "CPU pin skipped: rank %d: cannot read node %d CPUs: %s",
                rank,
                node,
                err,
            )
            return
    else:
        skipped = skip_cpus(opts.skip_cpus) if mode == "slice" else set()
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
                            opts.reserve,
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
                "CPU pin skip: rank %d node %d skip_cpus=%s; "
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
    if opts.migrate:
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


def _core_engine_target() -> set[int] | None:
    """Allowed host CPUs outside every active worker's step core."""
    try:
        reserved = _all_step_cpus()
    except (OSError, ValueError) as err:
        logger.warning_once(
            "CPU pin engine skipped: cannot read step core topology: %s",
            err,
        )
        return None
    if not reserved:
        return None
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
    except (OSError, ValueError):
        pass
    return (everything - reserved) or None


def engine_target(opts: CpuPinningOptions) -> set[int] | None:
    """Target CPU set for EngineCore and API-server processes, or None when off."""
    if opts.mode == "core":
        return _core_engine_target()
    want = _engine_node(opts)
    if want == "off":
        return None
    nodes = sorted({node for node, _ in all_chip_devices() if node >= 0})
    if not nodes:
        raise SlicePinError(
            f"additional_config.{KEY}.engine: no TPU devices on this host"
        )
    if want is not None and want not in nodes:
        raise SlicePinError(
            f"additional_config.{KEY}.engine: node {want} has no TPU devices ({nodes})"
        )
    if want is None:
        allowed = allowed_cpus()
        targets = [n for n in nodes if _node_allowed(n, allowed)]
        if not targets:
            raise SlicePinError(
                f"additional_config.{KEY}.engine: no TPU node {nodes} overlaps "
                "the allowed CPUs"
            )
    else:
        targets = [want]
    skipped = skip_cpus(opts.skip_cpus)
    cpus: set[int] = set()
    for node in targets:
        slots = max(1, len(node_peers(node)))
        free = reserved_cpus(node, slots, opts.reserve, skip=skipped)
        if not free:
            raise SlicePinError(
                f"additional_config.{KEY}.engine: node {node} has no reserved cores"
            )
        if not free <= node_cpus(node):
            raise SlicePinError(
                f"additional_config.{KEY}.engine: reserved {sorted(free)} "
                f"not on node {node}"
            )
        cpus |= free
    return cpus


_ENGINE_PINNED = threading.Lock()
_ENGINE_DONE: dict[str, int] = {}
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


def pin_engine_core(vllm_config: "VllmConfig | None") -> None:
    """Pin EngineCore after worker warmup completes (called by TpuMultiprocExecutor)."""
    opts = options(vllm_config)
    target = engine_target(opts)
    if target is None:
        return
    pin_engine_process("engine_core", target)


def patch_api_server_cpu_pin(
    vllm_config: "VllmConfig | None" = None,
) -> bool | None:
    """Pin each API-server process at FastAPI lifespan startup."""
    if _ENGINE_DONE:
        return None
    opts = options(vllm_config)
    if opts.mode != "core" and _engine_node(opts) == "off":
        return None
    from vllm_torchtpu.platforms.build_app_patch import (
        _BUILD_APP_MODULES,
        prepend_lifespan_startup,
        wrap_build_app,
    )

    if not any(name in sys.modules for name in _BUILD_APP_MODULES):
        return False
    target = engine_target(opts)
    if target is None:
        return None
    cpus: set[int] = target
    if not cpus <= os.sched_getaffinity(0):
        raise SlicePinError(
            f"api_server target {sorted(cpus)} is not inside the allowed CPUs"
        )

    def _with_pin(build_app: Any) -> Any:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            app = build_app(*args, **kwargs)
            prepend_lifespan_startup(
                app, lambda _app: pin_engine_process("api_server", cpus)
            )
            return app

        return wrapped

    if not wrap_build_app(_API_PATCH_FLAG, _with_pin):
        return False
    logger.info(
        "Applied TPU patch: API-server CPU pinning (target %s).",
        sorted(cpus),
    )
    return None
