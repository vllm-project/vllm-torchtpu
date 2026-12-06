# SPDX-License-Identifier: Apache-2.0
"""Pin a TPU worker's threads to host CPUs near its chip (VLLM_TPU_CPU_PIN).

A tpu7x 2x2x1 host has two NUMA nodes; two chips (four TensorCore PCI
functions) hang off each. Without pinning, the kernel runs a worker's host
threads anywhere, so a worker can drive a chip from the far socket or share a
physical core with another worker's hot thread. After warmup:

  ``numa``   every thread of the worker may use any CPU of its chip's node.
  ``slice``  each worker gets its own physical cores (with their SMT siblings)
             on its chip's node; the node's last ``VLLM_TPU_CPU_PIN_RESERVE``
             cores stay free for the engine core, API server and the kernel.

The chip's node comes from the worker's open /dev/vfio/<group> file, so the
binding follows whatever device libtpu opened. VLLM_TPU_CPU_PROBE_S=N logs
each worker's thread placement and context switches every N seconds.

``slice`` is strict (q38 SV-PAIR): it raises SlicePinError at warmup instead of
skipping or pinning wrongly when (R1) the worker does not hold exactly one TPU
device on exactly one node, (R2) that device is not among its node's devices,
(R3) the node has fewer than slots + RESERVE physical cores, (R4) a planned
core's SMT siblings leave the node, (R5) the plan is not inside the process's
allowed CPUs, or (R6) after pinning, any thread's read-back mask differs from
the plan. ``numa`` and ``off`` behave exactly as before.

VLLM_TPU_CPU_PIN_ENGINE (q38 SV-PAIR; slice only): ``reserved`` pins the
EngineCore process (after its executor is up, so the workers it spawned keep
their own affinity) and each API-server process (at its first chat or
completion request) to the cores the worker slices leave free on every node
with TPU devices; ``reserved:<node>`` to that node's free cores. ``off``
(default) changes nothing and imports nothing.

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

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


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


def _group_devices(group: str) -> list[tuple[int, str]]:
    """(NUMA node, PCI address) of the devices in an IOMMU group."""
    out = []
    for dev in sorted(glob.glob(f"/sys/kernel/iommu_groups/{group}/devices/*")):
        try:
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


def pin_all_threads(cpus: set[int]) -> int:
    """Set the affinity of every existing thread; new ones inherit it."""
    pinned = 0
    for task in os.listdir("/proc/self/task"):
        try:
            os.sched_setaffinity(int(task), cpus)
            pinned += 1
        except OSError:
            pass
    return pinned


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


# q38 SERVE r0pin mechanism check (VLLM_TPU_CPU_IRQ_DUMP_S): read-only, log-only.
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
            out.append(f"CPU IRQ DUMP rank={rank} seq={seq} t={t:.3f} src={path} UNREADABLE {exc}")
            continue
        b64 = base64.b64encode(gzip.compress(raw, 6, mtime=0)).decode()
        parts = [b64[i : i + chunk] for i in range(0, len(b64), chunk)] or [""]
        md5 = hashlib.md5(raw).hexdigest()
        for i, part in enumerate(parts):
            out.append(
                f"CPU IRQ DUMP rank={rank} seq={seq} t={t:.3f} src={path} part={i + 1}/{len(parts)} "
                f"bytes={len(raw)} md5={md5} b64={part}"
            )
    return out


def _irq_dump(interval: float, rank: int) -> None:
    seq = 0
    while True:
        for line in irq_dump_lines(rank, seq):
            logger.info("%s", line)
        seq += 1
        time.sleep(interval)


def apply(rank: int, local_rank: int) -> None:
    from vllm_torchtpu import envs

    mode = envs.VLLM_TPU_CPU_PIN
    if envs.VLLM_TPU_CPU_PROBE_S > 0:
        threading.Thread(
            target=_probe,
            args=(envs.VLLM_TPU_CPU_PROBE_S, rank),
            name="cpu-probe",
            daemon=True,
        ).start()
    if envs.VLLM_TPU_CPU_IRQ_DUMP_S > 0 and rank == 0:  # q38 SERVE r0pin mechanism check
        threading.Thread(
            target=_irq_dump,
            args=(envs.VLLM_TPU_CPU_IRQ_DUMP_S, rank),
            name="cpu-irq-dump",
            daemon=True,
        ).start()
    if mode not in ("off", "numa", "slice"):
        raise ValueError(f"VLLM_TPU_CPU_PIN={mode!r}: expected off, numa or slice")
    aff = affinity_config()
    if aff is not None and aff.main is not None:
        _pin_main(rank, local_rank, aff, mode)
    elif mode == "slice":
        _apply_slice(rank, local_rank, envs.VLLM_TPU_CPU_PIN_RESERVE)
    elif mode == "numa":
        _apply_numa(rank, local_rank)
    if aff is not None:
        start_placement(rank, local_rank, aff)


def _apply_numa(rank: int, local_rank: int) -> None:
    from vllm_torchtpu import envs

    mode = "numa"
    mine = my_chip_devices()
    nodes = {node for node, _ in mine}
    if len(nodes) != 1 or min(nodes) < 0:
        logger.warning("CPU pin skipped: rank %d chip devices %s", rank, mine)
        return
    node = nodes.pop()
    # Slot = this worker's device among the node's TPU devices, so the workers
    # sharing a node split its cores whatever their local ranks are.
    peers = [d for d in all_chip_devices() if d[0] == node]
    slots = max(1, len(peers))
    slot = peers.index(mine[0]) if mine[0] in peers else local_rank % slots
    cpus = plan(mode, node, slot, slots, envs.VLLM_TPU_CPU_PIN_RESERVE)
    n = pin_all_threads(cpus)
    logger.info(
        "CPU pin: rank %d local_rank %d node %d mode %s slot %d/%d cpus %s (%d threads)",
        rank,
        local_rank,
        node,
        mode,
        slot,
        slots,
        sorted(cpus),
        n,
    )


# ---------------------------------------------------------------------------
# q38 SV-PAIR: strict slice (R1-R6) and the EngineCore / API-server option.
# ---------------------------------------------------------------------------


class SlicePinError(RuntimeError):
    """VLLM_TPU_CPU_PIN=slice (or VLLM_TPU_CPU_PIN_ENGINE) refused to pin."""


def node_cpus(node: int) -> set[int]:
    return set(_cpulist(_read(f"/sys/devices/system/node/node{node}/cpulist")))


def skip_cpus() -> set[int]:
    """CPUs named by VLLM_TPU_CPU_PIN_SKIP_CPUS (q38 SERVE r0pin; empty when unset)."""
    from vllm_torchtpu import envs

    text = envs.VLLM_TPU_CPU_PIN_SKIP_CPUS.strip()
    return set(_cpulist(text)) if text else set()


def slice_cores(
    node: int, slots: int, reserve: int, skip: set[int] | None = None
) -> tuple[list[tuple[int, ...]], int]:
    """The node's physical cores and the cores per slot, checking R3 and R4.

    q38 SERVE r0pin: a physical core holding any CPU in ``skip`` (default:
    VLLM_TPU_CPU_PIN_SKIP_CPUS) is removed AFTER the cores per slot are fixed, so
    every slot keeps its size; the node's slices shift past the skipped core and
    the remainder (the engine reserve) shrinks by it. No slice or reserve holds a
    skipped core. Empty ``skip`` (the default) changes nothing.
    """
    cores = physical_cores(node)
    inside = node_cpus(node)
    for core in cores:
        if not set(core) <= inside:  # R4
            raise SlicePinError(
                f"R4: node {node} core {core} has SMT siblings outside the node's cpulist"
            )
    if slots < 1 or len(cores) - reserve < slots:  # R3
        raise SlicePinError(
            f"R3: node {node} has {len(cores)} physical cores for {slots} slots + "
            f"VLLM_TPU_CPU_PIN_RESERVE={reserve}"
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


def pin_exact(cpus: set[int], passes: int = 3) -> int:
    """Pin every thread to ``cpus`` and read every mask back (R6).

    A thread that exits while we walk is skipped. Threads created meanwhile by a
    thread not yet pinned are caught by the next pass. Any refused
    sched_setaffinity, or any read-back mask other than ``cpus`` after the last
    pass (for example a cgroup cpuset the kernel intersected with), raises.
    Returns the number of threads read back."""
    want = set(cpus)
    for _ in range(passes):
        for task in os.listdir("/proc/self/task"):
            tid = int(task)
            try:
                if os.sched_getaffinity(tid) != want:
                    os.sched_setaffinity(tid, want)
            except ProcessLookupError:
                continue
            except OSError as exc:
                raise SlicePinError(f"R6: sched_setaffinity({tid}) failed: {exc}") from exc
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
    raise SlicePinError(f"R6: {len(bad)} threads read back a mask other than the plan, e.g. {bad[:3]}")


def _apply_slice(rank: int, local_rank: int, reserve: int) -> None:
    mine = my_chip_devices()
    nodes = {node for node, _ in mine}
    if len(mine) != 1 or len(nodes) != 1 or min(nodes) < 0:  # R1
        raise SlicePinError(
            f"R1: rank {rank} must hold exactly one TPU device on one node, holds {mine}"
        )
    node = mine[0][0]
    peers = [d for d in all_chip_devices() if d[0] == node]
    if mine[0] not in peers:  # R2
        raise SlicePinError(f"R2: rank {rank} device {mine[0]} is not among node {node}'s {peers}")
    slots = len(peers)
    slot = peers.index(mine[0])
    _, per = slice_cores(node, slots, reserve)
    cpus = slice_plan(node, slot, slots, reserve)
    allowed = os.sched_getaffinity(0)
    if not cpus <= allowed:  # R5
        raise SlicePinError(
            f"R5: rank {rank} plan {sorted(cpus)} is not inside the allowed CPUs {sorted(allowed)}"
        )
    n = pin_exact(cpus)
    skipped = skip_cpus()
    if skipped:
        logger.info(
            "CPU pin skip: rank %d node %d VLLM_TPU_CPU_PIN_SKIP_CPUS=%s; plan holds none of them: %s",
            rank,
            node,
            sorted(skipped),
            not (cpus & skipped),
        )
    logger.info(
        "CPU pin: rank %d local_rank %d node %d mode slice slot %d/%d cores %d cpus %s "
        "(%d threads read back)",
        rank,
        local_rank,
        node,
        slot,
        slots,
        per,
        sorted(cpus),
        n,
    )


def engine_target() -> set[int] | None:
    """The CPUs VLLM_TPU_CPU_PIN_ENGINE asks for, or None when it is off."""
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
        want = None
    elif value.startswith("reserved:") and value[len("reserved:") :].isdigit():
        want = int(value[len("reserved:") :])
    else:
        raise SlicePinError(
            f"VLLM_TPU_CPU_PIN_ENGINE={value!r}: expected off, reserved or reserved:<node>"
        )
    per_node: dict[int, int] = {}
    for node, _ in all_chip_devices():
        if node >= 0:
            per_node[node] = per_node.get(node, 0) + 1
    if want is not None and want not in per_node:
        raise SlicePinError(f"VLLM_TPU_CPU_PIN_ENGINE: node {want} has no TPU devices ({per_node})")
    targets = sorted(per_node) if want is None else [want]
    if not targets:
        raise SlicePinError("VLLM_TPU_CPU_PIN_ENGINE: no TPU devices on this host")
    reserve = envs.VLLM_TPU_CPU_PIN_RESERVE
    cpus: set[int] = set()
    for node in targets:
        free = reserved_cpus(node, per_node[node], reserve)
        if not free:
            raise SlicePinError(f"VLLM_TPU_CPU_PIN_ENGINE: node {node} has no reserved cores")
        if not free <= node_cpus(node):
            raise SlicePinError(f"VLLM_TPU_CPU_PIN_ENGINE: reserved {sorted(free)} not on node {node}")
        cpus |= free
    return cpus


_ENGINE_PINNED = threading.Lock()
_ENGINE_DONE: dict[str, int] = {}


def pin_engine_process(role: str, cpus: set[int]) -> None:
    """Pin this whole process (every thread) to ``cpus`` once per role."""
    with _ENGINE_PINNED:
        if role in _ENGINE_DONE:
            return
        allowed = os.sched_getaffinity(0)
        if not cpus <= allowed:  # R5 for the process
            raise SlicePinError(f"R5: {role} target {sorted(cpus)} is not inside the allowed CPUs")
        n = pin_exact(cpus)
        _ENGINE_DONE[role] = os.getpid()
    logger.info("CPU pin engine: role=%s pid=%d cpus %s (%d threads read back)", role, os.getpid(), sorted(cpus), n)


def patch_engine_core_cpu_pin() -> None:
    """engine_core stage: pin the EngineCore process once its executor (and so its workers) is up.

    Same install shape as q38 SV-KNOB's patch_engine_core_for_host_knobs (core/host_knobs.py, credited): the wrapper
    runs after EngineCore.__init__, whose executor has spawned and warmed the workers (which have already pinned
    themselves), so they never inherit this mask. Off by default: nothing is imported or patched."""
    # VLLM_TPU_AFFINITY_ENGINE pins the process now, at engine-core start: each worker
    # it spawns is created on its own VLLM_TPU_AFFINITY_MAIN CPUs, so none inherits it.
    aff = affinity_config()
    if aff is not None and aff.engine is not None:
        pin_process("engine_core", aff.engine)
        return
    target = engine_target()
    if target is None:
        return
    if not target <= os.sched_getaffinity(0):  # R5, checked at startup
        raise SlicePinError(f"R5: engine_core target {sorted(target)} is not inside the allowed CPUs")
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_q38_cpu_pin_engine", False):
        return
    orig_init = EngineCore.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        pin_engine_process("engine_core", target)

    EngineCore.__init__ = __init__
    EngineCore._q38_cpu_pin_engine = True
    logger.info("VLLM_TPU_CPU_PIN_ENGINE: patched EngineCore.__init__ (target %s)", sorted(target))


def patch_api_server_cpu_pin() -> None:
    """platform_activation / worker_init: pin each API-server process at its first chat or completion request.

    Same hook as q38 SV-TTFT's api_loop_lag (OpenAIServingChat.create_chat_completion, credited), plus
    OpenAIServingCompletion.create_completion. By the first request the EngineCore process already exists, so it
    never inherits this mask. Off by default: nothing is imported or patched."""
    target = engine_target()
    if target is None:
        return
    if not target <= os.sched_getaffinity(0):  # R5, checked at startup
        raise SlicePinError(f"R5: api_server target {sorted(target)} is not inside the allowed CPUs")
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion

    for cls, name in ((OpenAIServingChat, "create_chat_completion"), (OpenAIServingCompletion, "create_completion")):
        orig = getattr(cls, name)
        if getattr(orig, "_q38_cpu_pin_api", False):
            continue

        def make(orig=orig):
            async def wrapped(self, *args, **kwargs):
                if "api_server" not in _ENGINE_DONE:
                    pin_engine_process("api_server", target)
                return await orig(self, *args, **kwargs)

            wrapped._q38_cpu_pin_api = True  # type: ignore[attr-defined]
            wrapped.__wrapped__ = orig  # type: ignore[attr-defined]
            return wrapped

        setattr(cls, name, make())
    logger.info(
        "VLLM_TPU_CPU_PIN_ENGINE: patched OpenAIServingChat.create_chat_completion and "
        "OpenAIServingCompletion.create_completion (target %s)",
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
# Thread names (comm, 15 characters) printed with their counts on the pools line.
POOL_LINE_TOP = 12
# Thread-count check period of the socket-thread scan, and the control-line schedule
# (seconds after the warmup-end pin, then every period; plus one a delay after the first
# socket threads are found).
SCAN_S = 2.0
CONTROL_DELAY_S = 60.0
CONTROL_PERIOD_S = 600.0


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


def pin_process(role: str, cpus: set[int]) -> None:
    """Pins every thread of this process to ``cpus`` (affinity_config checked them)."""
    n = pin_exact(cpus)
    logger.info(
        "CPU pin engine: role=%s pid=%d cpus %s (%d threads read back)",
        role,
        os.getpid(),
        sorted(cpus),
        n,
    )


def patch_worker_spawn_affinity() -> None:
    """engine_core stage: creates each worker process on its MAIN CPUs.

    The forking thread takes the rank's set for the length of make_worker_process and
    gets its own mask back after, so the child starts on those CPUs and first-touches
    its heap there. Off by default: nothing is imported or patched."""
    aff = affinity_config()
    if aff is None or aff.main is None:
        return
    from vllm.v1.executor.multiproc_executor import WorkerProc

    if getattr(WorkerProc, "_q38_affinity_spawn", False):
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
    WorkerProc._q38_affinity_spawn = True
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
    pin_process("api_server", aff.api)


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
