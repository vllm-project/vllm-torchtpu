# SPDX-License-Identifier: Apache-2.0
"""Host memory census of each server process (VLLM_TPU_HOST_CENSUS_S; every process).

Logging only. With ``VLLM_TPU_HOST_CENSUS_S=P`` (seconds, > 0) each process (API server, engine core, every
worker) runs one daemon thread that every P seconds logs a ``HOST census`` line about itself:

- ``/proc/self/smaps_rollup``: Rss, Pss and its anon / file / shmem parts, Anonymous, Locked, AnonHugePages, Swap.
- The allocator: with tcmalloc preloaded (the served image), its allocated bytes, heap size, page-heap free and
  unmapped bytes and cache free bytes; otherwise glibc ``mallinfo2`` (arena, mmap, used and free bytes).
- Python: ``gc.get_freeze_count()`` (objects frozen out of collection), ``gc.get_count()`` and
  ``sys.getallocatedblocks()`` (live pymalloc blocks).

Every ``VLLM_TPU_HOST_CENSUS_MAPS``-th line (default 6; 0 = never) also walks ``/proc/self/smaps`` and logs a
``HOST census maps`` line: resident memory by mapping, grouped by name (``[heap]``, ``[anon]`` for nameless
mappings, ``/dev/shm/*``, ``memfd:*``, device files, shared libraries and other files), the largest groups first
with their mapping count and largest single mapping. Nameless mappings are split by size (``[anon<1M]``,
``[anon1M]`` for pymalloc-sized arenas, ``[anon<64M]``, ``[anon<1G]``, ``[anon>=1G]``), which separates Python's
arenas, malloc's mmaps and large host buffers.

The engine core also logs ``HOST census node`` with the node's ``/proc/meminfo`` (MemTotal, MemAvailable,
Cached, Shmem, AnonPages, Mapped, Mlocked, HugePages, SUnreclaim), its cgroup's ``memory.stat`` (anon, file,
shmem, kernel, slab, sock) when readable, and the resident set of every process the pod's /proc shows.

With ``VLLM_TPU_HOST_CENSUS_STAGING_S=S`` (> 0) a P/D producer worker with bounded host staging
(QWEN4_EXP_PD_STAGING_LEASES) also samples the arena's free slots every S seconds (tpu_sync's
``pool_staging_summary_native``, one mutex-guarded read) and logs a ``HOST census staging`` line every P
seconds: the slots in lease on the tightest storage at p50 / p90 / p99 / max over the period, the fewest free
slots and how many samples found none free (a transfer then waits for a lease while its HBM blocks stay held).
Processes without a P/D producer stop sampling once they find none (or after an hour without a connector).

Reading smaps walks the process's page tables under its mmap lock (read side); with P in minutes the
cost is a few hundred ms of one background thread per process every few lines. Nothing here allocates device
memory or changes a code path.
"""

from __future__ import annotations

import ctypes
import gc
import os
import sys
import threading
import time
from collections import defaultdict

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_STARTED_PID: int | None = None
_ROLLUP_KEYS = (
    "Rss",
    "Pss",
    "Pss_Anon",
    "Pss_File",
    "Pss_Shmem",
    "Anonymous",
    "Locked",
    "AnonHugePages",
    "Swap",
)
_MEMINFO_KEYS = (
    "MemTotal",
    "MemAvailable",
    "MemFree",
    "Cached",
    "Buffers",
    "Shmem",
    "AnonPages",
    "Mapped",
    "Mlocked",
    "Unevictable",
    "SUnreclaim",
    "SReclaimable",
    "PageTables",
    "HugePages_Total",
    "HugePages_Free",
    "Hugepagesize",
)
_CGROUP_KEYS = ("anon", "file", "shmem", "kernel", "kernel_stack", "pagetables", "slab", "sock", "file_mapped")


class _Mallinfo2(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_size_t)
        for name in (
            "arena",
            "ordblks",
            "smblks",
            "hblks",
            "hblkhd",
            "usmblks",
            "fsmblks",
            "uordblks",
            "fordblks",
            "keepcost",
        )
    ]


_TCMALLOC_PROPS = (
    ("tc_allocated_mb", b"generic.current_allocated_bytes"),
    ("tc_heap_mb", b"generic.heap_size"),
    ("tc_pageheap_free_mb", b"tcmalloc.pageheap_free_bytes"),
    ("tc_unmapped_mb", b"tcmalloc.pageheap_unmapped_bytes"),
    ("tc_central_free_mb", b"tcmalloc.central_cache_free_bytes"),
    ("tc_thread_free_mb", b"tcmalloc.current_total_thread_cache_bytes"),
)


def _tcmalloc() -> str | None:
    """gperftools tcmalloc's numeric properties when it is the process's allocator (the served image
    preloads libtcmalloc.so.4), else None."""
    try:
        fn = ctypes.CDLL(None).MallocExtension_GetNumericProperty
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    fn.restype = ctypes.c_int
    parts = []
    for name, prop in _TCMALLOC_PROPS:
        value = ctypes.c_size_t(0)
        if fn(prop, ctypes.byref(value)):
            parts.append(f"{name}={value.value >> 20}")
    return " ".join(parts) or None


def _mallinfo() -> str:
    tc = _tcmalloc()
    if tc is not None:
        return tc
    try:
        libc = ctypes.CDLL("libc.so.6")
        fn = libc.mallinfo2
    except (OSError, AttributeError):
        return "malloc=n/a"
    fn.restype = _Mallinfo2
    m = fn()
    mb = 1 << 20
    return (
        f"malloc_arena_mb={m.arena // mb} malloc_mmap_mb={m.hblkhd // mb} malloc_used_mb={m.uordblks // mb} "
        f"malloc_free_mb={m.fordblks // mb} malloc_mmaps={m.hblks}"
    )


def read_kv_kb(path: str, keys) -> dict[str, int]:
    """``Key: value kB`` lines of a /proc file, for ``keys``; missing keys are left out."""
    want = set(keys)
    out: dict[str, int] = {}
    try:
        with open(path) as f:
            for line in f:
                name, _, rest = line.partition(":")
                if name in want:
                    fields = rest.split()
                    if fields:
                        out[name] = int(fields[0])
    except OSError:
        pass
    return out


def _rollup() -> str:
    vals = read_kv_kb("/proc/self/smaps_rollup", _ROLLUP_KEYS)
    return " ".join(f"{k}_mb={vals[k] // 1024}" for k in _ROLLUP_KEYS if k in vals) or "rollup=n/a"


def map_group(name: str, size_kb: int) -> str:
    """Census group of one mapping, from its pathname (empty for nameless) and size."""
    if not name:
        if size_kb < 1024:
            return "[anon<1M]"
        if size_kb == 1024:
            return "[anon1M]"
        if size_kb < 64 * 1024:
            return "[anon<64M]"
        if size_kb < 1024 * 1024:
            return "[anon<1G]"
        return "[anon>=1G]"
    if name.startswith("["):
        return name.split(":")[0] + ("]" if ":" in name else "")
    if name.startswith("/dev/shm/"):
        return "/dev/shm/" + name[len("/dev/shm/") :].split(".")[0][:40]
    if name.startswith("memfd:"):
        return name.split(" ")[0][:48]
    if name.startswith("/dev/"):
        return name
    base = os.path.basename(name.split(" ")[0])
    if ".so" in base:
        return "lib:" + base[:48]
    return "file:" + base[:48]


def parse_smaps(lines) -> dict[str, list[int]]:
    """group -> [rss_kb, pss_kb, anon_kb, mappings, largest_rss_kb] from smaps text lines."""
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    current = None
    size_kb = 0
    rss_kb = 0
    for line in lines:
        head = line.split(None, 1)[0] if line.strip() else ""
        if "-" in head and not head.endswith(":"):
            parts = line.split(None, 5)
            name = parts[5].strip() if len(parts) > 5 else ""
            start, _, end = parts[0].partition("-")
            try:
                size_kb = (int(end, 16) - int(start, 16)) // 1024
            except ValueError:
                size_kb = 0
            current = groups[map_group(name, size_kb)]
            current[3] += 1
            continue
        if current is None:
            continue
        key = head[:-1]
        if key == "Rss":
            rss_kb = int(line.split()[1])
            current[0] += rss_kb
            current[4] = max(current[4], rss_kb)
        elif key == "Pss":
            current[1] += int(line.split()[1])
        elif key == "Anonymous":
            current[2] += int(line.split()[1])
    return groups


def _maps_line(top: int = 14) -> str:
    try:
        with open("/proc/self/smaps") as f:
            groups = parse_smaps(f)
    except OSError as exc:
        return f"maps=n/a ({exc})"
    total = sum(g[0] for g in groups.values())
    ranked = sorted(groups.items(), key=lambda kv: kv[1][0], reverse=True)
    shown = [
        f"{name}={g[0] // 1024}mb(pss={g[1] // 1024} anon={g[2] // 1024} n={g[3]} max={g[4] // 1024})"
        for name, g in ranked[:top]
    ]
    rest = sum(g[0] for _, g in ranked[top:])
    return f"rss_mb={total // 1024} " + " ".join(shown) + f" rest_mb={rest // 1024} groups={len(groups)}"


def _node_line() -> str:
    mem = read_kv_kb("/proc/meminfo", _MEMINFO_KEYS)
    mem_part = " ".join(
        f"{k}={mem[k] // 1024 if k not in ('HugePages_Total', 'HugePages_Free') else mem[k]}"
        for k in _MEMINFO_KEYS
        if k in mem
    )
    cg = {}
    try:
        with open("/sys/fs/cgroup/memory.stat") as f:
            for line in f:
                name, _, value = line.partition(" ")
                if name in _CGROUP_KEYS:
                    cg[name] = int(value) >> 20
    except OSError:
        pass
    cg_part = " ".join(f"cg_{k}={cg[k]}" for k in _CGROUP_KEYS if k in cg) or "cg=n/a"
    procs = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/statm") as f:
                rss_pages = int(f.read().split()[1])
            with open(f"/proc/{pid}/comm") as f:
                comm = f.read().strip()
        except (OSError, ValueError, IndexError):
            continue
        procs.append((rss_pages * os.sysconf("SC_PAGE_SIZE") >> 20, pid, comm))
    procs.sort(reverse=True)
    proc_part = ",".join(f"{c}:{p}={r}" for r, p, c in procs[:24])
    return f"HOST census node (MiB) {mem_part} {cg_part} procs_rss_mb[{proc_part}] nprocs={len(procs)}"


def _role() -> str:
    try:
        import multiprocessing

        return multiprocessing.current_process().name
    except Exception:
        return "?"


def census_once(n: int, maps_every: int, node: bool) -> None:
    gen = gc.get_count()
    logger.info(
        "HOST census n=%d pid=%d role=%s t=%.1f %s %s gc_frozen=%d gc_count=%s pymalloc_blocks=%d threads=%d",
        n,
        os.getpid(),
        _role(),
        time.time(),
        _rollup(),
        _mallinfo(),
        gc.get_freeze_count(),
        "/".join(str(c) for c in gen),
        sys.getallocatedblocks(),
        threading.active_count(),
    )
    if maps_every > 0 and n % maps_every == 0:
        logger.info("HOST census maps n=%d pid=%d role=%s %s", n, os.getpid(), _role(), _maps_line())
    if node:
        logger.info("%s", _node_line())


def _loop(period: float, maps_every: int, node: bool) -> None:
    n = 0
    while True:
        time.sleep(period)
        n += 1
        try:
            census_once(n, maps_every, node)
        except Exception:
            logger.exception("HOST census failed; census off in this process.")
            return


def _staging_impl():
    """The native tpu_sync manager of this process's P/D connector worker, or None."""
    from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group

    if not has_kv_transfer_group():
        return None
    connector = get_kv_transfer_group()
    for candidate in (connector, *(getattr(connector, "_connectors", None) or ())):
        engine = getattr(getattr(candidate, "connector_worker", None), "_raiden_transfer_engine", None)
        impl = getattr(engine, "_impl", None)
        if impl is not None and hasattr(impl, "pool_staging_summary_native"):
            return impl
    return None


class StagingWindow:
    """Occupancy of the bounded P/D staging arena over one census period, from free-slot samples.

    Each sample takes the bounded storage with the fewest free slots; ``used`` is its slots in lease."""

    def __init__(self) -> None:
        self.used: list[int] = []
        self.slots = 0
        self.storages = 0
        self.min_free: int | None = None
        self.zero_free = 0

    def add(self, summary: dict) -> bool:
        bounded = [s for s in summary.get("storages", ()) if s.get("bounded")]
        if not bounded:
            return False
        tight = min(bounded, key=lambda s: (int(s["free_slots"]) / max(1, int(s["num_slots"])), int(s["free_slots"])))
        free, slots = int(tight["free_slots"]), int(tight["num_slots"])
        self.used.append(slots - free)
        self.slots = slots
        self.storages = len(bounded)
        self.min_free = free if self.min_free is None else min(self.min_free, free)
        self.zero_free += free == 0
        return True

    def line(self, n: int) -> str:
        used = sorted(self.used)
        q = lambda f: used[min(len(used) - 1, int(f * len(used)))] if used else 0  # noqa: E731
        return (
            f"HOST census staging n={n} pid={os.getpid()} role={_role()} slots={self.slots} "
            f"storages={self.storages} samples={len(used)} used_p50={q(0.5)} used_p90={q(0.9)} "
            f"used_p99={q(0.99)} used_max={used[-1] if used else 0} min_free={self.min_free} "
            f"zero_free={self.zero_free}"
        )


def _staging_loop(period: float, sample_s: float) -> None:
    give_up = time.monotonic() + 3600.0
    impl = None
    while impl is None:
        time.sleep(sample_s)
        impl = _staging_impl()
        if impl is None and time.monotonic() > give_up:
            return
    window, n, next_line = StagingWindow(), 0, time.monotonic() + period
    while True:
        time.sleep(sample_s)
        try:
            if not window.add(dict(impl.pool_staging_summary_native())):
                logger.info("HOST census staging: no bounded staging storage in this process; sampling off.")
                return
            if time.monotonic() >= next_line:
                n += 1
                logger.info("%s", window.line(n))
                window, next_line = StagingWindow(), next_line + period
        except Exception:
            logger.exception("HOST census staging failed; sampling off in this process.")
            return


def _start(node: bool) -> None:
    global _STARTED_PID
    period = float(envs.VLLM_TPU_HOST_CENSUS_S)
    if period <= 0 or _STARTED_PID == os.getpid():
        return
    _STARTED_PID = os.getpid()
    maps_every = int(envs.VLLM_TPU_HOST_CENSUS_MAPS)
    threading.Thread(
        target=_loop, args=(period, maps_every, node), name="host-census", daemon=True
    ).start()
    sample_s = float(envs.VLLM_TPU_HOST_CENSUS_STAGING_S)
    if sample_s > 0 and not node:
        threading.Thread(
            target=_staging_loop, args=(period, sample_s), name="host-census-staging", daemon=True
        ).start()
    logger.info(
        "Applied TPU patch: host memory census every %g s, maps every %d lines%s (VLLM_TPU_HOST_CENSUS_S).",
        period,
        maps_every,
        ", node lines" if node else "",
    )


def start_host_census() -> None:
    """Starts this process's census thread (not the engine core's node lines); nothing unless
    VLLM_TPU_HOST_CENSUS_S > 0."""
    _start(False)


def start_host_census_engine_core() -> None:
    """The engine core's census thread, with the node lines."""
    global _STARTED_PID
    if float(envs.VLLM_TPU_HOST_CENSUS_S) <= 0:
        return
    if _STARTED_PID == os.getpid():
        # Started without node lines at an earlier stage of this process: add a node-only thread.
        period = float(envs.VLLM_TPU_HOST_CENSUS_S)

        def node_loop() -> None:
            while True:
                time.sleep(period)
                try:
                    logger.info("%s", _node_line())
                except Exception:
                    logger.exception("HOST census node failed; node lines off.")
                    return

        threading.Thread(target=node_loop, name="host-census-node", daemon=True).start()
        return
    _start(True)
