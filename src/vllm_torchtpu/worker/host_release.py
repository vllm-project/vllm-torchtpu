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
"""Opt-in host-memory release diagnostics and post-warmup cache file dropping.

``TPUWorker`` already releases free allocator pages after ``load_model`` and
clears compile artifact records, traced ``aot_autograd`` module refs, and free
heap pages after ``compile_or_warm_up_model``. When
``VLLM_TPU_WARMUP_HOST_RELEASE=1`` (default off), this module wraps those
existing callbacks to:

* run ``gc.collect()`` before releasing free host pages after ``load_model``;
* log per-rank ``HOSTRELEASE`` anonymous RSS and gperftools tcmalloc counters
  around load and warm-up;
* when ``VLLM_TPU_WARMUP_DROP_FILES=<dir>[:<dir>...]`` is set, synchronize via
  the worker barrier at the end of warm-up and delete regular non-``*.lock``
  files on local rank 0 before ``compile_or_warm_up_model`` returns.
"""

import ctypes
import gc
import os
import stat
import time
from collections.abc import Callable, Iterable

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_GIB = float(1 << 30)

# gperftools tcmalloc numeric properties (MallocExtension_GetNumericProperty).
_TCMALLOC_PROPS = (
    ("in_use", "generic.current_allocated_bytes"),
    ("heap", "generic.heap_size"),
    ("pageheap_free", "tcmalloc.pageheap_free_bytes"),
    ("unmapped", "tcmalloc.pageheap_unmapped_bytes"),
    ("central_free", "tcmalloc.central_cache_free_bytes"),
    ("transfer_free", "tcmalloc.transfer_cache_free_bytes"),
    ("thread_free", "tcmalloc.thread_cache_free_bytes"),
)
_TCMALLOC_FREE_KEYS = ("pageheap_free", "central_free", "transfer_free", "thread_free")


def enabled() -> bool:
    return envs.VLLM_TPU_WARMUP_HOST_RELEASE


def drop_dirs() -> list[str]:
    parts = (p.strip() for p in envs.VLLM_TPU_WARMUP_DROP_FILES.split(":"))
    return [p for p in parts if p]


def rss_anon_gib() -> float:
    """RssAnon of this process (/proc/self/status) in GiB; -1 if unreadable."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) * 1024 / _GIB
    except OSError:
        pass
    return -1.0


def allocator_stats(process: object | None = None) -> dict[str, float]:
    """tcmalloc's byte counters in GiB; empty when tcmalloc is not loaded."""
    proc = process if process is not None else ctypes.CDLL(None)
    getter = getattr(proc, "MallocExtension_GetNumericProperty", None)
    if getter is None:
        return {}
    out: dict[str, float] = {}
    value = ctypes.c_size_t(0)
    for key, prop in _TCMALLOC_PROPS:
        if getter(prop.encode(), ctypes.byref(value)):
            out[key] = value.value / _GIB
    return out


def _fmt_alloc(stats: dict[str, float]) -> str:
    if not stats:
        return "allocator stats n/a"
    free = sum(stats.get(k, 0.0) for k in _TCMALLOC_FREE_KEYS)
    return (
        f"tcmalloc in_use {stats.get('in_use', 0.0):.2f} free {free:.2f} "
        f"(pageheap {stats.get('pageheap_free', 0.0):.2f}) "
        f"unmapped {stats.get('unmapped', 0.0):.2f} GiB"
    )


def drop_files(dirs: Iterable[str]) -> tuple[int, int]:
    """Delete regular non-symlink files under ``dirs`` except ``*.lock``."""
    files = 0
    nbytes = 0
    for root_dir in dirs:
        for dirpath, _dirnames, filenames in os.walk(root_dir):
            for name in filenames:
                if name.endswith(".lock"):
                    continue
                path = os.path.join(dirpath, name)
                try:
                    st = os.lstat(path)
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    os.unlink(path)
                except OSError:
                    continue
                files += 1
                # A hard-linked file frees its blocks with its last link.
                if st.st_nlink <= 1:
                    nbytes += st.st_blocks * 512
    return files, nbytes


def after_load(
    rank: int,
    release: Callable[[], None],
    process: object | None = None,
) -> None:
    """Collect cyclic garbage, run ``release``, and log ``HOSTRELEASE`` stats."""
    proc = process if process is not None else ctypes.CDLL(None)
    rss0, alloc0 = rss_anon_gib(), allocator_stats(proc)
    gc.collect()
    release()
    rss1, alloc1 = rss_anon_gib(), allocator_stats(proc)
    logger.info(
        "HOSTRELEASE rank=%d phase=load rss_anon %.2f -> %.2f GiB; "
        "before: %s; after: %s",
        rank,
        rss0,
        rss1,
        _fmt_alloc(alloc0),
        _fmt_alloc(alloc1),
    )


def after_warmup(
    rank: int,
    local_rank: int,
    clear_artifacts: Callable[[], None],
    drop_refs: Callable[[], None],
    freeze: Callable[[], None],
    release: Callable[[], None],
    barrier: Callable[[], None] | None,
    process: object | None = None,
) -> None:
    """Run warm-up host cleanup steps, drop configured cache dirs, and log."""
    proc = process if process is not None else ctypes.CDLL(None)
    steps: list[str] = []
    t0 = time.perf_counter()
    rss0 = rss = rss_anon_gib()
    alloc0 = allocator_stats(proc)

    def note(what: str) -> None:
        nonlocal rss
        now = rss_anon_gib()
        steps.append(f"{what} {now - rss:+.2f}")
        rss = now

    clear_artifacts()
    note("artifacts")
    drop_refs()
    note("traced_refs")
    freeze()
    note("gc_freeze")
    release()
    note("release")

    dropped_files = ""
    dirs = drop_dirs()
    if dirs:
        if barrier is not None:
            barrier()
        if local_rank == 0:
            count, nbytes = drop_files(dirs)
            dropped_files = (
                f"; dropped {count} files, {nbytes / _GIB:.2f} GiB "
                f"from {':'.join(dirs)}"
            )

    logger.info(
        "HOSTRELEASE rank=%d phase=warmup rss_anon %.2f -> %.2f GiB (%s) "
        "in %.1f s; before: %s; after: %s%s",
        rank,
        rss0,
        rss,
        ", ".join(steps),
        time.perf_counter() - t0,
        _fmt_alloc(alloc0),
        _fmt_alloc(allocator_stats(proc)),
        dropped_files,
    )
