# SPDX-License-Identifier: Apache-2.0
"""Returns the host memory that loading and warm-up leave behind (q38 exostier).

``VLLM_TPU_WARMUP_HOST_RELEASE=1`` (default off) turns on, in every worker:

* after ``load_model``: the expert stager's pooled host stand-ins are dropped
  (``model_loader_patches.ExpertParamStager.flush_all``) and the allocator's
  free pages go back to the OS;
* at the end of ``compile_or_warm_up_model``: torch's record of every compile
  artifact (``CacheArtifactManager``, read only by ``save_cache_artifacts``,
  which vLLM never calls) is cleared, the traced modules aot_autograd leaves on
  compiled forwards are dropped before ``freeze_gc_heap``'s collection, and the
  allocator's free pages go back to the OS.

``VLLM_TPU_WARMUP_DROP_FILES=<dir>[:<dir>...]`` (default empty): once every
rank has warmed up, local rank 0 deletes the regular files under these
directories, lock files excepted (the compile caches in a RAM-backed
/dev/shm). It runs before ``compile_or_warm_up_model`` returns, so before the
engine builds the scheduler whose offload controller the host tiers register
with. A later lookup that misses compiles anew.

Both are host-only and stay out of the compile key
(``tpu_compiler._TPU_COMPILE_ENV_IGNORED``). Each step logs one
``HOSTRELEASE`` line per rank with the process's anonymous RSS and, under
tcmalloc, the allocator's in-use and free bytes.
"""

import ctypes
import gc
import os
import time
import types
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

# Attributes torch's aot_module_simplified hangs on the forward it returns
# (https://github.com/pytorch/pytorch/issues/206390).
_AOT_TRACED_MODULE_ATTRS = ("zero_grad", "named_parameters", "named_buffers")


def enabled() -> bool:
    return envs.VLLM_TPU_WARMUP_HOST_RELEASE


def drop_dirs() -> list[str]:
    parts = (p.strip() for p in envs.VLLM_TPU_WARMUP_DROP_FILES.split(":"))
    return [p for p in parts if p]


def _process() -> ctypes.CDLL:
    return ctypes.CDLL(None)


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


def allocator_stats(process: ctypes.CDLL | None = None) -> dict[str, float]:
    """tcmalloc's byte counters in GiB; empty when tcmalloc is not loaded."""
    process = process if process is not None else _process()
    getter = getattr(process, "MallocExtension_GetNumericProperty", None)
    if getter is None:
        return {}
    out: dict[str, float] = {}
    value = ctypes.c_size_t(0)
    for key, prop in _TCMALLOC_PROPS:
        if getter(prop.encode(), ctypes.byref(value)):
            out[key] = value.value / _GIB
    return out


def release_free_heap(process: ctypes.CDLL | None = None) -> str:
    """Returns the allocator's free pages to the OS; names the allocator."""
    process = process if process is not None else _process()
    if hasattr(process, "MallocExtension_ReleaseFreeMemory"):
        process.MallocExtension_ReleaseFreeMemory()
        return "tcmalloc"
    if hasattr(process, "malloc_trim"):
        process.malloc_trim(0)
        return "glibc"
    return "none"


def _fmt_alloc(stats: dict[str, float]) -> str:
    if not stats:
        return "allocator stats n/a"
    free = sum(stats.get(k, 0.0) for k in _TCMALLOC_FREE_KEYS)
    return (
        f"tcmalloc in_use {stats.get('in_use', 0.0):.2f} free {free:.2f} "
        f"(pageheap {stats.get('pageheap_free', 0.0):.2f}) "
        f"unmapped {stats.get('unmapped', 0.0):.2f} GiB"
    )


def drop_traced_module_refs() -> int:
    """Drops the traced modules aot_autograd leaves on compiled forwards.

    ``aot_module_simplified`` hangs the traced GraphModule's ``zero_grad``,
    ``named_parameters`` and ``named_buffers`` on the forward it returns, and
    Dynamo's ``disable()`` wrapper copies them along. Inference never calls
    them, but they keep every compile-time graph, with its fake tensors, in
    host memory for the life of the worker.
    """
    dropped = 0
    for obj in gc.get_objects():
        # type(), not isinstance(): isinstance() reads __class__, which some
        # deprecated torch objects turn into a warning.
        if type(obj) is not types.FunctionType or not obj.__qualname__.endswith(
            "aot_module_simplified.<locals>.forward"
        ):
            continue
        attrs = obj.__dict__
        for name in _AOT_TRACED_MODULE_ATTRS:
            if name in attrs:
                del attrs[name]
                dropped += 1
    return dropped


def clear_compile_artifact_record() -> bool:
    """Clears torch's in-memory record of compile artifacts; False if absent."""
    try:
        from torch.compiler._cache import CacheArtifactManager
    except ImportError:
        return False
    CacheArtifactManager.clear()
    return True


def drop_files(dirs: Iterable[str]) -> tuple[int, int]:
    """Deletes regular files under ``dirs`` except ``*.lock``: (files, bytes)."""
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
                    if not os.path.isfile(path) or os.path.islink(path):
                        continue
                    os.unlink(path)
                except OSError:
                    continue
                files += 1
                # A hard-linked file frees its blocks with its last link.
                if st.st_nlink <= 1:
                    nbytes += st.st_blocks * 512
    return files, nbytes


def after_load(rank: int, process: ctypes.CDLL | None = None) -> None:
    """Returns the pages weight loading freed to the OS (the stager's pool is
    dropped by ``flush_all`` under the same switch)."""
    if not enabled():
        return
    process = process if process is not None else _process()
    rss0, alloc0 = rss_anon_gib(), allocator_stats(process)
    gc.collect()
    how = release_free_heap(process)
    rss1, alloc1 = rss_anon_gib(), allocator_stats(process)
    logger.info(
        "HOSTRELEASE rank=%d phase=load release=%s rss_anon %.2f -> %.2f GiB; "
        "before: %s; after: %s",
        rank,
        how,
        rss0,
        rss1,
        _fmt_alloc(alloc0),
        _fmt_alloc(alloc1),
    )


def after_warmup(
    rank: int,
    local_rank: int,
    freeze: Callable[[], None],
    barrier: Callable[[], None] | None,
    process: ctypes.CDLL | None = None,
) -> None:
    """Frees what warm-up no longer needs, then freezes the GC heap.

    ``freeze`` is the worker's ``freeze_gc_heap`` (its full collection frees
    the graphs the dropped references held); it runs whether or not the switch
    is on. ``barrier`` waits for every rank of the engine and is called only
    when there are files to drop.
    """
    if not enabled():
        freeze()
        return
    process = process if process is not None else _process()
    steps: list[str] = []
    t0 = time.perf_counter()
    rss = rss_anon_gib()
    rss0 = rss
    alloc0 = allocator_stats(process)

    def note(what: str) -> None:
        nonlocal rss
        now = rss_anon_gib()
        steps.append(f"{what} {now - rss:+.2f}")
        rss = now

    cleared = clear_compile_artifact_record()
    note("artifacts" if cleared else "artifacts(n/a)")
    dropped = drop_traced_module_refs()
    note(f"traced_refs({dropped})")
    freeze()
    note("gc_freeze")
    how = release_free_heap(process)
    note(f"release({how})")
    dropped_files = ""
    dirs = drop_dirs()
    if dirs:
        if barrier is not None:
            barrier()
        if local_rank == 0:
            n, b = drop_files(dirs)
            dropped_files = (
                f"; dropped {n} files, {b / _GIB:.2f} GiB from {':'.join(dirs)}"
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
        _fmt_alloc(allocator_stats(process)),
        dropped_files,
    )
