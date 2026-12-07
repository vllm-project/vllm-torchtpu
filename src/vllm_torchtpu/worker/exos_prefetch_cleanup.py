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
"""Cross-rank-safe Exos tmpfs model-prefetch cleanup before KV host-tier alloc.

When Exos prefetches a checkpoint into ``/dev/shm/exos-model-prefetch-<role>``
and ``--map-dir ./src`` shadows site-packages, the recipe's runtime patch to
``tpu_worker.py`` may not apply to the mapped tree. Without synchronous cleanup
after ``load_model()`` finishes on *all* PP/TP ranks, ~185.6 GB stays pinned in
tmpfs while ``TPURaidenOffloadingConnector`` allocates ``PREFILL_HOST_TIER_BYTES``.

Guarded by ``VLLM_TPU_UNLINK_EXOS_PREFETCH_AFTER_LOAD`` (default-OFF).
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import shutil
import time
from collections.abc import Callable

from vllm_torchtpu import envs

logger = logging.getLogger(__name__)

EXOS_PREFETCH_ENV_VAR = "EXOS_MODEL_PREFETCH_DIR"
EXOS_PREFETCH_DIR_PREFIX = "/dev/shm/exos-model-prefetch"


def is_safe_exos_prefetch_dir(
    path: str | None,
    *,
    _allowed_prefix: str = EXOS_PREFETCH_DIR_PREFIX,
) -> bool:
    """Return True iff ``path`` strictly targets an Exos model-prefetch dir.

    Rejects empty strings, relative paths, parent-directory traversal, symlinks
    escaping the prefix, and ``/dev/shm`` itself.
    """
    if not path or not isinstance(path, str):
        return False
    raw = path.strip()
    if not raw or not os.path.isabs(raw) or os.path.islink(raw):
        return False
    prefix = os.path.normpath(_allowed_prefix)
    norm = os.path.normpath(raw)
    real_prefix = os.path.realpath(prefix)
    real = os.path.realpath(raw)

    def _matches(candidate: str, base: str) -> bool:
        return (
            candidate == base
            or candidate.startswith(base + "-")
            or candidate.startswith(base + os.sep)
        )

    return _matches(norm, prefix) and _matches(real, real_prefix)


def _read_mem_available_mb() -> float:
    """Return host ``MemAvailable`` in MiB from ``/proc/meminfo`` (0.0 on error)."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def release_free_host_heap() -> None:
    """Return freed Python/C++ allocator pages to the OS before KV host alloc."""
    gc.collect()
    try:
        process = ctypes.CDLL(None)
        if hasattr(process, "MallocExtension_ReleaseFreeMemory"):
            process.MallocExtension_ReleaseFreeMemory()
            logger.info("Released free host heap via tcmalloc.")
        elif hasattr(process, "malloc_trim"):
            process.malloc_trim(0)
            logger.info("Released free host heap via glibc malloc_trim.")
    except Exception:
        logger.debug("Host heap release skipped.", exc_info=True)


def _get_default_cpu_barrier() -> Callable[[], None] | None:
    """Return a CPU process-group barrier across all model-parallel ranks."""
    try:
        import torch.distributed as dist
        from vllm.distributed.parallel_state import (
            get_world_group,
            model_parallel_is_initialized,
        )

        if dist.is_initialized() and model_parallel_is_initialized():
            world = get_world_group()
            if world.world_size > 1:
                cpu_group = getattr(world, "cpu_group", None)
                return lambda: dist.barrier(group=cpu_group)
    except Exception:
        logger.debug("CPU barrier unavailable during Exos prefetch cleanup.")
    return None


def cleanup_exos_prefetch_after_load(
    *,
    local_rank: int | None = None,
    use_dist_barrier: bool = True,
    barrier_fn: Callable[[], None] | None = None,
    release_heap_fn: Callable[[], None] | None = None,
    wait_timeout_s: float = 300.0,
    poll_interval_s: float = 0.05,
    _allowed_prefix: str = EXOS_PREFETCH_DIR_PREFIX,
) -> bool:
    """Synchronously unlink ``EXOS_MODEL_PREFETCH_DIR`` and trim host heap.

    Safe across PP/TP ranks:
    - No-op when ``VLLM_TPU_UNLINK_EXOS_PREFETCH_AFTER_LOAD`` is off (default).
    - Validates ``EXOS_MODEL_PREFETCH_DIR`` strictly matches
      ``/dev/shm/exos-model-prefetch*``.
    - Executes a pre-unlink barrier across ranks (when ``use_dist_barrier`` is
      True and a distributed CPU barrier or ``barrier_fn`` is available) so
      rank 0 never deletes safetensors while peer ranks are still loading.
    - Only ``local_rank == 0`` removes the directory; peer ranks synchronize on
      a post-unlink barrier (or poll until removal finishes when no barrier is
      active).
    - Runs ``gc.collect()`` + host heap release on every rank strictly before
      KV cache / host-tier allocation.

    Returns True if the prefetch directory was removed by this call.
    """
    if not envs.VLLM_TPU_UNLINK_EXOS_PREFETCH_AFTER_LOAD:
        return False

    prefetch_dir = os.environ.get(EXOS_PREFETCH_ENV_VAR, "").strip()
    if not prefetch_dir:
        return False

    if not is_safe_exos_prefetch_dir(prefetch_dir, _allowed_prefix=_allowed_prefix):
        logger.warning(
            "Refusing to unlink unsafe %s=%r (must match %s*)",
            EXOS_PREFETCH_ENV_VAR,
            prefetch_dir,
            _allowed_prefix,
        )
        return False

    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0") or 0)

    active_barrier = barrier_fn
    if active_barrier is None and use_dist_barrier:
        active_barrier = _get_default_cpu_barrier()

    # Pre-unlink barrier: guarantees every PP/TP rank finished load_model()
    # before local_rank 0 unlinks any prefetched shard files.
    if active_barrier is not None:
        active_barrier()

    mem_before_mb = _read_mem_available_mb() if local_rank == 0 else 0.0
    if local_rank == 0:
        logger.info(
            "[exos-prefetch] pre-unlink MemAvailable=%.1f MiB (%.2f GiB) dir=%s",
            mem_before_mb,
            mem_before_mb / 1024.0,
            prefetch_dir,
        )

    removed = False
    if local_rank == 0:
        if os.path.isdir(prefetch_dir):
            t0 = time.monotonic()
            shutil.rmtree(prefetch_dir, ignore_errors=True)
            elapsed = time.monotonic() - t0
            removed = not os.path.exists(prefetch_dir)
            logger.info(
                "[exos-prefetch] synchronously removed %s before KV allocation "
                "(%.2fs, removed=%s)",
                prefetch_dir,
                elapsed,
                removed,
            )
    elif active_barrier is None:
        deadline = time.monotonic() + max(0.0, wait_timeout_s)
        while os.path.isdir(prefetch_dir) and time.monotonic() < deadline:
            time.sleep(poll_interval_s)

    # Post-unlink barrier: guarantees tmpfs pages are freed before any rank
    # begins determine_available_memory() / PREFILL_HOST_TIER_BYTES allocation.
    if active_barrier is not None:
        active_barrier()

    if release_heap_fn is not None:
        gc.collect()
        release_heap_fn()
    else:
        release_free_host_heap()

    if local_rank == 0:
        mem_after_mb = _read_mem_available_mb()
        logger.info(
            "[exos-prefetch] post-unlink MemAvailable=%.1f MiB "
            "(%.2f GiB, delta=%+.1f MiB) removed=%s",
            mem_after_mb,
            mem_after_mb / 1024.0,
            mem_after_mb - mem_before_mb,
            removed,
        )

    return removed
