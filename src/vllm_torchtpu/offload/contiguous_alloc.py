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
"""Hand out fresh KV blocks as runs of consecutive ids for the offload tier.

Raiden moves a run of blocks consecutive on host and device as one copy per
KV array (`raiden_store._dma_order`). vLLM's block pool hands out the oldest
free blocks, which after some churn are scattered ids, so a load into them or
a later store of them pays a copy every few blocks and parks the TPU's
in-order queue that much longer. `install` makes the pool pick, among the
oldest few multiples of the request, the longest runs of consecutive ids:
eviction stays among the oldest free blocks, only their order changes.
`patch_block_pool` (a `patch_registry` entry) wraps vLLM's
`BlockPool.get_new_blocks` once per process; the wrapper changes only pools
that the Raiden offload scheduler binds with `install`, which it does when
`TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR` is above 1 (off by default). Any
other pool goes straight to vLLM's method, unless `VLLM_TPU_KV_ALLOC_ASCENDING`
is set: then every pool's fresh blocks come back sorted by id (a bound pool's
already do).

`VLLM_TPU_KV_ALLOC_RUN_WINDOW=W` (W >= 1; 0 = off, the default) extends the
run pick to every unbound pool: a request for n >= `RUN_MIN_BLOCKS` blocks
takes them through `oldest_runs` among the oldest ceil(W * n) free blocks
(implies the ascending order). Smaller requests just come back sorted.

Why ascending order matters without a scan: vLLM frees a request's blocks tail
first and pops new ones from the head of the free queue, so a run of
consecutive ids freed together comes back reversed. A KV transfer into such
pages (a P/D receive, a host-tier load) is then one DMA per page instead of
one per run, because the destination ids never ascend with the host staging
slots. Sorting what `get_new_blocks` pops changes only the order of a
request's block table, never which blocks are taken (the eviction order).
"""

from __future__ import annotations

import functools
import itertools
import math
import weakref
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The scan depth cap without lazy offload; under lazy offload the scheduler
# passes its lazy window, so a block is never handed out unseen by the scan.
DEFAULT_MAX_SCAN = 1024

# VLLM_TPU_KV_ALLOC_ASCENDING, read once by `patch_block_pool`.
_ascending = False

# VLLM_TPU_KV_ALLOC_RUN_WINDOW, read once by `patch_block_pool` (0 = off).
_run_window = 0.0

# Below this a transfer is small enough that its DMA count does not matter
# (VLLM_TPU_KV_ALLOC_RUN_WINDOW leaves such requests in vLLM's order, sorted).
RUN_MIN_BLOCKS = 32

# Pools bound by `install`, each with its (scan_factor, max_scan).
_bound_pools: weakref.WeakKeyDictionary[Any, tuple[int, int]] = (
    weakref.WeakKeyDictionary()
)


def ascending_runs(block_ids: Any) -> int:
    """Number of maximal runs of consecutive ascending ids (0 for none)."""
    runs = 0
    prev = None
    for block_id in block_ids:
        if prev is None or block_id != prev + 1:
            runs += 1
        prev = block_id
    return runs


def oldest_runs(queue: Any, num_blocks: int, scan: int) -> list | None:
    """`num_blocks` free blocks from the first `scan` of `queue` (oldest
    first), taken as the longest runs of consecutive block ids, in id order.

    Evicts no more prefix-cache entries than taking the oldest `num_blocks`
    would: the pool puts empty blocks first on purpose, so cached blocks are
    taken only up to the count among the oldest `num_blocks`. None when the
    scan finds no more than `num_blocks` blocks.
    """
    candidates = list(itertools.islice(queue.iter_blocks_after(None), scan))
    if len(candidates) <= num_blocks:
        return None
    cached_budget = sum(b.block_hash is not None for b in candidates[:num_blocks])
    by_id = sorted(candidates, key=lambda b: b.block_id)
    runs: list[list] = []
    for b in by_id:
        if runs and b.block_id == runs[-1][-1].block_id + 1:
            runs[-1].append(b)
        else:
            runs.append([b])
    # Longest first; a stable sort keeps lower ids first among equals.
    runs.sort(key=len, reverse=True)
    chosen: list = []
    taken: set[int] = set()

    def take(b) -> bool:
        nonlocal cached_budget
        if b.block_hash is not None:
            if cached_budget == 0:
                return False
            cached_budget -= 1
        chosen.append(b)
        taken.add(b.block_id)
        return True

    for run in runs:
        for b in run:
            if len(chosen) == num_blocks or not take(b):
                break
    # Top up in LRU order: the oldest `num_blocks` alone fit the budget.
    for b in candidates:
        if len(chosen) == num_blocks:
            break
        if b.block_id not in taken:
            take(b)
    chosen.sort(key=lambda b: b.block_id)
    return chosen


def patch_block_pool() -> None:
    """Wrap vLLM's `BlockPool.get_new_blocks` so a pool bound by `install`
    hands out its fresh blocks through `oldest_runs`, and, with
    VLLM_TPU_KV_ALLOC_ASCENDING, every other pool hands out the blocks vLLM
    picked sorted by id.

    The chosen blocks are moved to the head of the free queue and vLLM's own
    `get_new_blocks` pops them, so its bookkeeping (cache eviction, reuse
    watchers, ref counts, metrics) is unchanged. A request of n blocks looks
    at the oldest min(scan_factor * n, max(n, max_scan)) free blocks. Pools
    never bound go straight to vLLM's method. Applied at engine-core startup
    by `patch_registry.py`.
    """
    # TODO(https://github.com/vllm-project/vllm/issues/71729): Remove this
    # patch once the pinned vLLM has a BlockPool allocation-order hook; pass
    # `oldest_runs` through it.
    from vllm.v1.core.block_pool import BlockPool

    global _ascending, _run_window
    if BlockPool.__dict__.get("_tpu_contiguous_alloc_patch", False):
        return
    from vllm_torchtpu import envs

    window = float(envs.VLLM_TPU_KV_ALLOC_RUN_WINDOW)
    if window and not (math.isfinite(window) and window >= 1):
        raise ValueError(
            f"VLLM_TPU_KV_ALLOC_RUN_WINDOW must be 0 (off) or >= 1, got {window}"
        )
    _run_window = window
    # The run window implies the ascending order.
    _ascending = bool(envs.VLLM_TPU_KV_ALLOC_ASCENDING) or bool(_run_window)
    if _ascending:
        logger.info(
            "contiguous_alloc: fresh KV blocks handed out by ascending id "
            "(run window %s for >= %d blocks)",
            _run_window or "off",
            RUN_MIN_BLOCKS,
        )
    pool_get_new_blocks = BlockPool.get_new_blocks

    @functools.wraps(pool_get_new_blocks)
    def get_new_blocks(self, num_blocks: int) -> list:
        bound = _bound_pools.get(self)
        if bound is not None and 1 < num_blocks <= self.get_num_free_blocks():
            scan_factor, max_scan = bound
            scan = min(scan_factor * num_blocks, max(num_blocks, max_scan))
            queue = self.free_block_queue
            chosen = oldest_runs(queue, num_blocks, scan)
            if chosen is not None:
                for b in chosen:
                    queue.remove(b)
                queue.prepend_n(chosen)
                return pool_get_new_blocks(self, num_blocks)
        elif (
            bound is None
            and _run_window
            and RUN_MIN_BLOCKS <= num_blocks <= self.get_num_free_blocks()
        ):
            scan = min(
                self.get_num_free_blocks(), math.ceil(_run_window * num_blocks)
            )
            queue = self.free_block_queue
            chosen = oldest_runs(queue, num_blocks, scan)
            if chosen is not None:
                for b in chosen:
                    queue.remove(b)
                queue.prepend_n(chosen)
                blocks = pool_get_new_blocks(self, num_blocks)
                blocks.sort(key=lambda b: b.block_id)
                return blocks
        blocks = pool_get_new_blocks(self, num_blocks)
        if _ascending:
            blocks.sort(key=lambda b: b.block_id)
        return blocks

    BlockPool.get_new_blocks = get_new_blocks
    BlockPool._tpu_contiguous_alloc_patch = True


def is_installed(block_pool: Any) -> bool:
    """Whether `install` bound `block_pool`."""
    return block_pool in _bound_pools


def install(
    block_pool: Any, scan_factor: int = 3, max_scan: int = DEFAULT_MAX_SCAN
) -> None:
    """Bind `block_pool` so its `get_new_blocks` goes through `oldest_runs`
    (see `patch_block_pool`). `scan_factor` <= 1 leaves the pool alone; the
    first binding of a pool wins.
    """
    if scan_factor <= 1 or block_pool in _bound_pools:
        return
    # The patch registry applies this at engine-core startup; calling it here
    # too keeps a scheduler built outside that path (tests) the same.
    patch_block_pool()
    _bound_pools[block_pool] = (scan_factor, max_scan)
    logger.info(
        "contiguous_alloc: fresh KV blocks as consecutive runs from the oldest "
        "min(%d x n, max(n, %d)) free blocks",
        scan_factor,
        max_scan,
    )
