# SPDX-License-Identifier: Apache-2.0
"""Allocate KV blocks so a transfer into them moves few, long runs (env-gated).

vLLM frees a request's blocks tail first (``SingleTypeKVCacheManager.free``);
``BlockPool.free_blocks`` keeps that order (cached blocks appended at the
queue's tail, hashless ones prepended at its head), and ``get_new_blocks`` pops
from the head. A run of consecutive block ids freed together therefore comes
back reversed: descending in token order. A KV transfer into such pages
(a P/D Stage-3 receive, a host-tier load) is then one DMA per page and per
pool, not one per run of pages, because the destination ids never ascend
together with the host staging slots.

``VLLM_TPU_KV_ALLOC_ASCENDING=1``: each ``get_new_blocks`` call sorts the
blocks it pops by id. Which blocks are allocated (the LRU eviction order) is
unchanged; only their order in the request's block table changes, and a block
table may name any free block at any position.

``VLLM_TPU_KV_ALLOC_RUN_WINDOW=W`` (W >= 1; 0 = off) additionally lets a call
for ``n >= RUN_MIN_BLOCKS`` blocks pick them among the ``ceil(W * n)`` oldest
free blocks: the longest runs of consecutive ids first (the older run on a
tie), returned by ascending id. The blocks it takes may be up to ``W * n`` deep
in the eviction order instead of exactly the ``n`` oldest, which is the price
for longer runs; it implies the ascending order.
"""

import itertools
import math

from vllm.logger import init_logger

from vllm_torchtpu import envs

logger = init_logger(__name__)

# Below this a transfer is small enough that its DMA count does not matter.
RUN_MIN_BLOCKS = 32


def ascending_runs(block_ids) -> int:
    """Number of maximal runs of consecutive ascending ids (0 for none)."""
    runs = 0
    prev = None
    for block_id in block_ids:
        if prev is None or block_id != prev + 1:
            runs += 1
        prev = block_id
    return runs


def _longest_runs_first(candidates: list, num_blocks: int) -> list:
    """``num_blocks`` of ``candidates`` (in eviction order), longest id runs
    first, the older run (lower first position) on a tie; sorted by id."""
    age = {block.block_id: k for k, block in enumerate(candidates)}
    runs: list[list] = []
    for block in sorted(candidates, key=lambda b: b.block_id):
        if runs and block.block_id == runs[-1][-1].block_id + 1:
            runs[-1].append(block)
        else:
            runs.append([block])
    runs.sort(key=lambda run: (-len(run), min(age[b.block_id] for b in run)))
    chosen: list = []
    for run in runs:
        chosen.extend(run[: num_blocks - len(chosen)])
        if len(chosen) == num_blocks:
            break
    chosen.sort(key=lambda b: b.block_id)
    return chosen


def _take(pool, blocks: list) -> list:
    """Take free ``blocks`` out of the queue as ``get_new_blocks`` would.

    Mirrors the per-block bookkeeping of vLLM 0.29's ``BlockPool.get_new_blocks``;
    re-check it when the vLLM pin moves.
    """
    for block in blocks:
        pool.free_block_queue.remove(block)
        if pool.enable_caching:
            pool._maybe_evict_cached_block(block)
        assert block.ref_cnt == 0
        block.ref_cnt += 1
        if pool.metrics_collector:
            pool.metrics_collector.on_block_allocated(block)
    return blocks


def patch_ascending_block_alloc() -> None:
    window = envs.VLLM_TPU_KV_ALLOC_RUN_WINDOW
    if not (envs.VLLM_TPU_KV_ALLOC_ASCENDING or window):
        return
    if window and not (math.isfinite(window) and window >= 1):
        raise ValueError(
            f"VLLM_TPU_KV_ALLOC_RUN_WINDOW must be 0 (off) or >= 1, got {window}"
        )
    from vllm.v1.core.block_pool import BlockPool

    original = BlockPool.get_new_blocks
    if getattr(original, "_tpu_ascending_alloc_patch", False):
        return

    def get_new_blocks(self, num_blocks: int):
        if not window or num_blocks < RUN_MIN_BLOCKS:
            blocks = original(self, num_blocks)
            blocks.sort(key=lambda block: block.block_id)
            return blocks
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
        depth = min(self.get_num_free_blocks(), math.ceil(window * num_blocks))
        queue = self.free_block_queue
        candidates = list(itertools.islice(queue.iter_blocks_after(None), depth))
        return _take(self, _longest_runs_first(candidates, num_blocks))

    get_new_blocks._tpu_ascending_alloc_patch = True
    BlockPool.get_new_blocks = get_new_blocks
    logger.info(
        "KV blocks are handed out by ascending id (run window %s for >= %d blocks)",
        window or "off",
        RUN_MIN_BLOCKS,
    )
