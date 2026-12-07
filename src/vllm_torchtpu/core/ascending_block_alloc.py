# SPDX-License-Identifier: Apache-2.0
"""Hand newly allocated KV blocks out in ascending block-id order (env-gated).

vLLM frees a request's blocks tail first (``SingleTypeKVCacheManager.free``);
``BlockPool.free_blocks`` keeps that order (cached blocks appended at the
queue's tail, hashless ones prepended at its head), and ``get_new_blocks`` pops
from the head. A run of consecutive block ids freed together therefore comes
back reversed: descending in token order. A KV transfer into such pages
(a P/D Stage-3 receive, a host-tier load) is then one DMA per page and per
pool, not one per run of pages, because the destination ids never ascend
together with the host staging slots.

With ``VLLM_TPU_KV_ALLOC_ASCENDING=1`` each ``get_new_blocks`` call sorts the
blocks it pops by id before returning them. Which blocks are allocated (the
LRU eviction order) is unchanged; only their order in the request's block
table changes, and a block table may name any free block at any position.
"""

from vllm.logger import init_logger

from vllm_torchtpu import envs

logger = init_logger(__name__)


def ascending_runs(block_ids) -> int:
    """Number of maximal runs of consecutive ascending ids (0 for none)."""
    runs = 0
    prev = None
    for block_id in block_ids:
        if prev is None or block_id != prev + 1:
            runs += 1
        prev = block_id
    return runs


def patch_ascending_block_alloc() -> None:
    if not envs.VLLM_TPU_KV_ALLOC_ASCENDING:
        return
    from vllm.v1.core.block_pool import BlockPool

    original = BlockPool.get_new_blocks
    if getattr(original, "_tpu_ascending_alloc_patch", False):
        return

    def get_new_blocks(self, num_blocks: int):
        blocks = original(self, num_blocks)
        blocks.sort(key=lambda block: block.block_id)
        return blocks

    get_new_blocks._tpu_ascending_alloc_patch = True
    BlockPool.get_new_blocks = get_new_blocks
    logger.info(
        "VLLM_TPU_KV_ALLOC_ASCENDING: new KV blocks are handed out by ascending id"
    )
