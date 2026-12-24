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
"""Indexer caches of sparse QSA (query-selected sparse attention) layers.

A sparse QSA layer selects the KV blocks a query attends to from one
compressed key per ``compress_ratio`` tokens. Its indexer cache lives outside
the KV block pool, in bfloat16 tensors the runner allocates and binds:

* ``index_pool``, ``[num_index_pages, blocks_per_index_page // 2, 2,
  index_head_dim]``: the compressed keys. It is allocated next to the layer's
  KV pool with one index page per KV page, so the layer's block tables address
  both and a KV block copy can copy the matching index pages.
* ``raw_ring``, ``[num_ring_slots, ring_size, index_head_dim]``: the raw keys
  of each request's still-open block. A request owns one ring slot for as long
  as it holds KV and keeps the raw key of position ``p`` at ``p % ring_size``.

``QsaSideCaches`` owns these tensors and the request-to-slot mapping. It finds
the layers through the structural ``QsaSideCacheOwner`` protocol, so the
runner needs no model import. ``reserve_qsa_side_cache_hbm`` takes their bytes
out of the KV cache budget.
"""

from __future__ import annotations

import math
from collections.abc import Container, Iterable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import torch
from vllm.utils.math_utils import round_up
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder

from vllm_torchtpu.kv_cache_materializer import LayerKVCache
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.request_slot_table import RequestSlotAllocator
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

# Ring slot of a batch row without a request. The QSA op drops ring writes to
# a negative slot, so such a row can never alias a live request's slot.
NO_RING_SLOT = -1

_SIDE_CACHE_DTYPE = torch.bfloat16
# An index page packs its compressed keys in pairs: block ``b`` of a page is
# at ``[page, b // 2, b % 2]``.
_INDEX_POOL_PACKING = 2


@runtime_checkable
class QsaSideCacheOwner(Protocol):
    """A sparse QSA layer whose indexer cache the runner allocates and binds."""

    # Width of one indexer key.
    index_head_dim: int
    # Tokens pooled into one compressed key.
    compress_ratio: int
    # Layer name of the attention module whose KV pool the layer indexes.
    main_attn_layer_name: str

    def bind_side_caches(
        self,
        *,
        index_pool: torch.Tensor | None = None,
        raw_ring: torch.Tensor | None = None,
    ) -> None:
        """Binds the given cache tensors; ``None`` keeps the current one."""
        ...


def qsa_side_caches(runner: Any) -> QsaSideCaches | None:
    """`runner._qsa_side_caches`: None for a model without sparse QSA layers,
    and for a runner built without `load_model` (tests)."""
    side_caches = getattr(runner, "__dict__", {}).get("_qsa_side_caches")
    return side_caches if isinstance(side_caches, QsaSideCaches) else None


def qsa_ring_size(compress_ratio: int, num_speculative_tokens: int) -> int:
    """Raw keys a ring keeps per request.

    The smallest multiple of ``compress_ratio`` that holds an open block plus
    the speculative tokens of one step, so keys of rejected tokens never
    overwrite the open block's and are rewritten before they are read.
    """
    return round_up(compress_ratio + num_speculative_tokens, compress_ratio)


def index_pool_shape(
    owner: QsaSideCacheOwner, main_pool: torch.Tensor
) -> tuple[int, int, int, int]:
    """Shape of the index pool that shares the block tables of ``main_pool``.

    ``main_pool`` is ``[num_pages, page_size, ...]``. Each of its pages gets
    one index page of ``page_size // compress_ratio`` compressed keys:
    ``[num_pages, blocks_per_index_page // 2, 2, index_head_dim]``.
    """
    num_pages, page_size = main_pool.shape[:2]
    tokens_per_pair = owner.compress_ratio * _INDEX_POOL_PACKING
    if num_pages <= 0 or page_size <= 0 or page_size % tokens_per_pair:
        raise ValueError(
            f"The QSA index pool of {owner.main_attn_layer_name} needs a KV pool "
            "[num_pages, page_size, ...] whose page_size is a multiple of "
            f"{tokens_per_pair} tokens ({_INDEX_POOL_PACKING} compressed keys of "
            f"compress_ratio={owner.compress_ratio}), got "
            f"{tuple(main_pool.shape)}."
        )
    return (
        num_pages,
        page_size // tokens_per_pair,
        _INDEX_POOL_PACKING,
        owner.index_head_dim,
    )


def kv_pool_budget(
    available: int,
    *,
    raw_ring_bytes: int,
    main_block_bytes: int,
    index_block_bytes: int,
) -> int:
    """The share of ``available`` bytes the KV block pool may take.

    vLLM allocates ``num_blocks = budget // main_block_bytes`` scheduler
    blocks from the returned budget. The index pools then take ``num_blocks *
    index_block_bytes`` and the raw-key rings ``raw_ring_bytes``. The budget

        (available - raw_ring_bytes) * main_block_bytes
            // (main_block_bytes + index_block_bytes)

    gives the largest ``num_blocks`` for which

        num_blocks * (main_block_bytes + index_block_bytes) + raw_ring_bytes
            <= available
    """
    if available <= raw_ring_bytes:
        raise ValueError(
            f"The QSA raw-key rings take {raw_ring_bytes} bytes, which leaves "
            f"nothing of the {available} bytes available for the KV cache. "
            "Lower --max-num-seqs or raise --gpu-memory-utilization."
        )
    return (
        (available - raw_ring_bytes)
        * main_block_bytes
        // (main_block_bytes + index_block_bytes)
    )


def reserve_qsa_side_cache_hbm(runner: Any, available: int) -> int:
    """Takes the QSA side caches out of the ``available`` KV cache bytes.

    Returns the bytes left for the KV block pool, which the worker hands to
    vLLM to size the pool (see `kv_pool_budget`). ``available`` is returned
    unchanged for a model without sparse QSA layers, and when
    ``num_gpu_blocks_override`` pins the block count: vLLM then ignores the
    budget, so the side caches come on top of the pinned pool.
    """
    side_caches = qsa_side_caches(runner)
    if side_caches is None:
        return available
    main_block_bytes, block_sizes = _scheduler_block_plan(runner)
    raw_ring_bytes = side_caches.raw_ring_bytes()
    index_block_bytes = side_caches.index_block_bytes(block_sizes)
    pinned_blocks = runner.cache_config.num_gpu_blocks_override
    if pinned_blocks is not None:
        logger.warning(
            "num_gpu_blocks_override=%d pins the KV block pool, so the QSA "
            "side caches are allocated on top of it and are not taken from "
            "the KV cache budget: %d bytes of index pools and %d bytes of "
            "raw-key rings.",
            pinned_blocks,
            pinned_blocks * index_block_bytes,
            raw_ring_bytes,
        )
        return available
    budget = kv_pool_budget(
        available,
        raw_ring_bytes=raw_ring_bytes,
        main_block_bytes=main_block_bytes,
        index_block_bytes=index_block_bytes,
    )
    logger.info(
        "QSA side caches: %d of the %d KV cache bytes are left for the block "
        "pool (%d bytes per block); the index pools take %d bytes per block "
        "and the raw-key rings %d bytes.",
        budget,
        available,
        main_block_bytes,
        index_block_bytes,
        raw_ring_bytes,
    )
    return budget


def _scheduler_block_plan(runner: Any) -> tuple[int, dict[str, int]]:
    """How vLLM's KV cache planner sizes one scheduler block on this worker.

    Returns:
        ``(main_block_bytes, block_sizes)``: the bytes one scheduler block
        takes in the KV block pool, which is the divisor vLLM turns a KV
        cache budget into a block count with, and the tokens of one scheduler
        block by layer name.
    """
    vllm_config = runner.vllm_config
    builder = get_kv_cache_config_builder(vllm_config)
    groups = builder.get_kv_cache_groups(vllm_config, runner.get_kv_cache_spec())
    # As vLLM does, read the divisor off a one-block placement. Dividing by
    # the placed block count keeps it right when num_gpu_blocks_override
    # replaces the count.
    probe = builder.get_kv_cache_config_from_groups(vllm_config, groups, 1)
    (backing_bytes,) = {tensor.size for tensor in probe.kv_cache_tensors}
    block_sizes = {
        layer_name: group.kv_cache_spec.block_size
        for group in groups
        for layer_name in group.layer_names
    }
    return backing_bytes // probe.num_blocks, block_sizes


def _main_pool(
    kv_caches: Mapping[str, LayerKVCache], owner: QsaSideCacheOwner
) -> torch.Tensor:
    """The KV pool of the attention layer that ``owner`` indexes."""
    main_pool = kv_caches[owner.main_attn_layer_name]
    assert isinstance(main_pool, torch.Tensor), (
        f"{owner.main_attn_layer_name} must have a single-tensor KV pool"
    )
    return main_pool


class QsaSideCaches:
    """The indexer caches of a model's sparse QSA layers and their ring slots."""

    def __init__(
        self,
        owners: Sequence[QsaSideCacheOwner],
        *,
        max_num_reqs: int,
        num_speculative_tokens: int,
    ) -> None:
        self.owners = list(owners)
        self._num_speculative_tokens = num_speculative_tokens
        # Requests lease slots 1..max_num_reqs. Slot 0, the allocator's null
        # slot, stays unused: rows without a request carry NO_RING_SLOT.
        self._slots = RequestSlotAllocator(max_num_reqs)
        # One ring per owner, in owner order; empty until `allocate_raw_rings`.
        self.raw_rings: list[torch.Tensor] = []
        # One index pool per owner, in owner order; empty until
        # `allocate_index_pools`.
        self.index_pools: list[torch.Tensor] = []

    @classmethod
    def for_runner(cls, runner: Any) -> QsaSideCaches | None:
        """The side caches of the runner's loaded model and draft model, or None.

        Scans both ``runner.model`` and any loaded async draft model
        (``runner.drafter.draft_model``) so an MTP QSA layer gets its own
        compact index pool and raw-key ring alongside the target's layers.
        """
        models = [runner.model]
        draft_model = getattr(getattr(runner, "drafter", None), "draft_model", None)
        if draft_model is not None and draft_model is not runner.model:
            models.append(draft_model)
        owners: list[QsaSideCacheOwner] = []
        seen: set[int] = set()
        for model in models:
            for module in model.modules():
                if isinstance(module, QsaSideCacheOwner) and id(module) not in seen:
                    seen.add(id(module))
                    owners.append(module)
        if not owners:
            return None
        speculative_config = runner.speculative_config
        return cls(
            owners,
            max_num_reqs=runner.max_num_reqs,
            num_speculative_tokens=(
                0
                if speculative_config is None
                else speculative_config.num_speculative_tokens
            ),
        )

    def raw_ring_shape(self, owner: QsaSideCacheOwner) -> tuple[int, int, int]:
        """``[num_ring_slots, ring_size, index_head_dim]`` of ``owner``'s ring."""
        return (
            self._slots.max_num_reqs + 1,
            qsa_ring_size(owner.compress_ratio, self._num_speculative_tokens),
            owner.index_head_dim,
        )

    def allocate_raw_rings(self, device: torch.device) -> None:
        """Allocates a zeroed raw-key ring per layer and binds it.

        Must run before the first compiled forward that sees a bound KV pool.
        """
        self.raw_rings = [
            torch.zeros(
                self.raw_ring_shape(owner), dtype=_SIDE_CACHE_DTYPE, device=device
            )
            for owner in self.owners
        ]
        for owner, raw_ring in zip(self.owners, self.raw_rings, strict=True):
            owner.bind_side_caches(raw_ring=raw_ring)
        # Flush the zero-fill: PJRT only donates quiescent buffers, and a
        # pending write would make the QSA op copy the ring instead.
        synchronize_tensors(self.raw_rings)
        logger.info(
            "QSA raw-key rings: %d layers, shape %s, %d bytes in total",
            len(self.raw_rings),
            tuple(self.raw_rings[0].shape),
            sum(ring.nbytes for ring in self.raw_rings),
        )

    def raw_ring_bytes(self) -> int:
        """Bytes of all raw-key rings. They do not grow with the KV pool."""
        return _SIDE_CACHE_DTYPE.itemsize * sum(
            math.prod(self.raw_ring_shape(owner)) for owner in self.owners
        )

    def index_block_bytes(self, block_sizes: Mapping[str, int]) -> int:
        """Index-pool bytes one scheduler block takes, summed over the layers.

        ``block_sizes`` maps a layer name to the tokens of one of its scheduler
        blocks, each of which holds ``block_size // compress_ratio`` keys.
        """
        return _SIDE_CACHE_DTYPE.itemsize * sum(
            block_sizes[owner.main_attn_layer_name]
            // owner.compress_ratio
            * owner.index_head_dim
            for owner in self.owners
        )

    def allocate_index_pools(
        self, kv_caches: Mapping[str, LayerKVCache], device: torch.device
    ) -> None:
        """Allocates a zeroed index pool next to each layer's KV pool and binds it.

        ``kv_caches`` maps a layer name to the KV pool about to be bound to it.
        Must run before the first compiled forward that sees a bound KV pool.
        """
        self.index_pools = [
            torch.zeros(
                index_pool_shape(owner, _main_pool(kv_caches, owner)),
                dtype=_SIDE_CACHE_DTYPE,
                device=device,
            )
            for owner in self.owners
        ]
        for owner, index_pool in zip(self.owners, self.index_pools, strict=True):
            owner.bind_side_caches(index_pool=index_pool)
        # Flush the zero-fill, as for the raw-key rings.
        synchronize_tensors(self.index_pools)
        logger.info(
            "QSA index pools: %d layers, shape %s, %d bytes in total",
            len(self.index_pools),
            tuple(self.index_pools[0].shape),
            sum(pool.nbytes for pool in self.index_pools),
        )

    def check_cache_hit_alignment(self, cache_hit_alignment_tokens: int | None) -> None:
        """Requires prefix-cache hits to end on a compressed-block boundary.

        ``cache_hit_alignment_tokens`` is the token multiple a hit ends on
        (None when the engine has not resolved one). A request that resumes
        from a hit starts with a ring slot that still holds another request's
        raw keys. If its first token continued a block the cached prefix left
        open, that block would pool those stale keys.
        """
        if cache_hit_alignment_tokens is None:
            return
        for owner in self.owners:
            if cache_hit_alignment_tokens % owner.compress_ratio:
                raise ValueError(
                    "Sparse QSA needs prefix-cache hits to end on a compressed "
                    f"block: the cache-hit alignment ({cache_hit_alignment_tokens} "
                    "tokens) must be a multiple of compress_ratio="
                    f"{owner.compress_ratio}. Adjust --prefix-match-unit or "
                    "--block-size."
                )

    def release(self, req_ids: Iterable[str]) -> None:
        """Frees the ring slots of requests that finished or were preempted."""
        self._slots.release(req_ids)

    def release_stale(self, live_req_ids: Container[str]) -> None:
        """Frees the ring slots of requests that are not in ``live_req_ids``.

        A request the scheduler skips for a step stays live and keeps its slot.
        """
        self._slots.release(
            [
                req_id
                for req_id in self._slots.allocated_req_ids()
                if req_id not in live_req_ids
            ]
        )

    def fill_ring_slots(
        self,
        out: torch.Tensor,
        batch_req_ids: Sequence[str | None],
        start_index: int,
        num_reqs: int,
    ) -> None:
        """Writes the ring slot of each row of a chunk into ``out``.

        ``out`` is a host int32 ``[target_num_reqs]`` buffer. Row ``i`` gets the
        slot of ``batch_req_ids[start_index + i]`` for the first ``num_reqs``
        rows the batch holds, leasing one on a request's first step. All other
        rows (padding, and the rows an idle DP rank replays for a peer) get
        ``NO_RING_SLOT``.
        """
        out.fill_(NO_RING_SLOT)
        num_live = max(0, min(num_reqs, len(batch_req_ids) - start_index))
        for row in range(num_live):
            req_id = batch_req_ids[start_index + row]
            assert req_id is not None
            out[row] = self._slots.lease(req_id)
