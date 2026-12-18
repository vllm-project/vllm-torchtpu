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
the KV block pool, in bfloat16 tensors:

* ``index_pool``, ``[num_blocks, blocks_per_index_page // 2, 2,
  index_head_dim]``: the compressed keys. The layer registers it as a KV cache
  of its own, so vLLM gives it a KV cache group and block tables and the KV
  cache manager allocates it with one row per block ID.
* ``raw_ring``, ``[num_ring_slots, ring_size, index_head_dim]``: the raw keys
  of each request's still-open block. A request owns one ring slot for as long
  as it holds KV and keeps the raw key of position ``p`` at ``p % ring_size``.

``QsaSideCaches`` owns the rings and the request-to-slot mapping. It finds the
layers through the structural ``QsaSideCacheOwner`` protocol, so the runner
needs no model import. ``reserve_qsa_side_cache_hbm`` takes both tensors out
of the KV cache budget: vLLM plans a block from the KV pool's bytes alone.
"""

from __future__ import annotations

import math
from collections.abc import Container, Iterable, Sequence
from typing import Any, Protocol, runtime_checkable

import torch
from vllm.utils.math_utils import round_up
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.request_slot_table import RequestSlotAllocator
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

# Ring slot of a batch row without a request. The QSA op drops ring writes to
# a negative slot, so such a row can never alias a live request's slot.
NO_RING_SLOT = -1

_SIDE_CACHE_DTYPE = torch.bfloat16


class QsaIndexPool(Protocol):
    """The index pool of a sparse QSA layer, registered as a KV cache."""

    def kv_cache_shape(self, num_blocks: int) -> tuple[int, ...]:
        """Shape of the pool for ``num_blocks`` blocks, block axis first."""
        ...


@runtime_checkable
class QsaSideCacheOwner(Protocol):
    """A sparse QSA layer whose raw-key ring the runner allocates and binds."""

    # Width of one indexer key.
    index_head_dim: int
    # Tokens pooled into one compressed key.
    compress_ratio: int
    # The layer's index pool. The KV cache manager allocates and binds it.
    index_cache: QsaIndexPool

    def bind_side_caches(self, *, raw_ring: torch.Tensor) -> None:
        """Binds the raw-key ring."""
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


def kv_pool_budget(
    available: int,
    *,
    raw_ring_bytes: int,
    main_block_bytes: int,
    index_block_bytes: int,
) -> int:
    """The share of ``available`` bytes the KV block pool may take.

    vLLM allocates ``num_blocks = budget // main_block_bytes`` block IDs from
    the returned budget. Every block ID also has a row in each index pool,
    ``index_block_bytes`` in total, and the raw-key rings take
    ``raw_ring_bytes``. The budget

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
    """Takes the QSA indexer caches out of the ``available`` KV cache bytes.

    Returns the bytes left for the KV block pool, which the worker hands to
    vLLM to size the pool (see `kv_pool_budget`). ``available`` is returned
    unchanged for a model without sparse QSA layers, and when
    ``num_gpu_blocks_override`` pins the block count: vLLM then ignores the
    budget, so the indexer caches come on top of the pinned pool.
    """
    side_caches = qsa_side_caches(runner)
    if side_caches is None:
        return available
    raw_ring_bytes = side_caches.raw_ring_bytes()
    index_block_bytes = side_caches.index_block_bytes()
    pinned_blocks = runner.cache_config.num_gpu_blocks_override
    if pinned_blocks is not None:
        logger.warning(
            "num_gpu_blocks_override=%d pins the KV block pool, so the QSA "
            "indexer caches are allocated on top of it and are not taken from "
            "the KV cache budget: %d bytes of index pools and %d bytes of "
            "raw-key rings.",
            pinned_blocks,
            pinned_blocks * index_block_bytes,
            raw_ring_bytes,
        )
        return available
    main_block_bytes = _pool_block_bytes(runner)
    budget = kv_pool_budget(
        available,
        raw_ring_bytes=raw_ring_bytes,
        main_block_bytes=main_block_bytes,
        index_block_bytes=index_block_bytes,
    )
    logger.info(
        "QSA indexer caches: %d of the %d KV cache bytes are left for the "
        "block pool (%d bytes per block ID); the index pools take %d bytes "
        "per block ID and the raw-key rings %d bytes.",
        budget,
        available,
        main_block_bytes,
        index_block_bytes,
        raw_ring_bytes,
    )
    return budget


def _pool_block_bytes(runner: Any) -> int:
    """Bytes vLLM's KV cache planner charges for one block ID on this worker.

    This is the divisor vLLM turns a KV cache budget into a block count with.
    It covers the KV block pool only: the planner overlays the index pools'
    group on the pool's bytes, although the pools are tensors of their own.
    """
    vllm_config = runner.vllm_config
    builder = get_kv_cache_config_builder(vllm_config)
    groups = builder.get_kv_cache_groups(vllm_config, runner.get_kv_cache_spec())
    # As vLLM does, read the divisor off a one-block placement. Dividing by
    # the placed block count keeps it right when num_gpu_blocks_override
    # replaces the count.
    probe = builder.get_kv_cache_config_from_groups(vllm_config, groups, 1)
    (backing_bytes,) = {tensor.size for tensor in probe.kv_cache_tensors}
    return backing_bytes // probe.num_blocks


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

    @classmethod
    def for_runner(cls, runner: Any) -> QsaSideCaches | None:
        """The side caches of the runner's loaded model, or None if the model
        has no sparse QSA layer."""
        owners = [
            module
            for module in runner.model.modules()
            if isinstance(module, QsaSideCacheOwner)
        ]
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

    def index_block_bytes(self) -> int:
        """Bytes one block ID takes in the index pools, summed over the layers.

        Each pool has a row for every block ID, whichever KV cache group the
        ID is allocated to.
        """
        return _SIDE_CACHE_DTYPE.itemsize * sum(
            math.prod(owner.index_cache.kv_cache_shape(1)) for owner in self.owners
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
