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
"""Indexer side caches of sparse QSA (query-selected sparse attention) layers.

A sparse QSA layer keeps its indexer cache outside the KV block pool in two
side tensors that the runner allocates and binds:

* ``index_pool``: compressed keys allocated next to the layer's KV pool with
  one index page per KV page, so the layer's block tables address both and a KV
  block copy can copy the matching index pages.
* ``raw_ring``: recent raw keys of each request's still-open block. A request
  owns one 0-based ring slot for as long as it holds KV.

Each layer declares its own tensor shapes, dtypes, per-block index bytes, and
prefix-cache alignment divisor through the structural ``QsaSideCacheOwner``
protocol, so the runner needs no model import or layout knowledge.
``QsaSideCaches`` owns the allocated tensors, the request-to-slot table, and
the runner/drafter helpers. ``reserve_qsa_side_cache_hbm`` takes their bytes
out of the KV cache budget.
"""

from __future__ import annotations

import math
from collections.abc import Container, Iterable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import torch
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block_from_builder

from vllm_torchtpu.kv_cache_materializer import LayerKVCache
from vllm_torchtpu.layers.adapter.custom_ops.mamba_state_copy_op import (
    copy_pool_blocks,
)
from vllm_torchtpu.layers.core.attention_metadata import (
    stage_h2d_upload,
    zeros_h2d_source,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.request_slot_table import RequestSlotAllocator
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

# Ring slot of a batch row without a request. The QSA op drops ring writes to
# a negative slot, so such a row can never alias a live request's slot.
NO_RING_SLOT = -1

# Uploaded ring-index tensors kept for reuse (see `build_chunk_ring_indices`).
_MAX_STAGED_RING_INDICES = 16


@runtime_checkable
class QsaSideCacheOwner(Protocol):
    """A sparse QSA layer whose indexer side caches the runner allocates and binds."""

    # Layer name of the attention module whose KV pool the layer indexes.
    main_attn_layer_name: str
    # Prefix-cache hits must end on a multiple of this many tokens so a resumed
    # request never starts inside an open compressed block.
    cache_hit_alignment_divisor: int

    def index_pool_spec(
        self, main_pool_shape: tuple[int, ...]
    ) -> tuple[tuple[int, ...], torch.dtype]:
        """Return ``(shape, dtype)`` of the index pool matching ``main_pool_shape``."""
        ...

    def index_bytes_per_block(self, block_size: int) -> int:
        """Index-pool bytes required per scheduler block of ``block_size`` tokens."""
        ...

    def raw_ring_spec(
        self, num_slots: int, num_speculative_tokens: int
    ) -> tuple[tuple[int, ...], torch.dtype]:
        """Return ``(shape, dtype)`` of the raw-key ring for ``num_slots`` requests."""
        ...

    def bind_side_caches(
        self,
        *,
        index_pool: torch.Tensor | None = None,
        raw_ring: torch.Tensor | None = None,
    ) -> None:
        """Binds the given cache tensors; ``None`` keeps the current one."""
        ...

    def unbind_side_caches(
        self, *, index_pool: bool = False, raw_ring: bool = False
    ) -> None:
        """Resets the requested side-cache tensor(s) to their unbound state."""
        ...


def qsa_side_caches(runner: Any) -> QsaSideCaches | None:
    """`runner._qsa_side_caches`: None for a model without sparse QSA layers,
    and for a runner built without `load_model` (tests)."""
    side_caches = getattr(runner, "__dict__", {}).get("_qsa_side_caches")
    return side_caches if isinstance(side_caches, QsaSideCaches) else None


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
    if main_block_bytes <= 0:
        raise ValueError(f"main_block_bytes must be positive, got {main_block_bytes}.")
    if index_block_bytes < 0 or raw_ring_bytes < 0:
        raise ValueError(
            "QSA side-cache byte sizes must be non-negative, got "
            f"index_block_bytes={index_block_bytes}, raw_ring_bytes={raw_ring_bytes}."
        )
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


def reserve_qsa_side_cache_hbm(
    runner: Any,
    available: int,
    *,
    kv_cache_spec: Mapping[str, Any] | None = None,
) -> int:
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
    pinned_blocks = runner.cache_config.num_gpu_blocks_override
    main_block_bytes, block_sizes = _scheduler_block_plan(
        runner,
        kv_cache_spec=kv_cache_spec,
        need_main_block_bytes=pinned_blocks is None,
    )
    raw_ring_bytes = side_caches.raw_ring_bytes()
    index_block_bytes = side_caches.index_block_bytes(block_sizes)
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


def _scheduler_block_plan(
    runner: Any,
    *,
    kv_cache_spec: Mapping[str, Any] | None = None,
    need_main_block_bytes: bool = True,
) -> tuple[int, dict[str, int]]:
    """How vLLM's KV cache planner sizes one scheduler block on this worker.

    Uses ``kv_cache_spec`` (or the snapshot cached on ``runner.kv_cache_manager``)
    so ``determine_available_memory`` never re-runs ``runner.get_kv_cache_spec()``.

    Returns:
        ``(main_block_bytes, block_sizes)``: the bytes one scheduler block
        takes in the KV block pool (0 when ``need_main_block_bytes`` is False),
        and the tokens of one scheduler block by layer name.
    """
    vllm_config = runner.vllm_config
    if kv_cache_spec is None:
        manager = getattr(runner, "kv_cache_manager", None)
        cached = (
            getattr(manager, "_last_kv_cache_spec", None)
            if manager is not None
            else None
        )
        kv_cache_spec = (
            cached if isinstance(cached, Mapping) else runner.get_kv_cache_spec()
        )
    builder = get_kv_cache_config_builder(vllm_config)
    groups = builder.get_kv_cache_groups(vllm_config, dict(kv_cache_spec))
    block_sizes = {
        layer_name: group.kv_cache_spec.block_size
        for group in groups
        for layer_name in group.layer_names
    }
    main_block_bytes = (
        _pool_bytes_per_block_from_builder(builder, vllm_config, groups)
        if need_main_block_bytes
        else 0
    )
    return main_block_bytes, block_sizes


def _main_pool(
    kv_caches: Mapping[str, LayerKVCache], owner: QsaSideCacheOwner
) -> torch.Tensor:
    """The KV pool of the attention layer that ``owner`` indexes."""
    layer_name = owner.main_attn_layer_name
    if layer_name not in kv_caches:
        raise ValueError(
            f"Sparse QSA layer {layer_name!r} has no bound KV pool in kv_caches."
        )
    main_pool = kv_caches[layer_name]
    assert isinstance(main_pool, torch.Tensor), (
        f"{layer_name} must have a single-tensor KV pool"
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
        # RequestSlotAllocator leases 1..max_num_reqs (0 is its null slot).
        # Rings are indexed 0..max_num_reqs - 1 (`lease - 1`), while unslotted
        # rows carry NO_RING_SLOT (-1), so no dead slot 0 is allocated.
        self._slots = RequestSlotAllocator(max_num_reqs)
        # One ring per owner, in owner order; empty until `allocate_raw_rings`.
        self.raw_rings: list[torch.Tensor] = []
        # One index pool per owner, in owner order; empty until
        # `allocate_index_pools`.
        self.index_pools: list[torch.Tensor] = []
        # Device ring-index tensors already uploaded, keyed by their values.
        self._staged_ring_indices: dict[tuple[int, ...], torch.Tensor] = {}

    @classmethod
    def for_runner(
        cls, runner: Any, draft: torch.nn.Module | None = None
    ) -> QsaSideCaches | None:
        """Find each sparse layer once, including layers owned by the draft."""
        owners: list[QsaSideCacheOwner] = []
        seen: set[int] = set()
        for model in (runner.model, draft):
            if model is None:
                continue
            for module in model.modules():
                # Widened first: checking an nn.Module against a runtime
                # protocol directly is an unsafe overlap for type checkers.
                candidate: object = module
                if id(module) not in seen and isinstance(candidate, QsaSideCacheOwner):
                    owners.append(candidate)
                    seen.add(id(module))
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

    @property
    def main_attn_layer_names(self) -> frozenset[str]:
        """Attention layer names whose KV pools are indexed by sparse QSA."""
        return frozenset(owner.main_attn_layer_name for owner in self.owners)

    def owns_any_layer(self, layer_names: Iterable[str]) -> bool:
        """Whether any layer in ``layer_names`` has a sparse QSA indexer."""
        owned = self.main_attn_layer_names
        return any(name in owned for name in layer_names)

    def raw_ring_spec(
        self, owner: QsaSideCacheOwner
    ) -> tuple[tuple[int, ...], torch.dtype]:
        """``(shape, dtype)`` of ``owner``'s raw-key ring."""
        return owner.raw_ring_spec(
            self._slots.max_num_reqs, self._num_speculative_tokens
        )

    def _prepare_raw_rings(self, device: torch.device) -> list[torch.Tensor]:
        """Validate all raw-ring specs and allocate zeroed rings without mutating."""
        specs = [self.raw_ring_spec(owner) for owner in self.owners]
        return [
            torch.zeros(shape, dtype=dtype, device=device) for shape, dtype in specs
        ]

    def _prepare_index_pools(
        self, kv_caches: Mapping[str, LayerKVCache], device: torch.device
    ) -> list[torch.Tensor]:
        """Validate all index-pool specs and allocate zeroed pools without mutating."""
        specs = [
            owner.index_pool_spec(tuple(_main_pool(kv_caches, owner).shape))
            for owner in self.owners
        ]
        return [
            torch.zeros(shape, dtype=dtype, device=device) for shape, dtype in specs
        ]

    def _bind_owners(
        self,
        *,
        index_pools: list[torch.Tensor] | None = None,
        raw_rings: list[torch.Tensor] | None = None,
    ) -> None:
        """Bind all owners atomically, restoring prior state if any bind fails."""
        prev_pools = (
            self.index_pools if len(self.index_pools) == len(self.owners) else None
        )
        prev_rings = self.raw_rings if len(self.raw_rings) == len(self.owners) else None
        bound = 0
        try:
            for idx, owner in enumerate(self.owners):
                owner.bind_side_caches(
                    index_pool=None if index_pools is None else index_pools[idx],
                    raw_ring=None if raw_rings is None else raw_rings[idx],
                )
                bound += 1
        except Exception:
            for idx in range(bound):
                owner = self.owners[idx]
                restore_pool = (
                    prev_pools[idx]
                    if index_pools is not None and prev_pools is not None
                    else None
                )
                restore_ring = (
                    prev_rings[idx]
                    if raw_rings is not None and prev_rings is not None
                    else None
                )
                if restore_pool is not None or restore_ring is not None:
                    owner.bind_side_caches(
                        index_pool=restore_pool, raw_ring=restore_ring
                    )
                clear_pool = index_pools is not None and prev_pools is None
                clear_ring = raw_rings is not None and prev_rings is None
                if clear_pool or clear_ring:
                    owner.unbind_side_caches(index_pool=clear_pool, raw_ring=clear_ring)
            raise

    @staticmethod
    def _log_raw_rings(raw_rings: Sequence[torch.Tensor]) -> None:
        if raw_rings:
            logger.info(
                "QSA raw-key rings: %d layers, shape %s, %d bytes in total",
                len(raw_rings),
                tuple(raw_rings[0].shape),
                sum(ring.nbytes for ring in raw_rings),
            )

    @staticmethod
    def _log_index_pools(index_pools: Sequence[torch.Tensor]) -> None:
        if index_pools:
            logger.info(
                "QSA index pools: %d layers, shape %s, %d bytes in total",
                len(index_pools),
                tuple(index_pools[0].shape),
                sum(pool.nbytes for pool in index_pools),
            )

    def allocate_raw_rings(self, device: torch.device, *, sync: bool = True) -> None:
        """Allocates a zeroed raw-key ring per layer and binds it.

        Must run before the first compiled forward that sees a bound KV pool.
        """
        new_raw_rings = self._prepare_raw_rings(device)
        if sync and new_raw_rings:
            # Flush the zero-fill: PJRT only donates quiescent buffers, and a
            # pending write would make the QSA op copy the ring instead.
            synchronize_tensors(new_raw_rings)
        self._bind_owners(raw_rings=new_raw_rings)
        self.raw_rings = new_raw_rings
        self._log_raw_rings(new_raw_rings)

    def raw_ring_bytes(self) -> int:
        """Bytes of all raw-key rings. They do not grow with the KV pool."""
        total = 0
        for owner in self.owners:
            shape, dtype = self.raw_ring_spec(owner)
            total += math.prod(shape) * dtype.itemsize
        return total

    def index_block_bytes(self, block_sizes: Mapping[str, int]) -> int:
        """Index-pool bytes one scheduler block takes, summed over the layers."""
        total = 0
        for owner in self.owners:
            layer_name = owner.main_attn_layer_name
            block_size = block_sizes.get(layer_name)
            if block_size is None:
                raise ValueError(
                    f"Sparse QSA layer {layer_name!r} is missing from the KV "
                    "cache block plan (shared KV cache layers are not supported "
                    "for sparse QSA)."
                )
            total += owner.index_bytes_per_block(block_size)
        return total

    def allocate_index_pools(
        self,
        kv_caches: Mapping[str, LayerKVCache],
        device: torch.device,
        *,
        sync: bool = True,
    ) -> None:
        """Allocates a zeroed index pool next to each layer's KV pool and binds it.

        ``kv_caches`` maps a layer name to the KV pool about to be bound to it.
        Must run before the first compiled forward that sees a bound KV pool.
        """
        new_index_pools = self._prepare_index_pools(kv_caches, device)
        if sync and new_index_pools:
            # Flush the zero-fill, as for the raw-key rings.
            synchronize_tensors(new_index_pools)
        self._bind_owners(index_pools=new_index_pools)
        self.index_pools = new_index_pools
        self._log_index_pools(new_index_pools)

    def allocate_and_bind(
        self, kv_caches: Mapping[str, LayerKVCache], device: torch.device
    ) -> None:
        """Allocates, binds, and flushes index pools and raw-key rings in one sync."""
        new_index_pools = self._prepare_index_pools(kv_caches, device)
        new_raw_rings = self._prepare_raw_rings(device)
        allocated = [*new_index_pools, *new_raw_rings]
        if allocated:
            synchronize_tensors(allocated)
        self._bind_owners(index_pools=new_index_pools, raw_rings=new_raw_rings)
        self.index_pools = new_index_pools
        self.raw_rings = new_raw_rings
        self._log_index_pools(new_index_pools)
        self._log_raw_rings(new_raw_rings)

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
            divisor = owner.cache_hit_alignment_divisor
            if cache_hit_alignment_tokens % divisor:
                raise ValueError(
                    "Sparse QSA needs prefix-cache hits to end on a compressed "
                    f"block: the cache-hit alignment ({cache_hit_alignment_tokens} "
                    "tokens) must be a multiple of "
                    f"{divisor}. Adjust --prefix-match-unit or --block-size."
                )

    def copy_index_pages(self, src_t: torch.Tensor, dst_t: torch.Tensor) -> None:
        """Copies ``src_t -> dst_t`` index pages across all allocated index pools."""
        if self.index_pools:
            copy_pool_blocks(self.index_pools, src_t, dst_t)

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

    def _lease_chunk_slots(
        self,
        batch_req_ids: Sequence[str | None],
        start_index: int,
        num_reqs: int,
        target_num_reqs: int,
    ) -> tuple[int, ...]:
        """The 0-based ring slot of each of the ``target_num_reqs`` rows of a chunk.

        Row ``i`` gets the slot of ``batch_req_ids[start_index + i]`` for the
        first ``num_reqs`` rows the batch holds, leasing one on a request's
        first step. All other rows (padding, and the rows an idle DP rank
        replays for a peer) get ``NO_RING_SLOT``. A call that fails releases
        the slots it leased.
        """
        if start_index < 0 or num_reqs < 0:
            raise ValueError(
                "fill_ring_slots requires non-negative start_index and "
                f"num_reqs, got start_index={start_index}, num_reqs={num_reqs}."
            )
        num_live = max(0, min(num_reqs, len(batch_req_ids) - start_index))
        if num_live > target_num_reqs:
            raise ValueError(
                f"fill_ring_slots output buffer has {target_num_reqs} rows, "
                f"which cannot hold {num_live} live requests."
            )
        live_req_ids: list[str] = []
        for row in range(num_live):
            req_id = batch_req_ids[start_index + row]
            if req_id is None:
                raise ValueError(
                    f"Missing request ID at batch row {start_index + row}."
                )
            live_req_ids.append(req_id)
        newly_leased: list[str] = []
        slots: list[int] = []
        try:
            for req_id in live_req_ids:
                if self._slots.slot_for(req_id) is None:
                    newly_leased.append(req_id)
                slots.append(self._slots.lease(req_id) - 1)
        except Exception:
            # `release` skips the request whose lease raised.
            self._slots.release(newly_leased)
            raise
        return (*slots, *(NO_RING_SLOT,) * (target_num_reqs - num_live))

    def fill_ring_slots(
        self,
        out: torch.Tensor,
        batch_req_ids: Sequence[str | None],
        start_index: int,
        num_reqs: int,
    ) -> None:
        """Writes the 0-based ring slot of each row of a chunk into ``out``.

        ``out`` is a host int32 ``[target_num_reqs]`` buffer; see
        `_lease_chunk_slots` for the values. ``out`` is left untouched when
        the call fails.
        """
        if out.ndim != 1 or out.dtype != torch.int32:
            raise ValueError(
                "fill_ring_slots expects a 1-D int32 output tensor, got "
                f"{out.dtype}{list(out.shape)}."
            )
        slots = self._lease_chunk_slots(
            batch_req_ids, start_index, num_reqs, out.shape[0]
        )
        out.copy_(torch.tensor(slots, dtype=torch.int32))

    def build_chunk_ring_indices(
        self,
        runner: Any,
        start_index: int,
        num_reqs: int,
        target_num_reqs: int,
    ) -> torch.Tensor:
        """Device ``qsa_raw_ring_indices`` for the current batch chunk.

        A batch keeps its rows and slots from one decode step to the next, so
        the tensor uploaded for the same slot values is reused instead of
        staging a new upload every step. The QSA op only reads it.
        """
        # Preempted and finished requests release their slots in
        # _update_states; this also covers requests dropped any other way.
        self.release_stale(runner.requests.keys())
        slots = self._lease_chunk_slots(
            runner.input_batch.req_ids, start_index, num_reqs, target_num_reqs
        )
        staged = self._staged_ring_indices.get(slots)
        if staged is not None:
            return staged
        # Per-call buffer: a later chunk must not refill it while its upload
        # is in flight.
        indices = zeros_h2d_source(runner, target_num_reqs)
        indices.copy_(torch.tensor(slots, dtype=torch.int32))
        staged = stage_h2d_upload(runner, indices)
        # On a CPU device the upload returns the host buffer itself, which the
        # runner recycles after the next fence, so only a device copy is kept.
        if staged is not indices:
            if len(self._staged_ring_indices) >= _MAX_STAGED_RING_INDICES:
                self._staged_ring_indices.clear()
            self._staged_ring_indices[slots] = staged
        return staged

    def build_dummy_ring_indices(self, runner: Any, num_reqs: int) -> torch.Tensor:
        """Stage device ``qsa_raw_ring_indices`` filled with ``NO_RING_SLOT``.

        Warmup and idle-DP dummy runs pass this so they compile the same QSA
        op signature as serving while never touching a live request's ring.
        """
        return stage_h2d_upload(
            runner, torch.full((num_reqs,), NO_RING_SLOT, dtype=torch.int32)
        )

    def draft_ring_indices(self, chunk_ctx: Any, kernel_num_reqs: int) -> torch.Tensor:
        """Validate and return the target chunk's ring slots for a draft step."""
        ring_slots = chunk_ctx.qsa_raw_ring_indices
        if (
            ring_slots is None
            or ring_slots.shape != (kernel_num_reqs,)
            or ring_slots.dtype != torch.int32
        ):
            raise ValueError(
                "Sparse QSA draft needs an int32 ring slot per padded row "
                f"({kernel_num_reqs} rows)."
            )
        return ring_slots
