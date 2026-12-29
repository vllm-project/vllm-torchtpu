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
"""Prefix-cache retention for hybrid attention + Mamba/GDN ("align") models.

With ``--mamba-cache-mode align`` and ``--prefix-cache-retention-interval 0``,
the next turn of a conversation can only hit at the GDN state snapshot taken
at the previous prompt's boundary. If that snapshot is gone, the hit is 0 even
though every attention block is still cached.

vLLM frees the snapshot early. The floor-block state is freed by
``remove_skipped_blocks`` at the first decode block crossing, and the
partial-tail CoW copy is freed one step after prefill. The request's attention
blocks are only freed at finish. So in the LRU free queue the snapshot is
older than the attention blocks by the whole decode time. Under pressure it is
evicted first: the conversation becomes a full re-prefill while its 100k+
attention blocks remain in cache without a matching Mamba state. Under
multi-turn long-context serving, this causes avoidable re-prefills when follow-up
turns arrive after multi-second client think times.

This module keeps the full-block Mamba boundary snapshot (e.g. 640-token
aligned), the fine-grained CoW partial-tail snapshot (e.g. 128-token aligned),
and shared fork/subagent junction snapshots alive during decode and across
multi-turn think-time within a strictly bounded HBM pin budget:

1. Safe Prompt-Tail & Pre-Final Fork Checkpointing. A reasoning chat template
   rewrites the last ``safe_tail_offset`` prompt tokens on the next turn (the
   caller passes the model's value; Qwen3.5's is in ``models/qwen3_5/``). When
   ``num_prompt_tokens`` lands that close above a hash or Mamba block boundary,
   vLLM's tail checkpoint covers tokens the next turn changes.
   ``prepare_prefill_split`` and ``adjust_prefill_split`` then move the
   checkpoint to the one vLLM takes for ``num_prompt_tokens - safe_tail_offset``,
   and also checkpoint the pre-final full block of fork candidates so later
   requests that share all but the last block hit immediately. Without this
   checkpoint, vLLM's shared-prefix boundary snapshots the junction only when
   a second request reaches it, so that second request still recomputes the
   prefix. A fork candidate is decided once, at the request's first prefill
   chunk, from ``start <= 0`` (cold prefill), never from the request id. When
   vLLM's lookup set a junction below the fork checkpoint (a prefix shared
   with an earlier request), the chunk stops there and vLLM keeps that
   state; once the prefill has passed it, the junction moves to the fork
   checkpoint, and the passed junction is recorded so its state is kept too.
   Every checkpoint position comes from vLLM's
   ``get_mamba_prefill_checkpoint_position``, with the Mamba manager's EAGLE
   block drop and the block pool's hash lookahead (``prompt_tail``).
2. Pin running (full boundary + partial tail + fork junctions). Once a decoding
   request has released its full boundary snapshot or its CoW partial-tail
   snapshot (ref_cnt 0), take a reference on it. The Mamba groups use
   ``HybridRetentionMambaManager``, a ``MambaManager`` registered through
   ``KVCacheSpecRegistry`` for ``HybridRetentionMambaSpec``: it records the
   block vLLM keys at the prompt's tail checkpoint and the block a CoW moves
   that key to, in addition to dual-boundary probing, so both blocks are
   tracked and pinned.
3. Refresh & Demote at turn end. When a request finishes, its snapshot blocks
   are placed at the MRU end of the free queue after its attention blocks, and
   unreachable decode-output attention blocks past the last retained snapshot
   (+1 EAGLE block) are demoted to the head of the free queue.
4. Bounded Cross-Turn Conversation LRU + Fork-Anchor LRU + Compact 1-Turn
   Rollback Window. At the end of a turn, ownership of at most 2 Mamba blocks
   per Mamba group (full boundary + partial tail) is transferred into
   ``_conv_lru`` (``_MAX_CONVERSATIONS``, 96). When a newer
   turn of the same conversation finishes, up to
   ``_KEEP_PRIOR_TURNS`` (1) prior turn entries are
   compacted in-place to retain only their full-block boundary (releasing the
   prior turn's CoW partial-tail block), and shared root/fork junctions are
   retained in ``_fork_lru`` so sibling branches never evict each other's
   common prefix. "Same conversation" means "extends the retained prefix"
   (chained block-hash match), and fork anchors are keyed by block hash. A
   request whose lookup junction was recorded keeps two anchors: its fork
   checkpoint and, stored after it, vLLM's junction; when the cap or a
   shortage takes one of the two, the fork checkpoint goes first.
   Total pinned Mamba blocks, the running requests' pins included, are
   strictly capped by ``max_pinned_blocks`` (``_MAX_PINNED_BLOCKS``, 360, by
   default; 0 keeps nothing), and guards on ``block_pool.get_new_blocks`` /
   ``allocate_slots`` evict retained entries, then release running pins,
   when the pool itself is short of blocks. An ``allocate_slots`` refusal is
   classified first (see ``ALLOC_NONE_REASONS``); only a real shortage that
   the retained blocks can cover evicts, and only as many as cover it.

Models without a Mamba group, or with prefix caching off, are untouched. A
scheduler builds this only where :func:`retention_wanted` says so, on a KV
cache manager built from :func:`retention_kv_cache_config`.
"""

from __future__ import annotations

import dataclasses
import inspect
import time
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any, NamedTuple, cast

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator, SpecGroup
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    MambaSpec,
    get_mamba_prefill_checkpoint_position,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.request import Request

from vllm_torchtpu.core.scheduler_utils import format_counts, is_waiting_status
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_LOG_EVERY = 1000
# Give up pinning when decode has gone this many Mamba blocks past the prompt
# without the snapshot being released (e.g. another running request shares it).
_PIN_MAX_DECODE_BLOCKS = 4
# Probes that found no boundary snapshot scan the whole prompt; cap them.
_PIN_MAX_MISSED_PROBES = 3
# Maximum fork/root junction entries retained in _fork_lru (3 blocks each).
_MAX_FORK_LRU_ENTRIES = 16
# Over the pinned-block cap, fork anchors beyond this many are evicted before
# any latest-turn conversation entry: conversations hold the next turn's
# boundary, and this many anchors still cover the shared roots in use.
_MIN_FORK_ANCHORS_KEPT = 8
# Safety bound on per-request fork decisions (normally popped on finish).
_MAX_FORK_DECISIONS = 8192
# Why KVCacheManager.allocate_slots returned None:
#   inflight_reserve: required <= free but required > free - reserved_blocks, the
#     async-load admission gate that keeps the remaining-prompt blocks of every
#     in-flight prefill free (Scheduler._inflight_prefill_reserved_blocks).
#   no_blocks: required > free, a real shortage.
#   same_step: the hit ends on a Mamba block cached earlier in this step, which
#     MambaManager.get_num_blocks_to_allocate refuses with num_gpu_blocks + 1.
#   unknown: none of the above could be established.
# "required" is the coordinator's block count plus the waiting-request watermark.
ALLOC_NONE_REASONS = ("inflight_reserve", "no_blocks", "same_step", "unknown")
# The guard reads an allocate_slots call's arguments by vLLM's parameter
# names, whether the caller passed them by position or by keyword.
_ALLOCATE_SLOTS_SIGNATURE = inspect.signature(KVCacheManager.allocate_slots)
# Retention bounds and policy: the values the Qwen3.5 prefill legs were
# measured with (none of them set another value). The constructor arguments
# override them. The safe-tail offset belongs to a model's chat template, so
# the caller always passes it.
_MAX_CONVERSATIONS = 96
_MAX_PINNED_BLOCKS = 360
_KEEP_PRIOR_TURNS = 1
_SMART_FORK = True


class _ConvLRUEntry(NamedTuple):
    conv_key: Any
    req_id: str
    first_hash: Any
    boundary_idx: int
    boundary_hash: Any
    blocks: list[KVCacheBlock]
    hit: int
    full_blocks: tuple[KVCacheBlock, ...] = ()
    is_prior: bool = False
    is_root: bool = False
    # Token count of ``full_blocks``' boundary and the request's block hash
    # there: the key a fork anchor at that boundary has (``_store_in_fork_lru``).
    full_hit: int = 0
    full_boundary_hash: Any = None


class _ForkLRUEntry(NamedTuple):
    fork_key: Any
    req_id: str
    boundary_idx: int
    boundary_hash: Any
    blocks: list[KVCacheBlock]
    hit: int


class _PromptTail(NamedTuple):
    """A prompt's checkpoint positions, from vLLM's
    ``get_mamba_prefill_checkpoint_position`` (all in tokens)."""

    # The prompt length the next turn keeps: ``num_prompt_tokens`` minus the
    # safe-tail offset when the prompt ends that close above a block boundary.
    eff: int
    # The hash-block checkpoint retention keeps: vLLM's own (``raw_fine``)
    # unless that one covers a token the next turn rewrites, else vLLM's for
    # ``eff``.
    fine: int
    # The Mamba-block checkpoint for ``eff``, and the fork checkpoint one Mamba
    # block below it.
    full: int
    fork: int
    # vLLM's hash-block checkpoint for the whole prompt.
    raw_fine: int

    @property
    def tainted(self) -> bool:
        """Whether vLLM's own tail checkpoint covers a token past ``eff``."""
        return self.raw_fine > self.eff


@dataclasses.dataclass(frozen=True)
class HybridRetentionMambaSpec(MambaSpec):
    """An align-mode ``MambaSpec`` whose group gets
    ``HybridRetentionMambaManager``.

    :func:`retention_kv_cache_config` builds it on the scheduler's copy of the
    KV cache config. It adds no field, so the workers' ``MambaSpec`` describes
    the same memory. Registered by :func:`register_hybrid_retention_mamba_spec`,
    not at import time: a registration at import time would run before vLLM's
    built-in specs and keep them from loading.
    """


class HybridRetentionMambaManager(MambaManager):
    """vLLM's ``MambaManager``, plus what hybrid-state retention records for a
    running request: the block vLLM keys at the prompt's tail checkpoint, and
    the block a copy-on-write moves that key to. It also keeps vLLM's tail
    checkpoint off the tokens a reasoning chat template rewrites (see
    :meth:`HybridStateRetention.prompt_tail`). With no retention attached it
    is vLLM's ``MambaManager``.

    The overrides keep vLLM's signatures, and read vLLM's
    ``_checkpoints``, ``_partial_hit_reqs`` and ``_pending_cow_copies``
    directly, so the type checker or the first call flags a vLLM rename.
    """

    def __init__(
        self, kv_cache_spec: MambaSpec, block_pool: BlockPool, **kwargs: Any
    ) -> None:
        super().__init__(kv_cache_spec, block_pool, **kwargs)
        self.retention: HybridStateRetention | None = None

    def _cache_partial_tail_block(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None,
    ) -> BlockHashWithGroupId | None:
        retention = self.retention
        if retention is None:
            return super()._cache_partial_tail_block(
                request, num_tokens, retention_interval
            )
        request_id = request.request_id
        # vLLM keys an internal checkpoint at its own position, whatever
        # ``num_tokens`` is.
        checkpoint = self._checkpoints.get(request_id)
        orig_prompt = request.num_prompt_tokens
        safe_prompt = None
        if checkpoint is None:
            tail = retention.prompt_tail(orig_prompt)
            if tail.tainted:
                if num_tokens == tail.fine and tail.fine > tail.full:
                    # TODO(vllm-project/vllm#73501): Remove this rewrite
                    # once the pinned vLLM lets a Mamba prefill checkpoint
                    # stop short of the tail tokens the next turn rewrites.
                    # vLLM checkpoints only at its own position for the
                    # prompt; give it the safe prompt for this one call.
                    safe_prompt = tail.eff
                elif num_tokens == tail.raw_fine:
                    return None
        if safe_prompt is not None:
            request.num_prompt_tokens = safe_prompt
        try:
            block_hash = super()._cache_partial_tail_block(
                request, num_tokens, retention_interval
            )
        finally:
            if safe_prompt is not None:
                request.num_prompt_tokens = orig_prompt
        if block_hash is not None:
            # The block and token count vLLM keyed: an internal checkpoint's
            # reserved block at its position, a partial tail's source block,
            # or the block that ends on a block-aligned boundary.
            if checkpoint is not None:
                position, block_idx = checkpoint
                block = self.req_to_blocks[request_id][block_idx]
            elif num_tokens % self.block_size:
                position, block = num_tokens, self._partial_hit_reqs[request_id][1]
            else:
                position = num_tokens
                block = self.req_to_blocks[request_id][
                    cdiv(num_tokens, self.block_size) - 1
                ]
            retention.track_block(request_id, self.kv_cache_group_id, block, position)
        return block_hash

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        retention = self.retention
        if retention is None:
            return super().allocate_new_blocks(
                request_id, num_tokens, num_tokens_main_model
            )
        partial_hit = self._partial_hit_reqs.get(request_id)
        num_copies_before = len(self._pending_cow_copies)
        blocks = super().allocate_new_blocks(
            request_id, num_tokens, num_tokens_main_model
        )
        if partial_hit is not None:
            source = partial_hit[1]
            for copied, copy in self._pending_cow_copies[num_copies_before:]:
                if copied is source:
                    retention.replace_tracked_block(
                        request_id, self.kv_cache_group_id, source, copy
                    )
        return blocks


def register_hybrid_retention_mamba_spec() -> None:
    """Maps ``HybridRetentionMambaSpec`` to ``HybridRetentionMambaManager`` in
    vLLM's registry.

    Called from ``TpuPlatform.register_custom_kv_cache_specs``, which vLLM runs
    right after registering its built-in specs, in each process that looks a
    manager up. Registering the same pair again is a no-op.
    """
    KVCacheSpecRegistry.register(
        HybridRetentionMambaSpec,
        HybridRetentionMambaManager,
        uniform_type_base_spec=MambaSpec,
    )


def retention_kv_cache_config(kv_cache_config: KVCacheConfig) -> KVCacheConfig:
    """A copy of ``kv_cache_config`` whose align-mode ``MambaSpec`` groups use
    ``HybridRetentionMambaSpec``, so vLLM gives them
    ``HybridRetentionMambaManager``.

    A scheduler that builds :class:`HybridStateRetention` hands this copy to
    vLLM's scheduler, which builds its KV cache manager from it. Other groups,
    and Mamba groups of another spec class, are kept as they are.
    """
    groups = []
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if type(spec) is MambaSpec and spec.mamba_cache_mode == "align":
            fields = {
                f.name: getattr(spec, f.name)
                for f in dataclasses.fields(spec)
                if f.init
            }
            group = dataclasses.replace(
                group, kv_cache_spec=HybridRetentionMambaSpec(**fields)
            )
        groups.append(group)
    return dataclasses.replace(kv_cache_config, kv_cache_groups=groups)


def retention_wanted(vllm_config: VllmConfig) -> bool:
    """Whether a scheduler should keep hybrid-state snapshots: on a KV producer
    (a prefill leg). ``HybridStateRetention.enabled`` then also requires
    a Mamba group, a full-attention group and prefix caching."""
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        return False
    return kv_transfer_config.kv_role == "kv_producer"


def _allocate_slots_arguments(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """An allocate_slots call's arguments (``self`` excluded) by vLLM's
    parameter names, with vLLM's defaults for those not passed."""
    bound = _ALLOCATE_SLOTS_SIGNATURE.bind(None, *args, **kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


class HybridStateRetention:
    """Keeps GDN boundary, partial-tail, and fork-junction snapshots alive
    during decode and across multi-turn conversation think-time."""

    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        *,
        safe_tail_offset: int,
        max_conversations: int | None = None,
        max_pinned_blocks: int | None = None,
        keep_prior_turns: int | None = None,
        smart_fork: bool | None = None,
    ) -> None:
        """``safe_tail_offset``: how many trailing prompt tokens the model's
        chat template rewrites on the next turn of a conversation (Qwen3.5's
        is ``models.qwen3_5.retention.SAFE_TAIL_OFFSET``); 0 keeps vLLM's tail
        checkpoints as they are."""
        self.kvm = kv_cache_manager
        coordinator = kv_cache_manager.coordinator
        # Only vLLM's hybrid coordinator, which a model with more than one KV
        # cache spec type gets, groups the specs. The unitary coordinator
        # (one spec type) and the one without prefix caching have no Mamba
        # group beside full attention, so retention stays off with them.
        groups: list[SpecGroup] = (
            coordinator.attention_groups
            if isinstance(coordinator, HybridKVCacheCoordinator)
            else []
        )
        # Read only while ``enabled``, which needs the hybrid coordinator.
        self.coordinator = cast(HybridKVCacheCoordinator, coordinator)
        self.mamba_groups = [g for g in groups if isinstance(g.spec, MambaSpec)]
        self.attn_group_ids = [
            gid
            for g in groups
            if isinstance(g.spec, FullAttentionSpec)
            for gid in g.group_ids
        ]
        self.enabled = bool(
            kv_cache_manager.enable_caching
            and self.mamba_groups
            and self.attn_group_ids
        )
        self.block_pool: BlockPool = coordinator.block_pool
        if max_conversations is None:
            max_conversations = _MAX_CONVERSATIONS
        self.max_conversations = max(0, int(max_conversations))
        if max_pinned_blocks is None:
            max_pinned_blocks = _MAX_PINNED_BLOCKS
        self.max_pinned_blocks = max(0, int(max_pinned_blocks))
        self._explicit_keep_prior = keep_prior_turns
        if smart_fork is None:
            smart_fork = _SMART_FORK
        self.smart_fork = bool(smart_fork)
        self.safe_tail_offset = max(0, int(safe_tail_offset))

        # request_id -> (pinned snapshot blocks, snapshot hit length)
        self._pinned: dict[str, tuple[list[KVCacheBlock], int]] = {}
        # request_id -> (pinned pre-final/fork blocks, fork hit length)
        self._fork_pinned: dict[str, tuple[list[KVCacheBlock], int]] = {}
        # request_id -> (pinned blocks at vLLM's lookup junction, its length)
        self._junction_pinned: dict[str, tuple[list[KVCacheBlock], int]] = {}
        # request_id -> the junction vLLM set from the request's prefix lookup,
        # recorded when prepare_prefill_split moved it to the fork checkpoint
        # after the prefill passed it (dropped when the request is freed).
        self._lookup_junction: dict[str, int] = {}
        # request_ids that pinned their full boundary block and are still
        # waiting for their CoW partial-tail block to be created/released.
        self._pending_partial: set[str] = set()
        # request_id -> {(gid, boundary_tokens): (block, boundary_tokens)}
        # populated by HybridRetentionMambaManager (track_block and
        # replace_tracked_block).
        self._tracked_blocks: dict[
            str, dict[tuple[int, int], tuple[KVCacheBlock, int]]
        ] = {}
        # Cross-turn conversation LRU: conv_key -> _ConvLRUEntry
        self._conv_lru: OrderedDict[Any, _ConvLRUEntry] = OrderedDict()
        # Cross-turn fork/root junction LRU: fork_key -> _ForkLRUEntry
        self._fork_lru: OrderedDict[Any, _ForkLRUEntry] = OrderedDict()
        # request_id -> fork-candidate decision taken at its first prefill
        # chunk (kept across chunks and preemption, dropped at finish).
        self._fork_decision: dict[str, bool] = {}

        # request_id -> number of probes that found no snapshot
        self._missed: dict[str, int] = {}
        self._gave_up: set[str] = set()
        self._n_freed = 0
        self._n_pinned = 0
        self._n_refreshed = 0
        self._n_demoted_blocks = 0
        self._n_no_state = 0
        self._n_conv_retained = 0
        self._n_conv_evicted = 0
        self._n_fork_retained = 0
        self._n_fork_evicted = 0
        self._n_running_released = 0
        self._last_log_t = time.monotonic()
        # allocate_slots refusals by reason, and the retained entries each
        # reason evicted (cumulative).
        self.alloc_none: dict[str, int] = dict.fromkeys(ALLOC_NONE_REASONS, 0)
        self.alloc_none_evicted: dict[str, int] = dict.fromkeys(ALLOC_NONE_REASONS, 0)
        # Per scheduler step (reset by begin_step): refusal reasons of
        # waiting-request allocations, and waiting-request admissions.
        self.step_waiting_none: list[str] = []
        self.step_admits = 0
        self.step_async_admits = 0
        # Last coordinator.get_num_blocks_to_allocate result inside the
        # current allocate_slots call.
        self._last_need: int | None = None

        if self.enabled:
            stock = self._stock_mamba_groups()
            if stock:
                # Without the subclass nothing records the partial-tail
                # blocks or keeps the tail checkpoint off the rewritten tokens.
                logger.warning_once(
                    "Hybrid-state retention is off: the Mamba KV cache groups "
                    "%s do not use HybridRetentionMambaManager; build the KV "
                    "cache manager from retention_kv_cache_config(). GDN "
                    "snapshots are not kept across turns.",
                    ", ".join(str(gid) for gid in stock),
                )
                self.enabled = False
        if self.enabled:
            missing = self._missing_hook_targets()
            if missing:
                # Guards installed without these would pin snapshots without
                # the eviction under pressure.
                logger.warning_once(
                    "Hybrid-state retention is off: this vLLM has no %s, which "
                    "the retention guards wrap. GDN snapshots are not kept "
                    "across turns.",
                    ", ".join(missing),
                )
                self.enabled = False
        if self.enabled:
            self._attach_mamba_managers()
            self._install_block_pool_guards()

    def _mamba_group_ids(self) -> list[int]:
        return [gid for group in self.mamba_groups for gid in group.group_ids]

    def _mamba_manager(self, gid: int) -> HybridRetentionMambaManager:
        """Mamba group ``gid``'s manager; ``enabled`` needs every Mamba group
        to use ``HybridRetentionMambaManager`` (``_stock_mamba_groups``)."""
        return cast(
            HybridRetentionMambaManager, self.coordinator.single_type_managers[gid]
        )

    def _attach_mamba_managers(self) -> None:
        """Makes each Mamba group's HybridRetentionMambaManager report to this
        retention."""
        for gid in self._mamba_group_ids():
            self._mamba_manager(gid).retention = self

    def _stock_mamba_groups(self) -> list[int]:
        """The Mamba KV cache groups whose manager is not
        ``HybridRetentionMambaManager``."""
        managers = self.coordinator.single_type_managers
        return [
            gid
            for gid in self._mamba_group_ids()
            if not isinstance(managers[gid], HybridRetentionMambaManager)
        ]

    def _missing_hook_targets(self) -> list[str]:
        """The vLLM methods the guards wrap that this vLLM does not have."""
        targets: list[tuple[str, Any, str]] = [
            ("BlockPool", self.block_pool, "get_new_blocks"),
            ("BlockPool", self.block_pool, "reset_prefix_cache"),
            ("KVCacheCoordinator", self.coordinator, "get_num_blocks_to_allocate"),
            ("KVCacheManager", self.kvm, "allocate_slots"),
        ]
        return [
            f"{owner}.{name}"
            for owner, obj, name in targets
            if not callable(getattr(obj, name, None))
        ]

    def _get_keep_prior_turns(self) -> int:
        if self._explicit_keep_prior is not None:
            return max(0, int(self._explicit_keep_prior))
        return _KEEP_PRIOR_TURNS

    # --------------------------------------------- partial-tail tracking
    def track_block(
        self, request_id: str, gid: int, block: KVCacheBlock, boundary_tokens: int
    ) -> None:
        """Records ``block``, which vLLM keyed at ``boundary_tokens`` for
        ``request_id`` in Mamba group ``gid``."""
        if block.is_null:
            return
        per_req = self._tracked_blocks.setdefault(request_id, {})
        per_req[(gid, boundary_tokens)] = (block, boundary_tokens)

    def replace_tracked_block(
        self,
        request_id: str,
        gid: int,
        old_block: KVCacheBlock,
        new_block: KVCacheBlock,
    ) -> None:
        """Follows a copy-on-write that moved ``old_block``'s key to
        ``new_block``."""
        per_req = self._tracked_blocks.get(request_id)
        if not per_req:
            return
        for key, (blk, b_tokens) in list(per_req.items()):
            if key[0] == gid and blk is old_block:
                per_req[key] = (new_block, b_tokens)

    def _install_block_pool_guards(self) -> None:
        """Guard BlockPool.get_new_blocks (and KVCacheManager.allocate_slots /
        reset_prefix_cache) so cross-turn Mamba pins, then running requests'
        pins, are released when the pool is short of blocks."""
        # The guards rebind methods on these vLLM instances, so they are
        # handled untyped here.
        pool: Any = self.block_pool
        if not getattr(pool, "_hybrid_retention_guarded", False):
            pool._hybrid_retention_guarded = True
            orig_get_new_blocks = pool.get_new_blocks

            def _guarded_get_new_blocks(
                num_blocks: int, _orig: Any = orig_get_new_blocks
            ) -> Any:
                while self._get_num_free_blocks() < num_blocks:
                    if not self._release_one_pin():
                        break
                return _orig(num_blocks)

            pool.get_new_blocks = _guarded_get_new_blocks

            orig_reset = pool.reset_prefix_cache

            def _guarded_reset_prefix_cache(
                _orig: Any = orig_reset,
            ) -> Any:
                self.evict_all_conversations()
                return _orig()

            pool.reset_prefix_cache = _guarded_reset_prefix_cache

        kvm: Any = self.kvm
        if not getattr(kvm, "_hybrid_retention_guarded", False):
            kvm._hybrid_retention_guarded = True
            coordinator: Any = self.coordinator
            orig_need = coordinator.get_num_blocks_to_allocate

            def _recorded_need(
                *args: Any, _orig: Any = orig_need, **kwargs: Any
            ) -> Any:
                need = _orig(*args, **kwargs)
                self._last_need = need
                return need

            coordinator.get_num_blocks_to_allocate = _recorded_need

            orig_allocate_slots = kvm.allocate_slots

            def _guarded_allocate_slots(
                *args: Any,
                _orig: Any = orig_allocate_slots,
                **kwargs: Any,
            ) -> Any:
                return self._allocate_slots_with_eviction(_orig, args, kwargs)

            kvm.allocate_slots = _guarded_allocate_slots

    def _allocate_slots_with_eviction(
        self, orig: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        """Calls allocate_slots; on a real block shortage that the retained
        blocks can cover, releases the shortfall (retained entries first, then
        running requests' pins) and retries."""
        self._last_need = None
        res = orig(*args, **kwargs)
        call = _allocate_slots_arguments(args, kwargs)
        request = call["request"]
        reason = None
        while res is None:
            reason, required, free = self._classify_allocate_none(request, call)
            if reason != "no_blocks":
                break
            if free + self._num_releasable_blocks() < required:
                # Releasing every pin would still leave the request refused.
                break
            evicted = 0
            while self._get_num_free_blocks() < required:
                if not self._release_one_pin():
                    break
                evicted += 1
            if evicted == 0:
                break
            self.alloc_none_evicted["no_blocks"] += evicted
            self._last_need = None
            res = orig(*args, **kwargs)
        waiting = is_waiting_status(request)
        if res is None:
            if reason is None:
                reason = "unknown"
            self.alloc_none[reason] += 1
            if waiting:
                self.step_waiting_none.append(reason)
        elif waiting:
            self.step_admits += 1
            if call["delay_cache_blocks"]:
                self.step_async_admits += 1
        return res

    def _classify_allocate_none(
        self, request: Request, call: dict[str, Any]
    ) -> tuple[str, int, int]:
        """Returns (reason, required blocks, free blocks) for a None from
        allocate_slots, given the call's arguments by name
        (``_allocate_slots_arguments``); mirrors the two refusal checks in
        vLLM's KVCacheManager.allocate_slots."""
        free = self._get_num_free_blocks()
        if self._same_step_hit(call["new_computed_blocks"]):
            return "same_step", 0, free
        need = self._last_need
        if not isinstance(need, int):
            return "unknown", 0, free
        watermark = 0
        if call["has_scheduled_reqs"] and is_waiting_status(request):
            watermark = self.kvm.watermark_blocks
        required = need + watermark
        if required > free:
            return "no_blocks", required, free
        reserved = call["reserved_blocks"]
        if reserved > 0 and required > free - reserved:
            return "inflight_reserve", required, free
        return "unknown", required, free

    def _same_step_hit(self, new_computed_blocks: KVCacheBlocks | None) -> bool:
        """Returns whether the hit's last Mamba block was cached earlier this step."""
        if new_computed_blocks is None:
            return False
        blocks = new_computed_blocks.blocks
        if not blocks:
            return False
        for group in self.mamba_groups:
            for gid in group.group_ids:
                if gid >= len(blocks) or not blocks[gid]:
                    continue
                cached = self._mamba_manager(gid).cached_blocks_this_step
                if cached and blocks[gid][-1].block_hash in cached:
                    return True
        return False

    def begin_step(self) -> None:
        """Clears the per-step allocation record; called once per schedule()."""
        self.step_waiting_none.clear()
        self.step_admits = 0
        self.step_async_admits = 0

    def _get_num_free_blocks(self) -> int:
        return self.block_pool.get_num_free_blocks()

    def _pinned_block_lists(self) -> list[list[KVCacheBlock]]:
        return [
            *(e.blocks for e in self._conv_lru.values()),
            *(e.blocks for e in self._fork_lru.values()),
            *(blocks for blocks, _ in self._junction_pinned.values()),
            *(blocks for blocks, _ in self._pinned.values()),
            *(blocks for blocks, _ in self._fork_pinned.values()),
        ]

    def num_pinned_blocks(self) -> int:
        """Return total number of physical Mamba blocks retention currently
        holds a reference on: ``_conv_lru``, ``_fork_lru`` and the running
        requests' pins (``_pinned``, ``_fork_pinned``, ``_junction_pinned``)."""
        return sum(len(blocks) for blocks in self._pinned_block_lists())

    def _num_releasable_blocks(self) -> int:
        """Pinned blocks that releasing would return to the free pool: those
        only retention holds (``num_pinned_blocks()`` unless a request also
        holds one)."""
        return sum(
            1 for blocks in self._pinned_block_lists() for b in blocks if b.ref_cnt == 1
        )

    def _release_one_pin(self) -> bool:
        """Releases one retained entry, or, with none left, one running
        request's pins; returns whether anything was released."""
        if self._conv_lru or self._fork_lru:
            return self.evict_oldest_retained()
        return self._release_one_running_pin()

    def _release_one_running_pin(self) -> bool:
        """Releases the oldest running request's fork-checkpoint pin, or with
        none left the oldest lookup-junction pin, or else the oldest snapshot
        pin; that request is not pinned again. vLLM's lookup junction is a
        prefix other requests share, so it outlasts the fork checkpoints."""
        for pins in (self._fork_pinned, self._junction_pinned, self._pinned):
            if pins:
                rid = next(iter(pins))
                blocks, _ = pins.pop(rid)
                to_free = [b for b in blocks if not b.is_null and b.ref_cnt > 0]
                if to_free:
                    self.block_pool.free_blocks(to_free)
                self._pending_partial.discard(rid)
                self._gave_up.add(rid)
                self._n_running_released += 1
                return True
        return False

    def _make_room(self, num_blocks: int) -> bool:
        """Evicts retained entries until ``num_blocks`` more pins fit under
        ``max_pinned_blocks``; returns whether they fit."""
        while self.num_pinned_blocks() + num_blocks > self.max_pinned_blocks:
            if not (self._conv_lru or self._fork_lru):
                return False
            if not self._evict_for_cap():
                return False
        return True

    # ---------------------------------------------- prefill split coordination
    def _mamba_block_size(self) -> int:
        return self._mamba_manager(self.mamba_groups[0].group_ids[0]).block_size

    def _alignment_tokens(self) -> int:
        alignment = self.coordinator._cache_hit_alignment_tokens
        return alignment if alignment > 0 else self._mamba_block_size()

    def _max_retained_blocks_per_turn(self) -> int:
        num_mamba_gids = max(1, sum(len(g.group_ids) for g in self.mamba_groups))
        return 2 * num_mamba_gids

    def _effective_prompt_tokens(self, prompt: int) -> int:
        """Return the prompt length the next turn keeps: ``prompt`` minus
        ``safe_tail_offset`` when ``prompt`` lands within ``safe_tail_offset``
        tokens above a hash or Mamba block boundary (a reasoning chat template
        rewrites those trailing tokens), else ``prompt``."""
        offset = self.safe_tail_offset
        if offset > 0 and prompt > offset:
            hb = self._alignment_tokens()
            bs = self._mamba_block_size()
            if (prompt % hb) < offset or (prompt % bs) < offset:
                return prompt - offset
        return prompt

    def _checkpoint_position(self, num_tokens: int, block_size: int) -> int:
        """vLLM's Mamba prefill checkpoint for a ``num_tokens`` prompt at
        ``block_size`` granularity, with the Mamba managers' EAGLE block drop
        and the block pool's hash lookahead, as vLLM's scheduler and
        ``MambaManager`` compute it."""
        gid = self.mamba_groups[0].group_ids[0]
        drop = self._mamba_manager(gid).drop_eagle_checkpoint_block
        return get_mamba_prefill_checkpoint_position(
            num_tokens,
            block_size,
            drop,
            num_hash_lookahead_tokens=self.block_pool.num_hash_lookahead_tokens,
        )

    def prompt_tail(self, num_prompt_tokens: int) -> _PromptTail:
        """The checkpoint positions of a ``num_prompt_tokens`` prompt.

        vLLM checkpoints the prompt's tail at ``raw_fine`` (hash blocks). If
        that covers a token past the safe prompt ``eff``, retention
        checkpoints where vLLM would for ``eff`` instead (``fine``); ``full``
        is the Mamba block checkpoint for ``eff`` and ``fork`` the one a block
        below it.
        """
        hb = self._alignment_tokens()
        bs = self._mamba_block_size()
        eff = self._effective_prompt_tokens(num_prompt_tokens)
        raw_fine = self._checkpoint_position(num_prompt_tokens, hb)
        fine = raw_fine if raw_fine <= eff else self._checkpoint_position(eff, hb)
        full = self._checkpoint_position(eff, bs)
        return _PromptTail(
            eff=eff, fine=fine, full=full, fork=full - bs, raw_fine=raw_fine
        )

    def _is_fork_candidate(self, request: Request, start: int = 0) -> bool:
        """Return whether ``request`` should checkpoint its pre-final full block
        (``tail.fork``) as a shared fork junction.

        Decided once, at the request's first prefill chunk (the first call for
        its id), and reused for its later chunks: ``True`` iff the request starts
        as a cold prefill (``start <= 0``), independent of the request id.
        """
        if not self.smart_fork:
            return False
        rid = request.request_id
        decision = self._fork_decision.get(rid)
        if decision is not None:
            return decision
        prompt = request.num_prompt_tokens
        if start >= prompt:
            return False
        decision = start <= 0
        if len(self._fork_decision) >= _MAX_FORK_DECISIONS:
            self._fork_decision.pop(next(iter(self._fork_decision)))
        self._fork_decision[rid] = decision
        return decision

    def prepare_prefill_split(
        self, request: Request, start: int, num_new_tokens: int
    ) -> None:
        """Configure ``request.shared_prefix_boundary`` before
        ``Scheduler._mamba_block_aligned_split`` so ``MambaManager.cache_blocks``
        hashes the pre-final fork block (``tail.fork``) and/or the safe-tail
        full block when the safe prompt moves it below vLLM's own."""
        if not self.enabled:
            return
        prompt = request.num_prompt_tokens
        if prompt <= 0 or start >= prompt or num_new_tokens <= 0:
            return
        bs = self._mamba_block_size()
        tail = self.prompt_tail(prompt)
        full_boundary = tail.full
        cur_spb = request.shared_prefix_boundary

        if (
            self.smart_fork
            and full_boundary >= 2 * bs
            and self._is_fork_candidate(request, start)
        ):
            pre_full = tail.fork
            # A junction vLLM set below pre_full is moved once the prefill has
            # passed it: cache_blocks retains only the junction it is given.
            # The passed junction is recorded first. vLLM set it where the
            # lookup found a prefix other requests share, so its state (kept
            # when the chunk ended there) is kept as a fork anchor next to the
            # fork checkpoint's (_probe_lookup_junction). Retention itself
            # only sets pre_full or full_boundary, both above start here.
            if start < pre_full and (
                cur_spb == 0 or cur_spb <= start or cur_spb > pre_full
            ):
                if 0 < cur_spb <= start:
                    rid = request.request_id
                    if (
                        rid not in self._lookup_junction
                        and len(self._lookup_junction) >= _MAX_FORK_DECISIONS
                    ):
                        self._lookup_junction.pop(next(iter(self._lookup_junction)))
                    self._lookup_junction[rid] = cur_spb
                request.shared_prefix_boundary = pre_full
                cur_spb = pre_full

        # Pin the full boundary as the junction when it is below the raw
        # prompt's last full block, which vLLM's own replay boundary keeps.
        if (
            prompt // bs * bs > full_boundary >= bs
            and start < full_boundary
            and (cur_spb == 0 or cur_spb <= start)
        ):
            request.shared_prefix_boundary = full_boundary

    def prefill_checkpoint_stops(self, request: Request, start: int) -> list[int]:
        """Mamba state checkpoints this module needs past ``start``:
        ``tail.fork`` (smart-fork candidates), ``tail.full`` and
        ``tail.fine``."""
        if not self.enabled:
            return []
        prompt = request.num_prompt_tokens
        if prompt <= 0 or start >= prompt:
            return []
        bs = self._mamba_block_size()
        tail = self.prompt_tail(prompt)

        stops: list[int] = []
        if (
            self.smart_fork
            and tail.full >= 2 * bs
            and self._is_fork_candidate(request, start)
        ):
            stops.append(tail.fork)
        if tail.full >= bs:
            stops.append(tail.full)
        if tail.fine > tail.full:
            stops.append(tail.fine)
        return [s for s in stops if s > start]

    def adjust_prefill_split(self, request: Request, start: int, aligned: int) -> int:
        """Clip ``aligned`` prefill chunk tokens so the chunk stops at the
        Mamba state checkpoints this module needs (``tail.fork``,
        ``tail.full`` and ``tail.fine``)."""
        if not self.enabled or aligned <= 0:
            return aligned
        end = start + aligned
        stops = [s for s in self.prefill_checkpoint_stops(request, start) if s < end]
        if stops:
            return min(stops) - start
        return aligned

    # ------------------------------------------------------------------ probes
    def _probe(
        self, request: Request, max_length: int
    ) -> tuple[list[KVCacheBlock], int]:
        """Return (snapshot blocks of every Mamba group, hit length) for the
        longest retained snapshot at or below ``max_length`` (0 if none)."""
        if max_length <= 0:
            return [], 0
        coordinator = self.coordinator
        alignment = coordinator._cache_hit_alignment_tokens
        states: list[KVCacheBlock] = []
        hit = max_length
        for group in self.mamba_groups:
            mgr = coordinator.single_type_managers[group.group_ids[0]]
            hit_blocks, group_hit = group.manager_cls.find_longest_cache_hit(
                block_hashes=request.block_hashes,
                max_length=max_length,
                kv_cache_group_ids=group.group_ids,
                block_pool=self.block_pool,
                kv_cache_spec=group.spec,
                drop_eagle_block=False,
                alignment_tokens=alignment,
                dcp_world_size=mgr.dcp_world_size,
                pcp_world_size=mgr.pcp_world_size,
            )
            if group_hit <= 0:
                return [], 0
            hit = min(hit, group_hit)
            for blocks in hit_blocks:
                if blocks and not blocks[-1].is_null:
                    states.append(blocks[-1])
        return states, hit

    def _probe_own_states_with_full(
        self, request: Request
    ) -> tuple[list[KVCacheBlock], int, tuple[KVCacheBlock, ...], int]:
        """Probe both the full Mamba block boundary (``tail.full``) and the
        fine partial-tail boundary (up to the safe prompt), plus any tracked
        CoW partial-tail blocks, returning ``(states, hit, full_blocks,
        full_hit)``: ``full_hit`` is the token count of ``full_blocks``'
        boundary (0 without one)."""
        return self._probe_own(request)[:4]

    def _probe_own(
        self, request: Request
    ) -> tuple[list[KVCacheBlock], int, tuple[KVCacheBlock, ...], int, int]:
        """:meth:`_probe_own_states_with_full`'s result, plus the deepest
        state it took at or below the safe prompt (0 without one)."""
        raw_prompt = request.num_prompt_tokens
        if raw_prompt <= 0:
            return [], 0, (), 0, 0
        tail = self.prompt_tail(raw_prompt)
        target_len = tail.eff
        if target_len <= 0:
            return [], 0, (), 0, 0
        bs = self._mamba_block_size()

        states: list[KVCacheBlock] = []
        full_blocks: list[KVCacheBlock] = []
        seen_ids: set[int] = set()
        full_ids: set[int] = set()
        hit = 0
        full_hit = 0
        # The deepest state taken at or below the safe prompt.
        safe_hit = 0

        def take(found: list[KVCacheBlock], at: int) -> None:
            nonlocal full_hit, safe_hit
            if at <= target_len:
                safe_hit = max(safe_hit, at)
            for b in found:
                if id(b) not in seen_ids:
                    seen_ids.add(id(b))
                    states.append(b)
                if at % bs == 0 and id(b) not in full_ids:
                    full_ids.add(id(b))
                    full_blocks.append(b)
            if at % bs == 0:
                full_hit = max(full_hit, at)

        # 1. Full block boundary when distinct from the fine partial-tail
        #    boundary.
        if tail.full >= bs and tail.full < tail.fine:
            full_states, probed = self._probe(request, tail.full)
            if full_states and self._is_own_boundary(request, probed):
                take(full_states, probed)
                hit = max(hit, probed)

        # 2. Fine-grained partial-tail boundary or full boundary when the
        #    checkpoint is block-aligned.
        fine_states, fine_hit = self._probe(request, target_len)
        if (
            not fine_states or not self._is_own_boundary(request, fine_hit)
        ) and target_len < raw_prompt:
            fine_states, fine_hit = self._probe(request, raw_prompt)
        if fine_states and self._is_own_boundary(request, fine_hit):
            take(fine_states, fine_hit)
            hit = max(hit, fine_hit)

        # 3. Any CoW partial-tail blocks HybridRetentionMambaManager recorded.
        #    vLLM keys an internal checkpoint at its own position, which can
        #    cover a token past the safe prompt; such a block is taken only
        #    when no safe state was found.
        tracked = self._tracked_blocks.get(request.request_id)
        if tracked:
            own = [
                (b, b_tokens)
                for (_, _), (b, b_tokens) in sorted(tracked.items())
                if not b.is_null
                and b.block_hash is not None
                and self._is_own_boundary(request, b_tokens)
            ]
            if safe_hit or any(b_tokens <= target_len for _, b_tokens in own):
                own = [(b, n) for b, n in own if n <= target_len]
            for b, b_tokens in own:
                take([b], b_tokens)
                hit = max(hit, b_tokens)

        max_blocks = self._max_retained_blocks_per_turn()
        if len(states) > max_blocks:
            states = states[-max_blocks:]
            keep_ids = {id(b) for b in states}
            full_blocks = [b for b in full_blocks if id(b) in keep_ids]
        if not full_blocks:
            full_hit = 0
        return states, hit, tuple(full_blocks), full_hit, safe_hit

    def _probe_own_states(self, request: Request) -> tuple[list[KVCacheBlock], int]:
        states, hit, _, _ = self._probe_own_states_with_full(request)
        return states, hit

    def _tracked_past_the_safe_prompt(self, request: Request) -> set[int]:
        """The ids of this turn's tracked blocks keyed past the safe prompt:
        step 3 of :meth:`_probe_own` takes one only while the turn has no
        state at or below the safe prompt."""
        tracked = self._tracked_blocks.get(request.request_id)
        if not tracked:
            return set()
        eff = self.prompt_tail(request.num_prompt_tokens).eff
        return {id(b) for b, n in tracked.values() if n > eff}

    def _probe_fork_states(self, request: Request) -> tuple[list[KVCacheBlock], int]:
        """Probe the pre-final full block (``tail.fork``) or explicit
        ``request.shared_prefix_boundary`` when ``smart_fork`` is enabled."""
        if not self.smart_fork:
            return [], 0
        raw_prompt = request.num_prompt_tokens
        if raw_prompt <= 0:
            return [], 0
        bs = self._mamba_block_size()
        tail = self.prompt_tail(raw_prompt)
        full_boundary = tail.full
        spb = request.shared_prefix_boundary
        spb_aligned = (spb // bs) * bs

        fork_target = 0
        if bs <= spb_aligned < full_boundary:
            fork_target = spb_aligned
        elif full_boundary >= 2 * bs:
            # Any pre-final snapshot that exists (checkpointed by a fork
            # candidate) is worth keeping; non-candidates normally have none.
            fork_target = tail.fork

        if fork_target < bs:
            return [], 0
        fork_states, fork_hit = self._probe(request, fork_target)
        if fork_states and fork_hit == fork_target:
            return fork_states, fork_hit
        return [], 0

    def _probe_lookup_junction(
        self, request: Request
    ) -> tuple[list[KVCacheBlock], int]:
        """Probe the junction vLLM set from ``request``'s prefix lookup, which
        ``prepare_prefill_split`` recorded before moving it to the fork
        checkpoint (``_lookup_junction``), block-floored as
        ``_probe_fork_states`` floors ``shared_prefix_boundary``. Requests
        sharing that prefix resume there, so it is kept as a fork anchor next
        to the fork checkpoint."""
        if not self.smart_fork:
            return [], 0
        rid = request.request_id
        bs = self._mamba_block_size()
        target = (self._lookup_junction.get(rid, 0) // bs) * bs
        if target < bs:
            return [], 0
        states, hit = self._probe(request, target)
        if states and hit == target:
            return states, hit
        return [], 0

    def _is_own_boundary(self, request: Request, hit: int) -> bool:
        # This turn's snapshots end above its fork checkpoint (one Mamba block
        # below the full boundary, both from vLLM's checkpoint position: at
        # most eff - bs - 1 with the EAGLE block drop off, at most eff - 2 * bs
        # with it on); the fork checkpoint and anything older are shared-prefix
        # junctions, not this turn's snapshot.
        raw_prompt = request.num_prompt_tokens
        return hit > 0 and hit > self.prompt_tail(raw_prompt).fork

    # --------------------------------------- conversation & fork-anchor LRUs
    def _conv_key(self, request: Request) -> Any:
        block_hashes = request.block_hashes
        if block_hashes:
            return ("hash", len(block_hashes), block_hashes[-1])
        return ("id", request.request_id)

    def _claim_from_conv_lru_if_sole_owner(self, block: KVCacheBlock) -> bool:
        """If ``block`` is currently held solely by ``_conv_lru`` or
        ``_fork_lru`` (ref_cnt == 1), transfer its +1 ref out to the caller."""
        if block.ref_cnt != 1:
            return False
        for key, entry in list(self._conv_lru.items()):
            for idx, b in enumerate(entry.blocks):
                if b is block:
                    remaining = entry.blocks[:idx] + entry.blocks[idx + 1 :]
                    rem_full = tuple(fb for fb in entry.full_blocks if fb is not block)
                    if remaining:
                        self._conv_lru[key] = entry._replace(
                            blocks=remaining, full_blocks=rem_full
                        )
                    else:
                        del self._conv_lru[key]
                    return True
        for fkey, fentry in list(self._fork_lru.items()):
            for idx, b in enumerate(fentry.blocks):
                if b is block:
                    remaining = fentry.blocks[:idx] + fentry.blocks[idx + 1 :]
                    if remaining:
                        self._fork_lru[fkey] = fentry._replace(blocks=remaining)
                    else:
                        del self._fork_lru[fkey]
                    return True
        return False

    def _promote_entry_to_fork_lru(self, entry: _ConvLRUEntry) -> bool:
        """Transfer ``entry.full_blocks`` from ``_conv_lru`` into ``_fork_lru``
        without changing ``ref_cnt`` on the transferred full blocks, freeing
        any partial-tail blocks in ``entry.blocks``."""
        if not self.smart_fork or not entry.full_blocks:
            return False
        full_set = {id(b) for b in entry.full_blocks}
        keep_full = [
            b
            for b in entry.blocks
            if id(b) in full_set and not b.is_null and b.ref_cnt > 0
        ]
        drop_partial = [
            b
            for b in entry.blocks
            if id(b) not in full_set and not b.is_null and b.ref_cnt > 0
        ]
        if drop_partial:
            self.block_pool.free_blocks(drop_partial)
        if not keep_full:
            return False

        bs = self._mamba_block_size()
        hb = self._alignment_tokens()
        full_hit = entry.full_hit
        if full_hit < bs:
            self.block_pool.free_blocks(keep_full)
            return False
        # The key _store_in_fork_lru builds for an anchor at this boundary:
        # the full block's index and the request's hash there (not the
        # partial tail's, which a root turn's boundary_hash is).
        b_idx = full_hit // hb - 1
        fkey = (
            ("fork_hash", b_idx, entry.full_boundary_hash)
            if entry.full_boundary_hash is not None
            else ("fork_id", entry.req_id, full_hit)
        )
        if fkey in self._fork_lru:
            self.evict_fork_anchor(fkey)
        self._fork_lru[fkey] = _ForkLRUEntry(
            fork_key=fkey,
            req_id=entry.req_id,
            boundary_idx=b_idx,
            boundary_hash=entry.full_boundary_hash,
            blocks=keep_full,
            hit=full_hit,
        )
        self._fork_lru.move_to_end(fkey)
        self._n_fork_retained += 1
        while len(self._fork_lru) > _MAX_FORK_LRU_ENTRIES:
            if not self.evict_oldest_fork_anchor():
                break
        return True

    def _compact_conv_entry(self, conv_key: Any) -> None:
        """Compact a prior turn entry in ``_conv_lru`` in-place to retain only
        its full-block boundary (``entry.full_blocks``), unpinning any CoW
        partial-tail block."""
        entry = self._conv_lru.get(conv_key)
        if entry is None or entry.is_prior:
            return
        full_set = {id(b) for b in entry.full_blocks}
        keep_full = [b for b in entry.blocks if id(b) in full_set]
        drop_partial = [
            b
            for b in entry.blocks
            if id(b) not in full_set and not b.is_null and b.ref_cnt > 0
        ]
        if drop_partial:
            self.block_pool.free_blocks(drop_partial)
        if keep_full:
            self._conv_lru[conv_key] = entry._replace(blocks=keep_full, is_prior=True)
        else:
            self._conv_lru.pop(conv_key, None)
            self._n_conv_evicted += 1

    def _evict_matching_conv_entries(self, request: Request) -> bool:
        """Evict or compact old entries in ``_conv_lru`` for ``request``'s
        conversation beyond ``keep_prior`` turns (default 1 compacted turn).
        An entry belongs to ``request``'s conversation when ``request`` extends
        its retained prefix (block hash at the entry's boundary matches).
        Returns True if ``request`` had no prior conversation match (root turn)."""
        block_hashes = request.block_hashes
        keep_prior = self._get_keep_prior_turns()

        if not self._conv_lru:
            return True

        conv_key = self._conv_key(request)
        exact_evict: list[Any] = []
        prior_matches: list[Any] = []
        for key, entry in self._conv_lru.items():
            if key == conv_key:
                exact_evict.append(key)
                continue
            if (
                0 <= entry.boundary_idx < len(block_hashes)
                and entry.boundary_hash is not None
                and block_hashes[entry.boundary_idx] == entry.boundary_hash
            ):
                prior_matches.append(key)

        is_root = len(prior_matches) == 0 and len(exact_evict) == 0

        for key in exact_evict:
            self.evict_conversation(key)

        if keep_prior <= 0:
            for key in prior_matches:
                entry = self._conv_lru.get(key)
                if (
                    entry is not None
                    and self.smart_fork
                    and entry.is_root
                    and entry.full_blocks
                ):
                    self._conv_lru.pop(key, None)
                    self._promote_entry_to_fork_lru(entry)
                else:
                    self.evict_conversation(key)
        else:
            if len(prior_matches) > keep_prior:
                for key in prior_matches[:-keep_prior]:
                    entry = self._conv_lru.get(key)
                    if (
                        entry is not None
                        and self.smart_fork
                        and entry.is_root
                        and entry.full_blocks
                    ):
                        self._conv_lru.pop(key, None)
                        self._promote_entry_to_fork_lru(entry)
                    else:
                        self.evict_conversation(key)
            for key in prior_matches[-keep_prior:]:
                self._compact_conv_entry(key)

        return is_root

    def evict_conversation(self, conv_key: Any) -> bool:
        """Unpin and remove ``conv_key`` from the cross-turn conversation LRU."""
        entry = self._conv_lru.pop(conv_key, None)
        if entry is None:
            return False
        to_free = [b for b in entry.blocks if not b.is_null and b.ref_cnt > 0]
        if to_free:
            self.block_pool.free_blocks(to_free)
        self._n_conv_evicted += 1
        return True

    def evict_fork_anchor(self, fork_key: Any) -> bool:
        """Unpin and remove ``fork_key`` from the cross-turn fork-anchor LRU."""
        entry = self._fork_lru.pop(fork_key, None)
        if entry is None:
            return False
        to_free = [b for b in entry.blocks if not b.is_null and b.ref_cnt > 0]
        if to_free:
            self.block_pool.free_blocks(to_free)
        self._n_fork_evicted += 1
        return True

    def evict_oldest_fork_anchor(self) -> bool:
        """Evict the least-recently-used entry from ``_fork_lru``."""
        if not self._fork_lru:
            return False
        oldest_key = next(iter(self._fork_lru))
        return self.evict_fork_anchor(oldest_key)

    def evict_oldest_conversation(self) -> bool:
        """Evict the least-recently-used conversation from ``_conv_lru``
        (preferring compacted prior-turn entries first, or ``_fork_lru`` if
        ``_conv_lru`` is empty)."""
        if self._conv_lru:
            prior_key = next((k for k, v in self._conv_lru.items() if v.is_prior), None)
            if prior_key is not None:
                return self.evict_conversation(prior_key)
            oldest_key = next(iter(self._conv_lru))
            return self.evict_conversation(oldest_key)
        if self._fork_lru:
            return self.evict_oldest_fork_anchor()
        return False

    def evict_oldest_retained(self) -> bool:
        """Evict one retained entry when BlockPool free blocks run low,
        preferring compacted prior-turn entries and fork anchors before active
        latest-turn conversation boundaries."""
        for key, entry in self._conv_lru.items():
            if entry.is_prior:
                return self.evict_conversation(key)
        if self._fork_lru:
            return self.evict_oldest_fork_anchor()
        return self.evict_oldest_conversation()

    def evict_all_conversations(self) -> int:
        """Evict all entries from ``_conv_lru`` and ``_fork_lru``."""
        count = 0
        while self._fork_lru:
            if self.evict_oldest_fork_anchor():
                count += 1
            else:
                break
        while self._conv_lru:
            if self.evict_oldest_conversation():
                count += 1
            else:
                break
        return count

    def _evict_for_cap(self) -> bool:
        """Evicts one retained entry in cap order: a compacted prior turn,
        then fork anchors beyond ``_MIN_FORK_ANCHORS_KEPT``, then the oldest
        conversation, then the oldest fork anchor."""
        prior_key = next((k for k, v in self._conv_lru.items() if v.is_prior), None)
        if prior_key is not None:
            return self.evict_conversation(prior_key)
        if len(self._fork_lru) > _MIN_FORK_ANCHORS_KEPT:
            return self.evict_oldest_fork_anchor()
        if self._conv_lru:
            return self.evict_oldest_conversation()
        if self._fork_lru:
            return self.evict_oldest_fork_anchor()
        return False

    def _enforce_pinned_block_cap(self) -> None:
        """Enforce ``self.max_pinned_blocks`` over every block retention
        pins, the running requests' pins included, by evicting retained
        entries (compacted prior-turn entries first)."""
        while (
            self._conv_lru or self._fork_lru
        ) and self.num_pinned_blocks() > self.max_pinned_blocks:
            if not self._evict_for_cap():
                break

    def _store_in_fork_lru(
        self, request: Request, blocks: list[KVCacheBlock], hit: int
    ) -> None:
        if (
            not self.smart_fork
            or self.max_conversations <= 0
            or self.max_pinned_blocks <= 0
            or not blocks
            or hit <= 0
        ):
            return
        num_mamba_gids = max(1, sum(len(g.group_ids) for g in self.mamba_groups))
        candidates = [
            b
            for b in blocks[-num_mamba_gids:]
            if not b.is_null and b.block_hash is not None and b.ref_cnt == 0
        ]
        if not candidates:
            return
        rid = request.request_id
        block_hashes = request.block_hashes
        hb = self._alignment_tokens()
        boundary_idx = hit // hb - 1
        boundary_hash = (
            block_hashes[boundary_idx]
            if 0 <= boundary_idx < len(block_hashes)
            else None
        )
        if boundary_hash is not None:
            fkey: Any = ("fork_hash", boundary_idx, boundary_hash)
        else:
            fkey = ("fork_id", rid, hit)

        if fkey in self._fork_lru:
            self.evict_fork_anchor(fkey)

        retainable = [
            b
            for b in candidates
            if not b.is_null and b.block_hash is not None and b.ref_cnt == 0
        ]
        if not retainable:
            return

        self.block_pool.touch(retainable)
        self._fork_lru[fkey] = _ForkLRUEntry(
            fork_key=fkey,
            req_id=rid,
            boundary_idx=boundary_idx,
            boundary_hash=boundary_hash,
            blocks=retainable,
            hit=hit,
        )
        self._fork_lru.move_to_end(fkey)
        self._n_fork_retained += 1
        while len(self._fork_lru) > _MAX_FORK_LRU_ENTRIES:
            if not self.evict_oldest_fork_anchor():
                break
        self._enforce_pinned_block_cap()

    def _store_in_conv_lru(
        self,
        request: Request,
        blocks: list[KVCacheBlock],
        hit: int,
        full_blocks: tuple[KVCacheBlock, ...] = (),
        full_hit: int = 0,
    ) -> None:
        if (
            self.max_conversations <= 0
            or self.max_pinned_blocks <= 0
            or not blocks
            or hit <= 0
        ):
            return
        max_blocks = self._max_retained_blocks_per_turn()
        candidates = [
            b
            for b in blocks[-max_blocks:]
            if not b.is_null and b.block_hash is not None and b.ref_cnt == 0
        ]
        if not candidates:
            return

        is_root = self._evict_matching_conv_entries(request)

        # Re-filter in case _evict_matching_conv_entries changed ref_cnt.
        retainable = [
            b
            for b in candidates
            if not b.is_null and b.block_hash is not None and b.ref_cnt == 0
        ]
        if not retainable:
            return

        retainable_ids = {id(b) for b in retainable}
        retained_full = tuple(b for b in full_blocks if id(b) in retainable_ids)

        self.block_pool.touch(retainable)
        rid = request.request_id
        block_hashes = request.block_hashes
        first_hash = block_hashes[0] if block_hashes else None
        hb = self._alignment_tokens()
        boundary_idx = hit // hb - 1
        boundary_hash = (
            block_hashes[boundary_idx]
            if 0 <= boundary_idx < len(block_hashes)
            else None
        )
        if not retained_full:
            full_hit = 0
        full_idx = full_hit // hb - 1
        full_boundary_hash = (
            block_hashes[full_idx]
            if full_hit > 0 and 0 <= full_idx < len(block_hashes)
            else None
        )
        conv_key = self._conv_key(request)
        self._conv_lru[conv_key] = _ConvLRUEntry(
            conv_key=conv_key,
            req_id=rid,
            first_hash=first_hash,
            boundary_idx=boundary_idx,
            boundary_hash=boundary_hash,
            blocks=retainable,
            hit=hit,
            full_blocks=retained_full,
            is_prior=False,
            is_root=is_root,
            full_hit=full_hit,
            full_boundary_hash=full_boundary_hash,
        )
        self._conv_lru.move_to_end(conv_key)
        self._n_conv_retained += 1

        while len(self._conv_lru) > self.max_conversations:
            if not self.evict_oldest_conversation():
                break
        self._enforce_pinned_block_cap()

    # -------------------------------------------------------------------- pin
    def _maybe_log_telemetry(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_log_t) < 60.0:
            return
        self._last_log_t = now
        logger.info(
            "hybrid-retention telemetry: freed=%d pinned=%d refreshed=%d "
            "no_state=%d demoted_blocks=%d live_pins=%d conv_lru=%d "
            "fork_lru=%d pinned_blocks=%d free_blocks=%d conv_retained=%d "
            "conv_evicted=%d fork_retained=%d fork_evicted=%d "
            "running_released=%d alloc_none=%s alloc_none_evicted=%s",
            self._n_freed,
            self._n_pinned,
            self._n_refreshed,
            self._n_no_state,
            self._n_demoted_blocks,
            len(self._pinned),
            len(self._conv_lru),
            len(self._fork_lru),
            self.num_pinned_blocks(),
            self._get_num_free_blocks(),
            self._n_conv_retained,
            self._n_conv_evicted,
            self._n_fork_retained,
            self._n_fork_evicted,
            self._n_running_released,
            format_counts(self.alloc_none),
            format_counts(self.alloc_none_evicted),
        )

    def pin_running(self, running: Iterable[Request]) -> None:
        """Pin released boundary, partial-tail, and fork-junction snapshots of
        decoding requests. Call once per schedule() before allocation. The
        pins count against ``max_pinned_blocks``: retained entries are evicted
        to make room, and a request that finds none is not pinned. Of the two
        fork junctions, vLLM's lookup junction is pinned before the fork
        checkpoint."""
        if not self.enabled:
            return
        self._maybe_log_telemetry()
        bs = self._mamba_block_size()
        for request in running:
            rid = request.request_id
            if rid in self._gave_up:
                continue
            # A pinned request is probed again only while it waits for its
            # partial tail, so a fork or junction pin that found no room
            # under the cap is not tried again.
            if rid in self._pinned and rid not in self._pending_partial:
                continue
            prompt = request.num_prompt_tokens
            if prompt <= 0 or request.num_computed_tokens < prompt:
                continue
            states, hit, _, _, safe_hit = self._probe_own(request)
            if not states or not self._is_own_boundary(request, hit):
                self._count_miss(rid)
                continue

            cur_pinned, cur_hit = self._pinned.get(rid, ([], 0))
            cur_pinned = list(cur_pinned)
            # A block past the safe prompt that an earlier probe pinned, before
            # this turn's safe state landed, goes once the safe state is here,
            # with the hit it gave.
            past = self._tracked_past_the_safe_prompt(request)
            if safe_hit and any(id(b) in past for b in cur_pinned):
                self.block_pool.free_blocks([b for b in cur_pinned if id(b) in past])
                cur_pinned = [b for b in cur_pinned if id(b) not in past]
                cur_hit = 0
                if cur_pinned:
                    self._pinned[rid] = (cur_pinned, cur_hit)
                else:
                    del self._pinned[rid]
            cur_ids = {id(b) for b in cur_pinned}
            n_prev = len(cur_pinned)
            to_touch: list[KVCacheBlock] = []
            still_unreleased: list[KVCacheBlock] = []

            for b in states:
                if id(b) in cur_ids:
                    continue
                if b.ref_cnt == 0:
                    to_touch.append(b)
                elif self._claim_from_conv_lru_if_sole_owner(b):
                    cur_pinned.append(b)
                    cur_ids.add(id(b))
                else:
                    still_unreleased.append(b)

            # A block claimed from an LRU above is in neither the LRU nor
            # _pinned until _pinned is updated below, so the room made for the
            # new pins covers the claimed blocks too.
            n_claimed = len(cur_pinned) - n_prev
            if to_touch and not self._make_room(len(to_touch) + n_claimed):
                # No room under the cap: nothing new is pinned. The claimed
                # blocks stay pinned; the LRU counted them before the claim, so
                # the total does not grow.
                to_touch = []
                if not cur_pinned:
                    self._count_miss(rid)
                    continue

            if to_touch:
                self.block_pool.touch(to_touch)
                cur_pinned.extend(to_touch)
                cur_ids.update(id(b) for b in to_touch)

            if cur_pinned:
                was_pinned = rid in self._pinned
                new_hit = max(cur_hit, hit)
                self._pinned[rid] = (cur_pinned, new_hit)
                self._missed.pop(rid, None)
                if not was_pinned:
                    self._n_pinned += 1

            # Also pin released fork-junction blocks so they survive decode
            # until on_request_freed: the junction vLLM set from the lookup in
            # _junction_pinned, then the pre-final fork /
            # shared_prefix_boundary block in _fork_pinned. Each pin makes
            # room under the cap; when only one fits, the lookup junction
            # (a prefix other requests already share) has it.
            for fork_pins, probe in (
                (self._junction_pinned, self._probe_lookup_junction),
                (self._fork_pinned, self._probe_fork_states),
            ):
                if rid in fork_pins:
                    continue
                fork_states, fork_hit = probe(request)
                if fork_states and fork_hit >= bs:
                    fork_touch = [
                        b
                        for b in fork_states
                        if id(b) not in cur_ids and b.ref_cnt == 0
                    ]
                    if fork_touch and self._make_room(len(fork_touch)):
                        self.block_pool.touch(fork_touch)
                        fork_pins[rid] = (fork_touch, fork_hit)
                        cur_ids.update(id(b) for b in fork_touch)

            tail = self.prompt_tail(prompt)
            # A state past the safe prompt alone does not end the wait.
            expects_partial = (
                tail.full >= bs
                and tail.fine > tail.full
                and (max(cur_hit, hit) < tail.fine or (bool(past) and not safe_hit))
            )
            if still_unreleased or expects_partial:
                decoded = request.num_computed_tokens - prompt
                if decoded > _PIN_MAX_DECODE_BLOCKS * bs:
                    self._pending_partial.discard(rid)
                    if not cur_pinned:
                        self._gave_up.add(rid)
                elif cur_pinned:
                    self._pending_partial.add(rid)
            else:
                self._pending_partial.discard(rid)

    def _count_miss(self, rid: str) -> None:
        """A probe (or a pin) for ``rid`` found nothing; gives up after
        ``_PIN_MAX_MISSED_PROBES``."""
        missed = self._missed.get(rid, 0) + 1
        self._missed[rid] = missed
        if missed >= _PIN_MAX_MISSED_PROBES:
            self._pending_partial.discard(rid)
            if rid not in self._pinned:
                self._gave_up.add(rid)

    # ------------------------------------------------------------------- free
    def snapshot_attention_blocks(
        self, request: Request
    ) -> list[tuple[int, list[KVCacheBlock]]]:
        """Copy the request's full-attention block lists before they are freed."""
        if not self.enabled:
            return []
        out = []
        managers = self.coordinator.single_type_managers
        for gid in self.attn_group_ids:
            mgr = managers[gid]
            blocks = mgr.req_to_blocks.get(request.request_id)
            if blocks:
                out.append((int(mgr.block_size), list(blocks)))
        return out

    def on_request_freed(
        self, request: Request, attn_blocks: list[tuple[int, list[KVCacheBlock]]]
    ) -> None:
        """Call right after the scheduler freed a request's blocks (finish,
        abort or preemption; all go through ``_free_request_blocks``)."""
        if not self.enabled:
            return
        rid = request.request_id
        self._missed.pop(rid, None)
        self._gave_up.discard(rid)
        self._pending_partial.discard(rid)
        if request.is_finished():
            # Preempted requests keep their first-chunk fork decision.
            self._fork_decision.pop(rid, None)
        queue = self.block_pool.free_block_queue
        pinned = self._pinned.pop(rid, None)
        fork_pinned = self._fork_pinned.pop(rid, None)
        junction_pinned = self._junction_pinned.pop(rid, None)
        probed_states, probed_hit, full_blocks, full_hit, safe_hit = self._probe_own(
            request
        )
        past = self._tracked_past_the_safe_prompt(request)
        fork_states, fork_hit = self._probe_fork_states(request)
        junction_states, junction_hit = self._probe_lookup_junction(request)
        self._lookup_junction.pop(rid, None)
        self._tracked_blocks.pop(rid, None)

        if fork_pinned is not None:
            f_blocks, f_hit = list(fork_pinned[0]), fork_pinned[1]
            self.block_pool.free_blocks(f_blocks)
            if not fork_states:
                fork_states, fork_hit = f_blocks, f_hit
        if junction_pinned is not None:
            j_blocks, j_hit = list(junction_pinned[0]), junction_pinned[1]
            self.block_pool.free_blocks(j_blocks)
            if not junction_states:
                junction_states, junction_hit = j_blocks, j_hit

        if pinned is not None:
            states, hit = list(pinned[0]), pinned[1]
            # Release pinned blocks first so hashed blocks are appended to MRU.
            self.block_pool.free_blocks(states)
            # As in pin_running: a pin past the safe prompt, with its hit, is
            # dropped when this turn has a safe state.
            if safe_hit and any(id(b) in past for b in states):
                states = [b for b in states if id(b) not in past]
                hit = 0
            pinned_ids = {id(b) for b in states}
            if probed_states and self._is_own_boundary(request, probed_hit):
                for block in probed_states:
                    if id(block) in pinned_ids:
                        continue
                    if self._claim_from_conv_lru_if_sole_owner(block):
                        self.block_pool.free_blocks([block])
                        states.append(block)
                        pinned_ids.add(id(block))
                    elif block.ref_cnt == 0 and not block.is_null:
                        queue.remove(block)
                        queue.append(block)
                        states.append(block)
                        pinned_ids.add(id(block))
                hit = max(hit, probed_hit)
            if not full_blocks:
                bs = self._mamba_block_size()
                if hit % bs == 0:
                    full_blocks = tuple(states)
                    full_hit = hit
        else:
            states, hit = probed_states, probed_hit
            if states and self._is_own_boundary(request, hit):
                moved = False
                for block in states:
                    if self._claim_from_conv_lru_if_sole_owner(block):
                        self.block_pool.free_blocks([block])
                        moved = True
                    elif block.ref_cnt == 0 and not block.is_null:
                        queue.remove(block)
                        queue.append(block)
                        moved = True
                self._n_refreshed += int(moved)
            else:
                states = []
                hit = 0
                full_blocks = ()
                full_hit = 0
                self._n_no_state += 1

        # The fork checkpoint is kept as a fork anchor, also when this turn
        # left no snapshot of its own.
        state_ids = {id(b) for b in states}
        if fork_states and fork_hit > 0:
            distinct_fork = [b for b in fork_states if id(b) not in state_ids]
            if distinct_fork:
                self._store_in_fork_lru(request, distinct_fork, fork_hit)
        # vLLM's lookup junction is stored after the fork checkpoint, as the
        # newer of the two anchors, so over the cap the fork checkpoint is
        # evicted first.
        if junction_states and junction_hit > 0:
            taken = state_ids | {id(b) for b in fork_states}
            distinct_junction = [b for b in junction_states if id(b) not in taken]
            if distinct_junction:
                self._store_in_fork_lru(request, distinct_junction, junction_hit)

        if hit > 0:
            # Longest snapshot anywhere in the sequence: with dense retention
            # decode-time states are hashed too and nothing is demoted.
            _, reach = self._probe(request, request.num_tokens - 1)
            reach_hit = max(hit, reach)
            dead = []
            for block_size, blocks in attn_blocks:
                # +1 block: EAGLE groups match one block past the boundary.
                for block in blocks[cdiv(reach_hit, block_size) + 1 :]:
                    if (
                        block.ref_cnt == 0
                        and not block.is_null
                        and block.block_hash is not None
                    ):
                        dead.append(block)
            if dead:
                for block in dead:
                    queue.remove(block)
                queue.prepend_n(dead)
                self._n_demoted_blocks += len(dead)

            # Transfer ownership of at most the 2 latest Mamba blocks per group
            # (full boundary + partial tail) into the cross-turn conversation LRU.
            self._store_in_conv_lru(
                request, states, hit, full_blocks=full_blocks, full_hit=full_hit
            )

        self._n_freed += 1
        self._maybe_log_telemetry(force=(self._n_freed % _LOG_EVERY == 0))
