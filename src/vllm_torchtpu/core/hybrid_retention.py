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

1. Safe Prompt-Tail & Pre-Final Fork Checkpointing. Reasoning chat templates
   (e.g. Qwen3.5 ``<|im_start|>assistant\\n<think>\\n``) strip the trailing 4
   prompt tokens on the next turn; when ``num_prompt_tokens % 128 < 4`` (or
   ``% 640 < 4``), the nominal floor boundary is tainted by those 4 tokens.
   ``prepare_prefill_split`` and ``adjust_prefill_split`` align the checkpoint
   to ``num_prompt_tokens - 4`` and also checkpoint the pre-final full block
   (``f640 - 640``) of fork candidates so later requests that share all but
   the last block hit immediately. Without this checkpoint, vLLM's
   shared-prefix boundary snapshots the junction only when a second request
   reaches it, so that second request still recomputes the prefix. A fork
   candidate is decided once, at the request's first prefill chunk, from
   ``start <= 0`` (cold prefill), never from the request id.
2. Pin running (full boundary + partial tail + fork junction). Once a decoding
   request has released its full boundary snapshot or its CoW partial-tail
   snapshot (ref_cnt 0), take a reference on it. Hooks
   ``MambaManager._cache_partial_tail_block`` and
   ``MambaManager.allocate_new_blocks`` (CoW hash move) in addition to
   dual-boundary probing so both blocks are tracked and pinned.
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
   (chained block-hash match), and fork anchors are keyed by block hash.
   Total pinned Mamba blocks across ``_conv_lru`` and ``_fork_lru`` are
   strictly capped by ``max_pinned_blocks``: ``_MAX_PINNED_BLOCKS`` (360)
   by default; the pipeline chunk scheduler and PrefixAwareScheduler pass
   ``pinned_block_cap(pool size)``, at most 5% of the pool, and
   guards on ``block_pool.get_new_blocks`` / ``allocate_slots`` evict retained
   entries when the pool itself is short of blocks. An ``allocate_slots``
   refusal is classified first (see ``ALLOC_NONE_REASONS``); only a real
   shortage evicts, and only as many entries as cover it.

Models without a Mamba group, or with prefix caching off, are untouched. The
pipeline chunk scheduler builds this where :func:`retention_wanted` says so,
and PrefixAwareScheduler with the ``tpu_scheduler.hybrid_state_retention``
option.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any, NamedTuple

from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from vllm_torchtpu.core.scheduler_utils import (
    format_counts,
    is_waiting_status,
    kv_roles,
)

logger = init_logger("vllm." + __name__)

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
# Why KVCacheManager.allocate_slots returned None (vLLM 0.33):
#   inflight_reserve: required <= free but required > free - reserved_blocks, the
#     async-load admission gate that keeps the remaining-prompt blocks of every
#     in-flight prefill free (Scheduler._inflight_prefill_reserved_blocks).
#   no_blocks: required > free, a real shortage.
#   same_step: the hit ends on a Mamba block cached earlier in this step, which
#     MambaManager.get_num_blocks_to_allocate refuses with num_gpu_blocks + 1.
#   unknown: none of the above could be established.
# "required" is the coordinator's block count plus the waiting-request watermark.
ALLOC_NONE_REASONS = ("inflight_reserve", "no_blocks", "same_step", "unknown")
# Retention bounds and policy: the values the Qwen3.5 prefill legs were
# measured with (none of them set another value). The constructor arguments
# override them.
_MAX_CONVERSATIONS = 96
_MAX_PINNED_BLOCKS = 360
_KEEP_PRIOR_TURNS = 1
_SMART_FORK = True
_SAFE_TAIL_OFFSET = 4


# The share of the block pool, in percent, retention may pin across turns.
_MAX_PINNED_POOL_PERCENT = 5


def pinned_block_cap(num_gpu_blocks: int) -> int:
    """The cross-turn pinned-block cap for a pool of ``num_gpu_blocks``:
    ``_MAX_PINNED_BLOCKS`` (360, the value the measured prefill legs ran,
    whose pools held 8,675 blocks), and at most 5% of a smaller pool (below
    7,200 blocks). 0 for a pool under 20 blocks."""
    return min(_MAX_PINNED_BLOCKS, num_gpu_blocks * _MAX_PINNED_POOL_PERCENT // 100)


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


class _ConvLRUEntry(NamedTuple):
    conv_key: Any
    req_id: str
    first_hash: Any
    boundary_idx: int
    boundary_hash: Any
    blocks: list[Any]
    hit: int
    full_blocks: tuple[Any, ...] = ()
    is_prior: bool = False
    is_root: bool = False


class _ForkLRUEntry(NamedTuple):
    fork_key: Any
    req_id: str
    boundary_idx: int
    boundary_hash: Any
    blocks: list[Any]
    hit: int


def retention_wanted(vllm_config: Any) -> bool:
    """Whether a scheduler should keep hybrid-state snapshots: on a KV producer
    (a prefill leg). ``HybridStateRetention.enabled`` then also requires
    a Mamba group, a full-attention group and prefix caching."""
    return kv_roles(vllm_config.kv_transfer_config).producer


class HybridStateRetention:
    """Keeps GDN boundary, partial-tail, and fork-junction snapshots alive
    during decode and across multi-turn conversation think-time."""

    def __init__(
        self,
        kv_cache_manager: Any,
        max_conversations: int | None = None,
        max_pinned_blocks: int | None = None,
        keep_prior_turns: int | None = None,
        smart_fork: bool | None = None,
        safe_tail_offset: int | None = None,
    ) -> None:
        self.kvm = kv_cache_manager
        coordinator = getattr(kv_cache_manager, "coordinator", None)
        groups = list(getattr(coordinator, "attention_groups", None) or ())
        self.coordinator: Any = coordinator
        self.mamba_groups = [g for g in groups if isinstance(g.spec, MambaSpec)]
        self.attn_group_ids = [
            gid
            for g in groups
            if isinstance(g.spec, FullAttentionSpec)
            for gid in g.group_ids
        ]
        missing = [
            reason
            for reason, present in (
                ("no Mamba KV cache group", self.mamba_groups),
                ("no full-attention KV cache group", self.attn_group_ids),
                (
                    "prefix caching off",
                    getattr(kv_cache_manager, "enable_caching", False),
                ),
            )
            if not present
        ]
        # Why this engine cannot keep snapshots, or None when it can (the
        # hook check below can still turn retention off, with its own warning).
        self.off_reason: str | None = ", ".join(missing) or None
        self.enabled = self.off_reason is None
        self.block_pool: Any = getattr(coordinator, "block_pool", None)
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
        if safe_tail_offset is None:
            safe_tail_offset = _SAFE_TAIL_OFFSET
        self.safe_tail_offset = max(0, int(safe_tail_offset))

        # request_id -> (pinned snapshot blocks, snapshot hit length)
        self._pinned: dict[str, tuple[list[Any], int]] = {}
        # request_id -> (pinned pre-final/fork blocks, fork hit length)
        self._fork_pinned: dict[str, tuple[list[Any], int]] = {}
        # request_ids that pinned their full boundary block and are still
        # waiting for their CoW partial-tail block to be created/released.
        self._pending_partial: set[str] = set()
        # request_id -> {(gid, boundary_tokens): (block, boundary_tokens)}
        # populated by MambaManager._cache_partial_tail_block / CoW hooks.
        self._tracked_blocks: dict[str, dict[tuple[int, int], tuple[Any, int]]] = {}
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
            missing = self._missing_hook_targets()
            if missing:
                # Hooks installed without these would pin snapshots without
                # the partial-tail tracking or the eviction under pressure.
                logger.warning_once(
                    "Hybrid-state retention is off: this vLLM has no %s, which "
                    "the retention hooks wrap. GDN snapshots are not kept "
                    "across turns.",
                    ", ".join(missing),
                )
                self.enabled = False
        if self.enabled:
            self._install_mamba_manager_hooks()
            self._install_block_pool_guards()

    def _missing_hook_targets(self) -> list[str]:
        """The vLLM methods the hooks wrap that this vLLM does not have."""
        managers = self.coordinator.single_type_managers
        targets: list[tuple[str, Any, str]] = [
            ("BlockPool", self.block_pool, "get_new_blocks"),
            ("BlockPool", self.block_pool, "reset_prefix_cache"),
            ("KVCacheCoordinator", self.coordinator, "get_num_blocks_to_allocate"),
            ("KVCacheManager", self.kvm, "allocate_slots"),
        ]
        for group in self.mamba_groups:
            for gid in group.group_ids:
                for name in ("_cache_partial_tail_block", "allocate_new_blocks"):
                    targets.append((f"MambaManager (group {gid})", managers[gid], name))
        return [
            f"{owner}.{name}"
            for owner, obj, name in targets
            if not callable(getattr(obj, name, None))
        ]

    def _get_keep_prior_turns(self) -> int:
        if self._explicit_keep_prior is not None:
            return max(0, int(self._explicit_keep_prior))
        return _KEEP_PRIOR_TURNS

    # ------------------------------------------------------------------- hooks
    def _install_mamba_manager_hooks(self) -> None:
        """Hook MambaManager partial-tail caching and CoW hash movement so both
        the full 640-token boundary block and 128-token CoW partial-tail block
        are tracked for running requests."""
        managers = self.coordinator.single_type_managers
        for group in self.mamba_groups:
            for gid in group.group_ids:
                mgr = managers[gid]
                if getattr(mgr, "_hybrid_retention_hooked", False):
                    continue
                mgr._hybrid_retention_hooked = True

                orig_cache_partial = mgr._cache_partial_tail_block

                def _wrapped_cache_partial(
                    request: Any,
                    num_tokens: int,
                    *args: Any,
                    _orig: Any = orig_cache_partial,
                    _mgr: Any = mgr,
                    _gid: int = gid,
                    **kwargs: Any,
                ) -> Any:
                    if not self.enabled:
                        return _orig(request, num_tokens, *args, **kwargs)
                    orig_prompt = int(getattr(request, "num_prompt_tokens", 0) or 0)
                    eff_prompt = self._effective_prompt_tokens(orig_prompt)
                    hb = self._alignment_tokens()
                    bs = self._mamba_block_size()
                    fine_boundary = (eff_prompt // hb) * hb
                    full_boundary = (fine_boundary // bs) * bs
                    adjusted_prompt = False
                    if (
                        eff_prompt < orig_prompt
                        and fine_boundary > full_boundary
                        and int(num_tokens) == fine_boundary
                    ):
                        request.num_prompt_tokens = eff_prompt
                        adjusted_prompt = True
                    elif (
                        eff_prompt < orig_prompt
                        and int(num_tokens) == (orig_prompt // hb) * hb
                        and int(num_tokens) != fine_boundary
                    ):
                        return None
                    try:
                        res = _orig(request, num_tokens, *args, **kwargs)
                    finally:
                        if adjusted_prompt:
                            request.num_prompt_tokens = orig_prompt
                    if res is not None:
                        rid = request.request_id
                        partial_reqs = getattr(_mgr, "_partial_hit_reqs", None)
                        if isinstance(partial_reqs, dict) and rid in partial_reqs:
                            _, src_blk = partial_reqs[rid]
                            self._record_tracked_block(
                                rid, _gid, src_blk, int(num_tokens)
                            )
                        else:
                            req_blocks = getattr(_mgr, "req_to_blocks", {}).get(rid)
                            bidx = int(num_tokens) // int(_mgr.block_size)
                            if req_blocks and bidx < len(req_blocks):
                                self._record_tracked_block(
                                    rid,
                                    _gid,
                                    req_blocks[bidx],
                                    int(num_tokens),
                                )
                    return res

                mgr._cache_partial_tail_block = _wrapped_cache_partial

                orig_alloc_new = mgr.allocate_new_blocks

                def _wrapped_allocate_new_blocks(
                    request_id: str,
                    num_tokens: int,
                    num_tokens_main_model: int,
                    _orig: Any = orig_alloc_new,
                    _mgr: Any = mgr,
                    _gid: int = gid,
                ) -> Any:
                    if not self.enabled:
                        return _orig(request_id, num_tokens, num_tokens_main_model)
                    partial_reqs = getattr(_mgr, "_partial_hit_reqs", None)
                    had_partial = (
                        partial_reqs.get(request_id)
                        if isinstance(partial_reqs, dict)
                        else None
                    )
                    pending_cows = getattr(_mgr, "_pending_cow_copies", None)
                    cow_len_before = (
                        len(pending_cows) if isinstance(pending_cows, list) else 0
                    )
                    ret = _orig(request_id, num_tokens, num_tokens_main_model)
                    if had_partial is not None and isinstance(pending_cows, list):
                        _, src_blk = had_partial
                        for src_c, cow_blk in pending_cows[cow_len_before:]:
                            if src_c is src_blk:
                                self._replace_tracked_block(
                                    request_id, _gid, src_blk, cow_blk
                                )
                    return ret

                mgr.allocate_new_blocks = _wrapped_allocate_new_blocks

    def _record_tracked_block(
        self, request_id: str, gid: int, block: Any, boundary_tokens: int
    ) -> None:
        if block is None or getattr(block, "is_null", False):
            return
        per_req = self._tracked_blocks.setdefault(request_id, {})
        per_req[(gid, boundary_tokens)] = (block, boundary_tokens)

    def _replace_tracked_block(
        self, request_id: str, gid: int, old_block: Any, new_block: Any
    ) -> None:
        per_req = self._tracked_blocks.get(request_id)
        if not per_req:
            return
        for key, (blk, b_tokens) in list(per_req.items()):
            if key[0] == gid and blk is old_block:
                per_req[key] = (new_block, b_tokens)

    def _install_block_pool_guards(self) -> None:
        """Guard BlockPool.get_new_blocks (and KVCacheManager.allocate_slots /
        reset_prefix_cache) so cross-turn Mamba pins are evicted when the pool
        is short of blocks."""
        pool = self.block_pool
        if pool is not None and not getattr(pool, "_hybrid_retention_guarded", False):
            pool._hybrid_retention_guarded = True
            orig_get_new_blocks = pool.get_new_blocks

            def _guarded_get_new_blocks(
                num_blocks: int, _orig: Any = orig_get_new_blocks
            ) -> Any:
                while (
                    self._conv_lru or self._fork_lru
                ) and self._get_num_free_blocks() < num_blocks:
                    if not self.evict_oldest_retained():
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

        kvm = self.kvm
        if kvm is not None and not getattr(kvm, "_hybrid_retention_guarded", False):
            kvm._hybrid_retention_guarded = True
            coordinator = self.coordinator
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
        """Calls allocate_slots; on a real block shortage evicts the shortfall
        from the retained entries and retries."""
        if not self.enabled:
            return orig(*args, **kwargs)
        request = args[0] if args else kwargs["request"]
        self._last_need = None
        res = orig(*args, **kwargs)
        reason = None
        while res is None:
            reason, required, free = self._classify_allocate_none(request, kwargs)
            if reason != "no_blocks" or not (self._conv_lru or self._fork_lru):
                break
            evicted = 0
            while (self._conv_lru or self._fork_lru) and (
                self._get_num_free_blocks() < required
            ):
                if not self.evict_oldest_retained():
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
            if kwargs.get("delay_cache_blocks", False):
                self.step_async_admits += 1
        return res

    def _classify_allocate_none(
        self, request: Any, kwargs: dict[str, Any]
    ) -> tuple[str, int, int]:
        """Returns (reason, required blocks, free blocks) for a None from
        allocate_slots; mirrors the two refusal checks in vLLM 0.33's
        KVCacheManager.allocate_slots."""
        free = self._get_num_free_blocks()
        if self._same_step_hit(kwargs.get("new_computed_blocks")):
            return "same_step", 0, free
        need = self._last_need
        if not isinstance(need, int):
            return "unknown", 0, free
        watermark = 0
        if kwargs.get("has_scheduled_reqs", True) and is_waiting_status(request):
            watermark = int(getattr(self.kvm, "watermark_blocks", 0) or 0)
        required = need + watermark
        if required > free:
            return "no_blocks", required, free
        reserved = int(kwargs.get("reserved_blocks", 0) or 0)
        if reserved > 0 and required > free - reserved:
            return "inflight_reserve", required, free
        return "unknown", required, free

    def _same_step_hit(self, new_computed_blocks: Any) -> bool:
        """Returns whether the hit's last Mamba block was cached earlier this step."""
        blocks = getattr(new_computed_blocks, "blocks", None)
        if not blocks:
            return False
        managers = self.coordinator.single_type_managers
        for group in self.mamba_groups:
            for gid in group.group_ids:
                if gid >= len(blocks) or not blocks[gid]:
                    continue
                cached = getattr(managers[gid], "cached_blocks_this_step", None)
                if cached and getattr(blocks[gid][-1], "block_hash", None) in cached:
                    return True
        return False

    def begin_step(self) -> None:
        """Clears the per-step allocation record; called once per schedule()."""
        self.step_waiting_none.clear()
        self.step_admits = 0
        self.step_async_admits = 0

    def _get_num_free_blocks(self) -> int:
        pool = self.block_pool
        if pool is None:
            return 0
        return int(pool.get_num_free_blocks())

    def num_pinned_blocks(self) -> int:
        """Return total number of physical Mamba blocks currently pinned across
        ``_conv_lru`` and ``_fork_lru``."""
        return sum(len(e.blocks) for e in self._conv_lru.values()) + sum(
            len(e.blocks) for e in self._fork_lru.values()
        )

    # ---------------------------------------------- prefill split coordination
    def _mamba_block_size(self) -> int:
        gid = self.mamba_groups[0].group_ids[0]
        return int(self.coordinator.single_type_managers[gid].block_size)

    def _alignment_tokens(self) -> int:
        alignment = int(
            getattr(self.coordinator, "_cache_hit_alignment_tokens", 0) or 0
        )
        return alignment if alignment > 0 else self._mamba_block_size()

    def _max_retained_blocks_per_turn(self) -> int:
        num_mamba_gids = max(1, sum(len(g.group_ids) for g in self.mamba_groups))
        return 2 * num_mamba_gids

    def _effective_prompt_tokens(self, prompt: int) -> int:
        """Return safe prompt length accounting for chat-template trailing token
        overwrites (e.g. 4-token ``<|im_start|>assistant\\n<think>\\n`` suffix)
        when ``prompt`` lands within ``safe_tail_offset`` tokens above a hash
        or Mamba block boundary."""
        offset = self.safe_tail_offset
        if offset > 0 and prompt > offset:
            hb = self._alignment_tokens()
            bs = self._mamba_block_size()
            if (prompt % hb) < offset or (prompt % bs) < offset:
                return prompt - offset
        return prompt

    def _is_fork_candidate(self, request: Any, start: int = 0) -> bool:
        """Return whether ``request`` should checkpoint its pre-final full block
        (``f640 - 640``) as a shared fork junction.

        Decided once, at the request's first prefill chunk (the first call for
        its id), and reused for its later chunks: ``True`` iff the request starts
        as a cold prefill (``start <= 0``), independent of the request id.
        """
        if not self.smart_fork:
            return False
        rid = str(getattr(request, "request_id", "") or "")
        decision = self._fork_decision.get(rid)
        if decision is not None:
            return decision
        prompt = int(getattr(request, "num_prompt_tokens", 0) or 0)
        if start >= prompt:
            return False
        decision = start <= 0
        if len(self._fork_decision) >= _MAX_FORK_DECISIONS:
            self._fork_decision.pop(next(iter(self._fork_decision)))
        self._fork_decision[rid] = decision
        return decision

    def prepare_prefill_split(
        self, request: Any, start: int, num_new_tokens: int
    ) -> None:
        """Configure ``request.shared_prefix_boundary`` before
        ``Scheduler._mamba_block_aligned_split`` so ``MambaManager.cache_blocks``
        hashes the pre-final fork block (``f640 - 640``) and/or untainted
        safe-tail full block when ``prompt % bs < safe_tail_offset``."""
        if not self.enabled:
            return
        prompt = int(getattr(request, "num_prompt_tokens", 0) or 0)
        if prompt <= 0 or start >= prompt or num_new_tokens <= 0:
            return
        bs = self._mamba_block_size()
        hb = self._alignment_tokens()
        eff_prompt = self._effective_prompt_tokens(prompt)
        fine_boundary = (eff_prompt // hb) * hb
        full_boundary = (fine_boundary // bs) * bs
        raw_full = (prompt // bs) * bs
        cur_spb = int(getattr(request, "shared_prefix_boundary", 0) or 0)

        if (
            self.smart_fork
            and full_boundary >= 2 * bs
            and self._is_fork_candidate(request, start)
        ):
            pre_full = full_boundary - bs
            if start < pre_full and (cur_spb == 0 or cur_spb > pre_full):
                request.shared_prefix_boundary = pre_full
                cur_spb = pre_full

        if (
            raw_full > full_boundary >= bs
            and start < full_boundary
            and (
                cur_spb == 0
                or cur_spb <= start
                or (cur_spb == full_boundary - bs and start >= full_boundary - bs)
            )
        ):
            request.shared_prefix_boundary = full_boundary

    def prefill_checkpoint_stops(self, request: Any, start: int) -> list[int]:
        """Mamba state checkpoints this module needs past ``start``:
        ``pre_full = f640 - 640`` (smart-fork candidates), untainted
        ``full_boundary`` and untainted ``fine_boundary``."""
        if not self.enabled:
            return []
        prompt = int(getattr(request, "num_prompt_tokens", 0) or 0)
        if prompt <= 0 or start >= prompt:
            return []
        bs = self._mamba_block_size()
        hb = self._alignment_tokens()
        eff_prompt = self._effective_prompt_tokens(prompt)
        fine_boundary = (eff_prompt // hb) * hb
        full_boundary = (fine_boundary // bs) * bs

        stops: list[int] = []
        if (
            self.smart_fork
            and full_boundary >= 2 * bs
            and self._is_fork_candidate(request, start)
        ):
            stops.append(full_boundary - bs)
        if full_boundary >= bs:
            stops.append(full_boundary)
        if fine_boundary > full_boundary:
            stops.append(fine_boundary)
        return [s for s in stops if s > start]

    def adjust_prefill_split(self, request: Any, start: int, aligned: int) -> int:
        """Clip ``aligned`` prefill chunk tokens so the chunk stops at the
        Mamba state checkpoints this module needs (``pre_full = f640 - 640``,
        untainted ``full_boundary``, and untainted ``fine_boundary``)."""
        if not self.enabled or aligned <= 0:
            return aligned
        end = start + aligned
        stops = [s for s in self.prefill_checkpoint_stops(request, start) if s < end]
        if stops:
            return min(stops) - start
        return aligned

    # ------------------------------------------------------------------ probes
    def _probe(self, request: Any, max_length: int) -> tuple[list[Any], int]:
        """Return (snapshot blocks of every Mamba group, hit length) for the
        longest retained snapshot at or below ``max_length`` (0 if none)."""
        if max_length <= 0:
            return [], 0
        coordinator = self.coordinator
        alignment = coordinator._cache_hit_alignment_tokens
        states: list[Any] = []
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
                dcp_world_size=getattr(mgr, "dcp_world_size", 1),
                pcp_world_size=getattr(mgr, "pcp_world_size", 1),
            )
            if group_hit <= 0:
                return [], 0
            hit = min(hit, group_hit)
            for blocks in hit_blocks:
                if blocks and not blocks[-1].is_null:
                    states.append(blocks[-1])
        return states, hit

    def _probe_own_states_with_full(
        self, request: Any, use_decode_end: bool = False
    ) -> tuple[list[Any], int, tuple[Any, ...]]:
        """Probe both the full Mamba block boundary (floor640(eff_prompt)) and
        the fine partial-tail boundary (floor128(eff_prompt)), plus any tracked
        CoW partial-tail blocks, returning ``(states, hit, full_blocks)``."""
        raw_prompt = int(getattr(request, "num_prompt_tokens", 0) or 0)
        if use_decode_end:
            target_len = int(getattr(request, "num_tokens", 0) or 0) - 1
        else:
            target_len = self._effective_prompt_tokens(raw_prompt)
        if target_len <= 0:
            return [], 0, ()
        bs = self._mamba_block_size()
        hb = self._alignment_tokens()
        fine_boundary = (target_len // hb) * hb
        full_boundary = (fine_boundary // bs) * bs

        states: list[Any] = []
        full_blocks: list[Any] = []
        seen_ids: set[int] = set()
        full_ids: set[int] = set()
        hit = 0

        # 1. Full block boundary (e.g. 640-token aligned) when distinct from
        #    the fine partial-tail boundary.
        if full_boundary >= bs and full_boundary < fine_boundary:
            full_states, full_hit = self._probe(request, full_boundary)
            if full_states and self._is_own_boundary(request, full_hit):
                for b in full_states:
                    if id(b) not in seen_ids:
                        seen_ids.add(id(b))
                        states.append(b)
                    if full_hit % bs == 0 and id(b) not in full_ids:
                        full_ids.add(id(b))
                        full_blocks.append(b)
                hit = max(hit, full_hit)

        # 2. Fine-grained partial-tail boundary (e.g. 128-token aligned) or
        #    full boundary when prompt is block-aligned.
        fine_states, fine_hit = self._probe(request, target_len)
        if (
            (not fine_states or not self._is_own_boundary(request, fine_hit))
            and not use_decode_end
            and target_len < raw_prompt
        ):
            fine_states, fine_hit = self._probe(request, raw_prompt)
        if fine_states and self._is_own_boundary(request, fine_hit):
            for b in fine_states:
                if id(b) not in seen_ids:
                    seen_ids.add(id(b))
                    states.append(b)
                if fine_hit % bs == 0 and id(b) not in full_ids:
                    full_ids.add(id(b))
                    full_blocks.append(b)
            hit = max(hit, fine_hit)

        # 3. Any CoW partial-tail blocks recorded via MambaManager hooks.
        tracked = self._tracked_blocks.get(request.request_id)
        if tracked:
            for (_, _), (b, b_tokens) in sorted(tracked.items()):
                if (
                    b is not None
                    and not getattr(b, "is_null", False)
                    and getattr(b, "block_hash", None) is not None
                    and self._is_own_boundary(request, b_tokens)
                ):
                    if id(b) not in seen_ids:
                        seen_ids.add(id(b))
                        states.append(b)
                    if b_tokens % bs == 0 and id(b) not in full_ids:
                        full_ids.add(id(b))
                        full_blocks.append(b)
                    hit = max(hit, b_tokens)

        max_blocks = self._max_retained_blocks_per_turn()
        if len(states) > max_blocks:
            states = states[-max_blocks:]
            keep_ids = {id(b) for b in states}
            full_blocks = [b for b in full_blocks if id(b) in keep_ids]
        return states, hit, tuple(full_blocks)

    def _probe_own_states(
        self, request: Any, use_decode_end: bool = False
    ) -> tuple[list[Any], int]:
        states, hit, _ = self._probe_own_states_with_full(
            request, use_decode_end=use_decode_end
        )
        return states, hit

    def _probe_fork_states(self, request: Any) -> tuple[list[Any], int]:
        """Probe the pre-final full block (``full_boundary - bs``) or explicit
        ``request.shared_prefix_boundary`` when ``smart_fork`` is enabled."""
        if not self.smart_fork:
            return [], 0
        raw_prompt = int(getattr(request, "num_prompt_tokens", 0) or 0)
        eff_prompt = self._effective_prompt_tokens(raw_prompt)
        if eff_prompt <= 0:
            return [], 0
        bs = self._mamba_block_size()
        hb = self._alignment_tokens()
        fine_boundary = (eff_prompt // hb) * hb
        full_boundary = (fine_boundary // bs) * bs
        spb = int(getattr(request, "shared_prefix_boundary", 0) or 0)
        spb_aligned = (spb // bs) * bs

        fork_target = 0
        if bs <= spb_aligned < full_boundary:
            fork_target = spb_aligned
        elif full_boundary >= 2 * bs:
            # Any pre-final snapshot that exists (checkpointed by a fork
            # candidate) is worth keeping; non-candidates normally have none.
            fork_target = full_boundary - bs

        if fork_target < bs:
            return [], 0
        fork_states, fork_hit = self._probe(request, fork_target)
        if fork_states and fork_hit == fork_target:
            return fork_states, fork_hit
        return [], 0

    def _is_own_boundary(self, request: Any, hit: int) -> bool:
        # The replay boundary is floor(eff_prompt) at hash or block granularity;
        # anything older is a shared-prefix junction, not this turn's snapshot.
        raw_prompt = int(getattr(request, "num_prompt_tokens", 0) or 0)
        eff_prompt = self._effective_prompt_tokens(raw_prompt)
        return hit > 0 and hit > eff_prompt - 2 * self._mamba_block_size()

    # --------------------------------------- conversation & fork-anchor LRUs
    def _conv_key(self, request: Any) -> Any:
        block_hashes = getattr(request, "block_hashes", None)
        if block_hashes:
            return ("hash", len(block_hashes), block_hashes[-1])
        return ("id", str(getattr(request, "request_id", "") or ""))

    def _claim_from_conv_lru_if_sole_owner(self, block: Any) -> bool:
        """If ``block`` is currently held solely by ``_conv_lru`` or
        ``_fork_lru`` (ref_cnt == 1), transfer its +1 ref out to the caller."""
        if getattr(block, "ref_cnt", 0) != 1:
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
            if id(b) in full_set
            and not getattr(b, "is_null", False)
            and getattr(b, "ref_cnt", 0) > 0
        ]
        drop_partial = [
            b
            for b in entry.blocks
            if id(b) not in full_set
            and not getattr(b, "is_null", False)
            and getattr(b, "ref_cnt", 0) > 0
        ]
        if drop_partial:
            self.block_pool.free_blocks(drop_partial)
        if not keep_full:
            return False

        bs = self._mamba_block_size()
        hb = self._alignment_tokens()
        full_hit = (entry.hit // bs) * bs
        if full_hit < bs:
            self.block_pool.free_blocks(keep_full)
            return False
        b_idx = full_hit // hb - 1
        fkey = (
            ("fork_hash", b_idx, entry.boundary_hash)
            if entry.boundary_hash is not None
            else ("fork_id", entry.req_id, full_hit)
        )
        if fkey in self._fork_lru:
            self.evict_fork_anchor(fkey)
        self._fork_lru[fkey] = _ForkLRUEntry(
            fork_key=fkey,
            req_id=entry.req_id,
            boundary_idx=b_idx,
            boundary_hash=entry.boundary_hash,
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
            if id(b) not in full_set
            and not getattr(b, "is_null", False)
            and getattr(b, "ref_cnt", 0) > 0
        ]
        if drop_partial:
            self.block_pool.free_blocks(drop_partial)
        if keep_full:
            self._conv_lru[conv_key] = entry._replace(blocks=keep_full, is_prior=True)
        else:
            self._conv_lru.pop(conv_key, None)
            self._n_conv_evicted += 1

    def _evict_matching_conv_entries(self, request: Any) -> bool:
        """Evict or compact old entries in ``_conv_lru`` for ``request``'s
        conversation beyond ``keep_prior`` turns (default 1 compacted turn).
        An entry belongs to ``request``'s conversation when ``request`` extends
        its retained prefix (block hash at the entry's boundary matches).
        Returns True if ``request`` had no prior conversation match (root turn)."""
        block_hashes = list(getattr(request, "block_hashes", None) or ())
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
        to_free = [
            b
            for b in entry.blocks
            if not getattr(b, "is_null", False) and getattr(b, "ref_cnt", 0) > 0
        ]
        if to_free:
            self.block_pool.free_blocks(to_free)
        self._n_conv_evicted += 1
        return True

    def evict_fork_anchor(self, fork_key: Any) -> bool:
        """Unpin and remove ``fork_key`` from the cross-turn fork-anchor LRU."""
        entry = self._fork_lru.pop(fork_key, None)
        if entry is None:
            return False
        to_free = [
            b
            for b in entry.blocks
            if not getattr(b, "is_null", False) and getattr(b, "ref_cnt", 0) > 0
        ]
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

    def shutdown(self) -> None:
        """Stops retention for the rest of the engine's life.

        Releases every Mamba block retention holds (the running requests'
        pins and the cross-turn entries), drops the per-request records and
        clears ``enabled``, so every hook calls vLLM's method unchanged from
        then on. The scheduler calls it when a retention call raises.
        """
        self.enabled = False
        self.evict_all_conversations()
        for pins in (self._pinned, self._fork_pinned):
            for blocks, _ in pins.values():
                self.block_pool.free_blocks(blocks)
            pins.clear()
        self._tracked_blocks.clear()
        self._pending_partial.clear()
        self._fork_decision.clear()
        self._missed.clear()
        self._gave_up.clear()

    def _enforce_pinned_block_cap(self) -> None:
        """Enforce ``self.max_pinned_blocks`` across ``_conv_lru`` and
        ``_fork_lru``, evicting compacted prior-turn entries first."""
        if self.max_pinned_blocks <= 0:
            return
        while (
            self._conv_lru or self._fork_lru
        ) and self.num_pinned_blocks() > self.max_pinned_blocks:
            prior_key = next((k for k, v in self._conv_lru.items() if v.is_prior), None)
            if prior_key is not None:
                if not self.evict_conversation(prior_key):
                    break
            elif len(self._fork_lru) > _MIN_FORK_ANCHORS_KEPT:
                if not self.evict_oldest_fork_anchor():
                    break
            elif self._conv_lru:
                if not self.evict_oldest_conversation():
                    break
            elif self._fork_lru:
                if not self.evict_oldest_fork_anchor():
                    break
            else:
                break

    def _store_in_fork_lru(self, request: Any, blocks: list[Any], hit: int) -> None:
        if not self.smart_fork or self.max_conversations <= 0 or not blocks or hit <= 0:
            return
        num_mamba_gids = max(1, sum(len(g.group_ids) for g in self.mamba_groups))
        candidates = [
            b
            for b in blocks[-num_mamba_gids:]
            if not getattr(b, "is_null", False)
            and getattr(b, "block_hash", None) is not None
            and getattr(b, "ref_cnt", 0) == 0
        ]
        if not candidates:
            return
        rid = str(getattr(request, "request_id", "") or "")
        block_hashes = list(getattr(request, "block_hashes", None) or ())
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
            if not getattr(b, "is_null", False)
            and getattr(b, "block_hash", None) is not None
            and getattr(b, "ref_cnt", 0) == 0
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
        request: Any,
        blocks: list[Any],
        hit: int,
        full_blocks: tuple[Any, ...] = (),
    ) -> None:
        if self.max_conversations <= 0 or not blocks or hit <= 0:
            return
        max_blocks = self._max_retained_blocks_per_turn()
        candidates = [
            b
            for b in blocks[-max_blocks:]
            if not getattr(b, "is_null", False)
            and getattr(b, "block_hash", None) is not None
            and getattr(b, "ref_cnt", 0) == 0
        ]
        if not candidates:
            return

        is_root = self._evict_matching_conv_entries(request)

        # Re-filter in case _evict_matching_conv_entries changed ref_cnt.
        retainable = [
            b
            for b in candidates
            if not getattr(b, "is_null", False)
            and getattr(b, "block_hash", None) is not None
            and getattr(b, "ref_cnt", 0) == 0
        ]
        if not retainable:
            return

        retainable_ids = {id(b) for b in retainable}
        retained_full = tuple(b for b in full_blocks if id(b) in retainable_ids)

        self.block_pool.touch(retainable)
        rid = str(getattr(request, "request_id", "") or "")
        block_hashes = list(getattr(request, "block_hashes", None) or ())
        first_hash = block_hashes[0] if block_hashes else None
        hb = self._alignment_tokens()
        boundary_idx = hit // hb - 1
        boundary_hash = (
            block_hashes[boundary_idx]
            if 0 <= boundary_idx < len(block_hashes)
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
            "alloc_none=%s alloc_none_evicted=%s",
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
            format_counts(self.alloc_none),
            format_counts(self.alloc_none_evicted),
        )

    def pin_running(self, running: Any) -> None:
        """Pin released boundary, partial-tail, and fork-junction snapshots of
        decoding requests. Call once per schedule() before allocation."""
        if not self.enabled:
            return
        self._maybe_log_telemetry()
        bs = self._mamba_block_size()
        hb = self._alignment_tokens()
        for request in running:
            rid = request.request_id
            if rid in self._gave_up:
                continue
            if rid in self._pinned and rid not in self._pending_partial:
                continue
            prompt = request.num_prompt_tokens
            if prompt <= 0 or request.num_computed_tokens < prompt:
                continue
            states, hit = self._probe_own_states(request)
            if not states or not self._is_own_boundary(request, hit):
                missed = self._missed.get(rid, 0) + 1
                self._missed[rid] = missed
                if missed >= _PIN_MAX_MISSED_PROBES:
                    self._pending_partial.discard(rid)
                    if rid not in self._pinned:
                        self._gave_up.add(rid)
                continue

            cur_pinned, cur_hit = self._pinned.get(rid, ([], 0))
            cur_pinned = list(cur_pinned)
            cur_ids = {id(b) for b in cur_pinned}
            to_touch: list[Any] = []
            still_unreleased: list[Any] = []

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

            # Also pin released pre-final fork / shared_prefix_boundary blocks
            # in _fork_pinned so they survive decode until on_request_freed.
            if self.smart_fork and rid not in self._fork_pinned:
                fork_states, fork_hit = self._probe_fork_states(request)
                if fork_states and fork_hit >= bs:
                    fork_touch = [
                        b
                        for b in fork_states
                        if id(b) not in cur_ids and b.ref_cnt == 0
                    ]
                    if fork_touch:
                        self.block_pool.touch(fork_touch)
                        self._fork_pinned[rid] = (fork_touch, fork_hit)

            eff_prompt = self._effective_prompt_tokens(prompt)
            fine_boundary = (eff_prompt // hb) * hb
            full_boundary = (fine_boundary // bs) * bs
            expects_partial = (
                full_boundary >= bs
                and fine_boundary > full_boundary
                and max(cur_hit, hit) < fine_boundary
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

    # ------------------------------------------------------------------- free
    def snapshot_attention_blocks(self, request: Any) -> list[tuple[int, list[Any]]]:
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
        self, request: Any, attn_blocks: list[tuple[int, list[Any]]]
    ) -> None:
        """Call right after the scheduler freed a request's blocks (finish,
        abort or preemption; all go through ``_free_request_blocks``)."""
        if not self.enabled:
            return
        rid = request.request_id
        self._missed.pop(rid, None)
        self._gave_up.discard(rid)
        self._pending_partial.discard(rid)
        is_finished = getattr(request, "is_finished", None)
        if not callable(is_finished) or is_finished():
            # Preempted requests keep their first-chunk fork decision.
            self._fork_decision.pop(rid, None)
        queue = self.block_pool.free_block_queue
        pinned = self._pinned.pop(rid, None)
        fork_pinned = self._fork_pinned.pop(rid, None)
        probed_states, probed_hit, full_blocks = self._probe_own_states_with_full(
            request, use_decode_end=False
        )
        fork_states, fork_hit = self._probe_fork_states(request)
        self._tracked_blocks.pop(rid, None)

        if fork_pinned is not None:
            f_blocks, f_hit = list(fork_pinned[0]), fork_pinned[1]
            self.block_pool.free_blocks(f_blocks)
            if not fork_states:
                fork_states, fork_hit = f_blocks, f_hit

        if pinned is not None:
            states, hit = list(pinned[0]), pinned[1]
            # Release pinned blocks first so hashed blocks are appended to MRU.
            self.block_pool.free_blocks(states)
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
                self._n_no_state += 1

        if hit > 0:
            # Longest snapshot anywhere in the sequence: with dense retention
            # decode-time states are hashed too and nothing is demoted.
            _, reach = self._probe(request, request.num_tokens - 1)
            reach_hit = max(hit, reach)
            dead = []
            for block_size, blocks in attn_blocks:
                # +1 block: EAGLE groups match one block past the boundary.
                for block in blocks[_cdiv(reach_hit, block_size) + 1 :]:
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

            state_ids = {id(b) for b in states}
            if fork_states and fork_hit > 0:
                distinct_fork = [b for b in fork_states if id(b) not in state_ids]
                if distinct_fork:
                    self._store_in_fork_lru(request, distinct_fork, fork_hit)

            # Transfer ownership of at most the 2 latest Mamba blocks per group
            # (full boundary + partial tail) into the cross-turn conversation LRU.
            self._store_in_conv_lru(request, states, hit, full_blocks=full_blocks)

        self._n_freed += 1
        self._maybe_log_telemetry(force=(self._n_freed % _LOG_EVERY == 0))
