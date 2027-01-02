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
"""Opt-in prefix-cache diagnostics and prompt-checkpoint pinning."""

from __future__ import annotations

import contextvars
import json
from typing import Any, cast

import torch.distributed as dist

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_CURRENT_REQ: contextvars.ContextVar[tuple[str, int] | None] = contextvars.ContextVar(
    "tpu_prefix_cache_current_req", default=None
)
_PINNED_ATTR = "_tpu_pinned_prompt_block"
_EVICT_COUNTS_ATTR = "_tpu_evicted_by_group"
_PREFILL_STEPS_ATTR = "_tpu_prefill_sched_steps"


def _prefill_step_counts(scheduler: Any) -> dict[str, int]:
    counts = getattr(scheduler, _PREFILL_STEPS_ATTR, None)
    if counts is None:
        counts = {}
        setattr(scheduler, _PREFILL_STEPS_ATTR, counts)
    return counts


def _eviction_counts(block_pool: Any) -> dict[int, int]:
    counts = getattr(block_pool, _EVICT_COUNTS_ATTR, None)
    if counts is None:
        counts = {}
        setattr(block_pool, _EVICT_COUNTS_ATTR, counts)
    return counts


def _pinned_map(manager: Any) -> dict[str, int]:
    pinned = getattr(manager, _PINNED_ATTR, None)
    if pinned is None:
        pinned = {}
        setattr(manager, _PINNED_ATTR, pinned)
    return pinned


def _resolve_prompt_anchor_idx(
    blocks: list[Any],
    block_size: int,
    num_prompt_tokens: int,
    *,
    processed_computed_tokens: int,
    lookahead_tokens: int = 0,
    drop_eagle_block: bool = False,
) -> int | None:
    if block_size <= 0 or num_prompt_tokens <= block_size:
        return None
    proof_limit = (
        num_prompt_tokens
        if drop_eagle_block
        else num_prompt_tokens - max(1, lookahead_tokens)
    )
    anchor_pos = (proof_limit // block_size) * block_size
    if drop_eagle_block:
        anchor_pos -= block_size
    if anchor_pos <= 0 or processed_computed_tokens < anchor_pos:
        return None
    anchor_idx = (anchor_pos // block_size) - 1
    if anchor_idx < 0 or anchor_idx >= len(blocks):
        return None
    block = blocks[anchor_idx]
    if block.is_null or getattr(block, "block_hash", None) is None:
        return None
    return anchor_idx


def _patch_prefix_cache_event_log() -> None:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_group_id
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    if getattr(
        HybridKVCacheCoordinator.find_longest_cache_hit,
        "_tpu_prefix_cache_event_log_patch",
        False,
    ):
        return

    orig_get_computed = KVCacheManager.get_computed_blocks
    orig_find = HybridKVCacheCoordinator.find_longest_cache_hit
    orig_evict = BlockPool._maybe_evict_cached_block

    def get_computed_blocks(self, request, max_cache_hit_length=None):
        token = _CURRENT_REQ.set((str(request.request_id), int(request.num_tokens)))
        try:
            return orig_get_computed(self, request, max_cache_hit_length)
        finally:
            _CURRENT_REQ.reset(token)

    def find_longest_cache_hit(self, block_hashes, max_cache_hit_length):
        _, per_group_hits = self.find_longest_cache_hit_per_group(
            block_hashes, max_cache_hit_length
        )
        result = orig_find(self, block_hashes, max_cache_hit_length)
        _, final_hit, uncached_common = result
        attn_hits = []
        mamba_hits = []
        for spec, group_ids, _, _ in self.attention_groups:
            if isinstance(spec, MambaSpec):
                mamba_hits.extend(int(per_group_hits[gid]) for gid in group_ids)
            elif isinstance(spec, FullAttentionSpec):
                attn_hits.extend(int(per_group_hits[gid]) for gid in group_ids)
        req_info = _CURRENT_REQ.get()
        req_id, prompt_len = req_info if req_info is not None else ("", -1)
        block_pool = self.single_type_managers[0].block_pool
        evicted = {
            str(gid): cnt for gid, cnt in sorted(_eviction_counts(block_pool).items())
        }
        logger.info(
            "PREFIX_CACHE_EVENT %s",
            json.dumps(
                {
                    "req_id": req_id,
                    "prompt_len": prompt_len,
                    "attn_hit": max(attn_hits) if attn_hits else 0,
                    "mamba_hit": min(mamba_hits) if mamba_hits else 0,
                    "final_hit": int(final_hit),
                    "uncached_common_prefix": int(uncached_common),
                    "evicted_by_group": evicted,
                },
                sort_keys=True,
            ),
        )
        return result

    def _maybe_evict_cached_block(self, block) -> bool:
        block_hash = getattr(block, "block_hash", None)
        gid = get_group_id(block_hash) if block_hash is not None else None
        evicted = orig_evict(self, block)
        if evicted and gid is not None:
            counts = _eviction_counts(self)
            counts[gid] = counts.get(gid, 0) + 1
        return evicted

    cast(Any, find_longest_cache_hit)._tpu_prefix_cache_event_log_patch = True
    KVCacheManager.get_computed_blocks = get_computed_blocks  # type: ignore[method-assign]
    HybridKVCacheCoordinator.find_longest_cache_hit = find_longest_cache_hit  # type: ignore[method-assign]
    BlockPool._maybe_evict_cached_block = _maybe_evict_cached_block  # type: ignore[method-assign]
    _patch_prefill_sched_steps_log()


def _patch_prefill_sched_steps_log() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(
        Scheduler._update_after_schedule, "_tpu_prefix_cache_prefill_steps_patch", False
    ):
        return

    orig_after_schedule = Scheduler._update_after_schedule
    orig_update_from_output = Scheduler.update_from_output

    def _update_after_schedule(self, scheduler_output) -> None:
        counts = _prefill_step_counts(self)
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests.get(req_id)
            if (
                request is not None
                and request.num_computed_tokens < request.num_prompt_tokens
            ):
                rid = str(req_id)
                counts[rid] = counts.get(rid, 0) + 1
        return orig_after_schedule(self, scheduler_output)

    def update_from_output(self, scheduler_output, model_runner_output):
        result = orig_update_from_output(self, scheduler_output, model_runner_output)
        counts = _prefill_step_counts(self)
        if counts:
            for ec_outputs in result.values():
                for out in getattr(ec_outputs, "outputs", ()):
                    if not out.new_token_ids:
                        continue
                    rid = str(out.request_id)
                    steps = counts.pop(rid, None)
                    if steps is not None:
                        logger.info(
                            "PREFIX_CACHE_PREFILL_STEPS %s",
                            json.dumps(
                                {
                                    "prefill_sched_steps": int(steps),
                                    "req_id": rid,
                                },
                                sort_keys=True,
                            ),
                        )
            for rid in [r for r in counts if r not in self.requests]:
                counts.pop(rid, None)
        return result

    cast(Any, _update_after_schedule)._tpu_prefix_cache_prefill_steps_patch = True
    Scheduler._update_after_schedule = _update_after_schedule  # type: ignore[method-assign]
    Scheduler.update_from_output = update_from_output  # type: ignore[method-assign]


def _patch_pin_prompt_mamba_ckpt() -> None:
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    if getattr(
        MambaManager.remove_skipped_blocks, "_tpu_pin_prompt_mamba_ckpt_patch", False
    ):
        return

    orig_remove_range = MambaManager._remove_blocks_in_range
    orig_remove_skipped = MambaManager.remove_skipped_blocks
    orig_pop_free = MambaManager.pop_blocks_for_free

    def _remove_blocks_in_range(
        self, request_id: str, first_block: int, last_block: int
    ) -> None:
        if self.mamba_cache_mode != "align":
            return orig_remove_range(self, request_id, first_block, last_block)
        anchor_idx = _pinned_map(self).get(request_id)
        if anchor_idx is None:
            return orig_remove_range(self, request_id, first_block, last_block)
        blocks = self.req_to_blocks.get(request_id, [])
        first_block = max(first_block, self._num_retired_blocks.get(request_id, 0))
        last_block = min(last_block, len(blocks))
        if first_block >= last_block:
            return
        freed = []
        for i in range(last_block - 1, first_block - 1, -1):
            if i == anchor_idx or blocks[i].is_null:
                continue
            freed.append(blocks[i])
            blocks[i] = self._null_block
        if freed:
            self.block_pool.free_blocks(freed)
        self._num_retired_blocks[request_id] = last_block

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        pinned = _pinned_map(self)
        if (
            self.mamba_cache_mode == "align"
            and num_prompt_tokens is not None
            and request_id not in pinned
        ):
            blocks = self.req_to_blocks.get(request_id, [])
            lookahead = int(
                getattr(
                    getattr(self, "block_pool", None),
                    "num_hash_lookahead_tokens",
                    0,
                )
                or 0
            )
            drop_eagle = bool(getattr(self, "drop_eagle_checkpoint_block", False))
            anchor_idx = _resolve_prompt_anchor_idx(
                blocks,
                self.block_size,
                num_prompt_tokens,
                processed_computed_tokens=processed_computed_tokens,
                lookahead_tokens=lookahead,
                drop_eagle_block=drop_eagle,
            )
            if anchor_idx is not None:
                pinned[request_id] = anchor_idx
                if envs.VLLM_TPU_LOG_PREFIX_CACHE_EVENTS:
                    _pos = int((anchor_idx + 1) * self.block_size)
                    logger.info(
                        "PREFIX_CACHE_PIN %s",
                        json.dumps(
                            {
                                "anchor_idx": int(anchor_idx),
                                "anchor_pos": _pos,
                                "prompt_len": int(num_prompt_tokens),
                                "req_id": str(request_id),
                            },
                            sort_keys=True,
                        ),
                    )
        anchor_idx = pinned.get(request_id)
        had_last = False
        saved_last = None
        if (
            self.mamba_cache_mode == "align"
            and anchor_idx is not None
            and self.last_state_block_idx.get(request_id) == anchor_idx
        ):
            had_last = True
            saved_last = self.last_state_block_idx.pop(request_id)
        try:
            orig_remove_skipped(
                self, request_id, processed_computed_tokens, num_prompt_tokens
            )
        finally:
            if had_last and saved_last is not None:
                self.last_state_block_idx[request_id] = saved_last

    def pop_blocks_for_free(self, request_id: str):
        _pinned_map(self).pop(request_id, None)
        return orig_pop_free(self, request_id)

    cast(Any, remove_skipped_blocks)._tpu_pin_prompt_mamba_ckpt_patch = True
    MambaManager._remove_blocks_in_range = _remove_blocks_in_range  # type: ignore[method-assign]
    MambaManager.remove_skipped_blocks = remove_skipped_blocks  # type: ignore[method-assign]
    MambaManager.pop_blocks_for_free = pop_blocks_for_free  # type: ignore[method-assign]


_BUCKET_STATS_INTERVAL = 100
_BUCKET_STATS_STATE: dict[str, Any] = {"steps": 0, "decode": {}, "prefill": {}}


def _new_bucket_split() -> dict[str, Any]:
    return {
        "count": 0,
        "sum_scheduled": 0,
        "sum_bucket": 0,
        "le_7168_in_8192": 0,
        "hist": {},
    }


def _format_bucket_split(split: dict[str, Any]) -> dict[str, Any]:
    sum_sched = int(split.get("sum_scheduled", 0))
    sum_bucket = int(split.get("sum_bucket", 0))
    return {
        "count": int(split.get("count", 0)),
        "hist": dict(sorted(split.get("hist", {}).items())),
        "le_7168_in_8192": int(split.get("le_7168_in_8192", 0)),
        "pad_ratio": round(sum_bucket / sum_sched, 4) if sum_sched > 0 else 0.0,
        "sum_bucket": sum_bucket,
        "sum_scheduled": sum_sched,
    }


def record_step_bucket(
    *,
    sched_tokens: int,
    bucket_tokens: int,
    has_prefill: bool,
    flush_interval: int = _BUCKET_STATS_INTERVAL,
) -> None:
    """Aggregate per-step scheduled-token and bucket telemetry; log periodically."""
    if sched_tokens <= 0 or bucket_tokens <= 0:
        return
    if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
        return
    key = "prefill" if has_prefill else "decode"
    split = _BUCKET_STATS_STATE[key]
    if not split:
        split = _new_bucket_split()
        _BUCKET_STATS_STATE[key] = split
    split["count"] += 1
    split["sum_scheduled"] += int(sched_tokens)
    split["sum_bucket"] += int(bucket_tokens)
    if bucket_tokens == 8192 and sched_tokens <= 7168:
        split["le_7168_in_8192"] += 1
    bkey = str(int(bucket_tokens))
    split["hist"][bkey] = split["hist"].get(bkey, 0) + 1
    _BUCKET_STATS_STATE["steps"] += 1
    if _BUCKET_STATS_STATE["steps"] % flush_interval == 0:
        logger.info(
            "PREFIX_CACHE_BUCKET_STATS %s",
            json.dumps(
                {
                    "decode": _format_bucket_split(_BUCKET_STATS_STATE["decode"]),
                    "prefill": _format_bucket_split(_BUCKET_STATS_STATE["prefill"]),
                    "steps": int(_BUCKET_STATS_STATE["steps"]),
                },
                sort_keys=True,
            ),
        )


def install_patches() -> bool | None:
    """Install opted-in prefix-cache diagnostic and pinning patches."""
    if (
        not envs.VLLM_TPU_LOG_PREFIX_CACHE_EVENTS
        and not envs.VLLM_TPU_PIN_PROMPT_MAMBA_CKPT
    ):
        return None
    if envs.VLLM_TPU_LOG_PREFIX_CACHE_EVENTS:
        _patch_prefix_cache_event_log()
        logger.info("Applied TPU patch: prefix cache event logging.")
    if envs.VLLM_TPU_PIN_PROMPT_MAMBA_CKPT:
        _patch_pin_prompt_mamba_ckpt()
        logger.info("Applied TPU patch: prompt Mamba checkpoint pinning.")
    return True
