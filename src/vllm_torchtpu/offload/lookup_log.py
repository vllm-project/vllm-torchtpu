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
"""Opt-in prefix lookup and tier restore diagnostic logger for the Raiden
offload connector (`kv_connector_extra_config={"prefix_lookup_log": true}`).

See `docs/reference/kv_offload_metrics.md` for the `prefix-lookup` and
`tier-restore` JSON field reference.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_HBM_ATTR = "_tpu_hbm_lookup"
_LOGGED_ATTR = "_tpu_lookup_logged"
_LAST = 8
_clock = time.time


def contiguous(present: Sequence[bool], start: int = 0) -> int:
    """End of the run of present blocks starting at `start`."""
    end = start
    while end < len(present) and present[end]:
        end += 1
    return end


def rightmost(ckpt: Sequence[bool], lo: int, hi: int) -> int:
    """Rightmost boundary b in (lo, hi] whose checkpoint is present, else 0."""
    for b in range(min(hi, len(ckpt)), lo, -1):
        if ckpt[b - 1]:
            return b
    return 0


def summarize(
    hbm_attn: Sequence[bool] | None,
    hbm_ckpt: Sequence[bool] | None,
    tier_attn: Sequence[bool],
    tier_ckpt: Sequence[bool],
    local_blocks: int,
    cap: int,
) -> dict[str, Any]:
    """Build block-level lookup summary fields from per-block presence."""
    tier_attn = list(tier_attn[:cap])
    tier_ckpt = list(tier_ckpt[:cap])
    out: dict[str, Any] = {
        "tier_attn": contiguous(tier_attn, local_blocks),
        "tier_attn_any": sum(tier_attn),
        "tier_ckpts": [b + 1 for b, p in enumerate(tier_ckpt) if p][-_LAST:],
    }
    if hbm_attn is None or hbm_ckpt is None:
        out.update(hbm_attn=None, hbm_ckpts=None, union_attn=None, union_ckpt=None)
        return out
    hbm_attn = list(hbm_attn[:cap])
    hbm_ckpt = list(hbm_ckpt[:cap])
    union = [a or t for a, t in zip(hbm_attn, tier_attn)]
    union_attn = contiguous(union)
    out.update(
        hbm_attn=contiguous(hbm_attn),
        hbm_ckpts=[b + 1 for b, p in enumerate(hbm_ckpt) if p][-_LAST:],
        union_attn=union_attn,
        union_ckpt=rightmost(
            [a or t for a, t in zip(hbm_ckpt, tier_ckpt)], 0, union_attn
        ),
    )
    return out


def hbm_presence(
    block_pool, block_hashes, attn_gids: list[int], state_gids: list[int], cap: int
):
    """Per-block HBM cache presence for attention and recurrent-state groups."""
    attn, ckpt = [], []
    for k in range(min(cap, len(block_hashes))):
        attn.append(
            bool(attn_gids)
            and block_pool.get_cached_block(block_hashes[k], attn_gids) is not None
        )
        ckpt.append(
            bool(state_gids)
            and block_pool.get_cached_block(block_hashes[k], state_gids) is not None
        )
    return attn, ckpt


def _group_kinds(kv_cache_config, block_pool, managers):
    """Prefix-cacheable attention/state group ids, or None on block-size mismatch."""
    from vllm_torchtpu.core.kv_cache_compat import is_mamba_entry

    attn, state = [], []
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        spec = group.kv_cache_spec
        if not spec.prefix_cacheable:
            continue
        if managers[gid].block_size != block_pool.hash_block_size:
            return None
        (state if is_mamba_entry(spec) else attn).append(gid)
    return attn, state


def record_hbm(manager, request) -> None:
    """Snapshot HBM block presence onto `request` at its first lookup."""
    if getattr(request, _HBM_ATTR, None) is not None or request.num_computed_tokens:
        return
    kinds = _group_kinds(
        manager.kv_cache_config,
        manager.block_pool,
        manager.coordinator.single_type_managers,
    )
    if kinds is None:
        setattr(request, _HBM_ATTR, (None, None))
        return
    cap = max(request.num_tokens - 1, 0) // manager.block_pool.hash_block_size
    setattr(
        request,
        _HBM_ATTR,
        hbm_presence(manager.block_pool, request.block_hashes, kinds[0], kinds[1], cap),
    )


def log_lookup(sched, request, local_tokens: int, tier_tokens: int | None) -> None:
    """Emit one `prefix-lookup` JSON line at a request's first connector lookup."""
    if getattr(request, _LOGGED_ATTR, False):
        return
    req_status = sched._req_status.get(request.request_id)
    if req_status is None:
        return
    from vllm_torchtpu.core.kv_cache_compat import is_mamba_entry

    configs = sched.config.kv_group_configs
    block = configs[0].tokens_per_chunk
    if any(g.tokens_per_chunk != block for g in configs):
        return
    cap = max(request.num_tokens - 1, 0) // block
    attn_keys, state_keys = [], []
    for g, gs in zip(configs, req_status.group_states):
        keys = list(gs.offload_keys[:cap])
        (state_keys if is_mamba_entry(g.kv_cache_spec) else attn_keys).append(keys)
    manager = sched._raiden_manager
    req_context = req_status.req_context
    cache: dict[object, bool] = {}

    def key_resident(k) -> bool:
        hit = cache.get(k)
        if hit is None:
            hit = manager.is_key_resident(k, req_context)
            cache[k] = hit
        return hit

    def present(group_keys):
        n = min((len(k) for k in group_keys), default=0)
        return [
            bool(group_keys) and all(key_resident(keys[i]) for keys in group_keys)
            for i in range(n)
        ]

    hbm = getattr(request, _HBM_ATTR, None) or (None, None)
    line = {
        "req_id": request.request_id,
        "num_tokens": request.num_tokens,
        "block": block,
        "cap": cap,
        "local_tokens": local_tokens,
        "tier_tokens": tier_tokens,
        "junction_tokens": getattr(request, "shared_prefix_boundary", 0),
    }
    line.update(
        summarize(
            hbm[0],
            hbm[1],
            present(attn_keys),
            present(state_keys),
            local_tokens // block,
            cap,
        )
    )
    setattr(request, _LOGGED_ATTR, True)
    logger.info("prefix-lookup %s", json.dumps(line, separators=(",", ":")))


class RestoreLog:
    """Records `tier-restore` timing lines for host-tier load jobs."""

    def __init__(self, bytes_per_key: int):
        self.bytes_per_key = bytes_per_key
        self.asked: dict[str, float] = {}
        self.jobs: dict[int, tuple[str, int, int, float, float]] = {}
        self.last_poll = 0.0
        from vllm_torchtpu.offload.raiden_store import AdmissionOp

        self._load_op = AdmissionOp.LOAD

    def record_submit(self, req_id: str) -> None:
        self.asked[req_id] = _clock()

    def record_start(self, job_id: int, keys: Sequence[Any], req_id: str) -> None:
        start = _clock()
        self.jobs[job_id] = (
            req_id,
            len(keys),
            len(keys) * self.bytes_per_key,
            self.asked.pop(req_id, start),
            start,
        )

    def record_ended(self, finished: Sequence[Any], *, poll: bool) -> None:
        self.ended(finished, _clock(), poll=poll)

    def ended(self, finished: Sequence[Any], now: float, poll: bool) -> None:
        for job in finished:
            rec = self.jobs.pop(job.job_id, None) if job.op is self._load_op else None
            if rec is None:
                continue
            req_id, keys, nbytes, submit, start = rec
            end_lo = max(self.last_poll, start)
            line = {
                "req_id": req_id,
                "job": job.job_id,
                "keys": keys,
                "bytes": nbytes,
                "submit": round(submit, 4),
                "start": round(start, 4),
                "end_lo": round(end_lo, 4),
                "end": round(now, 4),
                "ok": job.success,
            }
            try:
                logger.info("tier-restore %s", json.dumps(line, separators=(",", ":")))
            except Exception:  # a diagnostic must never fail a schedule pass
                logger.exception("tier-restore: line failed for job %s", job.job_id)
        if poll:
            self.last_poll = now
