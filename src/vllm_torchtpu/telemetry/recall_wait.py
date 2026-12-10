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
"""Per-request KV recall wait tracking and zero-SHM wire helpers.

Tracks two explicit step-polled latency windows for async KV offload recalls in
`TPURaidenOffloadingScheduler` when `VLLM_TPU_AGENTIC_TELEMETRY=1`:
1. `load`: from `submit_load_job()` to `poll_finished_jobs()` in
   `build_connector_meta()` (step-polled store recall time).
2. `blocked`: from async recall admission (including any `deferred_loads` wait
   and worker completion echo) until the request is next scheduled onto a
   forward step (or terminates on a failed load).

Exports:
- Prometheus histograms (`vllm:tpu_kv_recall_load_seconds` and
  `vllm:tpu_kv_recall_blocked_seconds`, one sample per completed recall load /
  blocked cycle) over vLLM's existing `KVConnectorStats` ZMQ channel (works
  across single-host and multi-node DP).
- Private per-request telemetry under `kv_transfer_params["_tpu_agentic_recall"]`
  (per-request sum across loads), which `OutputProcessor` strips unconditionally
  before building `RequestOutput` so nothing leaks into HTTP API responses.
"""

from __future__ import annotations

import contextlib
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vllm.v1.metrics.cache_hit_source import CacheHitSource

from vllm_torchtpu.telemetry.lru import BoundedLRU

RECALL_TELEMETRY_PARAM_KEY = "_tpu_agentic_recall"
RECALL_LOAD_HISTOGRAM_NAME = "vllm:tpu_kv_recall_load_seconds"
RECALL_BLOCKED_HISTOGRAM_NAME = "vllm:tpu_kv_recall_blocked_seconds"
RECALL_WAIT_BUCKETS_SECONDS: tuple[float, ...] = (
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
)

_DEFAULT_MAX_REQUESTS = 16_384
_DEFAULT_MAX_PENDING_SAMPLES = 65_536


def outermost_tier(sources: Iterable[CacheHitSource]) -> CacheHitSource:
    """Return the outermost `CacheHitSource` following upstream tier ordering.

    Returns `CacheHitSource.EXTERNAL_UNSPECIFIED` when ``sources`` is empty.
    """
    items = list(sources)
    if not items:
        return CacheHitSource.EXTERNAL_UNSPECIFIED
    return CacheHitSource.outermost(items)


def _tier_from_key_sources(
    key_sources: Mapping[Any, Sequence[tuple[CacheHitSource, int]]] | None,
) -> CacheHitSource:
    if not key_sources:
        return CacheHitSource.EXTERNAL_UNSPECIFIED
    return outermost_tier(
        src for runs in key_sources.values() for src, count in runs if count > 0
    )


@dataclass(slots=True)
class _HitSourceSplit:
    host_tokens: int = 0
    p2p_tokens: int = 0
    disk_tokens: int = 0
    tier: CacheHitSource = CacheHitSource.EXTERNAL_UNSPECIFIED


@dataclass(slots=True)
class _InFlightRecall:
    req_id: str
    start_ts: float
    tier: CacheHitSource


@dataclass(slots=True)
class _AwaitingReschedule:
    blocked_start_ts: float
    tier: CacheHitSource
    outcome: str


@dataclass(slots=True)
class _CompletedRecall:
    total_load_s: float = 0.0
    total_blocked_s: float = 0.0
    tier: CacheHitSource | None = None
    outcome: str = "ok"
    dram_tokens: int = 0
    p2p_tokens: int = 0
    ssd_tokens: int = 0
    loads: int = 0
    blocked_samples: int = 0


class RequestRecallWaitTracker:
    """Bounded scheduler-side tracker for KV offload recall load and blocked waits."""

    def __init__(
        self,
        *,
        max_requests: int = _DEFAULT_MAX_REQUESTS,
        max_pending_samples: int = _DEFAULT_MAX_PENDING_SAMPLES,
    ) -> None:
        self._max_requests = max(1, max_requests)
        self._matched_ts: BoundedLRU[str, float] = BoundedLRU(self._max_requests)
        self._blocked_start: BoundedLRU[str, float] = BoundedLRU(self._max_requests)
        self._hit_sources: BoundedLRU[str, _HitSourceSplit] = BoundedLRU(
            self._max_requests
        )
        self._inflight_jobs: BoundedLRU[int, _InFlightRecall] = BoundedLRU(
            self._max_requests * 2
        )
        self._awaiting_reschedule: OrderedDict[str, _AwaitingReschedule] = OrderedDict()
        self._completed: BoundedLRU[str, _CompletedRecall] = BoundedLRU(
            self._max_requests
        )
        self._pending_load_samples: list[list[Any]] = []
        self._pending_blocked_samples: list[list[Any]] = []
        self._max_pending_samples = max(1, max_pending_samples)

    def _ensure_live_record(self, req_id: str) -> _CompletedRecall:
        rec = self._completed.get(req_id)
        if rec is None:
            rec = _CompletedRecall()
            self._completed.put(req_id, rec)
        return rec

    def _put_awaiting_reschedule(self, req_id: str, entry: _AwaitingReschedule) -> None:
        if req_id in self._awaiting_reschedule:
            self._awaiting_reschedule.move_to_end(req_id)
        self._awaiting_reschedule[req_id] = entry
        while len(self._awaiting_reschedule) > self._max_requests:
            self._awaiting_reschedule.popitem(last=False)

    def on_recall_matched(self, req_id: str, *, now: float | None = None) -> None:
        """Record timestamp when async offload match is returned by lookup.

        Captures deferred-load wait when vLLM parks the request in
        `WAITING_FOR_REMOTE_KVS` before calling `update_state_after_alloc()`.
        """
        if not req_id:
            return
        ts = time.monotonic() if now is None else float(now)
        self._matched_ts.put(req_id, ts)

    def clear_recall_matched(self, req_id: str) -> None:
        """Clear a pending lookup timestamp when lookup returns no async load."""
        if req_id:
            self._matched_ts.pop(req_id)

    def on_recall_admitted(self, req_id: str, *, now: float | None = None) -> None:
        """Mark request live when `update_state_after_alloc()` schedules a load."""
        if not req_id:
            return
        matched_ts = self._matched_ts.pop(req_id)
        blocked_ts = (
            matched_ts
            if matched_ts is not None
            else (time.monotonic() if now is None else float(now))
        )
        self._blocked_start.put(req_id, blocked_ts)
        self._ensure_live_record(req_id)

    def record_hit_sources(
        self, req_id: str, tokens_by_source: Mapping[CacheHitSource, int]
    ) -> None:
        """Record per-tier token counts for the request's current recall hit."""
        if not req_id or not tokens_by_source:
            return
        host = 0
        p2p = 0
        disk = 0
        seen: list[CacheHitSource] = []
        for src, count in tokens_by_source.items():
            if count <= 0:
                continue
            seen.append(src)
            if src is CacheHitSource.HOST:
                host += count
            elif src is CacheHitSource.P2P:
                p2p += count
            elif src is CacheHitSource.DISK:
                disk += count
        self._hit_sources.put(
            req_id,
            _HitSourceSplit(
                host_tokens=host,
                p2p_tokens=p2p,
                disk_tokens=disk,
                tier=outermost_tier(seen),
            ),
        )

    def on_load_submitted(
        self,
        *,
        job_id: int,
        req_id: str,
        key_sources: Mapping[Any, Sequence[tuple[CacheHitSource, int]]] | None = None,
        now: float | None = None,
    ) -> None:
        """Start the load timer when `submit_load_job()` runs.

        Always derives the job tier from `key_sources` first so preempted
        reloads do not inherit an earlier load's stale tier.
        """
        if not req_id:
            return
        start_ts = time.monotonic() if now is None else float(now)
        if key_sources:
            tier = _tier_from_key_sources(key_sources)
        else:
            hit = self._hit_sources.peek(req_id)
            tier = hit.tier if hit is not None else CacheHitSource.EXTERNAL_UNSPECIFIED

        # Create the per-request record at submit/admit (never on late finish)
        # so aborted requests popped before completion cannot leak orphans.
        self._ensure_live_record(req_id)
        if self._blocked_start.peek(req_id) is None:
            matched_ts = self._matched_ts.pop(req_id)
            self._blocked_start.put(
                req_id, matched_ts if matched_ts is not None else start_ts
            )
        self._inflight_jobs.put(
            job_id, _InFlightRecall(req_id=req_id, start_ts=start_ts, tier=tier)
        )

    def on_load_finished(
        self,
        *,
        job_id: int,
        req_id: str,
        success: bool,
        now: float | None = None,
    ) -> float | None:
        """Stop the load timer on poll completion and stage blocked-window end.

        Returns the load duration in seconds, or ``None`` if ``job_id`` was not
        tracked. Never re-creates ``_completed`` entries for already-popped
        (aborted) requests.
        """
        inflight = self._inflight_jobs.pop(job_id)
        if inflight is None:
            return None
        end_ts = time.monotonic() if now is None else float(now)
        load_s = max(0.0, end_ts - inflight.start_ts)
        outcome = "ok" if success else "failed"

        if len(self._pending_load_samples) < self._max_pending_samples:
            self._pending_load_samples.append(
                [inflight.tier.value, outcome, round(load_s, 6)]
            )

        target_req_id = req_id or inflight.req_id
        if target_req_id:
            rec = self._completed.get(target_req_id)
            if rec is not None:
                rec.total_load_s += load_s
                rec.tier = (
                    inflight.tier
                    if rec.tier is None
                    else outermost_tier((rec.tier, inflight.tier))
                )
                if not success:
                    rec.outcome = "failed"
                else:
                    hit = self._hit_sources.peek(target_req_id)
                    if hit is not None:
                        rec.dram_tokens = max(rec.dram_tokens, hit.host_tokens)
                        rec.p2p_tokens = max(rec.p2p_tokens, hit.p2p_tokens)
                        rec.ssd_tokens = max(rec.ssd_tokens, hit.disk_tokens)
                rec.loads += 1
                blocked_start = self._blocked_start.pop(target_req_id)
                if blocked_start is None:
                    blocked_start = inflight.start_ts
                self._put_awaiting_reschedule(
                    target_req_id,
                    _AwaitingReschedule(
                        blocked_start_ts=blocked_start,
                        tier=inflight.tier,
                        outcome=outcome,
                    ),
                )
        return load_s

    def has_awaiting_reschedule(self) -> bool:
        """Whether any recall-completed request is awaiting its next scheduled step."""
        return bool(self._awaiting_reschedule)

    def on_requests_scheduled(
        self,
        num_scheduled_tokens: Mapping[str, int] | None,
        *,
        now: float | None = None,
    ) -> None:
        """Close blocked-wait timers for recall requests scheduled in this step."""
        if not self._awaiting_reschedule or not isinstance(
            num_scheduled_tokens, Mapping
        ):
            return
        matched_ids: list[str] = []
        if len(self._awaiting_reschedule) <= len(num_scheduled_tokens):
            for rid in self._awaiting_reschedule:
                if num_scheduled_tokens.get(rid, 0) > 0:
                    matched_ids.append(rid)
        else:
            for rid, toks in num_scheduled_tokens.items():
                if toks > 0 and rid in self._awaiting_reschedule:
                    matched_ids.append(rid)
        if not matched_ids:
            return

        sched_ts = time.monotonic() if now is None else float(now)
        for rid in matched_ids:
            awaiting = self._awaiting_reschedule.pop(rid, None)
            if awaiting is None:
                continue
            blocked_s = max(0.0, sched_ts - awaiting.blocked_start_ts)
            if len(self._pending_blocked_samples) < self._max_pending_samples:
                self._pending_blocked_samples.append(
                    [awaiting.tier.value, awaiting.outcome, round(blocked_s, 6)]
                )
            rec = self._completed.get(rid)
            if rec is not None:
                rec.total_blocked_s += blocked_s
                rec.blocked_samples += 1

    def drain_load_samples(self) -> list[list[Any]]:
        """Return and clear buffered `[tier, outcome, load_seconds]` samples."""
        if not self._pending_load_samples:
            return []
        samples = self._pending_load_samples
        self._pending_load_samples = []
        return samples

    def drain_blocked_samples(self) -> list[list[Any]]:
        """Return and clear buffered `[tier, outcome, blocked_seconds]` samples."""
        if not self._pending_blocked_samples:
            return []
        samples = self._pending_blocked_samples
        self._pending_blocked_samples = []
        return samples

    def pop_request_telemetry(
        self,
        req_id: str,
        *,
        include_payload: bool = True,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """Pop finished/aborted request state and return wire payload if enabled."""
        if not req_id:
            return None
        self._matched_ts.pop(req_id)
        self._blocked_start.pop(req_id)
        self._hit_sources.pop(req_id)
        awaiting = self._awaiting_reschedule.pop(req_id, None)
        rec = self._completed.pop(req_id)

        # When a failed recall terminates the request before rescheduling
        # (`recompute_kv_load_failures=False`), close its blocked window here.
        if awaiting is not None and awaiting.outcome == "failed":
            end_ts = time.monotonic() if now is None else float(now)
            blocked_s = max(0.0, end_ts - awaiting.blocked_start_ts)
            if len(self._pending_blocked_samples) < self._max_pending_samples:
                self._pending_blocked_samples.append(
                    [awaiting.tier.value, awaiting.outcome, round(blocked_s, 6)]
                )
            if rec is not None:
                rec.total_blocked_s += blocked_s
                rec.blocked_samples += 1

        if not include_payload or rec is None or rec.loads <= 0:
            return None
        tier = (
            rec.tier.value
            if rec.tier is not None
            else CacheHitSource.EXTERNAL_UNSPECIFIED.value
        )
        payload: dict[str, Any] = {
            "recall_load_ms": round(rec.total_load_s * 1000.0, 3),
            "recall_tier": tier,
            "recall_outcome": rec.outcome,
        }
        if rec.blocked_samples > 0:
            payload["recall_blocked_ms"] = round(rec.total_blocked_s * 1000.0, 3)
        if rec.dram_tokens > 0:
            payload["dram_tokens"] = rec.dram_tokens
        if rec.p2p_tokens > 0:
            payload["p2p_tokens"] = rec.p2p_tokens
        if rec.ssd_tokens > 0:
            payload["ssd_tokens"] = rec.ssd_tokens
        return payload


def attach_recall_telemetry(
    params: Mapping[str, Any] | None, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Attach private recall telemetry without mutating existing P/D params."""
    merged = dict(params) if params is not None else {}
    merged[RECALL_TELEMETRY_PARAM_KEY] = dict(payload)
    return merged


def pop_recall_telemetry_from_output(
    engine_core_output: Any,
) -> dict[str, Any] | None:
    """Strip private recall telemetry from `EngineCoreOutput.kv_transfer_params`.

    Runs before `OutputProcessor` builds `RequestOutput` so internal telemetry
    never leaks into OpenAI/Anthropic HTTP JSON responses, while leaving real
    P/D `kv_transfer_params` untouched.
    """
    kv_params = getattr(engine_core_output, "kv_transfer_params", None)
    if not isinstance(kv_params, dict) or RECALL_TELEMETRY_PARAM_KEY not in kv_params:
        return None
    raw = kv_params.pop(RECALL_TELEMETRY_PARAM_KEY, None)
    if not kv_params:
        with contextlib.suppress(AttributeError):
            engine_core_output.kv_transfer_params = None
    return dict(raw) if isinstance(raw, Mapping) else None


def recall_payload_to_span_attributes(
    payload: Mapping[str, Any] | None,
) -> dict[str, int | float | str]:
    """Convert private recall telemetry payload into OTel span attributes."""
    if not payload:
        return {}
    attrs: dict[str, int | float | str] = {}
    load_ms = payload.get("recall_load_ms")
    if isinstance(load_ms, (int, float)) and load_ms >= 0.0:
        attrs["vllm.kv_cache.recall_load_ms"] = round(float(load_ms), 3)
    blocked_ms = payload.get("recall_blocked_ms")
    if isinstance(blocked_ms, (int, float)) and blocked_ms >= 0.0:
        attrs["vllm.kv_cache.recall_blocked_ms"] = round(float(blocked_ms), 3)
    tier = payload.get("recall_tier")
    if isinstance(tier, str) and tier:
        attrs["vllm.kv_cache.recall_tier"] = tier
    outcome = payload.get("recall_outcome")
    if isinstance(outcome, str) and outcome:
        attrs["vllm.kv_cache.recall_outcome"] = outcome
    for src_key, dst_key in (
        ("dram_tokens", "vllm.kv_cache.dram_tokens"),
        ("p2p_tokens", "vllm.kv_cache.p2p_tokens"),
        ("ssd_tokens", "vllm.kv_cache.ssd_tokens"),
    ):
        raw_tok = payload.get(src_key)
        if isinstance(raw_tok, int) and raw_tok > 0:
            attrs[dst_key] = raw_tok
    return attrs
