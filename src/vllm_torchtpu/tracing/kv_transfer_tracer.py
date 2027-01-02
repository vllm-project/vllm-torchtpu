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
"""OpenTelemetry transfer tracer for TPURaidenConnector.

Keeps persistent worker-side ``sampled_req_ids`` tracking, typed worker-to-
scheduler transfer summaries, and EngineCore cross-step accumulation +
``kv_transfer.{send,receive}`` span emission out of ``tpu_connector.py``.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorWorkerMetadata

from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
    RaidenSendResults,
)
from vllm_torchtpu.tracing.otel import emit_completed_span, is_otel_sampled


class TransferSummaryStatus(StrEnum):
    SENT = "sent"
    RECEIVED = "received"
    FAILED = "failed"
    EXPIRED = "expired"
    CONSUMER_CANCELLED = "consumer_cancelled"


_SEND_PHASES = frozenset({"staging", "d2h", "push"})
_RECV_PHASES = frozenset({"receive", "h2d"})
_FAILED_STATUSES = frozenset(
    {TransferSummaryStatus.FAILED, TransferSummaryStatus.EXPIRED}
)
_INSTRUMENTATION_NAME = "vllm_torchtpu.tracing.kv_transfer"

SummaryKey = tuple[str, int, bool, int]


class _HasStartMono(Protocol):
    start_mono_ns: int


def _resolve_ttl_ns(ttl_s: float | None) -> int:
    effective_s = dist_utils.get_raiden_registry_ttl_s() if ttl_s is None else ttl_s
    return int(effective_s * 1e9)


@dataclass(frozen=True, slots=True)
class TPUConnectorTransferSummary:
    """Per-rank settled transfer summary shipped from worker to EngineCore."""

    req_id: str
    uuid: int
    is_send: bool
    transfer_rank: int
    status: TransferSummaryStatus
    elapsed_ns: int | None = None
    code: str | None = None
    reason: str | None = None
    phases: dict[str, tuple[int, int]] | None = None

    @property
    def key(self) -> SummaryKey:
        return (self.req_id, self.uuid, self.is_send, self.transfer_rank)


@dataclass
class TPUConnectorWorkerMetadata(RaidenSendResults):
    """Worker-to-scheduler metadata carrying optional sampled transfer summaries."""

    summaries: dict[SummaryKey, TPUConnectorTransferSummary] = field(
        default_factory=dict
    )

    def aggregate(self, other: KVConnectorWorkerMetadata) -> TPUConnectorWorkerMetadata:
        super().aggregate(other)
        if isinstance(other, TPUConnectorWorkerMetadata):
            self.summaries.update(other.summaries)
        return self


def poll_engine_stats(
    engine: Any, *, include_details: bool
) -> tuple[list[str], list[str], list[str], dict[str, Any]]:
    """Polls ``poll_stats_with_details()`` when sampled, else ``poll_stats()``."""
    if include_details:
        result: Any = engine.poll_stats_with_details()
        details: dict[str, Any] = {}
        buckets: list[list[str]] = []
        for group in (result.sent, result.received, result.failed):
            req_ids: list[str] = []
            for item in group:
                req_id = str(item.req_id)
                req_ids.append(req_id)
                details[req_id] = item
            buckets.append(req_ids)
        return buckets[0], buckets[1], buckets[2], details
    done_sending, done_recving, failed_recving = engine.poll_stats()
    return list(done_sending), list(done_recving), list(failed_recving), {}


def _copy_phases(raw: Any) -> dict[str, tuple[int, int]] | None:
    if not isinstance(raw, Mapping):
        return None
    copied = {
        str(name): (int(bounds[0]), int(bounds[1]))
        for name, bounds in raw.items()
        if isinstance(bounds, (tuple, list)) and len(bounds) == 2
    }
    return copied or None


def _pop_expired[K, V: _HasStartMono](
    entries: dict[K, V], now_ns: int, ttl_ns: int
) -> list[V]:
    stale = [
        key for key, entry in entries.items() if now_ns - entry.start_mono_ns > ttl_ns
    ]
    return [entries.pop(key) for key in stale]


@dataclass(slots=True)
class _WorkerSampledEntry:
    uuid: int
    start_mono_ns: int
    is_empty: bool = False
    is_consumer_cancelled: bool = False
    failure_hint: tuple[str | None, str | None] | None = None
    native_detail: Any | None = None
    native_detail_is_failed: bool = False


class WorkerKVTransferTracer:
    """Tracks sampled request IDs on a worker until settled or TTL-expired."""

    def __init__(self, *, ttl_s: float | None = None) -> None:
        self._ttl_ns = _resolve_ttl_ns(ttl_s)
        self._sampled_sends: dict[tuple[str, int], _WorkerSampledEntry] = {}
        self._sampled_recvs: dict[str, _WorkerSampledEntry] = {}
        self._pending_summaries: dict[SummaryKey, TPUConnectorTransferSummary] = {}

    def has_sampled(self) -> bool:
        return bool(self._sampled_sends or self._sampled_recvs)

    def is_recv_sampled(self, req_id: str) -> bool:
        return req_id in self._sampled_recvs

    def record_metadata(
        self, metadata: TPUConnectorMetadata, *, is_producer: bool
    ) -> None:
        for req_id, uuid in metadata.reqs_to_release.items():
            self.release_send(req_id, int(uuid))
        if not metadata.sampled_req_ids:
            if self.has_sampled():
                self.evict_expired()
            return
        now_ns = time.perf_counter_ns()
        self.evict_expired(now_ns)
        if is_producer:
            for req_id in metadata.sampled_req_ids:
                send_meta = metadata.reqs_to_send.get(req_id)
                if send_meta is not None:
                    uuid = int(send_meta.uuid)
                    self._sampled_sends[(req_id, uuid)] = _WorkerSampledEntry(
                        uuid=uuid, start_mono_ns=now_ns
                    )
        else:
            for req_id in metadata.sampled_req_ids:
                load_meta = metadata.reqs_to_load.get(req_id)
                if load_meta is not None and not load_meta.release_only:
                    self._sampled_recvs[req_id] = _WorkerSampledEntry(
                        uuid=int(load_meta.uuid), start_mono_ns=now_ns
                    )

    def release_send(self, req_id: str, uuid: int) -> None:
        self._sampled_sends.pop((req_id, uuid), None)
        if self._pending_summaries:
            drop = [
                key
                for key in self._pending_summaries
                if key[0] == req_id and key[1] == uuid and key[2]
            ]
            for key in drop:
                del self._pending_summaries[key]

    def mark_empty_send(self, req_id: str, uuid: int) -> None:
        entry = self._sampled_sends.get((req_id, uuid))
        if entry is not None:
            entry.is_empty = True

    def note_send_consumer_cancelled(self, req_id: str, uuid: int) -> None:
        entry = self._sampled_sends.get((req_id, uuid))
        if entry is not None:
            entry.is_consumer_cancelled = True

    @staticmethod
    def _set_native_detail(
        entry: _WorkerSampledEntry, detail: Any, *, is_failed: bool
    ) -> None:
        detail_failed = (
            is_failed or detail.code is not None or detail.reason is not None
        )
        if entry.native_detail_is_failed and not detail_failed:
            return
        entry.native_detail = detail
        entry.native_detail_is_failed = detail_failed

    def stash_send_details(
        self,
        details: Mapping[str, Any],
        registered_sends: Mapping[str, Any],
        *,
        failed_req_ids: Collection[str] = (),
    ) -> None:
        if not self._sampled_sends:
            return
        failed_set = set(failed_req_ids)
        for req_id, detail in details.items():
            reg = registered_sends.get(req_id)
            if reg is not None:
                entry = self._sampled_sends.get((req_id, int(reg.uuid)))
                if entry is not None:
                    self._set_native_detail(
                        entry, detail, is_failed=req_id in failed_set
                    )

    def note_recv_detail(
        self, dest_req_id: str, detail: Any, *, is_failed: bool = False
    ) -> None:
        entry = self._sampled_recvs.get(dest_req_id)
        if entry is not None:
            self._set_native_detail(entry, detail, is_failed=is_failed)

    def note_recv_failure_hint(
        self,
        dest_req_id: str,
        *,
        code: str | None = None,
        reason: str | None = None,
    ) -> None:
        entry = self._sampled_recvs.get(dest_req_id)
        if entry is not None and entry.failure_hint is None:
            entry.failure_hint = (code, reason)

    def _record_summary(
        self,
        *,
        req_id: str,
        entry: _WorkerSampledEntry,
        is_send: bool,
        transfer_rank: int,
        status: TransferSummaryStatus,
        code: str | None = None,
        reason: str | None = None,
    ) -> None:
        detail = entry.native_detail
        elapsed_ns = detail.elapsed_ns if detail is not None else None
        if elapsed_ns is None and status != TransferSummaryStatus.CONSUMER_CANCELLED:
            elapsed_ns = max(0, time.perf_counter_ns() - entry.start_mono_ns)
        detail_code = detail.code if detail is not None else None
        detail_reason = detail.reason if detail is not None else None
        # SettledTransfer.phases is added by a follow-up tpu-sync-torch wheel bump.
        raw_phases = getattr(detail, "phases", None) if detail is not None else None
        summary = TPUConnectorTransferSummary(
            req_id=req_id,
            uuid=entry.uuid,
            is_send=is_send,
            transfer_rank=transfer_rank,
            status=status,
            elapsed_ns=elapsed_ns,
            code=detail_code or code,
            reason=detail_reason or reason,
            phases=_copy_phases(raw_phases),
        )
        self._pending_summaries[summary.key] = summary

    def record_send_outcome(
        self, req_id: str, uuid: int, outcome: str, *, transfer_rank: int
    ) -> None:
        entry = self._sampled_sends.pop((req_id, uuid), None)
        if entry is None or entry.is_empty:
            return
        code: str | None = None
        reason: str | None = None
        if outcome == "cancelled":
            if entry.is_consumer_cancelled:
                status = TransferSummaryStatus.CONSUMER_CANCELLED
            else:
                status = TransferSummaryStatus.EXPIRED
                code = "DEADLINE_EXCEEDED"
                reason = "send lease expired"
        elif outcome == "failed":
            status = TransferSummaryStatus.FAILED
        else:
            status = TransferSummaryStatus.SENT
        self._record_summary(
            req_id=req_id,
            entry=entry,
            is_send=True,
            transfer_rank=transfer_rank,
            status=status,
            code=code,
            reason=reason,
        )

    def record_recv_done(self, dest_req_id: str, *, transfer_rank: int) -> None:
        entry = self._sampled_recvs.pop(dest_req_id, None)
        if entry is not None:
            self._record_summary(
                req_id=dest_req_id,
                entry=entry,
                is_send=False,
                transfer_rank=transfer_rank,
                status=TransferSummaryStatus.RECEIVED,
            )

    def record_recv_failure(self, dest_req_id: str, *, transfer_rank: int) -> None:
        entry = self._sampled_recvs.pop(dest_req_id, None)
        if entry is None:
            return
        hint_code, hint_reason = entry.failure_hint or (None, None)
        self._record_summary(
            req_id=dest_req_id,
            entry=entry,
            is_send=False,
            transfer_rank=transfer_rank,
            status=TransferSummaryStatus.FAILED,
            code=hint_code,
            reason=hint_reason,
        )

    def cleanup_recv(self, dest_req_id: str) -> None:
        self._sampled_recvs.pop(dest_req_id, None)

    def evict_expired(self, now_ns: int | None = None) -> None:
        if not self._sampled_sends and not self._sampled_recvs:
            return
        now = time.perf_counter_ns() if now_ns is None else now_ns
        _pop_expired(self._sampled_sends, now, self._ttl_ns)
        _pop_expired(self._sampled_recvs, now, self._ttl_ns)

    def drain_worker_meta(
        self, pd_send_results: RaidenSendResults | None
    ) -> RaidenSendResults | TPUConnectorWorkerMetadata | None:
        has_outcomes = pd_send_results is not None and bool(pd_send_results.outcomes)
        if not self._pending_summaries:
            return pd_send_results if has_outcomes else None
        summaries, self._pending_summaries = self._pending_summaries, {}
        outcomes = (
            dict(pd_send_results.outcomes)
            if has_outcomes and pd_send_results is not None
            else {}
        )
        return TPUConnectorWorkerMetadata(outcomes=outcomes, summaries=summaries)


@dataclass(slots=True)
class _PendingTransfer:
    req_id: str
    uuid: int
    is_send: bool
    trace_headers: dict[str, str]
    num_blocks: int
    peer: str | None
    start_wall_ns: int
    start_mono_ns: int
    fail_reason: str | None = None
    summaries: dict[int, tuple[int, TPUConnectorTransferSummary]] = field(
        default_factory=dict
    )


def _attach_phase_attrs(
    attrs: dict[str, Any],
    phases: Mapping[str, tuple[int, int]] | None,
    *,
    is_send: bool,
) -> None:
    if not phases:
        return
    allowed = _SEND_PHASES if is_send else _RECV_PHASES
    for name, (start_off, end_off) in phases.items():
        if name in allowed:
            attrs[f"tpu_raiden.phase.{name}_ms"] = max(0, end_off - start_off) / 1e6


def _emit_pending(
    pending: _PendingTransfer,
    *,
    end_mono_ns: int,
    is_forced_failed: bool = False,
) -> None:
    end_wall_ns = pending.start_wall_ns + max(0, end_mono_ns - pending.start_mono_ns)
    active = list(pending.summaries.values())
    failed = [
        (step, summary)
        for step, summary in active
        if summary.status in _FAILED_STATUSES
    ]
    has_failure = bool(failed) or is_forced_failed
    winner: TPUConnectorTransferSummary | None = None
    is_cancelled = False

    if failed:
        winner = min(failed, key=lambda item: (item[0], item[1].transfer_rank))[1]
    elif active:
        winner = max(
            active,
            key=lambda item: (
                item[1].elapsed_ns or 0,
                item[0],
                item[1].transfer_rank,
            ),
        )[1]
        is_cancelled = pending.is_send and any(
            summary.status == TransferSummaryStatus.CONSUMER_CANCELLED
            for _, summary in active
        )

    attrs: dict[str, Any] = {
        "vllm.request.id": pending.req_id,
        "vllm.role": "prefill" if pending.is_send else "decode",
        "tpu_raiden.num_blocks": pending.num_blocks,
    }
    if pending.peer:
        attrs["tpu_raiden.peer"] = pending.peer
    if winner is not None:
        attrs["tpu_raiden.transfer_rank"] = winner.transfer_rank

    error_description: str | None = None
    if is_cancelled:
        attrs["tpu_raiden.cancelled"] = True
    else:
        if has_failure:
            if winner is not None and winner.code:
                attrs["tpu_raiden.error.code"] = winner.code
            winner_reason = winner.reason if winner is not None else None
            error_description = pending.fail_reason or winner_reason
        if winner is not None:
            if winner.elapsed_ns is not None:
                attrs["tpu_raiden.elapsed_ms"] = max(0, winner.elapsed_ns) / 1e6
            _attach_phase_attrs(attrs, winner.phases, is_send=pending.is_send)

    emit_completed_span(
        "kv_transfer.send" if pending.is_send else "kv_transfer.receive",
        start_time_ns=pending.start_wall_ns,
        end_time_ns=end_wall_ns,
        attributes=attrs,
        trace_headers=pending.trace_headers,
        is_error=has_failure,
        error_description=error_description if has_failure else None,
        instrumentation_name=_INSTRUMENTATION_NAME,
    )


class SchedulerKVTransferTracer:
    """EngineCore cross-step accumulator for ``kv_transfer.{send,receive}`` spans."""

    def __init__(self, *, ttl_s: float | None = None) -> None:
        self._ttl_ns = _resolve_ttl_ns(ttl_s)
        self._pending_sends: dict[tuple[str, int], _PendingTransfer] = {}
        self._send_uuids_by_req: dict[str, list[int]] = {}
        self._pending_recvs: dict[str, _PendingTransfer] = {}
        self._queued_sampled_sends: set[tuple[str, int]] = set()
        self._queued_sampled_recvs: set[str] = set()
        self._step_seq = 0

    def register_send(self, request: Any, *, uuid: int, num_blocks: int) -> bool:
        headers = request.trace_headers
        if not headers or not is_otel_sampled(headers):
            return False
        req_id = request.request_id
        send_uuid = int(uuid)
        key = (req_id, send_uuid)
        self._pending_sends[key] = _PendingTransfer(
            req_id=req_id,
            uuid=send_uuid,
            is_send=True,
            trace_headers=dict(headers),
            num_blocks=num_blocks,
            peer=None,
            start_wall_ns=time.time_ns(),
            start_mono_ns=time.perf_counter_ns(),
        )
        uuids = self._send_uuids_by_req.setdefault(req_id, [])
        if send_uuid not in uuids:
            uuids.append(send_uuid)
        self._queued_sampled_sends.add(key)
        return True

    def register_load(
        self,
        request: Any,
        *,
        uuid: int,
        local_block_ids: Sequence[int] | None,
        peer: str | None = None,
        fail_only: bool = False,
        is_inline_load: bool = False,
        fail_reason: str | None = None,
    ) -> bool:
        if is_inline_load or (not fail_only and not local_block_ids):
            return False
        headers = request.trace_headers
        if not headers or not is_otel_sampled(headers):
            return False
        req_id = request.request_id
        self._pending_recvs[req_id] = _PendingTransfer(
            req_id=req_id,
            uuid=int(uuid),
            is_send=False,
            trace_headers=dict(headers),
            num_blocks=len(local_block_ids or ()),
            peer=peer or None,
            start_wall_ns=time.time_ns(),
            start_mono_ns=time.perf_counter_ns(),
            fail_reason=fail_reason,
        )
        self._queued_sampled_recvs.add(req_id)
        return True

    def _pop_send(self, req_id: str, uuid: int) -> _PendingTransfer | None:
        key = (req_id, int(uuid))
        pending = self._pending_sends.pop(key, None)
        self._queued_sampled_sends.discard(key)
        uuids = self._send_uuids_by_req.get(req_id)
        if uuids is not None:
            if key[1] in uuids:
                uuids.remove(key[1])
            if not uuids:
                del self._send_uuids_by_req[req_id]
        return pending

    def discard_send(self, req_id: str, uuid: int) -> None:
        """Silently drops an abandoned send UUID without touching newer UUIDs."""
        self._pop_send(req_id, uuid)

    def take_sampled_req_ids(
        self,
        *,
        is_producer: bool,
        active_metas: Mapping[str, Any] | None = None,
    ) -> set[str] | None:
        """Drains newly registered sampled request IDs once (None when empty)."""
        if is_producer:
            if not self._queued_sampled_sends:
                return None
            queued, self._queued_sampled_sends = self._queued_sampled_sends, set()
            if active_metas is None:
                return {req_id for req_id, _ in queued}
            return {
                req_id
                for req_id, uuid in queued
                if (meta := active_metas.get(req_id)) is not None
                and int(meta.uuid) == uuid
            } or None
        if not self._queued_sampled_recvs:
            return None
        queued_recvs, self._queued_sampled_recvs = self._queued_sampled_recvs, set()
        if active_metas is None:
            return queued_recvs
        sampled: set[str] = set()
        for req_id in queued_recvs:
            meta = active_metas.get(req_id)
            if meta is None or meta.release_only:
                self._pending_recvs.pop(req_id, None)
            else:
                sampled.add(req_id)
        return sampled or None

    def merge_worker_meta(self, worker_meta: Any) -> None:
        """Merges worker summaries idempotently by (req_id, uuid, is_send, rank)."""
        if not isinstance(worker_meta, TPUConnectorWorkerMetadata):
            return
        if not worker_meta.summaries:
            return
        self._step_seq += 1
        step = self._step_seq
        for summary in worker_meta.summaries.values():
            if summary.is_send:
                pending = self._pending_sends.get((summary.req_id, summary.uuid))
            else:
                pending = self._pending_recvs.get(summary.req_id)
                if (
                    pending is not None
                    and pending.uuid
                    and summary.uuid
                    and pending.uuid != summary.uuid
                ):
                    pending = None
            if pending is None:
                continue
            existing = pending.summaries.get(summary.transfer_rank)
            if existing is None or existing[1] != summary:
                pending.summaries[summary.transfer_rank] = (step, summary)

    def finalize_from_output(
        self,
        connector_output: Any,
        *,
        active_send_uuids: Mapping[str, int] | None = None,
    ) -> None:
        """Merges worker summaries first, then emits finalized transfer spans."""
        self.merge_worker_meta(connector_output.kv_connector_worker_meta)
        if not self._pending_sends and not self._pending_recvs:
            return
        now_mono_ns = time.perf_counter_ns()
        for req_id in connector_output.finished_sending or ():
            uuid = active_send_uuids.get(req_id) if active_send_uuids else None
            if uuid is None:
                uuids = self._send_uuids_by_req.get(req_id)
                if not uuids:
                    continue
                uuid = uuids[0]
            pending = self._pop_send(req_id, uuid)
            if pending is not None:
                _emit_pending(pending, end_mono_ns=now_mono_ns)
        failed_recving = set(connector_output.failed_recving or ())
        for req_id in connector_output.finished_recving or ():
            pending = self._pending_recvs.pop(req_id, None)
            self._queued_sampled_recvs.discard(req_id)
            if pending is not None:
                _emit_pending(
                    pending,
                    end_mono_ns=now_mono_ns,
                    is_forced_failed=req_id in failed_recving,
                )
        if self._pending_sends or self._pending_recvs:
            self.evict_expired(now_mono_ns)

    def evict_expired(self, now_mono_ns: int | None = None) -> None:
        """Evicts expired transfers, emitting any captured partial-rank failures."""
        now = time.perf_counter_ns() if now_mono_ns is None else now_mono_ns
        expired_sends = [
            key
            for key, pending in self._pending_sends.items()
            if now - pending.start_mono_ns > self._ttl_ns
        ]
        expired: list[_PendingTransfer] = []
        for req_id, uuid in expired_sends:
            pending = self._pop_send(req_id, uuid)
            if pending is not None:
                expired.append(pending)
        for pending in _pop_expired(self._pending_recvs, now, self._ttl_ns):
            self._queued_sampled_recvs.discard(pending.req_id)
            expired.append(pending)
        for pending in expired:
            if any(s.status in _FAILED_STATUSES for _, s in pending.summaries.values()):
                _emit_pending(pending, end_mono_ns=now)
