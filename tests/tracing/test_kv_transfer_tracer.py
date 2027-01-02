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
"""Unit tests for ``kv_transfer.{send,receive}`` tracing."""

from __future__ import annotations

import pickle
import time
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode
from vllm.v1.outputs import KVConnectorOutput

from tests.tracing.otel_test_utils import (
    SAMPLED_HEADERS,
    UNSAMPLED_HEADERS,
    otel_exporter,  # noqa: F401
)
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    LoadMeta,
    SendMeta,
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
    RaidenSendOutcome,
    RaidenSendResults,
)
from vllm_torchtpu.tracing.kv_transfer_tracer import (
    SchedulerKVTransferTracer,
    TPUConnectorTransferSummary,
    TPUConnectorWorkerMetadata,
    TransferSummaryStatus,
    WorkerKVTransferTracer,
    poll_engine_stats,
)


def _req(
    req_id: str, headers: dict[str, str] | None = SAMPLED_HEADERS
) -> SimpleNamespace:
    return SimpleNamespace(request_id=req_id, trace_headers=headers)


def _detail(
    req_id: str,
    *,
    elapsed_ns: int | None = None,
    code: str | None = None,
    reason: str | None = None,
    phases: dict[str, tuple[int, int]] | None = None,
) -> SimpleNamespace:
    ns = SimpleNamespace(req_id=req_id, elapsed_ns=elapsed_ns, code=code, reason=reason)
    if phases is not None:
        ns.phases = phases
    return ns


def _load_meta(
    req_id: str,
    uuid: int = 1,
    blocks: list[int] | None = None,
    *,
    release_only: bool = False,
    fail_only: bool = False,
) -> LoadMeta:
    return LoadMeta(
        uuid=uuid,
        source_req_id=f"src-{req_id}",
        local_block_ids=[] if blocks is None else blocks,
        num_tokens=64,
        src_controller_address="10.0.0.1:9000",
        src_job_name="p",
        src_engine_id="p0",
        src_data_replica_idx=0,
        src_parallelism=1,
        release_only=release_only,
        fail_only=fail_only,
    )


def test_registration_gating_and_sampled_req_ids_once(
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    tracer = SchedulerKVTransferTracer()
    assert (
        tracer.register_load(_req("u", UNSAMPLED_HEADERS), uuid=1, local_block_ids=[0])
        is False
    )
    assert (
        tracer.register_load(
            _req("ts", {"tracestate": "k=v"}), uuid=1, local_block_ids=[0]
        )
        is False
    )
    assert tracer.register_load(_req("hit0"), uuid=1, local_block_ids=[]) is False
    assert tracer.register_load(_req("hitn"), uuid=1, local_block_ids=None) is False
    assert (
        tracer.register_load(
            _req("inl"), uuid=1, local_block_ids=[0], is_inline_load=True
        )
        is False
    )
    assert tracer.take_sampled_req_ids(is_producer=False) is None

    assert tracer.register_load(_req("ok"), uuid=10, local_block_ids=[1, 2])
    assert tracer.register_load(
        _req("fail0"),
        uuid=11,
        local_block_ids=[],
        fail_only=True,
        fail_reason="incomplete",
    )
    assert tracer.register_load(_req("aborted"), uuid=12, local_block_ids=[3])
    active = {
        "ok": _load_meta("ok", 10, [1, 2]),
        "fail0": _load_meta("fail0", 11, [], fail_only=True),
        "aborted": _load_meta("aborted", 12, [], release_only=True),
    }
    assert tracer.take_sampled_req_ids(is_producer=False, active_metas=active) == {
        "ok",
        "fail0",
    }
    assert tracer.take_sampled_req_ids(is_producer=False, active_metas={}) is None
    assert "aborted" not in tracer._pending_recvs


def test_poll_engine_stats_sampled_and_unsampled() -> None:
    calls: list[str] = []

    class _DetailedEngine:
        def poll_stats(self):
            calls.append("poll_stats")
            return ["s1"], ["r1"], []

        def poll_stats_with_details(self):
            calls.append("poll_stats_with_details")
            return SimpleNamespace(
                sent=[_detail("s1", elapsed_ns=500, phases={"d2h": (0, 200)})],
                received=[_detail("r1", elapsed_ns=700)],
                failed=[_detail("f1", code="UNAVAILABLE", reason="gone")],
            )

    engine = _DetailedEngine()
    assert poll_engine_stats(engine, include_details=False) == (["s1"], ["r1"], [], {})
    sent, received, failed, details = poll_engine_stats(engine, include_details=True)
    assert (sent, received, failed) == (["s1"], ["r1"], ["f1"])
    assert details["s1"].phases == {"d2h": (0, 200)}
    assert details["f1"].code == "UNAVAILABLE"
    assert calls == ["poll_stats", "poll_stats_with_details"]


def test_worker_metadata_aggregation_and_pickle_roundtrip() -> None:
    summary0 = TPUConnectorTransferSummary(
        "r1",
        1,
        True,
        0,
        TransferSummaryStatus.SENT,
        elapsed_ns=1_000_000,
        phases={"d2h": (0, 500_000)},
    )
    summary1 = TPUConnectorTransferSummary(
        "r1", 1, True, 1, TransferSummaryStatus.SENT, elapsed_ns=2_000_000
    )
    base = RaidenSendResults(
        outcomes={
            "r0": RaidenSendOutcome.UNCLAIMED_TIMEOUT,
            "r1": RaidenSendOutcome.SEND_FAILURE,
        }
    )
    meta0 = TPUConnectorWorkerMetadata(
        outcomes={"r1": RaidenSendOutcome.UNCLAIMED_TIMEOUT},
        summaries={summary0.key: summary0},
    )
    meta1 = TPUConnectorWorkerMetadata(
        summaries={summary1.key: summary1, summary0.key: summary0}
    )

    merged = base.aggregate(meta0)
    assert isinstance(merged, TPUConnectorWorkerMetadata)
    assert merged.outcomes == {
        "r0": RaidenSendOutcome.UNCLAIMED_TIMEOUT,
        "r1": RaidenSendOutcome.SEND_FAILURE,
    }
    merged = merged.aggregate(
        RaidenSendResults(outcomes={"r2": RaidenSendOutcome.SEND_FAILURE})
    )
    merged = merged.aggregate(meta1)
    assert set(merged.summaries) == {summary0.key, summary1.key}
    assert merged.outcomes["r2"] == RaidenSendOutcome.SEND_FAILURE

    out = KVConnectorOutput(finished_sending={"r1"}, kv_connector_worker_meta=merged)
    decoded = pickle.loads(pickle.dumps(out))
    assert isinstance(decoded.kv_connector_worker_meta, TPUConnectorWorkerMetadata)
    assert decoded.kv_connector_worker_meta.summaries == merged.summaries


def test_register_ahead_early_uuid_release_preserves_new_uuid(
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    sched = SchedulerKVTransferTracer()
    worker = WorkerKVTransferTracer()

    sched.register_send(_req("r1"), uuid=100, num_blocks=4)
    sched.register_send(_req("mismatched"), uuid=500, num_blocks=2)
    active1 = {
        "r1": SendMeta(uuid=100, local_block_ids=[0], expiration_time=999.0),
        "mismatched": SendMeta(uuid=999, local_block_ids=[0], expiration_time=999.0),
    }
    sampled1 = sched.take_sampled_req_ids(is_producer=True, active_metas=active1)
    assert sampled1 == {"r1"}
    worker.record_metadata(
        TPUConnectorMetadata(reqs_to_send=active1, sampled_req_ids=sampled1),
        is_producer=True,
    )

    # Even if uuid=100 already recorded a pending summary on the worker,
    # releasing uuid=100 must purge it without touching the new uuid=200.
    worker.record_send_outcome("r1", 100, "done", transfer_rank=0)
    assert worker._pending_summaries

    sched.register_send(_req("r1"), uuid=200, num_blocks=3)
    sched.discard_send("r1", 100)
    active2 = {"r1": SendMeta(uuid=200, local_block_ids=[0], expiration_time=999.0)}
    worker.record_metadata(
        TPUConnectorMetadata(
            reqs_to_send=active2,
            reqs_to_release={"r1": 100},
            sampled_req_ids=sched.take_sampled_req_ids(
                is_producer=True, active_metas=active2
            ),
        ),
        is_producer=True,
    )
    assert worker.drain_worker_meta(None) is None

    worker.record_send_outcome("r1", 100, "done", transfer_rank=0)
    assert worker.drain_worker_meta(None) is None

    worker.record_send_outcome("r1", 200, "done", transfer_rank=0)
    wmeta = worker.drain_worker_meta(None)
    assert wmeta is not None and worker.drain_worker_meta(None) is None
    sched.finalize_from_output(
        KVConnectorOutput(finished_sending={"r1"}, kv_connector_worker_meta=wmeta),
        active_send_uuids={"r1": 200},
    )
    spans = otel_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes["tpu_raiden.num_blocks"] == 3
    assert spans[0].status.status_code == StatusCode.UNSET


def test_stage3_phases_winner_selection_and_cancel_vs_expire(
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    sched = SchedulerKVTransferTracer()
    worker = WorkerKVTransferTracer()

    for req_id, uid in (("ok", 1), ("cc", 2), ("ex", 3)):
        sched.register_send(_req(req_id), uuid=uid, num_blocks=2)
    worker.record_metadata(
        TPUConnectorMetadata(
            reqs_to_send={
                req_id: SendMeta(uuid=uid, local_block_ids=[0], expiration_time=999.0)
                for req_id, uid in (("ok", 1), ("cc", 2), ("ex", 3))
            },
            sampled_req_ids=sched.take_sampled_req_ids(is_producer=True),
        ),
        is_producer=True,
    )
    worker.stash_send_details(
        {
            "ok": _detail(
                "ok",
                elapsed_ns=5_000_000,
                phases={
                    "staging": (0, 1_000_000),
                    "d2h": (1_000_000, 3_000_000),
                    "push": (2_000_000, 5_000_000),
                    "await_pull": (0, 999_000),
                },
            ),
            "cc": _detail("cc", elapsed_ns=500_000, phases={"staging": (0, 500_000)}),
        },
        {
            req_id: SimpleNamespace(uuid=uid)
            for req_id, uid in (("ok", 1), ("cc", 2), ("ex", 3))
        },
    )
    worker.note_send_consumer_cancelled("cc", 2)
    for req_id, uid, outcome in (
        ("ok", 1, "done"),
        ("cc", 2, "cancelled"),
        ("ex", 3, "cancelled"),
    ):
        worker.record_send_outcome(req_id, uid, outcome, transfer_rank=2)

    # Slower rank 2 merges in an earlier step; faster rank 0 merges later on
    # finalize so elapsed_ns (not step recency) must pick rank 2.
    sched.merge_worker_meta(worker.drain_worker_meta(None))
    fast0 = TPUConnectorTransferSummary(
        "ok",
        1,
        True,
        0,
        TransferSummaryStatus.SENT,
        elapsed_ns=1_000_000,
        phases={"d2h": (0, 100_000)},
    )
    sched.finalize_from_output(
        KVConnectorOutput(
            finished_sending={"ok", "cc", "ex"},
            kv_connector_worker_meta=TPUConnectorWorkerMetadata(
                summaries={fast0.key: fast0}
            ),
        )
    )
    by_req = {
        s.attributes["vllm.request.id"]: s for s in otel_exporter.get_finished_spans()
    }
    ok_attrs = dict(by_req["ok"].attributes or {})
    assert ok_attrs["tpu_raiden.transfer_rank"] == 2
    assert ok_attrs["tpu_raiden.elapsed_ms"] == pytest.approx(5.0)
    assert ok_attrs["tpu_raiden.phase.staging_ms"] == pytest.approx(1.0)
    assert ok_attrs["tpu_raiden.phase.d2h_ms"] == pytest.approx(2.0)
    assert ok_attrs["tpu_raiden.phase.push_ms"] == pytest.approx(3.0)
    assert "tpu_raiden.phase.await_pull_ms" not in ok_attrs
    assert "tpu_raiden.bytes" not in ok_attrs

    assert by_req["cc"].status.status_code == StatusCode.UNSET
    assert by_req["cc"].attributes["tpu_raiden.cancelled"] is True
    assert not any(k.startswith("tpu_raiden.phase.") for k in by_req["cc"].attributes)

    assert by_req["ex"].status.status_code == StatusCode.ERROR
    assert by_req["ex"].attributes["tpu_raiden.error.code"] == "DEADLINE_EXCEEDED"
    assert "tpu_raiden.failed_phase" not in by_req["ex"].attributes

    # Stage-3 receive phases (receive/h2d emitted, connect ignored) + scheduler peer.
    otel_exporter.clear()
    sched.register_load(_req("rv"), uuid=9, local_block_ids=[0], peer="10.0.0.9:9000")
    recv_summary = TPUConnectorTransferSummary(
        "rv",
        9,
        False,
        1,
        TransferSummaryStatus.RECEIVED,
        elapsed_ns=4_000_000,
        phases={
            "receive": (0, 2_500_000),
            "h2d": (2_000_000, 4_000_000),
            "connect": (0, 100),
        },
    )
    sched.finalize_from_output(
        KVConnectorOutput(
            finished_recving={"rv"},
            kv_connector_worker_meta=TPUConnectorWorkerMetadata(
                summaries={recv_summary.key: recv_summary}
            ),
        )
    )
    rv_attrs = dict(otel_exporter.get_finished_spans()[0].attributes or {})
    assert rv_attrs["tpu_raiden.peer"] == "10.0.0.9:9000"
    assert rv_attrs["tpu_raiden.phase.receive_ms"] == pytest.approx(2.5)
    assert rv_attrs["tpu_raiden.phase.h2d_ms"] == pytest.approx(2.0)
    assert "tpu_raiden.phase.connect_ms" not in rv_attrs


def test_first_failing_rank_fail_only_reason_and_ttl(
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    sched = SchedulerKVTransferTracer(ttl_s=1.0)
    worker = WorkerKVTransferTracer()

    # First failing rank wins; pending.fail_reason is preserved over worker reason.
    sched.register_load(
        _req("fo"),
        uuid=2,
        local_block_ids=[0],
        peer="10.0.0.2:9000",
        fail_only=True,
        fail_reason="incomplete destination pages",
    )
    worker.record_metadata(
        TPUConnectorMetadata(
            reqs_to_load={"fo": _load_meta("fo", 2, [0], fail_only=True)},
            sampled_req_ids=sched.take_sampled_req_ids(is_producer=False),
        ),
        is_producer=False,
    )
    worker.note_recv_failure_hint("fo", code="INVALID_ARGUMENT", reason=None)
    worker.record_recv_failure("fo", transfer_rank=1)
    sched.merge_worker_meta(worker.drain_worker_meta(None))
    later = TPUConnectorTransferSummary(
        "fo",
        2,
        False,
        0,
        TransferSummaryStatus.FAILED,
        code="INTERNAL",
        reason="late",
    )
    sched.finalize_from_output(
        KVConnectorOutput(
            finished_recving={"fo"},
            failed_recving={"fo"},
            kv_connector_worker_meta=TPUConnectorWorkerMetadata(
                summaries={later.key: later}
            ),
        )
    )
    span = otel_exporter.get_finished_spans()[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "incomplete destination pages"
    assert span.attributes["tpu_raiden.transfer_rank"] == 1
    assert span.attributes["tpu_raiden.error.code"] == "INVALID_ARGUMENT"

    # TTL eviction emits captured partial-rank failure only.
    otel_exporter.clear()
    sched.register_send(_req("hang-ok"), uuid=1, num_blocks=1)
    sched.register_send(_req("hang-fail"), uuid=2, num_blocks=1)
    partial = TPUConnectorTransferSummary(
        "hang-fail", 2, True, 0, TransferSummaryStatus.FAILED, reason="peer gone"
    )
    sched.merge_worker_meta(
        TPUConnectorWorkerMetadata(summaries={partial.key: partial})
    )
    sched.evict_expired(now_mono_ns=time.perf_counter_ns() + int(2.0 * 1e9))
    spans = otel_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes["vllm.request.id"] == "hang-fail"

    # Worker TTL eviction drops stale sampled receives.
    worker.record_metadata(
        TPUConnectorMetadata(
            reqs_to_load={"stale": _load_meta("stale", 4, [0])},
            sampled_req_ids={"stale"},
        ),
        is_producer=False,
    )
    worker.evict_expired(
        now_ns=time.perf_counter_ns()
        + int((dist_utils.get_raiden_registry_ttl_s() + 1.0) * 1e9)
    )
    assert worker.has_sampled() is False


def test_default_ttl_outlives_pull_timeout_and_unsampled_step_evicts(
    otel_exporter: InMemorySpanExporter,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_ns = 1_000_000_000_000
    monkeypatch.setattr(time, "perf_counter_ns", lambda: now_ns)
    monkeypatch.setattr(dist_utils, "get_p2p_wait_pull_timeout", lambda: 120)

    sched = SchedulerKVTransferTracer()
    worker = WorkerKVTransferTracer()
    sched.register_load(_req("timeout-req"), uuid=7, local_block_ids=[0])
    worker.record_metadata(
        TPUConnectorMetadata(
            reqs_to_load={"timeout-req": _load_meta("timeout-req", 7, [0])},
            sampled_req_ids=sched.take_sampled_req_ids(is_producer=False),
        ),
        is_producer=False,
    )

    # Just past the 120s pull timeout, an unsampled step must NOT evict yet.
    now_ns += int(120.5 * 1e9)
    worker.record_metadata(TPUConnectorMetadata(), is_producer=False)
    sched.evict_expired(now_mono_ns=now_ns)
    assert worker.is_recv_sampled("timeout-req") is True

    worker.note_recv_failure_hint(
        "timeout-req", code="DEADLINE_EXCEEDED", reason="receive timed out"
    )
    worker.record_recv_failure("timeout-req", transfer_rank=0)
    sched.finalize_from_output(
        KVConnectorOutput(
            finished_recving={"timeout-req"},
            failed_recving={"timeout-req"},
            kv_connector_worker_meta=worker.drain_worker_meta(None),
        )
    )
    spans = otel_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.ERROR
    assert spans[0].attributes["tpu_raiden.error.code"] == "DEADLINE_EXCEEDED"

    # Once past registry TTL (180s), an unsampled step evicts leaked worker state.
    worker.record_metadata(
        TPUConnectorMetadata(
            reqs_to_load={"leaked": _load_meta("leaked", 8, [0])},
            sampled_req_ids={"leaked"},
        ),
        is_producer=False,
    )
    assert worker.has_sampled() is True
    now_ns += int(181.0 * 1e9)
    worker.record_metadata(TPUConnectorMetadata(), is_producer=False)
    assert worker.has_sampled() is False


def test_failure_detail_not_overwritten_by_late_done_poll() -> None:
    worker = WorkerKVTransferTracer()
    worker.record_metadata(
        TPUConnectorMetadata(
            reqs_to_send={
                "s1": SendMeta(uuid=1, local_block_ids=[0], expiration_time=999.0)
            },
            sampled_req_ids={"s1"},
        ),
        is_producer=True,
    )
    reg = {"s1": SimpleNamespace(uuid=1)}
    worker.stash_send_details(
        {"s1": _detail("s1", elapsed_ns=3_000_000, code="UNAVAILABLE", reason="gone")},
        reg,
        failed_req_ids={"s1"},
    )
    worker.stash_send_details(
        {"s1": _detail("s1", elapsed_ns=4_000_000)},
        reg,
    )
    worker.record_send_outcome("s1", 1, "failed", transfer_rank=0)
    wmeta = worker.drain_worker_meta(None)
    assert isinstance(wmeta, TPUConnectorWorkerMetadata)
    send_summary = next(iter(wmeta.summaries.values()))
    assert (send_summary.status, send_summary.code, send_summary.reason) == (
        TransferSummaryStatus.FAILED,
        "UNAVAILABLE",
        "gone",
    )

    worker.record_metadata(
        TPUConnectorMetadata(
            reqs_to_load={"r1": _load_meta("r1", 2, [0])},
            sampled_req_ids={"r1"},
        ),
        is_producer=False,
    )
    worker.note_recv_detail(
        "r1",
        _detail("src-r1", elapsed_ns=2_000_000, code="ABORTED", reason="peer reset"),
        is_failed=True,
    )
    worker.note_recv_detail("r1", _detail("src-r1", elapsed_ns=2_500_000))
    worker.record_recv_failure("r1", transfer_rank=1)
    rmeta = worker.drain_worker_meta(None)
    assert isinstance(rmeta, TPUConnectorWorkerMetadata)
    recv_summary = next(iter(rmeta.summaries.values()))
    assert (recv_summary.status, recv_summary.code, recv_summary.reason) == (
        TransferSummaryStatus.FAILED,
        "ABORTED",
        "peer reset",
    )


def test_worker_unreported_abort_and_empty_send_rank_skip() -> None:
    worker = WorkerKVTransferTracer()
    worker.record_metadata(
        TPUConnectorMetadata(
            reqs_to_send={
                "empty": SendMeta(uuid=1, local_block_ids=[], expiration_time=999.0)
            },
            sampled_req_ids={"empty"},
        ),
        is_producer=True,
    )
    worker.mark_empty_send("empty", 1)
    worker.record_send_outcome("empty", 1, "done", transfer_rank=0)
    assert worker.drain_worker_meta(None) is None

    worker.record_metadata(
        TPUConnectorMetadata(
            reqs_to_load={"dst": _load_meta("dst", 5, [0])},
            sampled_req_ids={"dst"},
        ),
        is_producer=False,
    )
    worker.note_recv_failure_hint("dst", code="CANCELLED", reason="request aborted")
    worker.record_recv_failure("dst", transfer_rank=2)
    worker.cleanup_recv("dst")
    wmeta = worker.drain_worker_meta(None)
    assert isinstance(wmeta, TPUConnectorWorkerMetadata)
    summary = next(iter(wmeta.summaries.values()))
    assert (summary.status, summary.code, summary.transfer_rank) == (
        TransferSummaryStatus.FAILED,
        "CANCELLED",
        2,
    )
