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
"""Unit tests for ``kv_offload.load`` tracing in TPURaidenOffloadingScheduler."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.v1.kv_offload.base import GPULoadStoreSpec
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from tests.offload.test_raiden_store_offload import (
    _make_hashed_request,
    _make_real_scheduler,
)
from tests.tracing.otel_test_utils import (
    PARENT_SPAN_ID,
    SAMPLED_HEADERS,
    TRACE_ID,
    UNSAMPLED_HEADERS,
    otel_exporter,  # noqa: F401
)
from vllm_torchtpu.offload.raiden_connector import (
    _TRACE_TTL_NS,
    TPURaidenOffloadingConnector,
    TPURaidenOffloadingScheduler,
    derive_vllm_role,
)
from vllm_torchtpu.offload.raiden_store import (
    AdmissionOp,
    FinishedJob,
    RaidenLoadStoreSpec,
    RaidenOffloadingManager,
)

_EMPTY_META = OffloadingConnectorMetadata(load_jobs={}, store_jobs={})


class _FakeManager(RaidenOffloadingManager):
    def __init__(self) -> None:
        self._finished: list[FinishedJob] = []

    def submit_load_job(
        self,
        job_id: int,
        keys: list[Any],
        device_block_ids: list[int],
        req_id: str,
        pinned: bool = True,
    ) -> None:
        if not pinned:
            self._finished.append(
                FinishedJob(
                    job_id=job_id,
                    op=AdmissionOp.LOAD,
                    success=False,
                    req_id=req_id,
                    failed_device_block_ids=list(device_block_ids),
                )
            )

    def is_job_launched(self, job_id: int) -> bool:
        return False

    def drain_jobs(self, job_ids: set[int]) -> list[FinishedJob]:
        return []

    def poll_finished_jobs(self) -> list[FinishedJob]:
        out, self._finished = self._finished, []
        return out


def _make_scheduler() -> tuple[TPURaidenOffloadingScheduler, _FakeManager]:
    manager = _FakeManager()

    def _fake_super_init(self, spec, vllm_config, kv_cache_config):
        self.config = SimpleNamespace(sync_load_budget_bytes=0, num_workers=1)
        self.manager = manager

    with patch.object(OffloadingConnectorScheduler, "__init__", _fake_super_init):
        sched = TPURaidenOffloadingScheduler(
            spec=SimpleNamespace(prefix_lookup_log=False, staging_blocks=0),  # type: ignore[arg-type]
            vllm_config=None,  # type: ignore[arg-type]
            kv_cache_config=None,  # type: ignore[arg-type]
        )
    return sched, manager


def _make_req(
    req_id: str = "r1",
    *,
    trace_headers: dict[str, str] | None = SAMPLED_HEADERS,
    kv_transfer_params: dict[str, Any] | None = None,
) -> Any:
    return SimpleNamespace(
        request_id=req_id,
        trace_headers=trace_headers,
        kv_transfer_params=kv_transfer_params,
    )


def _step(
    sched: TPURaidenOffloadingScheduler, meta: OffloadingConnectorMetadata = _EMPTY_META
) -> None:
    with patch.object(
        OffloadingConnectorScheduler, "build_connector_meta", return_value=meta
    ):
        sched.build_connector_meta(None)  # type: ignore[arg-type]


def _load_meta(
    job_id: int,
    req_id: str,
    keys: list[Any],
    blocks: list[int],
    *,
    pinned: bool = True,
    key_sources: dict[Any, Any] | None = None,
) -> OffloadingConnectorMetadata:
    job = TransferJob(
        req_id=req_id,
        src_spec=RaidenLoadStoreSpec(keys, pinned=pinned, key_sources=key_sources),
        dst_spec=GPULoadStoreSpec(
            np.array(blocks, dtype=np.int64),
            group_sizes=[len(blocks)],
            block_indices=[0],
        ),
    )
    return OffloadingConnectorMetadata(load_jobs={job_id: job}, store_jobs={})


@pytest.mark.parametrize(
    ("kv_params", "expected_role"),
    [
        (None, "unified"),
        ({}, "unified"),
        ({"_p_side_truncated": True}, "unified"),
        ({"do_remote_decode": False}, "unified"),
        ({"do_remote_decode": False, "_p_side_truncated": True}, "unified"),
        ({"do_remote_decode": True, "_p_side_truncated": True}, "prefill"),
        ({"do_remote_prefill": True, "req_id": "p1"}, "decode"),
        ({"req_id": "p1", "uuid": 7}, "decode"),
        ({"do_remote_prefill": False, "req_id": "p1"}, "unified"),
    ],
)
def test_derive_vllm_role(kv_params: dict[str, Any] | None, expected_role: str) -> None:
    original = dict(kv_params) if kv_params is not None else None
    assert derive_vllm_role(kv_params) == expected_role
    assert kv_params == original


@pytest.mark.parametrize(
    ("kv_params", "expected_role", "keys", "blocks", "key_sources", "expected_tier"),
    [
        (
            {"_p_side_truncated": True},
            "unified",
            ["k1"],
            [10],
            {"k1": ((CacheHitSource.HOST, 1),)},
            "host",
        ),
        (
            {"do_remote_prefill": True, "req_id": "p1"},
            "decode",
            ["k1"],
            [10],
            {"k1": ((CacheHitSource.P2P, 1),)},
            "peer",
        ),
        (
            None,
            "unified",
            ["k1"],
            [10],
            {"k1": ((CacheHitSource.DISK, 2),)},
            "storage",
        ),
        (
            {"do_remote_prefill": True, "req_id": "p1"},
            "decode",
            ["k1", "k2"],
            [10, 11],
            {
                "k1": ((CacheHitSource.HOST, 1),),
                "k2": ((CacheHitSource.DISK, 1),),
            },
            "mixed",
        ),
        (
            None,
            "unified",
            ["k1"],
            [10],
            {},
            None,
        ),
        (
            None,
            "unified",
            ["k1"],
            [10],
            {"k1": ((CacheHitSource.HOST, 0),)},
            None,
        ),
    ],
)
def test_offload_load_role_pinned_tiers_and_timestamps(
    otel_exporter: InMemorySpanExporter,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    kv_params: dict[str, Any] | None,
    expected_role: str,
    keys: list[str],
    blocks: list[int],
    key_sources: dict[str, Any],
    expected_tier: str | None,
) -> None:
    wall_ns = [1_700_000_000_000_000_000]
    mono_ns = [5_000_000_000]
    monkeypatch.setattr(
        "vllm_torchtpu.offload.raiden_connector.time.time_ns", lambda: wall_ns[0]
    )
    monkeypatch.setattr(
        "vllm_torchtpu.offload.raiden_connector.time.perf_counter_ns",
        lambda: mono_ns[0],
    )

    sched, manager = _make_scheduler()
    with patch.object(OffloadingConnectorScheduler, "on_new_request"):
        sched.on_new_request(_make_req("r1", kv_transfer_params=kv_params))

    _step(sched, _load_meta(1, "r1", keys, blocks, key_sources=key_sources))
    assert otel_exporter.get_finished_spans() == ()
    mono_ns[0] += 4_250_000  # 4.25 ms elapsed
    manager._finished.append(
        FinishedJob(job_id=1, op=AdmissionOp.LOAD, success=True, req_id="r1")
    )
    _step(sched)

    span = otel_exporter.get_finished_spans()[0]
    assert span.name == "kv_offload.load"
    assert span.instrumentation_scope.name == "vllm_torchtpu.tracing.offload"
    assert span.status.status_code == StatusCode.UNSET
    assert format(span.context.trace_id, "032x") == TRACE_ID
    assert format(span.parent.span_id, "016x") == PARENT_SPAN_ID
    assert span.start_time == 1_700_000_000_000_000_000
    assert span.end_time == 1_700_000_000_004_250_000
    expected_attrs: dict[str, Any] = {
        "vllm.request.id": "r1",
        "vllm.role": expected_role,
        "tpu_raiden.num_blocks": len(blocks),
    }
    if expected_tier is not None:
        expected_attrs["tpu_raiden.offload.tier"] = expected_tier
    assert dict(span.attributes or {}) == expected_attrs


def test_offload_unpinned_sync_failure_omits_tier(
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    sched, _ = _make_scheduler()
    with patch.object(OffloadingConnectorScheduler, "on_new_request"):
        sched.on_new_request(_make_req("r-evict"))
    _step(sched, _load_meta(3, "r-evict", ["k1"], [7], pinned=False))

    spans = otel_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.ERROR
    assert dict(spans[0].attributes or {}) == {
        "vllm.request.id": "r-evict",
        "vllm.role": "unified",
        "tpu_raiden.num_blocks": 1,
    }


def test_offload_real_connector_request_finished_clears_req_traces(
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    """Exercises unpatched TPURaidenOffloadingConnector.request_finished path."""
    manager = MagicMock(spec=RaidenOffloadingManager)
    sched = _make_real_scheduler(manager)
    connector = object.__new__(TPURaidenOffloadingConnector)
    connector.connector_scheduler = sched

    req = _make_hashed_request("r-real-fin", prompt_tokens=32)
    req.trace_headers = SAMPLED_HEADERS
    sched.on_new_request(req)
    assert "r-real-fin" in sched._req_traces

    delay_free, params = connector.request_finished(req, [0, 1])
    assert delay_free is False
    assert params is None
    assert "r-real-fin" not in sched._req_traces


def test_offload_mid_load_abort_emits_after_request_finished(
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    sched, manager = _make_scheduler()
    req = _make_req("r-abort", kv_transfer_params={"do_remote_decode": True})
    with patch.object(OffloadingConnectorScheduler, "on_new_request"):
        sched.on_new_request(req)
    _step(
        sched,
        _load_meta(
            4, "r-abort", ["k1"], [9], key_sources={"k1": ((CacheHitSource.HOST, 1),)}
        ),
    )

    with patch.object(
        OffloadingConnectorScheduler, "request_finished", return_value=(False, None)
    ):
        assert sched.request_finished(req) == (False, None)
    assert "r-abort" not in sched._req_traces
    assert 4 in sched._in_flight_load_traces

    manager._finished.append(
        FinishedJob(job_id=4, op=AdmissionOp.LOAD, success=False, req_id="r-abort")
    )
    _step(sched)

    span = otel_exporter.get_finished_spans()[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["vllm.role"] == "prefill"
    assert span.attributes["tpu_raiden.offload.tier"] == "host"
    assert 4 not in sched._in_flight_load_traces


def test_offload_long_lived_request_keeps_trace_and_inflight_job_ttl_evicts(
    otel_exporter: InMemorySpanExporter,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sched, manager = _make_scheduler()
    with patch.object(OffloadingConnectorScheduler, "on_new_request"):
        sched.on_new_request(_make_req("r-u", trace_headers=UNSAMPLED_HEADERS))
        sched.on_new_request(_make_req("r-ts", trace_headers={"tracestate": "a=b"}))
    assert sched._req_traces == {}

    now_ns = [1_000_000_000]
    monkeypatch.setattr(
        "vllm_torchtpu.offload.raiden_connector.time.perf_counter_ns", lambda: now_ns[0]
    )
    with patch.object(OffloadingConnectorScheduler, "on_new_request"):
        sched.on_new_request(_make_req("r-long"))

    # A load triggered > _TRACE_TTL_NS after arrival (e.g. preemption reload)
    # must still emit its kv_offload.load span.
    now_ns[0] += _TRACE_TTL_NS + 5_000_000_000
    _step(
        sched,
        _load_meta(
            10, "r-long", ["k1"], [3], key_sources={"k1": ((CacheHitSource.HOST, 1),)}
        ),
    )
    now_ns[0] += 1_000_000
    manager._finished.append(
        FinishedJob(job_id=10, op=AdmissionOp.LOAD, success=True, req_id="r-long")
    )
    _step(sched)
    assert len(otel_exporter.get_finished_spans()) == 1
    assert otel_exporter.get_finished_spans()[0].attributes["vllm.request.id"] == (
        "r-long"
    )
    otel_exporter.clear()

    # An abandoned in-flight load job is evicted past _TRACE_TTL_NS on _step().
    _step(
        sched,
        _load_meta(
            11, "r-long", ["k1"], [4], key_sources={"k1": ((CacheHitSource.HOST, 1),)}
        ),
    )
    assert 11 in sched._in_flight_load_traces
    now_ns[0] += _TRACE_TTL_NS + 1
    _step(sched)
    assert 11 not in sched._in_flight_load_traces

    # Late FinishedJob after TTL eviction must not emit a span.
    manager._finished.append(
        FinishedJob(job_id=11, op=AdmissionOp.LOAD, success=True, req_id="r-long")
    )
    _step(sched)
    assert otel_exporter.get_finished_spans() == ()
