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
"""Unit tests for KV offload recall wait tracker and fail-closed stripping."""

from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace

import pytest
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from vllm_torchtpu.telemetry import ipc
from vllm_torchtpu.telemetry.recall_wait import (
    RECALL_TELEMETRY_PARAM_KEY,
    RequestRecallWaitTracker,
    attach_recall_telemetry,
    outermost_tier,
    pop_recall_telemetry_from_output,
    recall_payload_to_span_attributes,
)
from vllm_torchtpu.telemetry.vllm_hooks import (
    AgenticTelemetryService,
    install_agentic_telemetry_patches,
    patch_output_processor,
    patch_recall_telemetry_strip,
)


def test_outermost_tier_follows_upstream_cache_hit_source_precedence():
    assert outermost_tier([]) is CacheHitSource.EXTERNAL_UNSPECIFIED
    assert outermost_tier([CacheHitSource.HOST]) is CacheHitSource.HOST
    assert (
        outermost_tier([CacheHitSource.HOST, CacheHitSource.P2P]) is CacheHitSource.P2P
    )
    assert (
        outermost_tier([CacheHitSource.DISK, CacheHitSource.HOST])
        is CacheHitSource.DISK
    )
    assert (
        outermost_tier([CacheHitSource.HOST, CacheHitSource.P2P, CacheHitSource.DISK])
        is CacheHitSource.DISK
    )
    # Upstream ranks EXTERNAL_UNSPECIFIED outermost so mixed unknown tiers
    # are never misattributed as a known tier.
    assert (
        outermost_tier([CacheHitSource.HOST, CacheHitSource.EXTERNAL_UNSPECIFIED])
        is CacheHitSource.EXTERNAL_UNSPECIFIED
    )


def test_recall_tracker_measures_load_and_blocked_windows_including_deferred():
    tracker = RequestRecallWaitTracker()

    # Request r1: deferred load (15ms defer + 5ms submit delay + 45ms load + 15ms echo).
    tracker.on_recall_matched("r1", now=100.000)
    tracker.on_recall_admitted("r1", now=100.015)
    tracker.record_hit_sources(
        "r1",
        {CacheHitSource.HOST: 512, CacheHitSource.DISK: 256},
    )
    tracker.on_load_submitted(
        job_id=10,
        req_id="r1",
        key_sources={"k0": ((CacheHitSource.HOST, 2), (CacheHitSource.DISK, 2))},
        now=100.020,
    )
    load_s = tracker.on_load_finished(job_id=10, req_id="r1", success=True, now=100.065)
    assert load_s == pytest.approx(0.045, rel=1e-6)
    assert tracker.has_awaiting_reschedule() is True

    # Next step schedules r1 -> closes blocked window (80 ms total).
    tracker.on_requests_scheduled({"r1": 128, "other": 64}, now=100.080)
    assert tracker.has_awaiting_reschedule() is False

    # Request r2: failed load terminating on error without rescheduling.
    # Even when hit sources were recorded at admission, a failed load must NOT
    # report attempted tokens as recalled in dram_tokens/p2p_tokens/ssd_tokens.
    tracker.record_hit_sources("r2", {CacheHitSource.P2P: 256, CacheHitSource.HOST: 64})
    tracker.on_load_submitted(
        job_id=11,
        req_id="r2",
        key_sources={"k1": ((CacheHitSource.P2P, 4),)},
        now=200.000,
    )
    load_r2 = tracker.on_load_finished(
        job_id=11, req_id="r2", success=False, now=200.120
    )
    assert load_r2 == pytest.approx(0.120, rel=1e-6)
    # Pop closes blocked window for failed load at finish time.
    p2 = tracker.pop_request_telemetry("r2", include_payload=True, now=200.150)
    assert p2 == {
        "recall_load_ms": 120.0,
        "recall_blocked_ms": 150.0,
        "recall_tier": "p2p",
        "recall_outcome": "failed",
    }

    # Drain load and blocked histograms (in seconds).
    assert tracker.drain_load_samples() == [
        ["disk", "ok", 0.045],
        ["p2p", "failed", 0.12],
    ]
    assert tracker.drain_blocked_samples() == [
        ["disk", "ok", 0.08],
        ["p2p", "failed", 0.15],
    ]
    assert tracker.drain_load_samples() == []
    assert tracker.drain_blocked_samples() == []

    # Per-request OTel payload for r1.
    p1 = tracker.pop_request_telemetry("r1", include_payload=True)
    assert p1 == {
        "recall_load_ms": 45.0,
        "recall_blocked_ms": 80.0,
        "recall_tier": "disk",
        "recall_outcome": "ok",
        "dram_tokens": 512,
        "ssd_tokens": 256,
    }
    assert tracker.pop_request_telemetry("r1", include_payload=True) is None


def test_abort_during_inflight_load_leaves_no_orphans_or_evictions():
    """Late load completion after abort must not leak orphans or evict live records."""
    tracker = RequestRecallWaitTracker(max_requests=16_384)

    # Single abort during in-flight load.
    tracker.record_hit_sources("rA", {CacheHitSource.HOST: 1024})
    tracker.on_load_submitted(job_id=1, req_id="rA", now=0.0)
    assert tracker.pop_request_telemetry("rA", include_payload=True) is None
    tracker.on_load_finished(job_id=1, req_id="rA", success=True, now=0.050)
    assert len(tracker._completed) == 0
    assert tracker.has_awaiting_reschedule() is False

    # 16,384 aborted loads must never evict a live long-running request.
    tracker.record_hit_sources("long", {CacheHitSource.HOST: 4096})
    tracker.on_load_submitted(job_id=100, req_id="long", now=0.0)
    tracker.on_load_finished(job_id=100, req_id="long", success=True, now=0.010)
    tracker.on_requests_scheduled({"long": 64}, now=0.015)

    for i in range(1, 16_385):
        rid = f"ab{i}"
        tracker.on_load_submitted(job_id=1000 + i, req_id=rid, now=1.0)
        assert tracker.pop_request_telemetry(rid, include_payload=True) is None
        tracker.on_load_finished(job_id=1000 + i, req_id=rid, success=True, now=1.010)

    assert len(tracker._completed) == 1
    long_payload = tracker.pop_request_telemetry("long", include_payload=True)
    assert long_payload == {
        "recall_load_ms": 10.0,
        "recall_blocked_ms": 15.0,
        "recall_tier": "host",
        "recall_outcome": "ok",
        "dram_tokens": 4096,
    }
    assert len(tracker._completed) == 0


def test_preempted_reload_uses_job_key_sources_instead_of_stale_tier():
    """A preempted reload from HOST after an earlier DISK load records HOST on
    its per-load histogram sample, while the request span reports outermost DISK."""
    tracker = RequestRecallWaitTracker()

    # Load 1: DISK (200 ms load, 210 ms blocked).
    tracker.record_hit_sources("rB", {CacheHitSource.DISK: 2048})
    tracker.on_load_submitted(
        job_id=1,
        req_id="rB",
        key_sources={"k_disk": ((CacheHitSource.DISK, 4),)},
        now=0.0,
    )
    tracker.on_load_finished(job_id=1, req_id="rB", success=True, now=0.200)
    tracker.on_requests_scheduled({"rB": 64}, now=0.210)

    # Preempted reload: upstream skips get_external_cache_hit_sources(), so
    # _hit_sources still holds DISK, but key_sources says HOST.
    tracker.on_load_submitted(
        job_id=2,
        req_id="rB",
        key_sources={"k_host": ((CacheHitSource.HOST, 4),)},
        now=1.000,
    )
    tracker.on_load_finished(job_id=2, req_id="rB", success=True, now=1.002)
    tracker.on_requests_scheduled({"rB": 64}, now=1.008)

    assert tracker.drain_load_samples() == [
        ["disk", "ok", 0.2],
        ["host", "ok", 0.002],
    ]
    assert tracker.drain_blocked_samples() == [
        ["disk", "ok", 0.21],
        ["host", "ok", 0.008],
    ]
    assert tracker.pop_request_telemetry("rB", include_payload=True) == {
        "recall_load_ms": 202.0,
        "recall_blocked_ms": 218.0,
        "recall_tier": "disk",
        "recall_outcome": "ok",
        "ssd_tokens": 2048,
    }


@pytest.mark.parametrize("async_worker", [False, True])
def test_output_processor_strips_private_recall_before_http_and_enriches_spans(
    monkeypatch, tmp_path, async_worker
):
    """Recall telemetry must enrich spans (sync and async) without leaking to HTTP."""
    monkeypatch.setattr(ipc, "shm_dir", lambda: str(tmp_path))
    ipc.reset_server_token_for_tests("recall-strip-tok")
    svc = AgenticTelemetryService(
        block_size=4, replica_id="rep-recall", async_worker=async_worker
    )

    seen_http_kv_params: list[object] = []
    emitted_spans: list[dict[str, object]] = []

    def _fake_instrument(
        span_name, start_time, end_time=None, attributes=None, context=None, kind=None
    ):
        emitted_spans.append(dict(attributes or {}))

    class _FakeOutputProcessor:
        def __init__(self):
            self.request_states = {}
            self.tracing_enabled = True

        def process_outputs(self, engine_core_outputs):
            for out in engine_core_outputs:
                seen_http_kv_params.append(
                    dict(out.kv_transfer_params)
                    if isinstance(out.kv_transfer_params, dict)
                    else out.kv_transfer_params
                )
                st = self.request_states.get(out.request_id)
                if st is None:
                    continue
                st.is_prefilling = False
                if out.finish_reason is not None:
                    self.request_states.pop(out.request_id, None)
                    self.do_tracing(out, st, None)
            return SimpleNamespace(request_outputs=[], reqs_to_abort=[])

        def do_tracing(self, engine_core_output, req_state, iteration_stats):
            op_mod.instrument_manual(
                span_name="llm_request", start_time=1, attributes={}
            )

    op_mod = SimpleNamespace(
        OutputProcessor=_FakeOutputProcessor,
        instrument_manual=_fake_instrument,
    )
    # Installing strip-only first and upgrading to full patch must preserve
    # span enrichment cleanly without double-stripping.
    patch_recall_telemetry_strip(output_processor_cls=_FakeOutputProcessor)
    patch_output_processor(
        output_processor_cls=_FakeOutputProcessor,
        output_processor_mod=op_mod,
        service=svc,
    )

    try:
        op = _FakeOutputProcessor()

        # Case 1: standalone offload (only private telemetry in kv_transfer_params).
        h1 = {"x-agent-session-id": "s-recall", "x-agent-turn-id": "1"}
        op.request_states["r1"] = SimpleNamespace(
            request_id="r1",
            external_req_id="ext-r1",
            prompt_token_ids=list(range(16)),
            num_cached_tokens=8,
            trace_headers=h1,
            detokenizer=SimpleNamespace(output_token_ids=[99]),
            is_prefilling=True,
            streaming_input=False,
            lora_name=None,
            stats=None,
        )
        out1 = SimpleNamespace(
            request_id="r1",
            num_cached_tokens=8,
            num_external_computed_tokens=8,
            new_token_ids=[99],
            finish_reason="stop",
            trace_headers=h1,
            kv_transfer_params=attach_recall_telemetry(
                None,
                {
                    "recall_load_ms": 18.5,
                    "recall_blocked_ms": 24.0,
                    "recall_tier": "host",
                    "recall_outcome": "ok",
                    "dram_tokens": 8,
                },
            ),
            error=None,
        )
        op.process_outputs([out1])

        # Case 2: P/D disagg + offload combined (real P/D params must survive intact).
        h2 = {"x-agent-session-id": "s-recall", "x-agent-turn-id": "2"}
        op.request_states["r2"] = SimpleNamespace(
            request_id="r2",
            external_req_id="ext-r2",
            prompt_token_ids=list(range(16)),
            num_cached_tokens=12,
            trace_headers=h2,
            detokenizer=SimpleNamespace(output_token_ids=[100]),
            is_prefilling=True,
            streaming_input=False,
            lora_name=None,
            stats=None,
        )
        out2 = SimpleNamespace(
            request_id="r2",
            num_cached_tokens=12,
            num_external_computed_tokens=12,
            new_token_ids=[100],
            finish_reason="stop",
            trace_headers=h2,
            kv_transfer_params=attach_recall_telemetry(
                {"do_remote_decode": True, "remote_host": "10.0.0.5"},
                {
                    "recall_load_ms": 92.25,
                    "recall_blocked_ms": 105.5,
                    "recall_tier": "disk",
                    "recall_outcome": "ok",
                    "dram_tokens": 4,
                    "ssd_tokens": 8,
                },
            ),
            error=None,
        )
        # Case 3: errored output must also have private key stripped.
        out3 = SimpleNamespace(
            request_id="r3",
            num_cached_tokens=0,
            num_external_computed_tokens=0,
            new_token_ids=[],
            finish_reason="error",
            trace_headers=None,
            kv_transfer_params=attach_recall_telemetry(
                None,
                {
                    "recall_load_ms": 5.0,
                    "recall_tier": "host",
                    "recall_outcome": "failed",
                },
            ),
            error="kv load failed",
        )
        op.process_outputs([out2, out3])
        if async_worker:
            assert svc.flush_async(timeout=5.0) is True

        # HTTP outputs must NEVER see private recall key; P/D params survive.
        assert seen_http_kv_params[0] is None
        assert seen_http_kv_params[1] == {
            "do_remote_decode": True,
            "remote_host": "10.0.0.5",
        }
        assert seen_http_kv_params[2] is None
        assert RECALL_TELEMETRY_PARAM_KEY not in (seen_http_kv_params[1] or {})

        # OTel spans must carry full per-request recall load/blocked and tier tokens.
        assert emitted_spans[0]["vllm.kv_cache.recall_load_ms"] == 18.5
        assert emitted_spans[0]["vllm.kv_cache.recall_blocked_ms"] == 24.0
        assert emitted_spans[0]["vllm.kv_cache.recall_tier"] == "host"
        assert emitted_spans[0]["vllm.kv_cache.recall_outcome"] == "ok"
        assert emitted_spans[0]["vllm.kv_cache.dram_tokens"] == 8
        assert emitted_spans[0]["vllm.kv_cache.external_computed_tokens"] == 8

        assert emitted_spans[1]["vllm.kv_cache.recall_load_ms"] == 92.25
        assert emitted_spans[1]["vllm.kv_cache.recall_blocked_ms"] == 105.5
        assert emitted_spans[1]["vllm.kv_cache.recall_tier"] == "disk"
        assert emitted_spans[1]["vllm.kv_cache.dram_tokens"] == 4
        assert emitted_spans[1]["vllm.kv_cache.ssd_tokens"] == 8

        # Case 4: Embedded fallback payload on engine_core_output when
        # _agentic_recall_telemetry is absent on req_state (exercises
        # _snapshot_finish_inputs fallback path in async mode).
        req_fb = SimpleNamespace(
            request_id="r-fb",
            external_req_id="ext-r-fb",
            prompt_token_ids=list(range(16)),
            num_cached_tokens=8,
            trace_headers={"x-agent-session-id": "s-fb", "x-agent-turn-id": "1"},
            detokenizer=SimpleNamespace(output_token_ids=[101]),
            is_prefilling=False,
            streaming_input=False,
            lora_name=None,
            stats=None,
        )
        out_fb = SimpleNamespace(
            request_id="r-fb",
            num_cached_tokens=8,
            num_external_computed_tokens=8,
            new_token_ids=[101],
            finish_reason="stop",
            trace_headers=req_fb.trace_headers,
            kv_transfer_params=attach_recall_telemetry(
                None,
                {
                    "recall_load_ms": 11.25,
                    "recall_blocked_ms": 19.5,
                    "recall_tier": "p2p",
                    "recall_outcome": "ok",
                    "p2p_tokens": 8,
                },
            ),
            error=None,
        )
        op.do_tracing(out_fb, req_fb, None)
        if async_worker:
            assert svc.flush_async(timeout=5.0) is True
        assert emitted_spans[2]["vllm.kv_cache.recall_load_ms"] == 11.25
        assert emitted_spans[2]["vllm.kv_cache.recall_blocked_ms"] == 19.5
        assert emitted_spans[2]["vllm.kv_cache.recall_tier"] == "p2p"
        assert emitted_spans[2]["vllm.kv_cache.p2p_tokens"] == 8
    finally:
        svc.shutdown_async()
        ipc.reset_server_token_for_tests(None)


def test_install_agentic_telemetry_patches_flag_off_strips_private_recall_key(
    monkeypatch,
):
    """Flag-off install_agentic_telemetry_patches() installs only the strip hook."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "0")
    ipc.reset_server_token_for_tests(None)
    seen_kv_params: list[object] = []

    class _StubFlagOffProcessor:
        def process_outputs(self, engine_core_outputs):
            for out in engine_core_outputs:
                seen_kv_params.append(out.kv_transfer_params)
            return SimpleNamespace(request_outputs=[], reqs_to_abort=[])

    fake_op_mod = ModuleType("vllm.v1.engine.output_processor")
    fake_op_mod.OutputProcessor = _StubFlagOffProcessor  # type: ignore[attr-defined]
    for pkg in ("vllm", "vllm.v1", "vllm.v1.engine"):
        if pkg not in sys.modules:
            m = ModuleType(pkg)
            m.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, pkg, m)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.output_processor", fake_op_mod)
    monkeypatch.setattr(
        sys.modules["vllm.v1.engine"], "output_processor", fake_op_mod, raising=False
    )

    install_agentic_telemetry_patches()

    assert _StubFlagOffProcessor.__dict__.get("_tpu_agentic_recall_strip_patch") is True
    assert not _StubFlagOffProcessor.__dict__.get("_tpu_agentic_output_patch", False)
    assert ipc.SERVER_TOKEN_ENV not in os.environ

    proc = _StubFlagOffProcessor()
    proc.process_outputs(
        [
            SimpleNamespace(
                request_id="r1",
                kv_transfer_params=attach_recall_telemetry(
                    None, {"recall_load_ms": 5.0}
                ),
            ),
            SimpleNamespace(
                request_id="r2",
                kv_transfer_params=attach_recall_telemetry(
                    {"do_remote_decode": True}, {"recall_load_ms": 9.0}
                ),
            ),
        ]
    )
    assert seen_kv_params == [None, {"do_remote_decode": True}]


def test_fail_closed_strip_works_when_flag_off_or_telemetry_hook_raises(monkeypatch):
    """Private recall key must never leak if flag is off or telemetry raises."""
    # 1) Strip-only patch (flag=0 on API server while engine has flag=1).
    seen_flag_off: list[object] = []

    class _FlagOffOutputProcessor:
        def process_outputs(self, engine_core_outputs):
            for out in engine_core_outputs:
                seen_flag_off.append(out.kv_transfer_params)
            return SimpleNamespace(request_outputs=[], reqs_to_abort=[])

    patch_recall_telemetry_strip(output_processor_cls=_FlagOffOutputProcessor)
    op_off = _FlagOffOutputProcessor()
    out_only_recall = SimpleNamespace(
        request_id="r-off-1",
        kv_transfer_params=attach_recall_telemetry(None, {"recall_load_ms": 10.0}),
    )
    out_pd_and_recall = SimpleNamespace(
        request_id="r-off-2",
        kv_transfer_params=attach_recall_telemetry(
            {"remote_host": "10.0.0.1"}, {"recall_load_ms": 10.0}
        ),
    )
    op_off.process_outputs([out_only_recall, out_pd_and_recall])
    assert seen_flag_off == [None, {"remote_host": "10.0.0.1"}]

    # 2) Full patch where get_telemetry_service() raises immediately.
    seen_on_error: list[object] = []

    class _ErroringOutputProcessor:
        def __init__(self):
            self.request_states = {}
            self.tracing_enabled = False

        def process_outputs(self, engine_core_outputs):
            for out in engine_core_outputs:
                seen_on_error.append(out.kv_transfer_params)
            return SimpleNamespace(request_outputs=[], reqs_to_abort=[])

        def do_tracing(self, engine_core_output, req_state, iteration_stats):
            pass

    op_mod = SimpleNamespace(
        OutputProcessor=_ErroringOutputProcessor,
        instrument_manual=lambda *a, **kw: None,
    )
    patch_output_processor(
        output_processor_cls=_ErroringOutputProcessor,
        output_processor_mod=op_mod,
        service=None,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.telemetry.vllm_hooks.get_telemetry_service",
        lambda: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    op_err = _ErroringOutputProcessor()
    out_err = SimpleNamespace(
        request_id="r-err",
        kv_transfer_params=attach_recall_telemetry(
            {"do_remote_decode": True}, {"recall_load_ms": 7.5}
        ),
    )
    op_err.process_outputs([out_err])
    assert seen_on_error == [{"do_remote_decode": True}]


def test_pop_recall_telemetry_and_payload_conversion_edge_cases():
    out_none = SimpleNamespace(kv_transfer_params=None)
    assert pop_recall_telemetry_from_output(out_none) is None
    assert recall_payload_to_span_attributes(None) == {}

    attrs = recall_payload_to_span_attributes(
        {
            "recall_load_ms": 0.0,
            "recall_blocked_ms": 12.5,
            "recall_tier": "p2p",
            "recall_outcome": "ok",
            "p2p_tokens": 256,
        }
    )
    assert attrs == {
        "vllm.kv_cache.recall_load_ms": 0.0,
        "vllm.kv_cache.recall_blocked_ms": 12.5,
        "vllm.kv_cache.recall_tier": "p2p",
        "vllm.kv_cache.recall_outcome": "ok",
        "vllm.kv_cache.p2p_tokens": 256,
    }
