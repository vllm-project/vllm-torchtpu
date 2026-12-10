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
"""Unit tests for KV offload recall wait tracker and vllm.kv packing."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from vllm_torchtpu.telemetry import vllm_hooks
from vllm_torchtpu.telemetry.recall_wait import (
    RECALL_OPT_IN_ARG_KEY,
    RECALL_TELEMETRY_PARAM_KEY,
    RECALL_WAIT_BUCKETS_SECONDS,
    RequestRecallWaitTracker,
    attach_recall_telemetry,
    outermost_tier,
    pop_recall_telemetry_from_output,
    recall_payload_to_kv_entries,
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
    # Pop closes blocked window for failed load at finish time so the
    # Prometheus blocked histogram records the failed cycle (note: upstream
    # Scheduler.finish_requests() discards kv_transfer_params on fail/abort).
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


def test_recall_tracker_admit_without_lookup_timestamp_starts_at_admission():
    """Admitting without a prior lookup timestamp starts the blocked window at admit."""
    tracker = RequestRecallWaitTracker()

    tracker.on_recall_admitted("r-no-match", now=50.010)
    tracker.record_hit_sources("r-no-match", {CacheHitSource.HOST: 256})
    tracker.on_load_submitted(
        job_id=21,
        req_id="r-no-match",
        key_sources={"k": ((CacheHitSource.HOST, 2),)},
        now=50.030,
    )
    load_s = tracker.on_load_finished(
        job_id=21, req_id="r-no-match", success=True, now=50.055
    )
    assert load_s == pytest.approx(0.025, rel=1e-6)
    tracker.on_requests_scheduled({"r-no-match": 64}, now=50.070)

    assert tracker.drain_load_samples() == [["host", "ok", 0.025]]
    assert tracker.drain_blocked_samples() == [["host", "ok", 0.06]]
    assert tracker.pop_request_telemetry("r-no-match", include_payload=True) == {
        "recall_load_ms": 25.0,
        "recall_blocked_ms": 60.0,
        "recall_tier": "host",
        "recall_outcome": "ok",
        "dram_tokens": 256,
    }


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


def test_output_processor_strips_recall_and_packs_vllm_kv(monkeypatch):
    """Recall payload is stripped before orig_process and packed into `vllm.kv`."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    seen_kv_params: list[object] = []
    staged_attrs: list[dict[str, object]] = []

    class _FakeReqState:
        def __init__(self, req_id: str) -> None:
            self.request_id = req_id
            self.request_index = 0
            self.parent_req = None
            self.num_cached_tokens = 12
            self.remote_prefill_cached_tokens = None
            self.is_prefilling = True
            self.stats = None
            self._tpu_facts = None

    class _FakeOutputProcessor:
        def __init__(self) -> None:
            self.request_states: dict[str, _FakeReqState] = {}
            self.tracing_enabled = True
            self.external_req_ids: dict[str, list[str]] = {}

        def add_request(self, request, *_args, **_kwargs) -> None:
            self.request_states[request.request_id] = _FakeReqState(request.request_id)

        def process_outputs(self, engine_core_outputs):
            for out in engine_core_outputs:
                seen_kv_params.append(out.kv_transfer_params)
                st = self.request_states.get(out.request_id)
                if st is not None:
                    st.is_prefilling = False
                    if out.finish_reason is not None:
                        self.do_tracing(out, st, None)
            return SimpleNamespace(request_outputs=[], reqs_to_abort=[])

        def do_tracing(self, engine_core_output, req_state, iteration_stats) -> None:
            del engine_core_output, req_state, iteration_stats
            attrs = vllm_hooks._SPAN_ATTRS.get()
            if attrs is not None:
                staged_attrs.append(dict(attrs))

        def abort_requests(self, request_ids, internal: bool) -> list[str]:
            del internal
            return list(request_ids)

    fake_req_cls = SimpleNamespace(get_prefix_cache_hit_limit=lambda _req: None)
    vllm_hooks._patch_output_processor(
        _FakeOutputProcessor, _FakeReqState, fake_req_cls, SimpleNamespace()
    )

    op = _FakeOutputProcessor()
    op._tpu_engine_facts = {0: "iid=eng_0;dp=0;bs=16"}

    orig_extra = {"custom": "keep"}
    sp = SimpleNamespace(extra_args=orig_extra)
    req = SimpleNamespace(
        request_id="r1",
        session_id=None,
        trace_headers={"x-agent-turn-id": "1"},
        sampling_params=sp,
    )
    op.add_request(req)
    # Opt-in marker set via copy so caller's original dict is not mutated.
    assert sp.extra_args == {"custom": "keep", RECALL_OPT_IN_ARG_KEY: 1}
    assert orig_extra == {"custom": "keep"}

    out_prefill = SimpleNamespace(
        request_id="r1",
        prefill_stats=SimpleNamespace(
            num_local_cached_tokens=4, num_external_cached_tokens=8
        ),
        kv_transfer_params=None,
        finish_reason=None,
    )
    out_finish = SimpleNamespace(
        request_id="r1",
        prefill_stats=None,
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
        finish_reason="stop",
    )
    op.process_outputs([out_prefill, out_finish])

    # Internal key stripped before orig_process; real P/D params preserved.
    assert seen_kv_params == [
        None,
        {"do_remote_decode": True, "remote_host": "10.0.0.5"},
    ]
    assert RECALL_TELEMETRY_PARAM_KEY not in (seen_kv_params[1] or {})

    # Recall fields packed directly into `vllm.kv`.
    assert len(staged_attrs) == 1
    kv = str(staged_attrs[0]["vllm.kv"])
    assert kv.startswith("v=1.0;")
    assert kv.endswith(";end")
    for expected in (
        "loc=4;ext=8",
        "ro=ok",
        "dt=4",
        "st=8",
        "rl=92.25",
        "rb=105.5",
        "rt=disk",
        "fr=stop",
    ):
        assert expected in kv


@pytest.mark.parametrize(
    ("flag", "tracing_enabled", "has_sp", "expect_opt_in"),
    [
        ("0", True, True, False),
        ("1", False, True, False),
        ("1", True, False, False),
        ("1", True, True, True),
    ],
)
def test_add_request_opt_in_gated_on_flag_tracing_and_sampling_params(
    monkeypatch, flag, tracing_enabled, has_sp, expect_opt_in
):
    """Add `_tpu_obs` only if flag==1, tracing_enabled, and sampling_params set."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", flag)

    class _FakeReqState:
        def __init__(self, req_id: str) -> None:
            self.request_id = req_id
            self.request_index = 0
            self.parent_req = None
            self.num_cached_tokens = 0
            self.is_prefilling = True
            self.stats = None
            self._tpu_facts = None

    class _FakeOP:
        def __init__(self) -> None:
            self.request_states: dict[str, _FakeReqState] = {}
            self.tracing_enabled = tracing_enabled
            self.external_req_ids: dict[str, list[str]] = {}

        def add_request(self, request, *_args, **_kwargs) -> None:
            self.request_states[request.request_id] = _FakeReqState(request.request_id)

        def process_outputs(self, engine_core_outputs):
            return engine_core_outputs

        def do_tracing(self, *_args):
            pass

        def abort_requests(self, request_ids, internal: bool) -> list[str]:
            del internal
            return list(request_ids)

    vllm_hooks._patch_output_processor(
        _FakeOP,
        _FakeReqState,
        SimpleNamespace(get_prefix_cache_hit_limit=lambda _r: None),
        SimpleNamespace(),
    )
    op = _FakeOP()
    sp = SimpleNamespace(extra_args=None) if has_sp else None
    req = SimpleNamespace(
        request_id="r-gate",
        session_id=None,
        trace_headers=None,
        sampling_params=sp,
    )
    op.add_request(req)
    if has_sp:
        assert sp is not None
        if expect_opt_in:
            assert sp.extra_args == {RECALL_OPT_IN_ARG_KEY: 1}
        else:
            assert sp.extra_args is None

    # Client-supplied _tpu_obs must be stripped when tracing is off.
    if has_sp and not expect_opt_in:
        client_extra = {RECALL_OPT_IN_ARG_KEY: 1, "keep": "yes"}
        sp2 = SimpleNamespace(extra_args=client_extra)
        req2 = SimpleNamespace(
            request_id="r-spoof",
            session_id=None,
            trace_headers=None,
            sampling_params=sp2,
        )
        op.add_request(req2)
        assert sp2.extra_args == {"keep": "yes"}
        assert RECALL_OPT_IN_ARG_KEY in client_extra  # copy-safe for n>1


def test_pop_recall_telemetry_and_kv_entry_edge_cases():
    out_none = SimpleNamespace(kv_transfer_params=None)
    assert pop_recall_telemetry_from_output(out_none) is None

    # Common Raiden-only path (no P/D keys): stripping _tpu_agentic_recall
    # resets kv_transfer_params back to None rather than leaving {}.
    out_only_recall = SimpleNamespace(
        kv_transfer_params=attach_recall_telemetry(None, {"recall_outcome": "ok"})
    )
    assert pop_recall_telemetry_from_output(out_only_recall) == {"recall_outcome": "ok"}
    assert out_only_recall.kv_transfer_params is None

    assert recall_payload_to_kv_entries(None) == {}

    entries = recall_payload_to_kv_entries(
        {
            "recall_load_ms": 0.0,
            "recall_blocked_ms": 12.5,
            "recall_tier": "p2p",
            "recall_outcome": "ok",
            "p2p_tokens": 256,
            "dram_tokens": 0,
            "ssd_tokens": True,
        }
    )
    assert entries == {
        "ro": "ok",
        "pt": 256,
        "rl": 0.0,
        "rb": 12.5,
        "rt": "p2p",
    }
    assert recall_payload_to_kv_entries(
        {
            "recall_load_ms": float("inf"),
            "recall_blocked_ms": float("nan"),
            "recall_outcome": "ok",
        }
    ) == {"ro": "ok"}


def test_failed_initial_load_pops_hit_sources_before_preempted_reload():
    """Unconditional pop on failed load prevents stale tier tokens on later reload."""
    tracker = RequestRecallWaitTracker()

    # Load 1 (initial prefill) fails after recording DISK hit sources.
    tracker.on_recall_matched("r-fail-preempt", now=10.0)
    tracker.on_recall_admitted("r-fail-preempt", now=10.005)
    tracker.record_hit_sources("r-fail-preempt", {CacheHitSource.DISK: 2048})
    tracker.on_load_submitted(
        job_id=101,
        req_id="r-fail-preempt",
        key_sources={"k": ((CacheHitSource.DISK, 16),)},
        now=10.010,
    )
    tracker.on_load_finished(
        job_id=101, req_id="r-fail-preempt", success=False, now=10.040
    )
    tracker.on_requests_scheduled({"r-fail-preempt": 128}, now=10.050)

    # Load 2 (preempted reload, num_preemptions > 0 -> no record_hit_sources)
    # succeeds from HOST; stale DISK count must NOT leak into the payload.
    tracker.on_recall_matched("r-fail-preempt", now=20.0)
    tracker.on_recall_admitted("r-fail-preempt", now=20.005)
    tracker.on_load_submitted(
        job_id=102,
        req_id="r-fail-preempt",
        key_sources={"k": ((CacheHitSource.HOST, 16),)},
        now=20.010,
    )
    tracker.on_load_finished(
        job_id=102, req_id="r-fail-preempt", success=True, now=20.025
    )
    tracker.on_requests_scheduled({"r-fail-preempt": 128}, now=20.030)

    payload = tracker.pop_request_telemetry("r-fail-preempt", include_payload=True)
    assert payload is not None
    assert payload["recall_outcome"] == "failed"
    assert "ssd_tokens" not in payload
    assert "dram_tokens" not in payload
    assert "p2p_tokens" not in payload


def test_partial_load_failure_retry_preserves_both_blocked_samples():
    """E2: retry admitted before scheduling closes Load 1's blocked window cleanly."""
    assert RECALL_WAIT_BUCKETS_SECONDS[-2:] == (10.0, 30.0)

    tracker = RequestRecallWaitTracker()

    # Load 1 (DISK) fails at t=10.050; request is NOT scheduled before retry.
    tracker.on_recall_matched("r-retry", now=10.000)
    tracker.on_recall_admitted("r-retry", now=10.005)
    tracker.on_load_submitted(
        job_id=201,
        req_id="r-retry",
        key_sources={"k": ((CacheHitSource.DISK, 32),)},
        now=10.010,
    )
    tracker.on_load_finished(job_id=201, req_id="r-retry", success=False, now=10.050)

    # Load 2 (HOST retry of surviving prefix) matched at 10.060, admitted at 10.070.
    tracker.on_recall_matched("r-retry", now=10.060)
    tracker.on_recall_admitted("r-retry", now=10.070)
    tracker.on_load_submitted(
        job_id=202,
        req_id="r-retry",
        key_sources={"k": ((CacheHitSource.HOST, 16),)},
        now=10.075,
    )
    tracker.on_load_finished(job_id=202, req_id="r-retry", success=True, now=10.095)
    tracker.on_requests_scheduled({"r-retry": 128}, now=10.110)

    blocked = tracker.drain_blocked_samples()
    assert blocked == [
        ["disk", "failed", 0.06],
        ["host", "ok", 0.05],
    ]
    payload = tracker.pop_request_telemetry("r-retry", include_payload=True)
    assert payload is not None
    # Total blocked across both cycles: 60ms + 50ms = 110ms (no overlap/drop).
    assert payload["recall_blocked_ms"] == 110.0
    assert payload["recall_outcome"] == "failed"

    # Defensive fallback when a retry skips on_recall_admitted().
    tracker.on_load_submitted(
        job_id=301,
        req_id="r-direct",
        key_sources={"k": ((CacheHitSource.DISK, 16),)},
        now=20.000,
    )
    tracker.on_load_finished(job_id=301, req_id="r-direct", success=False, now=20.020)
    tracker.on_load_submitted(
        job_id=302,
        req_id="r-direct",
        key_sources={"k": ((CacheHitSource.HOST, 16),)},
        now=20.030,
    )
    tracker.on_load_finished(job_id=302, req_id="r-direct", success=True, now=20.045)
    tracker.on_requests_scheduled({"r-direct": 64}, now=20.060)

    assert tracker.drain_blocked_samples() == [
        ["disk", "failed", 0.03],
        ["host", "ok", 0.03],
    ]


def test_real_output_processor_recall_strip_and_worst_case_kv_size(
    monkeypatch, tmp_path
):
    """Real OutputProcessor strips recall wire payload and keeps vllm.kv <= 512 B."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import (
        EngineCoreOutput,
        EngineCoreRequest,
        FinishReason,
    )
    from vllm.v1.engine.output_processor import OutputProcessor, RequestState
    from vllm.v1.metrics.stats import IterationStats, PrefillStats

    key_file = tmp_path / "keys"
    key_file.write_text(f"{'11' * 32}\n{'22' * 32}\n", encoding="utf-8")
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    monkeypatch.setenv("VLLM_TPU_AGENTIC_HASH_KEY_FILE", str(key_file))
    old_hash_keys = vllm_hooks._HASH_KEYS
    vllm_hooks._HASH_KEYS = vllm_hooks._HashKeys(str(key_file))

    orig_add = OutputProcessor.add_request
    orig_process = OutputProcessor.process_outputs
    orig_trace = OutputProcessor.do_tracing
    orig_abort = OutputProcessor.abort_requests
    had_op_facts = "_tpu_engine_facts" in vars(OutputProcessor)
    had_op_marker = "_tpu_agentic_patched" in vars(OutputProcessor)
    had_rs_facts = "_tpu_facts" in vars(RequestState)
    staged: list[dict[str, Any]] = []
    try:

        def capture_trace(self, out, req_state, iteration_stats):
            del self, out, req_state, iteration_stats
            attrs = vllm_hooks._SPAN_ATTRS.get()
            if attrs is not None:
                staged.append(dict(attrs))

        OutputProcessor.do_tracing = capture_trace  # type: ignore[method-assign]
        vllm_hooks._patch_output_processor(
            OutputProcessor,
            RequestState,
            SimpleNamespace(get_prefix_cache_hit_limit=lambda _r: 8192),
            SimpleNamespace(),
        )
        op = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
        op._tpu_engine_facts = {
            0: "iid=engine-core-prod-0_dp12;dp=12;bs=128;hbs=64;dcp=4;la=16;mb=32"
        }

        req = EngineCoreRequest(
            request_id="req-real-op",
            prompt_token_ids=[1] * 4096,
            mm_features=None,
            sampling_params=SamplingParams(max_tokens=16),
            pooling_params=None,
            arrival_time=1_700_000_000.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            trace_headers={
                "x-agent-session-id": "sess-worst-case",
                "x-agent-turn-id": "12",
                "x-agent-parent-session-id": "parent-sess",
                "x-agent-parent-turn-id": "4",
                "x-agent-attempt": "3",
                "x-tenant-id": "tenant-1",
            },
            external_req_id="req-real-op",
            session_id=None,
        )
        op.add_request(req, prompt=None)
        assert req.sampling_params is not None
        assert req.sampling_params.extra_args == {RECALL_OPT_IN_ARG_KEY: 1}
        req_state = op.request_states["req-real-op"]
        if req_state.stats is not None:
            req_state.stats.num_preemptions = 2

        out = EngineCoreOutput(
            request_id="req-real-op",
            new_token_ids=[42],
            finish_reason=FinishReason.STOP,
            prefill_stats=PrefillStats(
                num_prompt_tokens=4096,
                num_computed_tokens=1024,
                num_cached_tokens=3072,
                num_local_cached_tokens=1024,
                num_external_cached_tokens=2048,
            ),
            kv_transfer_params=attach_recall_telemetry(
                None,
                {
                    "recall_load_ms": 123.456,
                    "recall_blocked_ms": 234.567,
                    "recall_tier": "disk",
                    "recall_outcome": "ok",
                    "dram_tokens": 512,
                    "p2p_tokens": 512,
                    "ssd_tokens": 1024,
                },
            ),
        )
        res = op.process_outputs(
            [out],
            engine_core_timestamp=1_700_000_001.0,
            iteration_stats=IterationStats(),
        )
        assert len(res.request_outputs) == 1
        # Stripped to None before RequestOutput construction (nothing leaks).
        assert out.kv_transfer_params is None
        assert res.request_outputs[0].kv_transfer_params is None
        assert len(staged) == 1
        kv = str(staged[0]["vllm.kv"])
        assert kv.startswith("v=1.0;")
        assert kv.endswith(";end")
        assert len(kv.encode("utf-8")) <= 512, f"vllm.kv exceeded 512 B: {len(kv)}"
        for expected in (
            "loc=1024;ext=2048",
            "ro=ok",
            "dt=512",
            "pt=512",
            "st=1024",
            "rl=123.456",
            "rb=234.567",
            "rt=disk",
            "kid=",
            "sp=",
            "pid=",
            "ptid=4",
            "att=3",
            "pm=2",
            "fr=stop",
        ):
            assert expected in kv
    finally:
        vllm_hooks._HASH_KEYS = old_hash_keys
        OutputProcessor.add_request = orig_add
        OutputProcessor.process_outputs = orig_process
        OutputProcessor.do_tracing = orig_trace
        OutputProcessor.abort_requests = orig_abort
        if not had_op_facts and "_tpu_engine_facts" in vars(OutputProcessor):
            delattr(OutputProcessor, "_tpu_engine_facts")
        if not had_op_marker and "_tpu_agentic_patched" in vars(OutputProcessor):
            delattr(OutputProcessor, "_tpu_agentic_patched")
        if not had_rs_facts and "_tpu_facts" in vars(RequestState):
            delattr(RequestState, "_tpu_facts")
