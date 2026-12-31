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
"""Unit tests for the OutputProcessor request-level OpenTelemetry tracing patch."""

from __future__ import annotations

import hashlib
import inspect
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import NoOpTracerProvider, ProxyTracerProvider, StatusCode
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import (
    EngineCoreEvent,
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.metrics.stats import (
    FinishedRequestStats,
    IterationStats,
    RequestSpecDecodeMetrics,
    RequestStateStats,
)

from tests.tracing.otel_test_utils import (
    PARENT_SPAN_ID,
    SAMPLED_HEADERS,
    TRACE_ID,
    UNSAMPLED_HEADERS,
    otel_exporter,  # noqa: F401
)
from vllm_torchtpu import patch_registry
from vllm_torchtpu.tracing import otel as otel_mod
from vllm_torchtpu.tracing.otel import emit_completed_span, is_otel_sampled
from vllm_torchtpu.tracing.output_processor_patch import (
    patch_output_processor_tracing,
)

# SHA-256 of upstream OutputProcessor.do_tracing in vLLM v0.34.0.
_STOCK_DO_TRACING_SHA256 = (
    "0e5c03f78ded33bce84cb0a0b24a0845ab1c83a2fd22303f712568308078f446"
)


@pytest.fixture
def patched_output_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    for method_name in ("add_request", "abort_requests", "do_tracing"):
        monkeypatch.setattr(
            OutputProcessor, method_name, getattr(OutputProcessor, method_name)
        )
    patch_output_processor_tracing()


def _make_request(
    request_id: str = "int-1",
    external_req_id: str = "ext-1",
    *,
    arrival_time: float = 1000.0,
    trace_headers: dict[str, str] | None = SAMPLED_HEADERS,
    n: int = 1,
    resumable: bool = False,
) -> SimpleNamespace:
    sampling_params = SamplingParams(
        max_tokens=16, temperature=0.7, top_p=0.9, n=n, detokenize=False
    )
    return SimpleNamespace(
        request_id=request_id,
        external_req_id=external_req_id,
        prompt_token_ids=[1, 2, 3],
        prompt_embeds=None,
        arrival_time=arrival_time,
        trace_headers=trace_headers,
        sampling_params=sampling_params,
        pooling_params=None,
        lora_request=None,
        resumable=resumable,
    )


def _make_real_engine_request(
    request_id: str = "req-1",
    *,
    arrival_time: float = 1000.0,
    trace_headers: dict[str, str] | None = SAMPLED_HEADERS,
    stop: list[str] | None = None,
) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(
            max_tokens=16,
            temperature=0.7,
            top_p=0.9,
            stop=stop,
            detokenize=bool(stop),
        ),
        pooling_params=None,
        arrival_time=arrival_time,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        trace_headers=trace_headers,
        external_req_id=f"ext-{request_id}",
    )


def _make_output(
    request_id: str = "int-1",
    finish_reason: FinishReason | None = FinishReason.STOP,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id, finish_reason=finish_reason, trace_headers=None
    )


class _FakeTokenizer:
    """Minimal tokenizer for driving stop-string matching in OutputProcessor."""

    is_fast: bool = False
    all_special_tokens: list[str] = []
    all_special_ids: list[int] = []

    def __len__(self) -> int:
        return 100

    def get_added_vocab(self) -> dict[str, int]:
        return {}

    def convert_ids_to_tokens(self, ids: list[int], skip_special_tokens: bool = False):
        return [{10: "hi", 11: "STOP"}.get(i, f"t{i}") for i in ids]

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens)


def test_output_processor_signatures_hash_and_registry(
    patched_output_processor: None,
) -> None:
    target = (
        "vllm_torchtpu.tracing.output_processor_patch:patch_output_processor_tracing"
    )
    entries = [p for p in patch_registry.PATCHES if p.target == target]
    assert len(entries) == 1
    assert entries[0].stages == patch_registry._ACTIVE

    # Guard against upstream OutputProcessor.do_tracing drift on vLLM pin bumps.
    stock_do_tracing = inspect.unwrap(OutputProcessor.do_tracing)
    digest = hashlib.sha256(
        inspect.getsource(stock_do_tracing).encode("utf-8")
    ).hexdigest()
    assert digest == _STOCK_DO_TRACING_SHA256

    empty = inspect.Parameter.empty
    pos_or_kw = inspect.Parameter.POSITIONAL_OR_KEYWORD

    def _params(fn):
        return [
            (p.name, p.kind, p.default)
            for p in inspect.signature(inspect.unwrap(fn)).parameters.values()
        ]

    assert _params(OutputProcessor.add_request) == [
        ("self", pos_or_kw, empty),
        ("request", pos_or_kw, empty),
        ("prompt", pos_or_kw, empty),
        ("parent_req", pos_or_kw, None),
        ("request_index", pos_or_kw, 0),
        ("queue", pos_or_kw, None),
    ]
    assert _params(OutputProcessor.abort_requests) == [
        ("self", pos_or_kw, empty),
        ("request_ids", pos_or_kw, empty),
        ("internal", pos_or_kw, empty),
    ]
    assert _params(OutputProcessor.do_tracing) == [
        ("self", pos_or_kw, empty),
        ("engine_core_output", pos_or_kw, empty),
        ("req_state", pos_or_kw, empty),
        ("iteration_stats", pos_or_kw, empty),
    ]

    before = (
        OutputProcessor.add_request,
        OutputProcessor.abort_requests,
        OutputProcessor.do_tracing,
    )
    patch_output_processor_tracing()
    assert before == (
        OutputProcessor.add_request,
        OutputProcessor.abort_requests,
        OutputProcessor.do_tracing,
    )


def test_is_otel_sampled_guards(
    otel_exporter: InMemorySpanExporter,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert is_otel_sampled(SAMPLED_HEADERS) is True
    for rejected in (
        UNSAMPLED_HEADERS,
        None,
        {},
        {"tracestate": "vendor=1"},
        {"traceparent": "not-a-traceparent"},
    ):
        assert is_otel_sampled(rejected) is False

    # Production case: vllm.process_id matches current pid (int and str forms).
    for pid_val in (os.getpid(), str(os.getpid())):
        exporter = InMemorySpanExporter()
        pid_provider = TracerProvider(
            resource=Resource.create({"vllm.process_id": pid_val})
        )
        pid_provider.add_span_processor(SimpleSpanProcessor(exporter))
        monkeypatch.setattr(trace, "get_tracer_provider", lambda p=pid_provider: p)
        try:
            assert is_otel_sampled(SAMPLED_HEADERS) is True
            assert (
                emit_completed_span(
                    "pid_check",
                    start_time_ns=100,
                    end_time_ns=200,
                    trace_headers=SAMPLED_HEADERS,
                )
                is True
            )
            assert len(exporter.get_finished_spans()) == 1
        finally:
            pid_provider.shutdown()

    for inactive in (ProxyTracerProvider(), NoOpTracerProvider()):
        monkeypatch.setattr(trace, "get_tracer_provider", lambda p=inactive: p)
        assert is_otel_sampled(SAMPLED_HEADERS) is False

    forked_provider = TracerProvider(resource=Resource.create({"vllm.process_id": "0"}))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: forked_provider)
    warn_once = MagicMock()
    monkeypatch.setattr(otel_mod.logger, "warning_once", warn_once)
    try:
        assert is_otel_sampled(SAMPLED_HEADERS) is False
        assert is_otel_sampled(SAMPLED_HEADERS) is False
        assert warn_once.call_count == 2
    finally:
        forked_provider.shutdown()


def test_add_request_skips_when_tracing_disabled_and_preserves_streaming(
    patched_output_processor: None,
) -> None:
    disabled = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=False)
    disabled.add_request(_make_request("d1", "ed1"), prompt=None)
    assert not hasattr(disabled.request_states["d1"], "_trace_headers")

    processor = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
    processor.add_request(
        _make_request("s1", "es1", arrival_time=100.0, resumable=True), prompt="hello"
    )
    state = processor.request_states["s1"]
    orig_wall, orig_mono = state._arrival_wall_ns, state._arrival_mono_ns
    processor.add_request(
        _make_request(
            "s1", "es1", arrival_time=200.0, trace_headers=None, resumable=True
        ),
        prompt=" world",
    )
    assert (state._trace_headers, state._arrival_wall_ns, state._arrival_mono_ns) == (
        SAMPLED_HEADERS,
        orig_wall,
        orig_mono,
    )


def test_process_outputs_real_path_length_stop_error_and_no_log_stats(
    patched_output_processor: None,
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    # 1) Engine LENGTH finish on healthy scheduled path (wraps orig_do_tracing).
    processor = OutputProcessor(
        tokenizer=_FakeTokenizer(), log_stats=True, tracing_enabled=True
    )
    req_len = _make_real_engine_request("req-len", arrival_time=1000.0)
    processor.add_request(req_len, prompt="hello")
    iter_stats = IterationStats()
    iter_stats.iteration_timestamp = 1002.0
    processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-len",
                new_token_ids=[10],
                finish_reason=FinishReason.LENGTH,
                events=[
                    EngineCoreEvent(type=EngineCoreEventType.QUEUED, timestamp=1000.1),
                    EngineCoreEvent(
                        type=EngineCoreEventType.SCHEDULED, timestamp=1000.5
                    ),
                ],
                trace_headers=SAMPLED_HEADERS,
            )
        ],
        engine_core_timestamp=1001.5,
        iteration_stats=iter_stats,
    )

    # 2) Detokenizer stop string overrides engine finish_reason=None -> "stop".
    req_stop = _make_real_engine_request("req-stop", arrival_time=1000.0, stop=["STOP"])
    processor.add_request(req_stop, prompt="hello")
    iter_stats_stop = IterationStats()
    iter_stats_stop.iteration_timestamp = 1003.0
    processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-stop",
                new_token_ids=[10, 11],
                finish_reason=None,
                events=[
                    EngineCoreEvent(type=EngineCoreEventType.QUEUED, timestamp=1000.2),
                    EngineCoreEvent(
                        type=EngineCoreEventType.SCHEDULED, timestamp=1000.4
                    ),
                ],
                trace_headers=None,
            )
        ],
        engine_core_timestamp=1002.0,
        iteration_stats=iter_stats_stop,
    )

    # 3) Unscheduled FinishReason.ERROR (scheduled_ts == 0, new_token_ids == []):
    #    IterationStats.update_from_output sets first_token_ts == last_token_ts,
    #    so decode latency must still be omitted.
    req_err = _make_real_engine_request("req-err", arrival_time=1000.0)
    processor.add_request(req_err, prompt="hello")
    iter_stats_err = IterationStats()
    iter_stats_err.iteration_timestamp = 1001.0
    processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-err",
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                trace_headers=None,
            )
        ],
        engine_core_timestamp=1000.8,
        iteration_stats=iter_stats_err,
    )

    # 4) --disable-log-stats (log_stats=False, iteration_stats=None).
    no_stats = OutputProcessor(tokenizer=None, log_stats=False, tracing_enabled=True)
    req_ns = _make_real_engine_request("req-ns", arrival_time=1000.0)
    no_stats.add_request(req_ns, prompt="hello")
    no_stats.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-ns",
                new_token_ids=[10, 11],
                finish_reason=FinishReason.STOP,
                trace_headers=SAMPLED_HEADERS,
            )
        ],
        engine_core_timestamp=1001.0,
        iteration_stats=None,
    )

    spans = otel_exporter.get_finished_spans()
    assert len(spans) == 4
    by_id = {s.attributes["vllm.request.id"]: s for s in spans}

    len_span = by_id["req-len"]
    assert len_span.instrumentation_scope.name == "vllm.tracing.otel"
    assert len_span.status.status_code == StatusCode.UNSET
    assert list(len_span.attributes["gen_ai.response.finish_reasons"]) == ["length"]
    assert len_span.attributes["gen_ai.latency.time_in_queue"] == pytest.approx(0.4)
    assert len_span.attributes["gen_ai.latency.time_in_model_decode"] == pytest.approx(
        0.0
    )

    stop_span = by_id["req-stop"]
    assert stop_span.status.status_code == StatusCode.UNSET
    assert list(stop_span.attributes["gen_ai.response.finish_reasons"]) == ["stop"]
    assert format(stop_span.context.trace_id, "032x") == TRACE_ID

    err_span = by_id["req-err"]
    assert err_span.instrumentation_scope.name == "vllm.tracing.otel"
    assert err_span.status.status_code == StatusCode.ERROR
    assert list(err_span.attributes["gen_ai.response.finish_reasons"]) == ["error"]
    assert "gen_ai.latency.time_in_model_decode" not in err_span.attributes
    assert "gen_ai.latency.time_to_first_token" not in err_span.attributes
    assert "gen_ai.latency.time_in_queue" not in err_span.attributes

    ns_span = by_id["req-ns"]
    assert ns_span.status.status_code == StatusCode.UNSET
    assert list(ns_span.attributes["gen_ai.response.finish_reasons"]) == ["stop"]
    assert ns_span.attributes["gen_ai.usage.completion_tokens"] == 2
    assert "vllm.request.num_preemptions" not in ns_span.attributes


def test_do_tracing_stop_error_override_and_dedup(
    patched_output_processor: None,
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    processor = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
    processor.add_request(_make_request(), prompt="hi")
    state = processor.request_states["int-1"]
    state.is_prefilling = False
    state.num_cached_tokens, state.num_cache_creation_tokens = 2, 1
    spec = RequestSpecDecodeMetrics.new(num_spec_tokens=3)
    spec.observe(num_draft_tokens=3, num_accepted=2)
    spec.observe(num_draft_tokens=2, num_accepted=1)
    state.spec_decode_metrics = spec
    state.stats = RequestStateStats(
        num_generation_tokens=5,
        num_preemptions=2,
        arrival_time=1000.0,
        queued_ts=10.0,
        scheduled_ts=10.5,
        first_token_ts=11.0,
        last_token_ts=12.5,
        first_token_latency=0.6,
        is_corrupted=True,
    )
    iter_stats = IterationStats()
    iter_stats.iteration_timestamp = 1003.0
    iter_stats.finished_requests.append(
        FinishedRequestStats(finish_reason=FinishReason.STOP, request_id="ext-1")
    )
    processor.do_tracing(
        _make_output(finish_reason=FinishReason.LENGTH), state, iter_stats
    )
    processor.do_tracing(
        _make_output(finish_reason=FinishReason.STOP), state, iter_stats
    )

    # Mismatched finished_requests tail -> use output finish_reason; None -> STOP.
    processor.add_request(_make_request("int-err", "ext-err"), prompt=None)
    processor.do_tracing(
        _make_output("int-err", FinishReason.ERROR),
        processor.request_states["int-err"],
        iter_stats,
    )
    processor.add_request(_make_request("int-stop", "ext-stop"), prompt=None)
    processor.do_tracing(
        _make_output("int-stop", None),
        processor.request_states["int-stop"],
        iter_stats,
    )

    spans = otel_exporter.get_finished_spans()
    assert len(spans) == 3
    stop_span, err_span, detok_span = spans
    assert stop_span.name == "llm_request"
    assert stop_span.instrumentation_scope.name == "vllm.tracing.otel"
    assert stop_span.status.status_code == StatusCode.UNSET
    assert format(stop_span.context.trace_id, "032x") == TRACE_ID
    assert format(stop_span.parent.span_id, "016x") == PARENT_SPAN_ID
    attrs = dict(stop_span.attributes or {})
    assert attrs["gen_ai.request.id"] == "ext-1"
    assert attrs["vllm.request.id"] == "int-1"
    assert list(attrs["gen_ai.response.finish_reasons"]) == ["stop"]
    assert attrs["gen_ai.usage.prompt_tokens"] == 3
    assert attrs["gen_ai.usage.completion_tokens"] == 5
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 2
    assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 1
    assert attrs["vllm.request.num_preemptions"] == 2
    assert attrs["vllm.usage.draft_tokens"] == 5
    assert attrs["vllm.usage.accepted_draft_tokens"] == 3
    assert attrs["vllm.request.is_corrupted"] is True
    assert attrs["gen_ai.latency.e2e"] == pytest.approx(3.0)
    assert attrs["gen_ai.latency.time_in_queue"] == pytest.approx(0.5)
    assert attrs["gen_ai.latency.time_to_first_token"] == pytest.approx(0.6)

    assert err_span.status.status_code == StatusCode.ERROR
    assert list(err_span.attributes["gen_ai.response.finish_reasons"]) == ["error"]
    assert "vllm.request.is_corrupted" not in err_span.attributes
    assert "vllm.usage.draft_tokens" not in err_span.attributes
    assert list(detok_span.attributes["gen_ai.response.finish_reasons"]) == ["stop"]


def test_latency_guards_and_disable_log_stats(
    patched_output_processor: None,
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    processor = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
    processor.add_request(_make_request(), prompt=None)
    state = processor.request_states["int-1"]
    state.stats = RequestStateStats(
        arrival_time=1005.0,
        queued_ts=50.0,
        scheduled_ts=0.0,
        first_token_ts=51.0,
        last_token_ts=51.0,
        first_token_latency=0.25,
    )
    iter_stats = IterationStats()
    iter_stats.iteration_timestamp = 1004.0
    processor.do_tracing(
        _make_output(finish_reason=FinishReason.ERROR), state, iter_stats
    )
    attrs = dict(otel_exporter.get_finished_spans()[0].attributes or {})
    assert not any(k.startswith("gen_ai.latency.") for k in attrs)

    no_stats = OutputProcessor(tokenizer=None, log_stats=False, tracing_enabled=True)
    no_stats.add_request(_make_request("ns", "ens"), prompt=None)
    ns_state = no_stats.request_states["ns"]
    assert ns_state.stats is None and ns_state.detokenizer is not None
    ns_state.detokenizer.output_token_ids.extend([10, 20, 30])
    no_stats.do_tracing(_make_output("ns"), ns_state, None)
    ns_attrs = dict(otel_exporter.get_finished_spans()[1].attributes or {})
    assert ns_attrs["gen_ai.usage.completion_tokens"] == 3
    assert ns_attrs["gen_ai.latency.e2e"] >= 0.0
    assert "vllm.request.num_preemptions" not in ns_attrs


def test_abort_requests_n_gt_1_and_external_id(
    patched_output_processor: None,
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    processor = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
    parent = SimpleNamespace(
        request_id="parent-1",
        external_req_id="ext-n2",
        child_requests={"child-0", "child-1"},
        get_outputs=lambda cid, out: ([], False),
    )
    for idx, cid in enumerate(("child-0", "child-1")):
        processor.add_request(
            _make_request(cid, "ext-n2", n=2),
            prompt=None,
            parent_req=parent,
            request_index=idx,
        )
    child0_stats = processor.request_states["child-0"].stats
    child0_stats.num_generation_tokens = 4
    child0_stats.scheduled_ts = 10.0
    child0_stats.first_token_latency = 0.2

    aborted = processor.abort_requests((rid for rid in ["parent-1"]), internal=True)
    assert set(aborted) == {"child-0", "child-1"}

    processor.add_request(_make_request("int-x", "ext-x"), prompt=None)
    assert processor.abort_requests(["ext-x"], internal=False) == ["int-x"]

    spans = otel_exporter.get_finished_spans()
    assert len(spans) == 3
    by_id = {s.attributes["vllm.request.id"]: s for s in spans}
    for span in spans:
        assert span.status.status_code == StatusCode.ERROR
        assert list(span.attributes["gen_ai.response.finish_reasons"]) == ["abort"]
    assert by_id["child-0"].attributes["gen_ai.usage.completion_tokens"] == 4
    assert by_id["child-0"].attributes["gen_ai.latency.time_to_first_token"] == (
        pytest.approx(0.2)
    )
    assert "gen_ai.latency.time_to_first_token" not in by_id["child-1"].attributes


def test_configured_sampler_respected_for_unsampled_traceparent(
    patched_output_processor: None,
    otel_exporter: InMemorySpanExporter,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processor = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
    # Default ParentBased(AlwaysOn) drops traceparent flag 00.
    processor.add_request(
        _make_request("u1", "eu1", trace_headers=UNSAMPLED_HEADERS), prompt=None
    )
    processor.do_tracing(_make_output("u1"), processor.request_states["u1"], None)
    processor.add_request(
        _make_request("u2", "eu2", trace_headers=UNSAMPLED_HEADERS), prompt=None
    )
    assert processor.abort_requests(["u2"], internal=True) == ["u2"]
    assert otel_exporter.get_finished_spans() == ()

    # AlwaysOn sampler exports spans even when traceparent flag is 00.
    always_on_exporter = InMemorySpanExporter()
    always_on_provider = TracerProvider(sampler=ALWAYS_ON)
    always_on_provider.add_span_processor(SimpleSpanProcessor(always_on_exporter))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: always_on_provider)
    try:
        processor.add_request(
            _make_request("u3", "eu3", trace_headers=UNSAMPLED_HEADERS), prompt=None
        )
        processor.do_tracing(_make_output("u3"), processor.request_states["u3"], None)
        assert len(always_on_exporter.get_finished_spans()) == 1
    finally:
        always_on_provider.shutdown()

    # Uninitialized ProxyTracerProvider emits nothing.
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: ProxyTracerProvider())
    processor.add_request(_make_request("p1", "ep1"), prompt=None)
    processor.do_tracing(_make_output("p1"), processor.request_states["p1"], None)
    assert otel_exporter.get_finished_spans() == ()


def test_coexists_with_sibling_span_processor_and_abort_dedup(
    monkeypatch: pytest.MonkeyPatch,
    otel_exporter: InMemorySpanExporter,  # noqa: F811
) -> None:
    """Verifies coexistence with agentic telemetry hooks (e.g. vllm.kv / _tpu_facts)."""

    class _SiblingFactsProcessor(SpanProcessor):
        def on_start(self, span, parent_context=None):
            if span.name == "llm_request":
                span.set_attribute("vllm.kv", "v=1.0;dp=0;end")
                span.set_attribute("gen_ai.conversation.id", "conv-1")

    provider = trace.get_tracer_provider()
    assert isinstance(provider, TracerProvider)
    provider.add_span_processor(_SiblingFactsProcessor())

    for method_name in ("add_request", "abort_requests", "do_tracing"):
        monkeypatch.setattr(
            OutputProcessor, method_name, getattr(OutputProcessor, method_name)
        )
    patch_output_processor_tracing()

    processor = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
    processor.add_request(_make_request("c1", "ec1"), prompt=None)
    state = processor.request_states["c1"]
    state.is_prefilling = False
    state.num_cached_tokens = 12
    # Simulate sibling agentic telemetry managing cache_read omission.
    state._tpu_facts = SimpleNamespace(emitted=False)
    state.stats = RequestStateStats(
        num_generation_tokens=2,
        arrival_time=1000.0,
        queued_ts=10.0,
        scheduled_ts=10.2,
        first_token_ts=10.5,
        last_token_ts=10.8,
        first_token_latency=0.5,
    )
    iter_stats = IterationStats()
    iter_stats.iteration_timestamp = 1001.0
    processor.do_tracing(_make_output("c1"), state, iter_stats)

    # Simulate sibling already having emitted an abort span.
    processor.add_request(_make_request("c2", "ec2"), prompt=None)
    state2 = processor.request_states["c2"]
    state2._tpu_facts = SimpleNamespace(emitted=True)
    assert processor.abort_requests(["c2"], internal=True) == ["c2"]

    spans = otel_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs["vllm.kv"] == "v=1.0;dp=0;end"
    assert attrs["gen_ai.conversation.id"] == "conv-1"
    assert list(attrs["gen_ai.response.finish_reasons"]) == ["stop"]
    assert "gen_ai.usage.cache_read.input_tokens" not in attrs
    assert state._tpu_facts.emitted is True
