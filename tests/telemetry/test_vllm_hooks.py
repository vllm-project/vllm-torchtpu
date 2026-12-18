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
"""Real-class unit tests for API-server OTel span KV cache fact hooks."""

from __future__ import annotations

import base64
import contextvars
import copy
import hashlib
import os
import time
from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
import vllm.tracing as vllm_tracing
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from starlette.datastructures import Headers
from vllm.entrypoints.generate.base.serving import GenerateBaseServing
from vllm.outputs import RequestError
from vllm.sampling_params import SamplingParams
from vllm.tracing import otel as vllm_otel
from vllm.tracing import utils as tracing_utils
from vllm.v1.engine import (
    EngineCoreEvent,
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreReadyResponse,
    EngineCoreRequest,
    FinishReason,
    PrefixHashConfig,
)
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core_client import (
    DPAsyncMPClient,
    DPLBAsyncMPClient,
    MPClient,
)
from vllm.v1.engine.detokenizer import IncrementalDetokenizer
from vllm.v1.engine.output_processor import (
    OutputProcessor,
    RequestOutputCollector,
    RequestState,
)
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.metrics.stats import IterationStats, PrefillStats

from vllm_torchtpu.telemetry import vllm_hooks as hooks

KEY1_BYTES = bytes.fromhex("11" * 32)
KEY2_BYTES = bytes.fromhex("22" * 32)
KEY1_HEX = KEY1_BYTES.hex()
KEY2_HEX = KEY2_BYTES.hex()
KEY1_KID = hashlib.blake2b(b"kid", key=KEY1_BYTES, digest_size=4).hexdigest()
KEY2_KID = hashlib.blake2b(b"kid", key=KEY2_BYTES, digest_size=4).hexdigest()

FORBIDDEN_KV_KEYS = frozenset(
    {"cb", "pd", "ebs", "lh", "sh", "mh", "ev", "re", "r", "sn", "hev"}
)


def _expected_hash(key: bytes, raw_id: str, tenant: str = "") -> str:
    return hashlib.blake2b(
        f"{tenant}\x00{raw_id}".encode(), key=key, digest_size=12
    ).hexdigest()


def _parse_kv(kv: str) -> dict[str, str]:
    assert kv.startswith("v=1.0;"), kv
    assert kv.endswith(";end"), kv
    assert len(kv.encode("utf-8")) <= 512, f"vllm.kv exceeded 512 B: {len(kv)}"
    entries: dict[str, str] = {}
    for part in kv.split(";"):
        if part == "end":
            continue
        k, sep, v = part.partition("=")
        assert sep == "=" and k and v, f"Malformed kv entry {part!r} in {kv!r}"
        assert k not in entries, f"Duplicate kv key {k!r} in {kv!r}"
        entries[k] = v
    assert FORBIDDEN_KV_KEYS.isdisjoint(entries), (
        f"Forbidden keys {FORBIDDEN_KV_KEYS & set(entries)} in {kv!r}"
    )
    return entries


def _make_ready_response(
    *,
    dp_rank: int = 0,
    instance_id: str = "abcde_dp0",
    block_size: int = 128,
    effective_attention_block_size: int | None = None,
    hash_block_size: int | None = None,
    num_lookahead_tokens: int = 0,
    decode_context_parallel_size: int = 1,
    mamba_block_size: int | None = None,
) -> EngineCoreReadyResponse:
    prefix_hash_config = (
        PrefixHashConfig(
            hash_algo="sha256",
            hash_block_size=hash_block_size,
            none_hash=b"\x00" * 32,
            num_lookahead_tokens=num_lookahead_tokens,
        )
        if hash_block_size is not None
        else None
    )
    return EngineCoreReadyResponse(
        max_model_len=8192,
        num_gpu_blocks=64,
        block_size=block_size,
        dp_stats_address=None,
        dtype="bfloat16",
        vllm_version="0.34.0",
        world_size=1,
        data_parallel_size=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        decode_context_parallel_size=decode_context_parallel_size,
        data_parallel_rank=dp_rank,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        instance_id=instance_id,
        supports_lora=False,
        max_loras=0,
        mamba_block_size=mamba_block_size,
        effective_attention_block_size=effective_attention_block_size,
        prefix_hash_config=prefix_hash_config,
    )


def _make_mp_client() -> MPClient:
    client = object.__new__(MPClient)
    client.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=16384),
        cache_config=SimpleNamespace(
            num_gpu_blocks=0,
            block_size=128,
            mamba_block_size=None,
            effective_attention_block_size=None,
        ),
        parallel_config=SimpleNamespace(_coord_store_port=0),
    )
    client._effective_attention_block_sizes = set()
    client.stats_update_address = None
    client._kv_event_sources = {}
    client.coordinator_input_address = None
    client.coordinator_output_address = None
    return client


def _make_core_request(
    req_id: str,
    *,
    external_req_id: str | None = None,
    prompt_len: int = 256,
    session_id: str | None = None,
    trace_headers: dict[str, str] | None = None,
    sampling_params: SamplingParams | None = None,
    data_parallel_rank: int | None = None,
) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=req_id,
        prompt_token_ids=list(range(prompt_len)),
        mm_features=None,
        sampling_params=sampling_params or SamplingParams(max_tokens=16),
        pooling_params=None,
        arrival_time=1_700_000_000.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=data_parallel_rank,
        trace_headers=trace_headers,
        external_req_id=external_req_id or req_id,
        session_id=session_id,
    )


class _StopStringDetokenizer(IncrementalDetokenizer):
    """Triggers OutputProcessor's stop-string finish branch on token 99."""

    def update(self, new_token_ids: list[int], stop_terminated: bool) -> str | None:
        self.token_ids.extend(new_token_ids)
        return "STOP" if 99 in new_token_ids else None


def _snapshot_patch_targets() -> dict[str, Any]:
    return {
        "otel_entry": vllm_tracing._REGISTERED_TRACING_BACKENDS["otel"],
        "trace_headers": list(tracing_utils.TRACE_HEADERS),
        "async_llm_init": AsyncLLM.__init__,
        "mp_ready": MPClient._apply_ready_response,
        "dp_choose": DPAsyncMPClient.get_core_engine_for_request,
        "dplb_choose": DPLBAsyncMPClient.get_core_engine_for_request,
        "op_add": OutputProcessor.add_request,
        "op_process": OutputProcessor.process_outputs,
        "op_trace": OutputProcessor.do_tracing,
        "op_abort": OutputProcessor.abort_requests,
        "had_dp_op": "_tpu_output_processor" in vars(DPAsyncMPClient),
        "had_op_facts": "_tpu_engine_facts" in vars(OutputProcessor),
        "had_op_marker": "_tpu_agentic_patched" in vars(OutputProcessor),
        "had_rs_facts": "_tpu_facts" in vars(RequestState),
    }


def _restore_patch_targets(snap: dict[str, Any]) -> None:
    vllm_tracing._REGISTERED_TRACING_BACKENDS["otel"] = snap["otel_entry"]
    tracing_utils.TRACE_HEADERS[:] = snap["trace_headers"]
    AsyncLLM.__init__ = snap["async_llm_init"]
    MPClient._apply_ready_response = snap["mp_ready"]
    DPAsyncMPClient.get_core_engine_for_request = snap["dp_choose"]
    DPLBAsyncMPClient.get_core_engine_for_request = snap["dplb_choose"]
    OutputProcessor.add_request = snap["op_add"]
    OutputProcessor.process_outputs = snap["op_process"]
    OutputProcessor.do_tracing = snap["op_trace"]
    OutputProcessor.abort_requests = snap["op_abort"]
    if not snap["had_dp_op"] and "_tpu_output_processor" in vars(DPAsyncMPClient):
        delattr(DPAsyncMPClient, "_tpu_output_processor")
    if not snap["had_op_facts"] and "_tpu_engine_facts" in vars(OutputProcessor):
        delattr(OutputProcessor, "_tpu_engine_facts")
    if not snap["had_op_marker"] and "_tpu_agentic_patched" in vars(OutputProcessor):
        delattr(OutputProcessor, "_tpu_agentic_patched")
    if not snap["had_rs_facts"] and "_tpu_facts" in vars(RequestState):
        delattr(RequestState, "_tpu_facts")


@pytest.fixture(scope="module")
def otel_exporter() -> InMemorySpanExporter:
    """Initializes the global OTel TracerProvider once via patched init_tracer."""
    exporter = InMemorySpanExporter()
    snap = _snapshot_patch_targets()
    old_tel = os.environ.get("VLLM_TPU_AGENTIC_TELEMETRY")
    old_rep = os.environ.get("VLLM_TPU_REPLICA_ID")
    orig_get_exporter = vllm_otel.get_span_exporter
    orig_batch_proc = vllm_otel.BatchSpanProcessor
    try:
        os.environ["VLLM_TPU_AGENTIC_TELEMETRY"] = "1"
        os.environ["VLLM_TPU_REPLICA_ID"] = "replica-test-0"
        hooks.install_agentic_telemetry_patches()
        vllm_otel.get_span_exporter = lambda _endpoint: exporter
        vllm_otel.BatchSpanProcessor = SimpleSpanProcessor  # type: ignore[misc]
        vllm_tracing.init_tracer("vllm.llm_engine", "http://127.0.0.1:4318")
        # Calling init_tracer a second time must not register duplicate processors.
        vllm_tracing.init_tracer("vllm.llm_engine", "http://127.0.0.1:4318")
    finally:
        vllm_otel.get_span_exporter = orig_get_exporter
        vllm_otel.BatchSpanProcessor = orig_batch_proc
        if old_tel is None:
            os.environ.pop("VLLM_TPU_AGENTIC_TELEMETRY", None)
        else:
            os.environ["VLLM_TPU_AGENTIC_TELEMETRY"] = old_tel
        if old_rep is None:
            os.environ.pop("VLLM_TPU_REPLICA_ID", None)
        else:
            os.environ["VLLM_TPU_REPLICA_ID"] = old_rep
        _restore_patch_targets(snap)
    return exporter


@pytest.fixture
def key_file(tmp_path) -> str:
    path = tmp_path / "hash.key"
    path.write_text(f"{KEY1_HEX}\n", encoding="utf-8")
    return str(path)


@pytest.fixture
def installed_hooks(monkeypatch, otel_exporter, key_file):
    """Installs real-class patches for one test and restores upstream classes after."""
    otel_exporter.clear()
    snap = _snapshot_patch_targets()
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    monkeypatch.setenv("VLLM_TPU_AGENTIC_HASH_KEY_FILE", key_file)
    hooks.install_agentic_telemetry_patches()
    try:
        yield otel_exporter
    finally:
        otel_exporter.clear()
        _restore_patch_targets(snap)
        hooks._HASH_KEYS = hooks._HashKeys("")


def _make_processor(
    *,
    tracing_enabled: bool = True,
    log_stats: bool = True,
    ready: EngineCoreReadyResponse | None = None,
) -> tuple[OutputProcessor, MPClient]:
    client = _make_mp_client()
    op = OutputProcessor(
        tokenizer=None, log_stats=log_stats, tracing_enabled=tracing_enabled
    )
    hooks._link(op, client)
    if ready is not None:
        client._apply_ready_response(msgspec.msgpack.encode(ready))
    return op, client


def test_session_ids_are_keyed_hashed_and_never_emitted_raw(installed_hooks):
    op, _ = _make_processor(ready=_make_ready_response())
    raw_sid = "raw-secret-session-42"
    raw_pid = "raw-secret-parent-9"
    traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    req = _make_core_request(
        "req-1",
        session_id=raw_sid,
        trace_headers={
            "traceparent": traceparent,
            "x-agent-session-id": "fallback-ignored",
            "x-agent-turn-id": " 3 ",
            "x-agent-parent-session-id": raw_pid,
            "x-agent-parent-turn-id": "1",
            "x-agent-attempt": "2",
            "x-tenant-id": "tenant-alpha",
        },
    )
    op.add_request(req, prompt=None)

    # Agent headers must be stripped before ZMQ; W3C traceparent remains.
    assert req.trace_headers == {"traceparent": traceparent}

    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-1",
                new_token_ids=[10],
                finish_reason=FinishReason.STOP,
                trace_headers=req.trace_headers,
                prefill_stats=PrefillStats(
                    num_prompt_tokens=256,
                    num_computed_tokens=128,
                    num_cached_tokens=128,
                    num_local_cached_tokens=128,
                    num_external_cached_tokens=0,
                ),
            )
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )

    spans = installed_hooks.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs["gen_ai.conversation.id"] == _expected_hash(
        KEY1_BYTES, raw_sid, "tenant-alpha"
    )
    assert attrs["vllm.session.turn_id"] == 3
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 128

    kv = _parse_kv(attrs["vllm.kv"])
    assert kv["pid"] == _expected_hash(KEY1_BYTES, raw_pid, "tenant-alpha")
    assert kv["ptid"] == "1"
    assert kv["att"] == "2"
    assert kv["kid"] == KEY1_KID
    assert kv["loc"] == "128"
    assert kv["ext"] == "0"
    assert kv["fr"] == "stop"

    # Neither raw ID nor tenant appears anywhere on the span.
    serialized = repr(attrs)
    assert raw_sid not in serialized
    assert raw_pid not in serialized
    assert "tenant-alpha" not in serialized
    assert "fallback-ignored" not in serialized


def test_no_session_request_emits_only_per_request_counts(installed_hooks):
    op, _ = _make_processor(ready=_make_ready_response())
    # Whitespace-only session_id and parent_id must behave as stateless.
    req = _make_core_request(
        "req-stateless",
        session_id="   ",
        trace_headers={"x-agent-parent-session-id": " \t "},
    )
    op.add_request(req, prompt=None)
    assert req.trace_headers is None

    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-stateless",
                new_token_ids=[5],
                finish_reason=FinishReason.LENGTH,
                prefill_stats=PrefillStats(
                    num_prompt_tokens=256,
                    num_computed_tokens=256,
                    num_cached_tokens=0,
                    num_local_cached_tokens=0,
                    num_external_cached_tokens=0,
                ),
            )
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )

    spans = installed_hooks.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert "gen_ai.conversation.id" not in attrs
    assert "vllm.session.turn_id" not in attrs
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 0
    kv = _parse_kv(attrs["vllm.kv"])
    assert kv["loc"] == "0"
    assert kv["ext"] == "0"
    assert kv["fr"] == "length"
    for absent in ("kid", "pid", "sp", "ph", "att", "ptid", "ci"):
        assert absent not in kv


def test_session_header_precedence_with_starlette_headers(installed_hooks):
    op, _ = _make_processor(ready=_make_ready_response())

    # Upstream GenerateBaseServing._get_session_id precedence:
    # body.session_id > X-Session-ID > vllm_xargs["session_id"] > None.
    raw_headers = Headers(
        {
            "X-Session-ID": "hdr-session",
            "X-Agent-Session-ID": "agent-session",
            "X-Agent-Turn-ID": "4",
        }
    )
    raw_req = SimpleNamespace(headers=raw_headers)
    assert (
        GenerateBaseServing._get_session_id(
            SimpleNamespace(session_id="body-session", vllm_xargs={"session_id": "x"}),
            raw_req,
        )
        == "body-session"
    )
    assert (
        GenerateBaseServing._get_session_id(
            SimpleNamespace(session_id=None, vllm_xargs={"session_id": "x"}),
            raw_req,
        )
        == "hdr-session"
    )
    assert (
        GenerateBaseServing._get_session_id(
            SimpleNamespace(session_id=None, vllm_xargs={"session_id": "xargs-sess"}),
            SimpleNamespace(headers=Headers({"X-Agent-Session-ID": "agent-session"})),
        )
        == "xargs-sess"
    )

    # Starlette Headers lookup via upstream extract_trace_headers lowercases keys.
    extracted = dict(tracing_utils.extract_trace_headers(raw_headers))
    assert extracted["x-agent-session-id"] == "agent-session"
    assert extracted["x-agent-turn-id"] == "4"

    # Case 1: request.session_id (from body / X-Session-ID / vllm_xargs) wins over
    # x-agent-session-id.
    req_primary = _make_core_request(
        "req-primary", session_id="hdr-session", trace_headers=dict(extracted)
    )
    op.add_request(req_primary, prompt=None)
    assert op.request_states["req-primary"]._tpu_facts.attrs[
        "gen_ai.conversation.id"
    ] == _expected_hash(KEY1_BYTES, "hdr-session")

    # Case 2: request.session_id absent -> falls back to x-agent-session-id.
    req_fallback = _make_core_request(
        "req-fallback", session_id=None, trace_headers=dict(extracted)
    )
    op.add_request(req_fallback, prompt=None)
    assert op.request_states["req-fallback"]._tpu_facts.attrs[
        "gen_ai.conversation.id"
    ] == _expected_hash(KEY1_BYTES, "agent-session")

    # Case 3: whitespace-only request.session_id -> falls back to x-agent-session-id.
    req_blank = _make_core_request(
        "req-blank", session_id="  ", trace_headers=dict(extracted)
    )
    op.add_request(req_blank, prompt=None)
    assert op.request_states["req-blank"]._tpu_facts.attrs[
        "gen_ai.conversation.id"
    ] == _expected_hash(KEY1_BYTES, "agent-session")


def test_install_on_real_classes_and_flag_off_noop(monkeypatch):
    snap = _snapshot_patch_targets()
    try:
        # Flag off: install must touch nothing.
        monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "0")
        hooks.install_agentic_telemetry_patches()
        assert snap["trace_headers"] == tracing_utils.TRACE_HEADERS
        assert OutputProcessor.add_request is snap["op_add"]
        assert MPClient._apply_ready_response is snap["mp_ready"]
        assert AsyncLLM.__init__ is snap["async_llm_init"]
        assert vllm_tracing._REGISTERED_TRACING_BACKENDS["otel"] is snap["otel_entry"]
        assert "_tpu_agentic_patched" not in vars(OutputProcessor)

        # Flag on: installs on real upstream classes and is idempotent.
        monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
        hooks.install_agentic_telemetry_patches()
        patched_add = OutputProcessor.add_request
        headers_after_first = list(tracing_utils.TRACE_HEADERS)
        for h in hooks.AGENT_HEADERS:
            assert h in headers_after_first
        assert OutputProcessor.add_request is not snap["op_add"]
        assert MPClient._apply_ready_response is not snap["mp_ready"]
        assert DPLBAsyncMPClient.get_core_engine_for_request is not snap["dplb_choose"]
        assert DPAsyncMPClient.get_core_engine_for_request is not snap["dp_choose"]
        assert AsyncLLM.__init__ is not snap["async_llm_init"]

        # Second call is a no-op (no double-wrapping or duplicate headers).
        hooks.install_agentic_telemetry_patches()
        assert OutputProcessor.add_request is patched_add
        assert headers_after_first == tracing_utils.TRACE_HEADERS
    finally:
        _restore_patch_targets(snap)


def test_tracing_disabled_strips_agent_headers_and_emits_no_spans(installed_hooks):
    op, _ = _make_processor(tracing_enabled=False, ready=_make_ready_response())
    req = _make_core_request(
        "req-notrace",
        session_id="sess-1",
        trace_headers={
            "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "x-agent-session-id": "sess-1",
            "x-tenant-id": "t1",
        },
    )
    op.add_request(req, prompt=None)
    assert req.trace_headers == {
        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    }
    assert op.request_states["req-notrace"]._tpu_facts is None

    # Finish and abort both emit zero spans when tracing is off.
    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-notrace",
                new_token_ids=[1],
                finish_reason=FinishReason.STOP,
            )
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )
    req2 = _make_core_request("req-notrace-abort", session_id="sess-1")
    op.add_request(req2, prompt=None)
    assert op.abort_requests(["req-notrace-abort"], internal=True) == [
        "req-notrace-abort"
    ]
    assert installed_hooks.get_finished_spans() == ()


def test_real_output_processor_otel_resource_on_start_and_contextvar_isolation(
    installed_hooks,
):
    provider = trace.get_tracer_provider()
    assert isinstance(provider, TracerProvider)
    assert provider.resource.attributes["vllm.server.replica_id"] == "replica-test-0"
    assert vars(provider).get("_tpu_facts_processor_registered") is True
    # Only one _FactsSpanProcessor registered despite two init_tracer calls.
    facts_procs = [
        p
        for p in provider._active_span_processor._span_processors
        if type(p).__name__ == "_FactsSpanProcessor"
    ]
    assert len(facts_procs) == 1

    op, _ = _make_processor(ready=_make_ready_response(instance_id="srv9_dp0"))
    req = _make_core_request(
        "req-full",
        external_req_id="ext-full",
        prompt_len=300,
        session_id="sess-full",
        trace_headers={"x-agent-turn-id": "2"},
    )
    op.add_request(req, prompt=None)
    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-full",
                new_token_ids=[1, 2, 3],
                finish_reason=FinishReason.STOP,
                prefill_stats=PrefillStats(
                    num_prompt_tokens=300,
                    num_computed_tokens=44,
                    num_cached_tokens=256,
                    num_local_cached_tokens=256,
                    num_external_cached_tokens=0,
                ),
            )
        ],
        engine_core_timestamp=1_700_000_002.0,
        iteration_stats=IterationStats(),
    )

    spans = installed_hooks.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "llm_request"
    assert span.resource.attributes["vllm.server.replica_id"] == "replica-test-0"
    attrs = dict(span.attributes or {})
    # Upstream attributes stay intact alongside our 4 keys.
    assert attrs["gen_ai.usage.prompt_tokens"] == 300
    assert attrs["gen_ai.usage.completion_tokens"] == 3
    assert attrs["gen_ai.request.id"] == "ext-full"
    assert "gen_ai.latency.e2e" in attrs
    assert attrs["gen_ai.conversation.id"] == _expected_hash(KEY1_BYTES, "sess-full")
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 256
    assert attrs["vllm.session.turn_id"] == 2
    assert _parse_kv(attrs["vllm.kv"])["iid"] == "srv9_dp0"

    # ContextVar must be reset after do_tracing, even if a non-llm_request span
    # runs while staged or if ContextVars are isolated across concurrent contexts.
    assert hooks._SPAN_ATTRS.get() is None
    tracer = trace.get_tracer(__name__)
    token = hooks._SPAN_ATTRS.set({"vllm.kv": "v=1.0;dp=0;fr=stop;end"})
    try:
        with tracer.start_as_current_span("other_span"):
            pass

        def _isolated_span() -> None:
            assert hooks._SPAN_ATTRS.get() is None
            with tracer.start_as_current_span("llm_request"):
                pass

        contextvars.Context().run(_isolated_span)
    finally:
        hooks._SPAN_ATTRS.reset(token)
    assert hooks._SPAN_ATTRS.get() is None

    extra_spans = installed_hooks.get_finished_spans()[1:]
    assert len(extra_spans) == 2
    assert "vllm.kv" not in (extra_spans[0].attributes or {})
    assert "vllm.kv" not in (extra_spans[1].attributes or {})


def test_vllm_kv_grammar_all_fields_hit_limit_and_degraded(installed_hooks, key_file):
    # Rotate key file so both kid and sp are emitted.
    with open(key_file, "w", encoding="utf-8") as f:
        f.write(f"{KEY2_HEX}\n{KEY1_HEX}\n")
    hooks._HASH_KEYS = hooks._HashKeys(key_file)

    op, _ = _make_processor(
        ready=_make_ready_response(
            dp_rank=3,
            instance_id="1770000000000000000_dp3",
            block_size=128,
            effective_attention_block_size=256,
            hash_block_size=128,
            num_lookahead_tokens=4,
            decode_context_parallel_size=2,
            mamba_block_size=16,
        )
    )

    # Bypass via skip_reading_prefix_cache -> hl=0.
    sp_bypass = SamplingParams(max_tokens=8, skip_reading_prefix_cache=True)
    req_bypass = _make_core_request(
        "req-bypass",
        session_id="sess-all",
        sampling_params=sp_bypass,
        trace_headers={
            "x-agent-turn-id": "5",
            "x-agent-parent-session-id": "par-all",
            "x-agent-parent-turn-id": "2",
            "x-agent-attempt": "3",
        },
    )
    parent = ParentRequest(req_bypass)
    op.add_request(req_bypass, prompt=None, parent_req=parent, request_index=1)
    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-bypass",
                new_token_ids=[1],
                finish_reason=FinishReason.STOP,
                events=[EngineCoreEvent.new_event(EngineCoreEventType.PREEMPTED)],
                prefill_stats=PrefillStats(
                    num_prompt_tokens=256,
                    num_computed_tokens=256,
                    num_cached_tokens=0,
                    num_local_cached_tokens=0,
                    num_external_cached_tokens=0,
                ),
            )
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )

    # Prompt logprobs with prefix cache allowed -> hl=prompt_logprob_start (128).
    sp_plp = SamplingParams(
        max_tokens=4,
        prompt_logprobs=1,
        prompt_logprob_start=128,
        skip_reading_prefix_cache=False,
    )
    req_plp = _make_core_request("req-plp", sampling_params=sp_plp)
    op.add_request(req_plp, prompt=None)
    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-plp",
                new_token_ids=[2],
                finish_reason=FinishReason.STOP,
            )
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )

    # Missing ready response (e.g., InprocClient) -> ph=degraded, no bs/iid.
    op_degraded = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
    req_deg = _make_core_request("req-deg")
    op_degraded.add_request(req_deg, prompt=None)
    op_degraded.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-deg",
                new_token_ids=[3],
                finish_reason=FinishReason.STOP,
            )
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )

    spans = installed_hooks.get_finished_spans()
    assert len(spans) == 3

    kv_all = _parse_kv(dict(spans[0].attributes or {})["vllm.kv"])
    assert kv_all == {
        "v": "1.0",
        "iid": "1770000000000000000_dp3",
        "dp": "3",
        "bs": "256",
        "hbs": "128",
        "dcp": "2",
        "la": "4",
        "mb": "16",
        "loc": "0",
        "ext": "0",
        "fr": "stop",
        "pm": "1",
        "hl": "0",
        "pid": _expected_hash(KEY2_BYTES, "par-all"),
        "ptid": "2",
        "att": "3",
        "ci": "1",
        "kid": KEY2_KID,
        "sp": _expected_hash(KEY1_BYTES, "sess-all"),
    }

    kv_plp = _parse_kv(dict(spans[1].attributes or {})["vllm.kv"])
    assert kv_plp["hl"] == "128"
    # Absent keys must never default to 0.
    for absent in ("loc", "ext", "pm", "ab_pre", "att", "pid", "ptid", "ci"):
        assert absent not in kv_plp

    kv_deg = _parse_kv(dict(spans[2].attributes or {})["vllm.kv"])
    assert kv_deg["ph"] == "degraded"
    assert "bs" not in kv_deg
    assert "iid" not in kv_deg


def test_msgspec_ready_response_ranks_0_to_10_dcp_and_sanitization(installed_hooks):
    client = _make_mp_client()
    for rank in range(11):
        # Rank 10 tests unclipped _dp10; rank 2 tests DCP hbs < bs;
        # rank 3 tests bs fallback when effective_attention_block_size is None;
        # rank 4 tests hbs == bs omitted and sanitized instance_id.
        if rank == 2:
            resp = _make_ready_response(
                dp_rank=rank,
                instance_id=f"inst0_dp{rank}",
                block_size=128,
                effective_attention_block_size=256,
                hash_block_size=128,
                decode_context_parallel_size=2,
            )
        elif rank == 3:
            resp = _make_ready_response(
                dp_rank=rank,
                instance_id=f"inst0_dp{rank}",
                block_size=64,
                effective_attention_block_size=None,
            )
        elif rank == 4:
            resp = _make_ready_response(
                dp_rank=rank,
                instance_id="bad;id=with spaces_dp4",
                block_size=128,
                effective_attention_block_size=128,
                hash_block_size=128,
            )
        else:
            resp = _make_ready_response(
                dp_rank=rank,
                instance_id=f"abcde_dp{rank}",
                block_size=128,
                effective_attention_block_size=128,
            )
        client._apply_ready_response(msgspec.msgpack.encode(resp))

    facts_by_rank = vars(client)["_tpu_engine_facts"]
    assert set(facts_by_rank) == set(range(11))

    # Full _dp10 preserved without truncation or clobbering.
    kv10 = _parse_kv(f"v=1.0;{facts_by_rank[10]};fr=stop;end")
    assert kv10["iid"] == "abcde_dp10"
    assert kv10["dp"] == "10"
    assert kv10["bs"] == "128"
    assert "hbs" not in kv10 and "dcp" not in kv10

    # DCP rank: effective bs=256, hbs=128, dcp=2.
    kv2 = _parse_kv(f"v=1.0;{facts_by_rank[2]};fr=stop;end")
    assert kv2["bs"] == "256"
    assert kv2["hbs"] == "128"
    assert kv2["dcp"] == "2"

    # Fallback to raw block_size when effective_attention_block_size is None.
    kv3 = _parse_kv(f"v=1.0;{facts_by_rank[3]};fr=stop;end")
    assert kv3["bs"] == "64"

    # hbs omitted when equal to bs; illegal chars in iid sanitized.
    kv4 = _parse_kv(f"v=1.0;{facts_by_rank[4]};fr=stop;end")
    assert kv4["iid"] == "bad_id_with_spaces_dp4"
    assert "hbs" not in kv4

    # Multiproc DP sends one identical bare instance_id on every rank: suffix each
    # rank with _dp{rank} so ranks stay distinct, without doubling Ray-style IDs.
    mp_client = _make_mp_client()
    bare_iid = "1797430877878328410"
    for rank in (0, 1, 10):
        mp_client._apply_ready_response(
            msgspec.msgpack.encode(
                _make_ready_response(dp_rank=rank, instance_id=bare_iid)
            )
        )
    mp_facts = vars(mp_client)["_tpu_engine_facts"]
    kv_bare0 = _parse_kv(f"v=1.0;{mp_facts[0]};fr=stop;end")
    kv_bare1 = _parse_kv(f"v=1.0;{mp_facts[1]};fr=stop;end")
    kv_bare10 = _parse_kv(f"v=1.0;{mp_facts[10]};fr=stop;end")
    assert kv_bare0["iid"] == f"{bare_iid}_dp0"
    assert kv_bare1["iid"] == f"{bare_iid}_dp1"
    assert kv_bare10["iid"] == f"{bare_iid}_dp10"
    assert kv_bare0["iid"] != kv_bare1["iid"]

    # Empty instance_id stays omitted (never emits a bare "_dp0" suffix).
    empty_client = _make_mp_client()
    empty_client._apply_ready_response(
        msgspec.msgpack.encode(_make_ready_response(dp_rank=0, instance_id=""))
    )
    kv_empty = _parse_kv(
        f"v=1.0;{vars(empty_client)['_tpu_engine_facts'][0]};fr=stop;end"
    )
    assert "iid" not in kv_empty


def test_dplb_dp_async_and_single_engine_rank_capture(installed_hooks):
    # 1. Real DPLBAsyncMPClient: captures rank from get_core_engine_for_request
    # for both explicit data_parallel_rank (rank 10 -> 2-byte LE) and LB choice.
    dplb = object.__new__(DPLBAsyncMPClient)
    dplb.vllm_config = _make_mp_client().vllm_config
    dplb._effective_attention_block_sizes = set()
    dplb.stats_update_address = None
    dplb._kv_event_sources = {}
    dplb.coordinator_input_address = None
    dplb.coordinator_output_address = None
    ranks = list(range(11))
    dplb.core_engines = [r.to_bytes(2, "little") for r in ranks]
    dplb.lb_engines = [[0, 0, 0.0] for _ in ranks]
    dplb.engine_inflight = defaultdict(int)
    dplb.reqs_in_flight = {}
    dplb.streaming_reqs = set()
    dplb.client_count = 1
    dplb.eng_start_index = 1  # Forces first LB pick onto rank 1.
    for r in ranks:
        dplb._apply_ready_response(
            msgspec.msgpack.encode(
                _make_ready_response(dp_rank=r, instance_id=f"dplb_dp{r}")
            )
        )

    op = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
    hooks._link(op, dplb)

    req_lb = _make_core_request("req-lb")
    op.add_request(req_lb, prompt=None)
    assert op.request_states["req-lb"]._tpu_facts.dp is None
    chosen = dplb.get_core_engine_for_request(req_lb)
    assert int.from_bytes(chosen, "little") == 1
    assert op.request_states["req-lb"]._tpu_facts.dp == 1

    req_r10 = _make_core_request("req-r10", data_parallel_rank=10)
    op.add_request(req_r10, prompt=None)
    chosen10 = dplb.get_core_engine_for_request(req_r10)
    assert int.from_bytes(chosen10, "little") == 10
    assert op.request_states["req-r10"]._tpu_facts.dp == 10

    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-lb", new_token_ids=[1], finish_reason=FinishReason.STOP
            ),
            EngineCoreOutput(
                request_id="req-r10",
                new_token_ids=[2],
                finish_reason=FinishReason.STOP,
            ),
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )
    spans = installed_hooks.get_finished_spans()
    kvs = {
        dict(s.attributes or {})["gen_ai.request.id"]: _parse_kv(
            dict(s.attributes or {})["vllm.kv"]
        )
        for s in spans
    }
    assert kvs["req-lb"]["dp"] == "1" and kvs["req-lb"]["iid"] == "dplb_dp1"
    assert kvs["req-r10"]["dp"] == "10" and kvs["req-r10"]["iid"] == "dplb_dp10"

    # 2. Real DPAsyncMPClient (external LB managing >1 local rank, fixed core_engine).
    dp_ext = object.__new__(DPAsyncMPClient)
    dp_ext.vllm_config = _make_mp_client().vllm_config
    dp_ext._effective_attention_block_sizes = set()
    dp_ext.stats_update_address = None
    dp_ext._kv_event_sources = {}
    dp_ext.coordinator_input_address = None
    dp_ext.coordinator_output_address = None
    dp_ext.core_engine = (2).to_bytes(2, "little")
    for r in (2, 3):
        dp_ext._apply_ready_response(
            msgspec.msgpack.encode(
                _make_ready_response(dp_rank=r, instance_id=f"ext_dp{r}")
            )
        )
    op_ext = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
    hooks._link(op_ext, dp_ext)
    req_ext = _make_core_request("req-ext")
    op_ext.add_request(req_ext, prompt=None)
    assert dp_ext.get_core_engine_for_request(req_ext) == dp_ext.core_engine
    assert op_ext.request_states["req-ext"]._tpu_facts.dp == 2

    # 3. Single-engine static dp set directly in add_request.
    op_single, _ = _make_processor(
        ready=_make_ready_response(dp_rank=0, instance_id="single_dp0")
    )
    req_s = _make_core_request("req-single")
    op_single.add_request(req_s, prompt=None)
    assert op_single.request_states["req-single"]._tpu_facts.dp == 0


def test_add_request_n3_shared_trace_headers_copy_safety(installed_hooks):
    op, _ = _make_processor(ready=_make_ready_response())
    shared_headers = {
        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "tracestate": "congo=t61rcWkgMzE",
        "x-agent-session-id": "shared-sess",
        "x-agent-turn-id": "7",
        "x-tenant-id": "shared-tenant",
    }
    base_req = _make_core_request(
        "parent-n3",
        external_req_id="ext-n3",
        sampling_params=SamplingParams(n=3, max_tokens=8),
        trace_headers=shared_headers,
    )
    # Mirror AsyncLLM.generate n>1 shallow-copy fan-out.
    parent = ParentRequest(base_req)
    children: list[EngineCoreRequest] = []
    for idx in range(3):
        child_id, child_params = parent.get_child_info(idx)
        child_req = base_req if idx == 2 else copy.copy(base_req)
        child_req.request_id = child_id
        child_req.sampling_params = child_params
        children.append(child_req)

    for idx, child_req in enumerate(children):
        op.add_request(child_req, prompt=None, parent_req=parent, request_index=idx)

    # Original shared dict must not have been mutated in place.
    assert "x-agent-session-id" in shared_headers
    assert "x-tenant-id" in shared_headers

    expected_cid = _expected_hash(KEY1_BYTES, "shared-sess", "shared-tenant")
    for idx, child_req in enumerate(children):
        # Every child sent to ZMQ has zero agent headers and keeps W3C headers.
        assert child_req.trace_headers == {
            "traceparent": shared_headers["traceparent"],
            "tracestate": shared_headers["tracestate"],
        }
        # Every child captured session, turn, and choice index.
        facts = op.request_states[child_req.request_id]._tpu_facts
        assert facts.attrs["gen_ai.conversation.id"] == expected_cid
        assert facts.attrs["vllm.session.turn_id"] == 7
        assert f"ci={idx}" in facts.tail


def test_abort_spans_pre_output_mid_decode_n3_stop_string_and_arrival_error(
    installed_hooks,
):
    op, _ = _make_processor(ready=_make_ready_response(instance_id="ab0_dp0"))
    trace_id_hex = "11111111111111112222222222222222"
    tp = f"00-{trace_id_hex}-3333333333333333-01"

    # (a) Pre-output abort: ab_pre=1, no loc/ext, no cache_read, traceparent preserved.
    req_pre = _make_core_request(
        "req-pre",
        external_req_id="ext-pre",
        prompt_len=200,
        session_id="sess-ab",
        trace_headers={"traceparent": tp, "x-agent-turn-id": "1"},
    )
    op.add_request(req_pre, prompt=None)
    assert op.abort_requests(["ext-pre"], internal=False) == ["req-pre"]

    # (b) Mid-decode abort: after first output + 2 tokens -> has loc/ext & cache_read.
    req_mid = _make_core_request(
        "req-mid",
        external_req_id="ext-mid",
        prompt_len=256,
        session_id="sess-ab",
        trace_headers={"x-agent-turn-id": "2"},
    )
    op.add_request(req_mid, prompt=None)
    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-mid",
                new_token_ids=[11, 12],
                finish_reason=None,
                prefill_stats=PrefillStats(
                    num_prompt_tokens=256,
                    num_computed_tokens=128,
                    num_cached_tokens=128,
                    num_local_cached_tokens=128,
                    num_external_cached_tokens=0,
                ),
            )
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )
    assert op.abort_requests(["req-mid"], internal=True) == ["req-mid"]

    # (c1) n=3 aborted via parent internal ID (upstream recurses into abort_requests).
    base_a = _make_core_request(
        "par-int",
        external_req_id="ext-par-int",
        sampling_params=SamplingParams(n=3, max_tokens=8),
        session_id="sess-ab",
    )
    parent_a = ParentRequest(base_a)
    for idx in range(3):
        cid, cparams = parent_a.get_child_info(idx)
        creq = base_a if idx == 2 else copy.copy(base_a)
        creq.request_id = cid
        creq.sampling_params = cparams
        op.add_request(creq, prompt=None, parent_req=parent_a, request_index=idx)
    aborted_a = op.abort_requests(["par-int"], internal=True)
    assert len(aborted_a) == 3

    # (c2) n=3 aborted via external ID.
    base_b = _make_core_request(
        "par-ext",
        external_req_id="ext-par-ext",
        sampling_params=SamplingParams(n=3, max_tokens=8),
        session_id="sess-ab",
    )
    parent_b = ParentRequest(base_b)
    for idx in range(3):
        cid, cparams = parent_b.get_child_info(idx)
        creq = base_b if idx == 2 else copy.copy(base_b)
        creq.request_id = cid
        creq.sampling_params = cparams
        op.add_request(creq, prompt=None, parent_req=parent_b, request_index=idx)
    aborted_b = op.abort_requests(["ext-par-ext"], internal=False)
    assert len(aborted_b) == 3

    # (d) Stop-string finish -> reqs_to_abort -> subsequent abort_requests:
    # must emit exactly 1 span with fr=stop (NOT fr=None) and 0 abort dupes.
    req_stop = _make_core_request(
        "req-stopstr", external_req_id="ext-stopstr", session_id="sess-ab"
    )
    op.add_request(req_stop, prompt=None)
    op.request_states["req-stopstr"].detokenizer = _StopStringDetokenizer()
    out_stop = op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-stopstr",
                new_token_ids=[99],
                finish_reason=None,
                prefill_stats=PrefillStats(
                    num_prompt_tokens=256,
                    num_computed_tokens=256,
                    num_cached_tokens=0,
                    num_local_cached_tokens=0,
                    num_external_cached_tokens=0,
                ),
            )
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )
    assert out_stop.reqs_to_abort == ["req-stopstr"]
    assert op.abort_requests(out_stop.reqs_to_abort, internal=True) == []

    # (e) Arrival-rejected error: 0 spans.
    req_err = _make_core_request("req-err", external_req_id="ext-err")
    queue = RequestOutputCollector(req_err.sampling_params.output_kind, "req-err")
    op.add_request(req_err, prompt=None, queue=queue)
    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-err",
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                error=RequestError(code="engine_paused", message="paused"),
            )
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )
    op.abort_requests(["req-err"], internal=True)

    # (f) log_stats=False: abort emits 0 spans without crashing.
    op_nostats, _ = _make_processor(log_stats=False, ready=_make_ready_response())
    op_nostats.add_request(_make_core_request("req-nostats"), prompt=None)
    assert op_nostats.abort_requests(["req-nostats"], internal=True) == ["req-nostats"]

    # Verify every emitted span.
    spans = installed_hooks.get_finished_spans()
    # Expected: 1 pre + 1 mid + 3 par-int + 3 par-ext + 1 stopstr = 9 spans.
    assert len(spans) == 9
    by_ext: dict[str, list[Any]] = defaultdict(list)
    for s in spans:
        by_ext[dict(s.attributes or {})["gen_ai.request.id"]].append(s)

    # Pre-output abort checks.
    pre_span = by_ext["ext-pre"][0]
    assert f"{pre_span.context.trace_id:032x}" == trace_id_hex
    pre_attrs = dict(pre_span.attributes or {})
    assert "gen_ai.usage.cache_read.input_tokens" not in pre_attrs
    assert pre_attrs["gen_ai.usage.prompt_tokens"] == 200
    assert pre_attrs["gen_ai.usage.completion_tokens"] == 0
    pre_kv = _parse_kv(pre_attrs["vllm.kv"])
    assert pre_kv["fr"] == "abort"
    assert pre_kv["ab_pre"] == "1"
    assert "loc" not in pre_kv and "ext" not in pre_kv

    # Mid-decode abort checks.
    mid_attrs = dict(by_ext["ext-mid"][0].attributes or {})
    assert mid_attrs["gen_ai.usage.cache_read.input_tokens"] == 128
    assert mid_attrs["gen_ai.usage.completion_tokens"] == 2
    mid_kv = _parse_kv(mid_attrs["vllm.kv"])
    assert mid_kv["fr"] == "abort"
    assert "ab_pre" not in mid_kv
    assert mid_kv["loc"] == "128" and mid_kv["ext"] == "0"

    # n=3 parent abort checks (both internal and external): exact 1 span per child.
    for ext_name in ("ext-par-int", "ext-par-ext"):
        assert len(by_ext[ext_name]) == 3
        cis = {
            _parse_kv(dict(s.attributes or {})["vllm.kv"])["ci"]
            for s in by_ext[ext_name]
        }
        assert cis == {"0", "1", "2"}

    # Stop-string finish: exactly 1 span, fr=stop.
    assert len(by_ext["ext-stopstr"]) == 1
    stop_kv = _parse_kv(dict(by_ext["ext-stopstr"][0].attributes or {})["vllm.kv"])
    assert stop_kv["fr"] == "stop"

    # Arrival-rejected and no-stats: 0 spans.
    assert "ext-err" not in by_ext
    assert "req-nostats" not in by_ext


def test_key_file_fail_closed_formats_rotation_and_reload_interval(
    installed_hooks, monkeypatch, tmp_path
):
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    # 1. Missing file -> fail closed: no conversation.id, no pid, ph=nokey.
    missing = str(tmp_path / "does-not-exist.key")
    hooks._HASH_KEYS = hooks._HashKeys(missing)
    op, _ = _make_processor(ready=_make_ready_response())
    req_nokey = _make_core_request(
        "req-nokey",
        session_id="secret-sess",
        trace_headers={"x-agent-parent-session-id": "secret-parent"},
    )
    op.add_request(req_nokey, prompt=None)
    attrs_nokey = hooks._span_attributes(
        op, op.request_states["req-nokey"], FinishReason.STOP, False
    )
    assert "gen_ai.conversation.id" not in attrs_nokey
    kv_nokey = _parse_kv(attrs_nokey["vllm.kv"])
    assert kv_nokey["ph"] == "nokey"
    assert "pid" not in kv_nokey and "kid" not in kv_nokey
    assert "secret-sess" not in repr(attrs_nokey)
    assert "secret-parent" not in repr(attrs_nokey)

    # 2. Short (<32 B) and oversized (>64 B) keys fail closed.
    kpath = tmp_path / "rotate.key"
    for bad in ("aa" * 16, "bb" * 65, "not-valid-key!!!"):
        kpath.write_text(f"{bad}\n", encoding="utf-8")
        hk = hooks._HashKeys(str(kpath))
        hk.refresh()
        assert hk.current is None and hk.kid is None

    # 3. Leading blank line + base64 current key works; reload respects 10 s interval.
    k1_b64 = base64.b64encode(KEY1_BYTES).decode("ascii")
    kpath.write_text(f"\n\n{k1_b64}\n", encoding="utf-8")
    hooks._HASH_KEYS = hooks._HashKeys(str(kpath))

    req1 = _make_core_request("req-k1", session_id="sess-rot")
    op.add_request(req1, prompt=None)
    attrs1 = hooks._span_attributes(
        op, op.request_states["req-k1"], FinishReason.STOP, False
    )
    assert attrs1["gen_ai.conversation.id"] == _expected_hash(KEY1_BYTES, "sess-rot")
    kv1 = _parse_kv(attrs1["vllm.kv"])
    assert kv1["kid"] == KEY1_KID and "sp" not in kv1

    # Rotate file to [KEY2, KEY1], advance only 5 s -> cached KEY1 still used.
    kpath.write_text(f"{KEY2_HEX}\n{KEY1_HEX}\n", encoding="utf-8")
    now[0] += 5.0
    req_cached = _make_core_request("req-cached", session_id="sess-rot")
    op.add_request(req_cached, prompt=None)
    assert op.request_states["req-cached"]._tpu_facts.attrs[
        "gen_ai.conversation.id"
    ] == _expected_hash(KEY1_BYTES, "sess-rot")

    # Advance past 10 s -> reloads [KEY2, KEY1], emits kid=KEY2_KID and sp=KEY1 hash.
    now[0] += 6.0
    req2 = _make_core_request("req-k2", session_id="sess-rot")
    op.add_request(req2, prompt=None)
    attrs2 = hooks._span_attributes(
        op, op.request_states["req-k2"], FinishReason.STOP, False
    )
    assert attrs2["gen_ai.conversation.id"] == _expected_hash(KEY2_BYTES, "sess-rot")
    kv2 = _parse_kv(attrs2["vllm.kv"])
    assert kv2["kid"] == KEY2_KID
    assert kv2["sp"] == _expected_hash(KEY1_BYTES, "sess-rot")


def test_prefill_stats_retained_past_first_step_and_preemptions_recorded(
    installed_hooks,
):
    op, _ = _make_processor(ready=_make_ready_response(instance_id="pm0_dp0"))
    req = _make_core_request("req-multi", prompt_len=640, session_id="sess-pm")
    op.add_request(req, prompt=None)

    # Step 1: PrefillStats arrives (local=384, external=128); request stays running.
    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-multi",
                new_token_ids=[10],
                finish_reason=None,
                prefill_stats=PrefillStats(
                    num_prompt_tokens=640,
                    num_computed_tokens=128,
                    num_cached_tokens=512,
                    num_local_cached_tokens=384,
                    num_external_cached_tokens=128,
                ),
            )
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )

    # Step 2: prefill_stats is None; two PREEMPTED events arrive.
    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-multi",
                new_token_ids=[11],
                finish_reason=None,
                events=[
                    EngineCoreEvent.new_event(EngineCoreEventType.PREEMPTED),
                    EngineCoreEvent.new_event(EngineCoreEventType.PREEMPTED),
                ],
            )
        ],
        engine_core_timestamp=1_700_000_002.0,
        iteration_stats=IterationStats(),
    )

    # Step 3: final output without prefill_stats.
    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-multi",
                new_token_ids=[12],
                finish_reason=FinishReason.LENGTH,
            )
        ],
        engine_core_timestamp=1_700_000_003.0,
        iteration_stats=IterationStats(),
    )

    spans = installed_hooks.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 512
    assert attrs["gen_ai.usage.completion_tokens"] == 3
    kv = _parse_kv(attrs["vllm.kv"])
    assert kv["loc"] == "384"
    assert kv["ext"] == "128"
    assert kv["pm"] == "2"
    assert kv["fr"] == "length"


def test_async_llm_init_wrapper_links_output_processor_and_engine_core(monkeypatch):
    snap = _snapshot_patch_targets()
    try:
        op = OutputProcessor(tokenizer=None, log_stats=True, tracing_enabled=True)
        client = _make_mp_client()

        def fake_init(self) -> None:
            self.output_processor = op
            self.engine_core = client

        AsyncLLM.__init__ = fake_init  # type: ignore[method-assign]
        monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
        hooks.install_agentic_telemetry_patches()

        inst = AsyncLLM()  # type: ignore[call-arg]
        assert inst.output_processor is op
        assert inst.engine_core is client
        assert op._tpu_engine_facts is vars(client)["_tpu_engine_facts"]
        assert client._tpu_output_processor is op
    finally:
        _restore_patch_targets(snap)


def test_resolve_replica_id_hostname_fallback_and_header_int_validation(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_REPLICA_ID", raising=False)
    monkeypatch.setattr(hooks.socket, "gethostname", lambda: "tpu-host-42")
    assert hooks._resolve_replica_id() == "tpu-host-42"

    assert hooks._header_int({"x-agent-turn-id": " 42 "}, "x-agent-turn-id") == 42
    for bad in ("", "   ", "-1", "abc", "12.3", "\u0661\u0662", "1" * 10):
        assert hooks._header_int({"x-agent-turn-id": bad}, "x-agent-turn-id") is None


def test_hash_keys_warns_when_line2_rotation_key_is_invalid(tmp_path, monkeypatch):
    key_file = tmp_path / "keys"
    key_file.write_text(f"{KEY1_HEX}\nnot-a-valid-key\n", encoding="utf-8")
    warned: list[str] = []
    monkeypatch.setattr(
        hooks.logger, "warning_once", lambda msg, *a: warned.append(msg)
    )
    hk = hooks._HashKeys(str(key_file))
    hk.refresh()
    assert hk.current == KEY1_BYTES
    assert hk.kid == KEY1_KID
    assert hk.previous is None
    assert any("line 2" in m for m in warned)


def test_pre_prefill_error_omits_cache_read_while_remote_prefill_keeps_it(
    installed_hooks,
):
    op, _ = _make_processor(ready=_make_ready_response())

    # Pre-prefill FinishReason.ERROR (no PrefillStats received): must omit
    # cache_read instead of reporting a misleading 0.
    req_err = _make_core_request("req-pre-err")
    op.add_request(req_err, prompt=None)
    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-pre-err",
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
            )
        ],
        engine_core_timestamp=1_700_000_001.0,
        iteration_stats=IterationStats(),
    )

    # Remote prefill sets req_state.remote_prefill_cached_tokens without
    # PrefillStats: cache_read must still be emitted.
    req_remote = _make_core_request(
        "req-remote-prefill",
        sampling_params=SamplingParams(
            max_tokens=16,
            extra_args={
                "kv_transfer_params": {
                    "do_remote_prefill": True,
                    "remote_prefill_cached_tokens": 512,
                }
            },
        ),
    )
    op.add_request(req_remote, prompt=None)
    op.process_outputs(
        [
            EngineCoreOutput(
                request_id="req-remote-prefill",
                new_token_ids=[10],
                finish_reason=FinishReason.STOP,
            )
        ],
        engine_core_timestamp=1_700_000_002.0,
        iteration_stats=IterationStats(),
    )

    by_id = {
        (s.attributes or {})["gen_ai.request.id"]: dict(s.attributes or {})
        for s in installed_hooks.get_finished_spans()
    }
    err_attrs = by_id["req-pre-err"]
    assert "gen_ai.usage.cache_read.input_tokens" not in err_attrs
    err_kv = _parse_kv(err_attrs["vllm.kv"])
    assert err_kv["fr"] == "error"
    assert "loc" not in err_kv
    assert "ext" not in err_kv

    remote_attrs = by_id["req-remote-prefill"]
    assert remote_attrs["gen_ai.usage.cache_read.input_tokens"] == 512
    remote_kv = _parse_kv(remote_attrs["vllm.kv"])
    assert remote_kv["fr"] == "stop"
