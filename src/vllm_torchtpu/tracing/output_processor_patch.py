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
"""Request-level OpenTelemetry patch on vLLM's ``OutputProcessor``.

Wraps ``add_request``, ``abort_requests``, and ``do_tracing`` to enrich
API-server ``llm_request`` spans with OTel status, resolved finish reasons,
cache token counts, preemption count, optional spec-decode and corruption
fields, client-abort spans, ``--disable-log-stats`` tolerance, and
zero/negative latency guards. Zero per-step hot-path (``process_outputs``)
hooks.

On the normal scheduled path with valid non-negative timestamps, ``do_tracing``
calls upstream ``OutputProcessor.do_tracing`` (``vllm/v1/engine/output_processor.py``
at v0.34.0) while an idempotent ``SpanProcessor`` attaches the extra attributes
and ``StatusCode.ERROR`` without clobbering sibling span processors (e.g.
``vllm.kv`` / ``gen_ai.conversation.id``). It falls back to
``vllm.tracing.instrument_manual`` only when ``req_state.stats`` or
``iteration_stats`` is ``None`` (where stock ``do_tracing`` asserts) or when
unscheduled / zero timestamps would cause stock ``do_tracing`` to emit negative
latencies, preserving the ``vllm.tracing.otel`` instrumentation scope and the
configured OTel sampler on every path.
"""

from __future__ import annotations

import contextvars
import functools
import time
from collections.abc import Iterable
from typing import Any

from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.trace import SpanKind, Status, StatusCode

from vllm_torchtpu.tracing.otel import (
    extract_trace_span_context,
    get_active_sdk_tracer_provider,
)

_PATCHED_ATTR = "_vllm_torchtpu_request_tracing_patched"
_PROCESSOR_MARKER = "_vllm_torchtpu_request_span_processor_registered"
_NS_PER_S = 1e9

# (extra_attributes, is_error) staged around `orig_do_tracing` / `instrument_manual`.
_PENDING_SPAN_ENRICHMENT: contextvars.ContextVar[tuple[dict[str, Any], bool] | None] = (
    contextvars.ContextVar("_vllm_torchtpu_pending_span_enrichment", default=None)
)


class _RequestSpanEnrichmentProcessor(SpanProcessor):
    """Applies staged request-level attributes and error status to ``llm_request``."""

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        pending = _PENDING_SPAN_ENRICHMENT.get()
        if pending is None or span.name != "llm_request":
            return
        attrs, is_error = pending
        if attrs:
            existing = getattr(span, "attributes", None) or {}
            for key, value in attrs.items():
                if key not in existing:
                    span.set_attribute(key, value)
        if is_error:
            span.set_status(Status(StatusCode.ERROR))


def _ensure_enrichment_processor(provider: TracerProvider) -> None:
    if _PROCESSOR_MARKER not in vars(provider):
        provider.add_span_processor(_RequestSpanEnrichmentProcessor())
        vars(provider)[_PROCESSOR_MARKER] = True


def _is_already_emitted(req_state: Any) -> bool:
    if getattr(req_state, "_trace_emitted", False):
        return True
    tpu_facts = getattr(req_state, "_tpu_facts", None)
    return bool(tpu_facts is not None and getattr(tpu_facts, "emitted", False))


def _mark_emitted(req_state: Any) -> None:
    req_state._trace_emitted = True
    tpu_facts = getattr(req_state, "_tpu_facts", None)
    if tpu_facts is not None:
        tpu_facts.emitted = True


def _collect_abort_candidates(
    processor: Any, req_ids: list[str], internal: bool
) -> dict[str, Any]:
    """Resolves candidate ``RequestState`` objects in O(|aborted|)."""
    candidates: dict[str, Any] = {}
    request_states = processor.request_states
    parent_requests = processor.parent_requests

    def _add_internal(internal_id: str) -> None:
        state = request_states.get(internal_id)
        if state is not None:
            candidates[internal_id] = state
            return
        parent = parent_requests.get(internal_id)
        if parent is not None:
            for child_id in parent.child_requests:
                child_state = request_states.get(child_id)
                if child_state is not None:
                    candidates[child_id] = child_state

    if internal:
        for rid in req_ids:
            _add_internal(rid)
    else:
        for rid in req_ids:
            for internal_id in processor.external_req_ids.get(rid, ()):
                _add_internal(internal_id)
    return candidates


def _resolve_monotonic_window_ns(
    req_state: Any, *, now_wall_ns: int, now_mono_ns: int
) -> tuple[int, int]:
    arrival_wall_ns = getattr(req_state, "_arrival_wall_ns", None)
    if arrival_wall_ns is None:
        stats = req_state.stats
        arrival_wall_ns = (
            int(stats.arrival_time * _NS_PER_S) if stats is not None else now_wall_ns
        )
    arrival_mono_ns = getattr(req_state, "_arrival_mono_ns", None)
    if arrival_mono_ns is not None:
        return arrival_wall_ns, arrival_wall_ns + max(0, now_mono_ns - arrival_mono_ns)
    return arrival_wall_ns, max(arrival_wall_ns, now_wall_ns)


def _has_valid_upstream_latencies(
    metrics: Any, iteration_stats: Any, completion_tokens: int
) -> bool:
    """True when stock ``OutputProcessor.do_tracing`` emits non-negative latencies."""
    raw_e2e = iteration_stats.iteration_timestamp - metrics.arrival_time
    queued_ts = metrics.queued_ts
    scheduled_ts = metrics.scheduled_ts
    first_token_ts = metrics.first_token_ts
    last_token_ts = metrics.last_token_ts
    return bool(
        raw_e2e >= 0
        and queued_ts > 0
        and scheduled_ts >= queued_ts
        and first_token_ts >= scheduled_ts
        and last_token_ts >= first_token_ts
        and completion_tokens > 0
        and metrics.first_token_latency >= 0
    )


def _build_extra_attributes(
    req_state: Any, finish_reason: Any, metrics: Any | None
) -> dict[str, Any]:
    """Builds request-level enrichment attributes added beyond stock vLLM."""
    attributes: dict[str, Any] = {
        "vllm.request.id": req_state.request_id,
        "gen_ai.response.finish_reasons": [str(finish_reason)],
        "gen_ai.usage.cache_creation.input_tokens": (
            req_state.num_cache_creation_tokens
        ),
    }
    # When agentic telemetry (`_tpu_facts`) is active, defer cache_read so its
    # known-vs-unknown omission contract stays authoritative; otherwise omit
    # cache_read while still prefilling (before prompt cache counts settle).
    if getattr(req_state, "_tpu_facts", None) is None and not req_state.is_prefilling:
        attributes["gen_ai.usage.cache_read.input_tokens"] = req_state.num_cached_tokens

    if metrics is not None:
        attributes["vllm.request.num_preemptions"] = metrics.num_preemptions
        if metrics.is_corrupted:
            attributes["vllm.request.is_corrupted"] = True

    spec_decode = req_state.spec_decode_metrics
    if spec_decode is not None:
        spec_dict = spec_decode.to_dict()
        attributes["vllm.usage.draft_tokens"] = int(spec_dict["num_draft_tokens"])
        attributes["vllm.usage.accepted_draft_tokens"] = int(
            spec_dict["num_accepted_draft_tokens"]
        )
    return attributes


def patch_output_processor_tracing() -> None:
    """Installs the request-level tracing patch on ``OutputProcessor`` (idempotent)."""
    from vllm.tracing import SpanAttributes, instrument_manual
    from vllm.v1.engine import FinishReason
    from vllm.v1.engine.output_processor import OutputProcessor

    if getattr(OutputProcessor.do_tracing, _PATCHED_ATTR, False):
        return

    error_reasons = (FinishReason.ERROR, FinishReason.ABORT)
    orig_add_request = OutputProcessor.add_request
    orig_abort_requests = OutputProcessor.abort_requests
    orig_do_tracing = OutputProcessor.do_tracing

    def _emit_fallback_llm_request_span(
        *,
        provider: TracerProvider,
        req_state: Any,
        finish_reason: Any,
        trace_context: Any,
        iteration_stats: Any | None,
        now_wall_ns: int,
        now_mono_ns: int,
    ) -> None:
        _ensure_enrichment_processor(provider)
        metrics = req_state.stats
        if metrics is not None:
            completion_tokens = metrics.num_generation_tokens
        elif req_state.detokenizer is not None:
            completion_tokens = req_state.detokenizer.num_output_tokens()
        else:
            completion_tokens = 0

        attributes: dict[str, Any] = {
            SpanAttributes.GEN_AI_REQUEST_ID: req_state.external_req_id,
            SpanAttributes.GEN_AI_USAGE_PROMPT_TOKENS: req_state.prompt_len,
            SpanAttributes.GEN_AI_USAGE_COMPLETION_TOKENS: completion_tokens,
            **_build_extra_attributes(req_state, finish_reason, metrics),
        }

        if metrics is not None and iteration_stats is not None:
            arrival_wall_ns = int(metrics.arrival_time * _NS_PER_S)
            raw_e2e = iteration_stats.iteration_timestamp - metrics.arrival_time
            if raw_e2e >= 0:
                attributes[SpanAttributes.GEN_AI_LATENCY_E2E] = raw_e2e
                end_time_ns = arrival_wall_ns + int(raw_e2e * _NS_PER_S)
            else:
                end_time_ns = arrival_wall_ns
        else:
            arrival_wall_ns, end_time_ns = _resolve_monotonic_window_ns(
                req_state, now_wall_ns=now_wall_ns, now_mono_ns=now_mono_ns
            )
            attributes[SpanAttributes.GEN_AI_LATENCY_E2E] = (
                end_time_ns - arrival_wall_ns
            ) / _NS_PER_S

        if metrics is not None:
            queued_ts = metrics.queued_ts
            scheduled_ts = metrics.scheduled_ts
            first_token_ts = metrics.first_token_ts
            last_token_ts = metrics.last_token_ts

            if queued_ts > 0 and scheduled_ts > 0 and scheduled_ts >= queued_ts:
                attributes[SpanAttributes.GEN_AI_LATENCY_TIME_IN_QUEUE] = (
                    scheduled_ts - queued_ts
                )
            if (
                scheduled_ts > 0
                and first_token_ts > 0
                and first_token_ts >= scheduled_ts
            ):
                attributes[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_PREFILL] = (
                    first_token_ts - scheduled_ts
                )
            if (
                scheduled_ts > 0
                and completion_tokens > 0
                and first_token_ts > 0
                and last_token_ts > 0
                and last_token_ts >= first_token_ts
            ):
                attributes[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_DECODE] = (
                    last_token_ts - first_token_ts
                )
            if scheduled_ts > 0 and last_token_ts > 0 and last_token_ts >= scheduled_ts:
                attributes[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_INFERENCE] = (
                    last_token_ts - scheduled_ts
                )
            if (
                scheduled_ts > 0
                and completion_tokens > 0
                and metrics.first_token_latency >= 0
            ):
                attributes[SpanAttributes.GEN_AI_LATENCY_TIME_TO_FIRST_TOKEN] = (
                    metrics.first_token_latency
                )

        for value, attr_name in (
            (req_state.top_p, SpanAttributes.GEN_AI_REQUEST_TOP_P),
            (req_state.max_tokens_param, SpanAttributes.GEN_AI_REQUEST_MAX_TOKENS),
            (req_state.temperature, SpanAttributes.GEN_AI_REQUEST_TEMPERATURE),
            (req_state.n, SpanAttributes.GEN_AI_REQUEST_N),
        ):
            if value:
                attributes[attr_name] = value

        token = _PENDING_SPAN_ENRICHMENT.set(({}, finish_reason in error_reasons))
        try:
            instrument_manual(
                span_name="llm_request",
                start_time=arrival_wall_ns,
                end_time=max(end_time_ns, arrival_wall_ns),
                attributes=attributes,
                context=trace_context,
                kind=SpanKind.SERVER,
            )
        finally:
            _PENDING_SPAN_ENRICHMENT.reset(token)

    @functools.wraps(orig_add_request)
    def add_request(
        self: OutputProcessor,
        request: Any,
        prompt: str | None,
        parent_req: Any = None,
        request_index: int = 0,
        queue: Any = None,
    ) -> None:
        if not self.tracing_enabled:
            return orig_add_request(
                self, request, prompt, parent_req, request_index, queue
            )
        is_new = request.request_id not in self.request_states
        orig_add_request(self, request, prompt, parent_req, request_index, queue)
        if is_new:
            req_state: Any = self.request_states.get(request.request_id)
            if req_state is not None:
                req_state._trace_headers = request.trace_headers
                req_state._arrival_wall_ns = int(request.arrival_time * _NS_PER_S)
                req_state._arrival_mono_ns = time.perf_counter_ns()
        return None

    @functools.wraps(orig_abort_requests)
    def abort_requests(
        self: OutputProcessor,
        request_ids: Iterable[str],
        internal: bool,
    ) -> list[str]:
        if not self.tracing_enabled:
            return orig_abort_requests(self, request_ids, internal)
        provider = get_active_sdk_tracer_provider()
        if provider is None:
            return orig_abort_requests(self, request_ids, internal)
        req_ids = list(request_ids)
        if not req_ids:
            return orig_abort_requests(self, req_ids, internal)
        candidates = _collect_abort_candidates(self, req_ids, internal)
        aborted_ids = orig_abort_requests(self, req_ids, internal)
        if not candidates or not aborted_ids:
            return aborted_ids
        now_mono_ns = time.perf_counter_ns()
        now_wall_ns = time.time_ns()
        for aborted_id in aborted_ids:
            req_state: Any = candidates.get(aborted_id)
            if req_state is None or _is_already_emitted(req_state):
                continue
            _mark_emitted(req_state)
            trace_ctx, _ = extract_trace_span_context(
                getattr(req_state, "_trace_headers", None)
            )
            _emit_fallback_llm_request_span(
                provider=provider,
                req_state=req_state,
                finish_reason=FinishReason.ABORT,
                trace_context=trace_ctx,
                iteration_stats=None,
                now_wall_ns=now_wall_ns,
                now_mono_ns=now_mono_ns,
            )
        return aborted_ids

    @functools.wraps(orig_do_tracing)
    def do_tracing(
        self: OutputProcessor,
        engine_core_output: Any,
        req_state: Any,
        iteration_stats: Any,
    ) -> None:
        if _is_already_emitted(req_state):
            return
        provider = get_active_sdk_tracer_provider()
        if provider is None:
            return

        finish_reason = None
        if (
            iteration_stats is not None
            and iteration_stats.finished_requests
            and iteration_stats.finished_requests[-1].request_id
            == req_state.external_req_id
        ):
            finish_reason = iteration_stats.finished_requests[-1].finish_reason
        if finish_reason is None:
            raw_reason = engine_core_output.finish_reason
            finish_reason = FinishReason.STOP if raw_reason is None else raw_reason

        metrics = req_state.stats
        if (
            metrics is not None
            and iteration_stats is not None
            and _has_valid_upstream_latencies(
                metrics, iteration_stats, metrics.num_generation_tokens
            )
        ):
            _ensure_enrichment_processor(provider)
            extra_attrs = _build_extra_attributes(req_state, finish_reason, metrics)
            saved_headers = getattr(req_state, "_trace_headers", None)
            patched_headers = False
            if engine_core_output.trace_headers is None and saved_headers:
                engine_core_output.trace_headers = saved_headers
                patched_headers = True
            token = _PENDING_SPAN_ENRICHMENT.set(
                (extra_attrs, finish_reason in error_reasons)
            )
            try:
                orig_do_tracing(self, engine_core_output, req_state, iteration_stats)
            finally:
                _PENDING_SPAN_ENRICHMENT.reset(token)
                if patched_headers:
                    engine_core_output.trace_headers = None
            _mark_emitted(req_state)
            return

        _mark_emitted(req_state)
        trace_headers = engine_core_output.trace_headers or getattr(
            req_state, "_trace_headers", None
        )
        trace_ctx, _ = extract_trace_span_context(trace_headers)
        _emit_fallback_llm_request_span(
            provider=provider,
            req_state=req_state,
            finish_reason=finish_reason,
            trace_context=trace_ctx,
            iteration_stats=iteration_stats,
            now_wall_ns=time.time_ns(),
            now_mono_ns=time.perf_counter_ns(),
        )

    setattr(add_request, _PATCHED_ATTR, True)
    setattr(abort_requests, _PATCHED_ATTR, True)
    setattr(do_tracing, _PATCHED_ATTR, True)

    OutputProcessor.add_request = add_request  # type: ignore[method-assign]
    OutputProcessor.abort_requests = abort_requests  # type: ignore[method-assign]
    OutputProcessor.do_tracing = do_tracing  # type: ignore[method-assign]
