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
"""Minimal 3-method OpenTelemetry patch on vLLM's ``OutputProcessor``.

Wraps ``add_request``, ``abort_requests``, and ``do_tracing`` to emit L1
``llm_request`` spans with OTel status, resolved finish reasons, cache token
counts, preemption count, optional spec-decode and corruption fields,
client-abort spans, ``--disable-log-stats`` tolerance, and zero/negative
latency guards. Zero per-step hot-path (``process_outputs``) hooks.

Pinned to vLLM v0.34.0; remove once upstream vLLM supports these natively.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Iterable
from typing import Any

from vllm_torchtpu.tracing.otel import (
    emit_completed_span,
    extract_trace_span_context,
    get_active_sdk_tracer_provider,
)

_PATCHED_ATTR = "_vllm_torchtpu_l1_tracing_patched"
_INSTRUMENTATION_NAME = "vllm_torchtpu.tracing.output_processor"
_NS_PER_S = 1e9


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


def _is_unsampled_span_context(span_ctx: Any) -> bool:
    return bool(
        span_ctx is not None and span_ctx.is_valid and not span_ctx.trace_flags.sampled
    )


def patch_output_processor_tracing() -> None:
    """Installs the 3-method L1 tracing patch on ``OutputProcessor`` (idempotent)."""
    from vllm.tracing import SpanAttributes, SpanKind
    from vllm.v1.engine import FinishReason
    from vllm.v1.engine.output_processor import OutputProcessor

    if getattr(OutputProcessor.do_tracing, _PATCHED_ATTR, False):
        return

    error_reasons = (FinishReason.ERROR, FinishReason.ABORT)
    orig_add_request = OutputProcessor.add_request
    orig_abort_requests = OutputProcessor.abort_requests
    orig_do_tracing = OutputProcessor.do_tracing

    def _emit_llm_request_span(
        *,
        provider: Any,
        req_state: Any,
        finish_reason: Any,
        trace_context: Any,
        iteration_stats: Any | None,
        now_wall_ns: int,
        now_mono_ns: int,
    ) -> None:
        metrics = req_state.stats
        if metrics is not None:
            completion_tokens = metrics.num_generation_tokens
        elif req_state.detokenizer is not None:
            completion_tokens = req_state.detokenizer.num_output_tokens()
        else:
            completion_tokens = 0

        attributes: dict[str, Any] = {
            SpanAttributes.GEN_AI_REQUEST_ID: req_state.external_req_id,
            "vllm.request.id": req_state.request_id,
            "gen_ai.response.finish_reasons": [str(finish_reason)],
            SpanAttributes.GEN_AI_USAGE_PROMPT_TOKENS: req_state.prompt_len,
            SpanAttributes.GEN_AI_USAGE_COMPLETION_TOKENS: completion_tokens,
            "gen_ai.usage.cache_read.input_tokens": req_state.num_cached_tokens,
            "gen_ai.usage.cache_creation.input_tokens": (
                req_state.num_cache_creation_tokens
            ),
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
            attributes["vllm.request.num_preemptions"] = metrics.num_preemptions
            if metrics.is_corrupted:
                attributes["vllm.request.is_corrupted"] = True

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
                first_token_ts > 0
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

        spec_decode = req_state.spec_decode_metrics
        if spec_decode is not None:
            attributes["vllm.usage.draft_tokens"] = int(spec_decode.num_draft_tokens)
            attributes["vllm.usage.accepted_draft_tokens"] = sum(
                j * count for j, count in enumerate(spec_decode.histogram)
            )

        for value, attr_name in (
            (req_state.top_p, SpanAttributes.GEN_AI_REQUEST_TOP_P),
            (req_state.max_tokens_param, SpanAttributes.GEN_AI_REQUEST_MAX_TOKENS),
            (req_state.temperature, SpanAttributes.GEN_AI_REQUEST_TEMPERATURE),
            (req_state.n, SpanAttributes.GEN_AI_REQUEST_N),
        ):
            if value:
                attributes[attr_name] = value

        emit_completed_span(
            "llm_request",
            start_time_ns=arrival_wall_ns,
            end_time_ns=end_time_ns,
            attributes=attributes,
            trace_context=trace_context,
            provider=provider,
            kind=SpanKind.SERVER,
            is_error=finish_reason in error_reasons,
            instrumentation_name=_INSTRUMENTATION_NAME,
        )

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
            if req_state is None or getattr(req_state, "_trace_emitted", False):
                continue
            req_state._trace_emitted = True
            trace_ctx, span_ctx = extract_trace_span_context(
                getattr(req_state, "_trace_headers", None)
            )
            if _is_unsampled_span_context(span_ctx):
                continue
            _emit_llm_request_span(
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
        if getattr(req_state, "_trace_emitted", False):
            return
        req_state._trace_emitted = True
        provider = get_active_sdk_tracer_provider()
        if provider is None:
            return
        trace_headers = engine_core_output.trace_headers or getattr(
            req_state, "_trace_headers", None
        )
        trace_ctx, span_ctx = extract_trace_span_context(trace_headers)
        if _is_unsampled_span_context(span_ctx):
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

        _emit_llm_request_span(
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
