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
"""Shared OpenTelemetry sampling guards and completed-span emission helpers."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, cast

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

otel_trace: Any
SDKTracerProvider: Any
OtelStatus: Any
OtelStatusCode: Any
_PROPAGATOR: Any
try:
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
    from opentelemetry.trace import Status as OtelStatus
    from opentelemetry.trace import StatusCode as OtelStatusCode
    from opentelemetry.trace.propagation.tracecontext import (
        TraceContextTextMapPropagator,
    )

    _OTEL_AVAILABLE = True
    _PROPAGATOR = TraceContextTextMapPropagator()
except ImportError:
    _OTEL_AVAILABLE = False
    otel_trace = cast(Any, None)
    SDKTracerProvider = cast(Any, None)
    OtelStatus = cast(Any, None)
    OtelStatusCode = cast(Any, None)
    _PROPAGATOR = cast(Any, None)

_has_warned_forked_provider = False


def get_active_sdk_tracer_provider() -> Any | None:
    """Returns the global SDK TracerProvider if active and not inherited via fork.

    Rejects missing OTel SDK, ``NoOpTracerProvider``, and the default
    uninitialized ``ProxyTracerProvider``. Relies on vLLM's ``vllm.process_id``
    resource attribute to detect forked children.
    """
    global _has_warned_forked_provider
    if not _OTEL_AVAILABLE:
        return None
    provider = otel_trace.get_tracer_provider()
    if not isinstance(provider, SDKTracerProvider):
        return None
    resource = getattr(provider, "resource", None)
    attrs = getattr(resource, "attributes", None)
    provider_pid = attrs.get("vllm.process_id") if isinstance(attrs, Mapping) else None
    if provider_pid is not None and str(provider_pid) != str(os.getpid()):
        if not _has_warned_forked_provider:
            _has_warned_forked_provider = True
            logger.warning(
                "Skipping OpenTelemetry spans in forked process %d because the "
                "TracerProvider was initialized in parent pid %s. Set "
                "VLLM_WORKER_MULTIPROC_METHOD=spawn for fork-safe tracing.",
                os.getpid(),
                provider_pid,
            )
        return None
    return provider


def extract_trace_span_context(
    trace_headers: Mapping[str, str] | None,
) -> tuple[Any | None, Any | None]:
    """Extracts ``(context, span_context)`` from W3C trace headers."""
    if not _OTEL_AVAILABLE or not trace_headers:
        return None, None
    ctx = _PROPAGATOR.extract(trace_headers)
    return ctx, otel_trace.get_current_span(ctx).get_span_context()


def is_otel_sampled(trace_headers: Mapping[str, str] | None) -> bool:
    """Returns True iff an SDK provider is active and ``traceparent`` is sampled.

    Rejects empty headers, ``tracestate``-only dicts (which would otherwise mint
    unjoinable trace IDs), and unsampled ``-00`` headers.
    """
    if not trace_headers or get_active_sdk_tracer_provider() is None:
        return False
    _, span_ctx = extract_trace_span_context(trace_headers)
    return bool(
        span_ctx is not None and span_ctx.is_valid and span_ctx.trace_flags.sampled
    )


def emit_completed_span(
    span_name: str,
    *,
    start_time_ns: int,
    end_time_ns: int,
    attributes: Mapping[str, Any] | None = None,
    trace_headers: Mapping[str, str] | None = None,
    trace_context: Any = None,
    provider: Any = None,
    kind: Any = None,
    is_error: bool = False,
    error_description: str | None = None,
    instrumentation_name: str = "vllm_torchtpu.tracing",
) -> bool:
    """Emits a completed OTel span with explicit nanosecond timestamps."""
    active_provider = get_active_sdk_tracer_provider() if provider is None else provider
    if active_provider is None:
        return False
    ctx = trace_context
    if ctx is None and trace_headers:
        ctx, _ = extract_trace_span_context(trace_headers)
    span_kwargs: dict[str, Any] = {"name": span_name, "start_time": start_time_ns}
    if ctx is not None:
        span_kwargs["context"] = ctx
    if kind is not None:
        span_kwargs["kind"] = kind
    span = active_provider.get_tracer(instrumentation_name).start_span(**span_kwargs)
    if span.is_recording():
        if attributes:
            span.set_attributes(attributes)
        if is_error:
            status = (
                OtelStatus(OtelStatusCode.ERROR, error_description)
                if error_description is not None
                else OtelStatus(OtelStatusCode.ERROR)
            )
            span.set_status(status)
    span.end(end_time=max(end_time_ns, start_time_ns))
    return True
