# Request-Level OpenTelemetry Tracing

When vLLM OpenTelemetry tracing is enabled (`--otlp-traces-endpoint`), `vllm-torchtpu` installs an API-server `OutputProcessor` patch that enriches vLLM's `llm_request` spans while keeping the `vllm.tracing.otel` instrumentation scope and respecting the configured OTel sampler.

## Added `llm_request` Span Attributes

Alongside stock vLLM `gen_ai.*` attributes, the patch attaches:

| Attribute | Type | Notes |
| :--- | :--- | :--- |
| `vllm.request.id` | `str` | Internal engine request ID (distinct per child when `n > 1`). |
| `gen_ai.response.finish_reasons` | `list[str]` | Resolved finish reason (`stop`, `length`, `abort`, `error`, etc.), including detokenizer stop-string overrides. |
| `gen_ai.usage.cache_read.input_tokens` | `int` | Cached prompt tokens; omitted while still prefilling or when agentic telemetry manages the attribute. |
| `gen_ai.usage.cache_creation.input_tokens` | `int` | Newly created prefix-cache prompt tokens. |
| `vllm.request.num_preemptions` | `int` | Per-request preemption count (when request stats are enabled). |
| `vllm.request.is_corrupted` | `bool` | Present and `true` only when logits corruption (`VLLM_COMPUTE_NANS_IN_LOGITS`) triggered. |
| `vllm.usage.draft_tokens` | `int` | Proposed speculative draft tokens (when speculative decoding metrics are present). |
| `vllm.usage.accepted_draft_tokens` | `int` | Accepted speculative draft tokens (from `RequestSpecDecodeMetrics.to_dict()`). |

## Error Status, Abort Spans, and Guards

- **OTel span status:** Spans whose resolved finish reason is `error` or `abort` are marked `StatusCode.ERROR`; normal completions keep `StatusCode.UNSET`.
- **Client-abort spans:** When `OutputProcessor.abort_requests` cancels in-flight requests (including `n > 1` parent-to-child expansion and external request IDs) that have not already emitted a span, the patch emits an `llm_request` span with `gen_ai.response.finish_reasons = ["abort"]` and `StatusCode.ERROR` using a monotonic elapsed window from request arrival.
- **`--disable-log-stats` and zero-timestamp guards:** Stock `OutputProcessor.do_tracing` is wrapped via a `SpanProcessor` on normal scheduled requests with non-negative timestamps. When `--disable-log-stats` leaves `RequestState.stats` or `IterationStats` unset, or when an unscheduled error/pooling request has `scheduled_ts == 0` or `completion_tokens == 0`, the patch falls back to `vllm.tracing.instrument_manual` and omits invalid latency attributes (including `gen_ai.latency.time_in_model_decode` and `gen_ai.latency.time_to_first_token`).
- **Sampling & fork safety:** Sampling is delegated to the configured OTel `TracerProvider` sampler (so `OTEL_TRACES_SAMPLER=always_on` exports requests even with `traceparent` flag `00`, matching stock vLLM). Forked child processes whose `vllm.process_id` resource attribute differs from `os.getpid()` skip span emission and log one warning.
