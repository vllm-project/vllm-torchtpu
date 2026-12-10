# Agentic Serving Telemetry

`vllm-torchtpu` provides opt-in OpenTelemetry (OTel) span hooks on the API server that attach per-request KV cache facts onto vLLM's `llm_request` span, plus opt-in scheduler-side recall wait tracking in `TPURaidenOffloadingConnector` on `EngineCore`.

The hooks record **facts only** — values vLLM already holds:

- No in-server prefix cache miss classification.
- No prompt token hashing or per-session history tracking inside the server.
- No background worker threads and no TPU device/runner hooks.

Offline analysis tools consume the exported OTel spans to attribute prefix cache misses (routing across replicas or data-parallel ranks, engine restarts, and same-server loss bounds) across multi-turn agentic sessions.

## Prerequisites and enabling

Span facts and recall wait metrics are **off by default**. Enable them with:

- `VLLM_TPU_AGENTIC_TELEMETRY=1`: installs the API-server OTel span hooks and, when `TPURaidenOffloadingConnector` is configured, enables scheduler-side recall wait histograms and per-request recall telemetry on `EngineCore` (when running API server and `EngineCore` in separate environments, enable on the API server before `EngineCore` and disable on `EngineCore` before the API server).
- `--otlp-traces-endpoint <url>`: enables vLLM OpenTelemetry tracing (typically pointing to a local OpenTelemetry Collector sidecar).
- `VLLM_TPU_AGENTIC_HASH_KEY_FILE=<path>`: path to the cluster-shared key file used to pseudonymize session IDs on spans (see [Key file format and rotation](#key-file-format-and-rotation)).
- `VLLM_TPU_REPLICA_ID=<id>` *(optional)*: logical replica identifier attached to the OTel Resource as `vllm.server.replica_id` (defaults to the container hostname).
- `OTEL_EXPORTER_OTLP_TRACES_COMPRESSION=gzip` *(recommended)*: reduces OTLP wire size per span.
- Keep vLLM request stats logging enabled (the default; do **not** pass `--disable-log-stats`), because vLLM tracing and per-request preemption counts rely on `RequestState.stats`.

Example launch configuration:

```bash
VLLM_TPU_AGENTIC_TELEMETRY=1 \
VLLM_TPU_REPLICA_ID=replica-0 \
VLLM_TPU_AGENTIC_HASH_KEY_FILE=/etc/vllm-telemetry-key/keys \
OTEL_EXPORTER_OTLP_TRACES_COMPRESSION=gzip \
vllm serve Qwen/Qwen3-8B \
  --otlp-traces-endpoint http://127.0.0.1:4318/v1/traces
```

If you sample traces at a gateway or collector, sample **deterministically per session** rather than per individual request. Random per-request sampling drops prior turns, causing offline attribution to classify follow-up turns as `unknown`.

## Request headers and session precedence

Session IDs are resolved in this order:

1. `session_id` in the request body
2. `X-Session-ID` HTTP header
3. `vllm_xargs["session_id"]`
4. `x-agent-session-id` HTTP header (fallback)

The following optional HTTP headers are forwarded through vLLM's `TRACE_HEADERS` into the API server's `OutputProcessor` and **stripped from `trace_headers` before forwarding to `EngineCore`** (using a filtered copy, so `n > 1` parallel sampling children safely share the original headers and `EngineCore` never echoes agent headers back on decode steps):

| Header | Type | Purpose |
| :--- | :--- | :--- |
| `x-agent-session-id` | String | Fallback session identifier when `session_id` / `X-Session-ID` / `vllm_xargs["session_id"]` are absent. Pseudonymized before export. |
| `x-agent-turn-id` | Non-negative integer (≤9 digits) | Turn index within the session, exported as `vllm.session.turn_id`. |
| `x-agent-parent-session-id` | String | Parent session identifier for forked sessions. Pseudonymized with the same key and exported as `pid`. |
| `x-agent-parent-turn-id` | Non-negative integer (≤9 digits) | Turn index of the parent session where the fork branched, exported as `ptid`. |
| `x-agent-attempt` | Non-negative integer (≤9 digits) | Retry attempt number for the same turn, exported as `att`. |
| `x-tenant-id` | String | Optional tenant namespace mixed into session pseudonymization (`tenant \x00 session_id`). Never emitted on spans. |

Standard W3C `traceparent` and `tracestate` headers are preserved untouched for both normal and aborted spans.

## Span attributes and `vllm.kv` v1.0 contract

### OTel Resource and top-level span attributes

The tracer wrapper attaches `vllm.server.replica_id` to the OTel Resource. Per-request spans (`llm_request`) keep all upstream vLLM attributes intact and add up to four attributes:

| Location | Attribute | Description |
| :--- | :--- | :--- |
| Resource | `vllm.server.replica_id` | Logical replica ID from `VLLM_TPU_REPLICA_ID` (defaults to hostname). |
| Span | `gen_ai.conversation.id` | 24-hex keyed `BLAKE2b(f"{tenant}\x00{session_id}".encode(), key=K, digest_size=12).hexdigest()`. Omitted when stateless or when no usable key is loaded. |
| Span | `gen_ai.usage.cache_read.input_tokens` | Total prefix-cached prompt tokens (`req_state.num_cached_tokens`). Omitted on pre-output aborts (`ab_pre=1`) or when prefill cache stats were never received (for example pre-prefill `FinishReason.ERROR`). |
| Span | `vllm.session.turn_id` | Integer turn ID from `x-agent-turn-id`, when provided. |
| Span | `vllm.kv` | Compact semicolon-delimited fact string (`v=1.0;...;end`, typically ≤512 B; if setting `OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT`, keep it ≥512 so `;end` is not truncated). An absent key means **unknown**, never `0`. |

### `vllm.kv` keys

Every `vllm.kv` value begins with `v=1.0;` and ends with `;end` (a missing `;end` indicates truncation). Keys are omitted when not applicable or unavailable:

| Key | Presence | Meaning |
| :--- | :--- | :--- |
| `v` | Always first | Grammar version (`1.0`). |
| `iid` | When engine ready received | Full per-rank `EngineCore` `instance_id` (sanitized to `[A-Za-z0-9._-]`, suffixed with `_dp<rank>` when absent so Multiproc DP ranks stay distinct, and never clipped so multi-digit suffixes such as `_dp10` are preserved). Changes across engine restarts. |
| `dp` | When rank known | Data-parallel rank serving the request (captured at engine selection for internal/external DP LB, or statically for single-engine deployments). |
| `bs` | When engine ready received | Effective full-attention KV block size in tokens (`effective_attention_block_size or block_size`). |
| `hbs` | Conditional (`hbs != bs`) | Prefix-cache hash block size (`prefix_hash_config.hash_block_size`). Offline readers compute the prefix match unit as `U' = prev.hbs or prev.bs`. |
| `dcp` | Conditional (`> 1`) | Decode context parallel size. |
| `la` | Conditional (`> 0`) | Prefix-hash lookahead tokens (`prefix_hash_config.num_lookahead_tokens`). |
| `mb` | Conditional (hybrid models) | Mamba state block size (`mamba_block_size`). |
| `loc` | After first output | Local HBM prefix-cache hit tokens (`PrefillStats.num_local_cached_tokens`). Omitted on pre-output aborts. |
| `ext` | After first output | External KV offload/transfer hit tokens (`PrefillStats.num_external_cached_tokens`). Omitted on pre-output aborts. |
| `fr` | Always | Finish reason (`stop`, `length`, `abort`, `error`, `repetition`). Stop-string finishes emit `fr=stop`. |
| `ab_pre` | Pre-output aborts (`1`) | Request aborted before its first output arrived (`loc`, `ext`, and `gen_ai.usage.cache_read.input_tokens` are omitted). |
| `pm` | Conditional (`> 0`) | Number of scheduler preemptions observed on the request (`stats.num_preemptions`). |
| `hl` | Conditional | Prefix-cache hit limit from upstream `Request.get_prefix_cache_hit_limit()`. `hl=0` indicates prefix-cache reads were bypassed (e.g., `skip_reading_prefix_cache=True` or default `prompt_logprobs`). |
| `pid` | Conditional | Pseudonymized parent session ID (`x-agent-parent-session-id`). |
| `ptid` | Conditional | Parent turn ID (`x-agent-parent-turn-id`). |
| `att` | Conditional | Attempt number (`x-agent-attempt`). |
| `ci` | Conditional (`n > 1`) | Parallel sampling choice index (`0..n-1`). |
| `kid` | When keyed | 8-hex key identifier `BLAKE2b(b"kid", key=K_current, digest_size=4).hexdigest()`. |
| `sp` | During key rotation | Previous-key pseudonym for the current session ID (`BLAKE2b` with line-2 key), letting offline tooling stitch sessions across a rotation. |
| `ro` | When offload recall ran | Recall outcome (`ok` or `failed`). |
| `dt` | Host DRAM offload hit (`> 0`) | Host DRAM offload tokens recalled for the request. |
| `pt` | Peer DRAM offload hit (`> 0`) | Peer DRAM offload tokens recalled via the global registry. |
| `st` | Storage/SSD offload hit (`> 0`) | Storage/SSD offload tokens recalled for the request. |
| `rl` | When offload recall ran | Per-request sum (ms) of step-polled offload load durations (`submit_load_job()` to `poll_finished_jobs()`). |
| `rb` | When offload recall completed | Per-request sum (ms) of scheduler blocked durations from recall admission until next scheduled (or error termination). |
| `rt` | When offload recall ran | Outermost offload tier (`host`, `p2p`, `disk`, or `external_unspecified`). |
| `ph` | Error / degraded only | `nokey` when a session/parent header was sent but no usable key was loaded; `degraded` when engine ready geometry was unavailable (for example `InprocClient`). When both apply, `nokey` takes precedence (absent `iid`/`bs` already signals degraded geometry). |
| `end` | Always last | End-of-record sentinel. |

### KV offload recall wait metrics

When `VLLM_TPU_AGENTIC_TELEMETRY=1` with `TPURaidenOffloadingConnector`, two Prometheus histograms (in seconds) are also exported over vLLM's `KVConnectorStats` ZMQ channel (no `/dev/shm` files; works across single-host and multi-node DP):

- `vllm:tpu_kv_recall_load_seconds{tier, outcome}`: one sample per submitted recall load, measuring step-polled `submit_load_job()` to `poll_finished_jobs()` duration (rounded to scheduler step boundaries, not raw DMA kernel time; covers all submitted loads, including mid-load client aborts upon completion).
- `vllm:tpu_kv_recall_blocked_seconds{tier, outcome}`: one sample per completed recall cycle, measuring total scheduler blocked duration from recall admission (including deferred-load wait and worker completion echo) until next scheduled (or error termination on a failed load; excludes client aborts before rescheduling and deferred-load aborts before submission).

The API server opts each traced request in via `sampling_params.extra_args["_tpu_obs"] = 1` when both `VLLM_TPU_AGENTIC_TELEMETRY=1` and OTel tracing (`--otlp-traces-endpoint`) are enabled, and strips any client-supplied `_tpu_obs` otherwise. When that marker is absent, `EngineCore` omits the internal `_tpu_agentic_recall` wire key from `kv_transfer_params` so it cannot reach HTTP responses.

> **Scope of per-request recall span keys (`ro`/`dt`/`pt`/`st`/`rl`/`rb`/`rt`):** Because upstream vLLM's `Scheduler` populates `kv_transfer_params` only when `EngineCore` itself finishes a request (`_free_request`), per-request recall keys appear on `llm_request` spans for `EngineCore`-terminated finishes (`stop` token / `length`). Requests terminated on the API server by a stop string, mid-decode client aborts, or `kv_load_failure_policy="fail"` omit `ro`/`dt`/`pt`/`st`/`rl`/`rb`/`rt` on the OTel span (since `EngineCore` has not called `request_finished()` yet or `Scheduler.finish_requests()` discards `kv_transfer_params`). `vllm:tpu_kv_recall_load_seconds` still captures 100% of submitted recall loads (and `vllm:tpu_kv_recall_blocked_seconds` captures all completed recall cycles reaching scheduling or load-failure termination).

Aborted requests emit an `llm_request` span with `fr=abort`, `gen_ai.usage.prompt_tokens`, `gen_ai.usage.completion_tokens`, `gen_ai.request.id`, and the same four attributes above. Arrival-rejected errors emit no span, and stop-string finishes emit a single `fr=stop` span with no duplicate abort span.

## Key file format and rotation

Point `VLLM_TPU_AGENTIC_HASH_KEY_FILE` at a single newline-delimited ASCII text file shared across all serving replicas in the cluster:

- **Line 1:** current key (required for emitting session IDs).
- **Line 2 *(optional)*:** previous key, kept during a rotation overlap window.
- **Encoding:** each non-blank line must be hex-encoded or base64-encoded and decode to **32–64 bytes** (raw binary files are rejected). Generate a 32-byte hex key with:

```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

- **Kubernetes Secret mount:** mount the Secret as a **directory** volume (for example `/etc/vllm-telemetry-key`), **never** with `subPath`. Directory mounts update atomically via symlink swap so current and previous keys rotate together; `subPath` mounts never receive Secret updates.
- **Reload cadence:** the API server re-reads the file at most once every 10 seconds on the request path using a monotonic clock (no background thread).
- **Fail closed:** if `VLLM_TPU_AGENTIC_HASH_KEY_FILE` is unset, missing, unreadable, or line 1 fails validation, the server logs a warning once, omits `gen_ai.conversation.id` and `pid`, and emits `ph=nokey` on requests that carry a session or parent ID. It never emits raw session IDs and never invents a per-process random key.

## Privacy and security

- **No prompt or response content on spans:** spans contain only token counts, KV geometry, placement IDs, finish reasons, and keyed pseudonyms. Raw session IDs, parent IDs, tenant IDs, prompts, completions, and token IDs are never written to OTel spans.
- **Keep vLLM request/output logging OFF:** do not enable `--enable-log-requests` or `--enable-log-outputs` in production. Those flags write raw prompt and response content to server logs independently of OTel spans.
- **Session IDs are optional:** clients that omit all session headers still receive per-request cache-hit counts and KV geometry, and offline analysis places them in `no_session`.
- **Raiden SSD offload tier:** when KV cache offloading is configured with an SSD tier, prompt-derived KV cache tensors are written to local or attached SSD storage. Review disk encryption, access controls, and data retention policies for that tier separately from OTel span retention.

## Overhead

- **Default off (`VLLM_TPU_AGENTIC_TELEMETRY=0`):** no hooks are installed and serving overhead is zero.
- **Enabled (`VLLM_TPU_AGENTIC_TELEMETRY=1`):** attaches lightweight per-request attributes on the API-server event loop and tracks scheduler-side recall timestamps in `TPURaidenOffloadingConnector` when offloading is enabled (no token hashing, no worker thread, no TPU device/runner hooks); OTel `BatchSpanProcessor` encoding and export run off the request hot path (enable `OTEL_EXPORTER_OTLP_TRACES_COMPRESSION=gzip` to minimize wire size).

## Offline prefix cache attribution buckets

External offline consumers (not shipped in this repository) reconstruct per-session turn chains from the exported spans and partition every turn's prompt tokens into ten conservative buckets whose sum equals `gen_ai.usage.prompt_tokens`:

- **Hits:** `hbm_hit` (from `loc`) and `offload_hit` (from `ext`).
- **Baseline and growth:** `first_turn` (uncached prompt on turn 1) and `new_input` (minimum new tokens past what the previous turn sealed).
- **Loss upper bounds** (at most one non-zero loss bucket per turn, using match unit `U' = prev.hbs or prev.bs`):
    - `routing_loss_replica`: session moved to a different `vllm.server.replica_id`.
    - `routing_loss_dp`: same replica, different `dp` rank.
    - `restart_loss`: same replica and `dp`, different engine `iid`.
    - `same_server_loss`: same replica, `dp`, and `iid` yet missed; reported as a `[prompt-only, prompt+reply]` range rather than a point "eviction" count because cache eviction and client prompt edits are indistinguishable without prompt hashing.
- **Non-attributable:** `unknown` (missing or ambiguous prior span, `ab_pre=1` pre-output abort, `prompt_shrank`, missing geometry, or unparseable facts) and `no_session` (stateless request with no session ID or `ph=nokey`).
- **Diagnostic flags:** contextual flags such as `prior_aborted`, `prompt_shrank`, `stale_hit`, `cache_bypassed` (`hl=0`), `n_gt_1`, and `fork` accompany the bucket totals.

## Limitations

- **No client edit attribution:** because the server hashes no prompt tokens, same-server misses caused by LRU eviction, `/reset_prefix_cache`, LoRA or `cache_salt` changes, and client prompt edits all fold into the `same_server_loss` range.
- **Pre-output aborts:** requests aborted before their first output (`ab_pre=1`) do not carry mid-prefill cache hit counts because the scheduler has not emitted `PrefillStats` yet.
- **Disaggregated prefill/decode (P/D):** attributing cache reuse across separate prefill and decode deployments is out of scope for these API-server span hooks.
- **In-process engines:** `InprocClient` does not exchange `MPClient` ready responses, so spans omit per-rank `iid`/`bs` and emit `ph=degraded`.
