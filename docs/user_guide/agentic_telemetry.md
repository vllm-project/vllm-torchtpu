# Agentic Serving Telemetry

`vllm-torchtpu` provides opt-in host-side telemetry (`VLLM_TPU_AGENTIC_TELEMETRY=1`)
for multi-turn and agentic workloads to explain why prompt tokens hit or miss the
TPU KV prefix cache and how much TPU compute goes to static shape bucket padding.

## Enabling Telemetry

Set `VLLM_TPU_AGENTIC_TELEMETRY=1` on the serving process (zero overhead when off).
Clients pass session correlation headers on each turn:

| HTTP Header | Purpose |
| --- | --- |
| `x-agent-session-id` | Logical agent session identifier (keyed-hashed before emission; raw values are never logged or exported). |
| `x-agent-parent-session-id` | Optional parent session identifier for forked sub-agent sessions (also keyed-hashed before emission). |
| `x-agent-turn-id` (or `x-agent-turn-index`) | 1-based integer turn index within the session, used to distinguish cold Turn 1 from multi-turn routing hops. |

## Prefill Input Token Attribution

For requests carrying a session or parent session handle, `SessionTurnTracker`
partitions every prompt into six mutually exclusive categories emitted on
OpenTelemetry request spans. Across every attributed request, the six counts sum
exactly to `len(prompt_token_ids)`.

| Span Attribute | Meaning |
| --- | --- |
| `gen_ai.usage.cache_read_input_tokens` | Prompt tokens served directly from the KV prefix cache (`num_cached_tokens`). |
| `vllm.usage.new_input_tokens` | Genuinely new prompt tokens appended after the prior turn (such as the latest user message, tool output, or Turn 1 input), plus any unchanged tokens in a trailing unsealed partial KV block that vLLM V1 APC had not yet sealed into HBM on the prior turn. |
| `vllm.usage.prefix_mutation_loss_tokens` | Prior-prompt tokens invalidated because an earlier token or cache namespace (`lora_name`, `cache_salt`) changed before the prior assistant reply boundary. |
| `vllm.usage.unreused_reply_loss_tokens` | Prior-reply tokens invalidated at or after the prior assistant reply boundary (for example, stripped reasoning blocks or modified assistant history). |
| `vllm.usage.affinity_honored_eviction_tokens` | Unchanged prior-turn (or parent-fork) sealed full-block prefix tokens that missed on the same replica and DP rank because KV blocks were evicted under capacity pressure. |
| `vllm.usage.routing_loss_tokens` | All uncached tokens (`total - cache_hit`, including new input) on a multi-turn request (`turn_id > 1`) that landed on a replica or DP rank without its previous turn state (cold hop or revisit after intermediate turns elsewhere). |

### Requests Without a Session Handle

Requests without `x-agent-session-id` or `x-agent-parent-session-id` (or before
an executor block size is available) do not fabricate session categories. Their
spans emit only per-request cache counts:

| Span Attribute | Description |
| --- | --- |
| `vllm.usage.session_attribution_available` | `false` when no session handle (or block size) is available; `true` when full six-category attribution ran. |
| `gen_ai.usage.cache_read_input_tokens` | Prompt tokens served from the KV prefix cache. |
| `vllm.usage.uncached_input_tokens` | Remaining prompt tokens (`prompt_len - cache_hit`). |

### Supporting Span Attributes

| Span Attribute | Emitted When | Description |
| --- | --- | --- |
| `gen_ai.session.id` | Session header present | Per-process keyed BLAKE2b digest of `x-agent-session-id` (never the raw customer ID). |
| `gen_ai.session.parent_id` | Parent session header present | Per-process keyed BLAKE2b digest of `x-agent-parent-session-id`. |
| `gen_ai.session.turn_id` | Turn header present | Integer turn index from `x-agent-turn-id` / `x-agent-turn-index`. |
| `gen_ai.server.replica_id` | Always | Logical replica identifier (`VLLM_TPU_REPLICA_ID` or hostname). |
| `vllm.server.dp_rank` | Always | Data-parallel engine rank (`EngineCoreOutputs.engine_index` under internal DP, or `data_parallel_index` under external/dense DP). |
| `gen_ai.usage.mutation_offset_token_idx` | `prefix_mutation_loss > 0` | Block-aligned token index where the prompt diverged from the session's prior turn. |
| `vllm.usage.attribution_degraded` | After an async queue drop for the session | `true` on the next turn after an earlier turn's async completion event dropped; the revisit-hop rule is skipped for that turn so unchanged evicted history is preserved against the older prior. |
| `vllm.kv_cache.external_computed_tokens` | External KV hit > 0 | Tokens satisfied from an external KV tier (Host DRAM, peer DRAM, storage, or remote P/D prefill). |
| `vllm.kv_cache.recall_load_ms` | Offload KV recall ran | Per-request sum (ms) of step-polled offload load durations (`submit_load_job()` to `poll_finished_jobs()`) in `TPURaidenOffloadingConnector`. |
| `vllm.kv_cache.recall_blocked_ms` | Offload KV recall completed | Per-request sum (ms) of scheduler blocked durations from recall admission (including deferred-load wait and worker echo) until next scheduled (or error termination on failed load). |
| `vllm.kv_cache.recall_tier` | Offload KV recall ran | Outermost offload tier involved across the request's recall loads (`host`, `p2p`, `disk`, or `external_unspecified`, via `CacheHitSource.outermost`). |
| `vllm.kv_cache.recall_outcome` | Offload KV recall ran | `ok` when all recall loads completed, or `failed` if any recall load failed. |
| `vllm.kv_cache.dram_tokens` | Host DRAM offload hit | Host DRAM offload tokens recalled for the request. |
| `vllm.kv_cache.p2p_tokens` | Peer DRAM offload hit | Tokens recalled from a peer engine or store node via the global registry. |
| `vllm.kv_cache.ssd_tokens` | Storage tier offload hit | Storage/SSD offload tokens recalled for the request. |

## Privacy & Bounded Host Overhead

- **Zero raw prompt/reply retention**: `SessionTurnTracker` stores only keyed
  chained BLAKE2b block digests (and keyed partial-block tail digests) using a
  per-process 32-byte CSPRNG key. No raw customer token IDs are retained across
  turns, and no chat-template marker scanning is used; prior prompt vs. reply
  boundaries are tracked directly via recorded turn lengths. Because the hash
  key is generated per process, hashed `gen_ai.session.id` values correlate turns
  within one API server process rather than across restarts or sibling replicas.
- **Off-event-loop worker with bounded token budget**: `OutputProcessor` hooks
  offload hashing, classification, span enrichment, and optional JSONL logging
  (`VLLM_TPU_AGENTIC_SPAN_LOG`) onto a background worker thread bounded by
  `VLLM_TPU_AGENTIC_MAX_QUEUED_TOKENS` (auto-sized as `32 * max_model_len`,
  synced from the engine via token-scoped `/dev/shm` and clamped between 16M
  and 128M tokens, corresponding to roughly ~650 MiB to ~5 GiB of queued
  `list[int]` prompt snapshots if the worker falls behind; override explicitly
  with `VLLM_TPU_AGENTIC_MAX_QUEUED_TOKENS` on memory-constrained hosts).
- **Drop visibility**: Dropped or deferred async telemetry events increment the
  per-process Prometheus counter
  `vllm:agentic_telemetry_dropped_events_total{replica_id, reason}` (`reason` in
  `queue_full`, `token_budget`, `prefill_deferred`).

## KV Offload Recall Wait Metrics

When `VLLM_TPU_AGENTIC_TELEMETRY=1` with `TPURaidenOffloadingConnector`, two
Prometheus histograms (in seconds) are also exposed over vLLM's
`KVConnectorStats` ZMQ channel (no `/dev/shm` files; works across single-host
and multi-node DP):

- `vllm:tpu_kv_recall_load_seconds{tier, outcome}`: one sample per completed
  recall load, measuring step-polled `submit_load_job()` to
  `poll_finished_jobs()` duration (rounded to scheduler step boundaries, not raw
  DMA kernel time).
- `vllm:tpu_kv_recall_blocked_seconds{tier, outcome}`: one sample per completed
  recall cycle, measuring total scheduler blocked duration from recall admission
  (including deferred-load wait and worker completion echo) until next scheduled
  (or error termination on a failed load).

On `llm_request` OTel spans, `vllm.kv_cache.recall_load_ms` and
`vllm.kv_cache.recall_blocked_ms` report the per-request sum across recall loads
in milliseconds. Even when `VLLM_TPU_AGENTIC_TELEMETRY=0` on the API server, a
lightweight fail-closed wrapper on `OutputProcessor.process_outputs` strips the
internal `_tpu_agentic_recall` wire key so it can never reach
HTTP responses.

## TPU Bucket Padding Metrics

When `VLLM_TPU_AGENTIC_TELEMETRY=1`, `TPUModelRunner` also records real vs.
static-shape bucket filler tokens per forward chunk after warmup completes,
exposed on `/metrics` via token-scoped `/dev/shm` IPC:

- `vllm:tpu_padding_rounds_total{phase, replica_id}` (`phase` in `prompt`, `reply`)
- `vllm:tpu_padding_tokens_total{phase, kind, replica_id}` (`kind` in `real`, `filler`)

## Configuration & IPC Notes

- **Automatic block-size sync**: `TpuPlatform.update_block_size_for_backend()`
  publishes the finalized logical KV block size (`block_size * max(pcp, dcp)`)
  to `/dev/shm` keyed by `VLLM_TPU_AGENTIC_SERVER_TOKEN` (generated once by the
  top-level server process and inherited by child workers). This avoids `/proc`
  ancestry heuristics so it works when the API server runs as PID 1 in
  containers and isolates sibling servers sharing a launcher host.
- **Explicit override**: Set `VLLM_TPU_AGENTIC_BLOCK_SIZE` to override automatic
  block-size detection.
- **Compile cache invariance**: All `VLLM_TPU_AGENTIC_*` and
  `VLLM_TPU_REPLICA_ID` variables are ignored in XLA compile cache keys so
  toggling or tuning telemetry never triggers graph recompilation.
