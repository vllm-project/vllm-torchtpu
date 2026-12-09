# Agentic Serving Telemetry

`vllm-torchtpu` provides host-side telemetry for multi-turn and agentic workloads
to explain why prompt tokens hit or miss the TPU KV prefix cache and when HBM
block evictions or padding occur.

## Prefill Input Token Attribution

`SessionTurnTracker` partitions every request's `prompt_token_ids` into seven
mutually exclusive categories emitted by `TokenBreakdown.to_span_attributes()`.
Across every request, the seven counts sum exactly to the total prompt length:

```text
sum(vllm.usage.input_tokens.<category>) == len(prompt_token_ids)
```

| Span Attribute | Meaning |
| --- | --- |
| `vllm.usage.input_tokens.cache_hit` | Prompt tokens served directly from the KV prefix cache (`num_cached_tokens`). |
| `vllm.usage.input_tokens.cross_session_opportunity` | Cold-start or stateless prompt tokens whose chained block hashes were previously seen on this replica under a different session with the same cache key (`cache_salt`, LoRA, multimodal key), but missed HBM. |
| `vllm.usage.input_tokens.affinity_honored_eviction` | Unchanged prior-turn (or parent-fork) prefix tokens that missed HBM on the same replica because KV blocks were evicted under capacity pressure. |
| `vllm.usage.input_tokens.routing_loss` | Prior-turn history tokens that missed because a multi-turn request (`turn_id > 1`) landed on a replica without its previous turn state (first-visit hop or revisit after intermediate turns elsewhere). |
| `vllm.usage.input_tokens.prefix_mutation_loss` | Previously seen prefix blocks invalidated because an earlier prompt token (or cache key) changed before the previous assistant reply boundary (for example, history compaction or dynamic system prompt edits). |
| `vllm.usage.input_tokens.unreused_reply_loss` | Tokens invalidated at or after the previous assistant reply boundary (for example, stripped reasoning/thinking blocks or unaligned reply tails sharing a partial KV page). |
| `vllm.usage.input_tokens.new_input` | Genuinely new prompt tokens (such as the latest user message, tool output, or tokens after a child session diverges from its parent prior). |

### Supporting Attribution Attributes

| Span Attribute | Emitted When | Description |
| --- | --- | --- |
| `gen_ai.usage.mutation_offset_token_idx` | `prefix_mutation_loss > 0` | First token index where the prompt diverged from the session's prior turn (exact in Tier 1; block-aligned in Tier 2). |
| `gen_ai.session.parent_id` | Request provides a parent session ID | Parent session identifier inherited by a forked sub-agent session. |

## Hardware & KV Cache Eviction Attributes

`BlockEvictionTracker` and `extract_hardware_span_attributes()` attach HBM
eviction and KV-transfer metadata under the `vllm.` namespace:

| Span Attribute | Description |
| --- | --- |
| `vllm.kv_cache.time_since_eviction_ms` | Milliseconds between the latest eviction of a missed block (or session) and the current request. |
| `vllm.kv_cache.lru_horizon_ms` | Eviction horizon age in milliseconds for the pool or session. |
| `vllm.kv_cache.session_evicted_at_ms` | Epoch timestamp (ms) of the most recent block eviction for this session. |
| `vllm.kv_cache.external_computed_tokens` | Tokens satisfied from an external KV tier (DRAM, SSD, or remote P/D prefill). |
| `vllm.kv_cache.dram_tokens`, `dram_bytes`, `dram_ms` | Host DRAM KV offload hit volume and transfer time. |
| `vllm.kv_cache.ssd_tokens`, `ssd_bytes`, `ssd_ms` | SSD KV offload hit volume and transfer time. |
| `vllm.kv_cache.remote_tokens`, `transfer_ms` | Disaggregated (P/D) remote KV transfer volume and latency. |
| `vllm.tpu.shape_padding_tokens` | TPU static-shape bucket padding tokens attributed to the request. |

## Configuration Notes

- **Explicit KV Block Size**: `SessionTurnTracker(block_size=...)` requires the
    active TPU KV-cache page size (for example, `128` for standard paged attention
    at `max_model_len > 8192`, or `1024` for MLA) so block-aligned attribution
    matches actual TPU KV pages.
- **Tenant & Adapter Isolation**: Pass `cache_key` (incorporating `cache_salt`,
    LoRA name, and multimodal hashes) to `classify_prefill()` and
    `record_turn_completion()` so rolling block hashes never attribute
    `cross_session_opportunity` across isolated cache namespaces.
- **Tokenizer Turn Markers**: `resolve_turn_markers_from_tokenizer()` detects
    ChatML, Llama 3 (`<|start_header_id|>` / `<|eot_id|>`), Llama 4
    (`<|header_start|>` / `<|eot|>`), Gemma 2/3/4, and DeepSeek turn delimiters
    from a `TokenizerLike` instance, and falls back cleanly when delimiters are
    absent or role names span multiple tokens.
- **Bounded Memory**: Session tracking uses a two-tier LRU bounded by both
    entry counts (`tier1_maxsize`, `tier2_maxsize`) and token/block budgets
    (`tier1_max_tokens`, `tier2_max_blocks`).
