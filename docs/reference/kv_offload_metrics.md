# KV Cache Offloading Metrics

With `TPURaidenOffloadingConnector`, alone or as a child of `TPUMultiConnector`, the `/metrics` endpoint shows which tier served each prefix-cache hit: the engine's host DRAM pool, a host DRAM pool reached through the global registry (another engine or a store node), or the storage tier. For all other metrics, see [Production Metrics](https://docs.vllm.ai/en/latest/usage/metrics/) in the vLLM documentation.

## `vllm:prompt_tokens_cached_by_source`

vLLM's counter of cached prompt tokens, by the tier that supplied them. The connector reports the hits that it serves as `host`, `p2p`, or `disk`:

| `source` | Tier |
| :--- | :--- |
| `device` | The prefix cache in TPU memory (HBM). |
| `host` | The engine's host DRAM pool. |
| `p2p` | A block read through the global registry, from another engine or from a store node. |
| `disk` | The storage tier. |
| `external_unspecified` | No tier reported: tokens pulled from a prefill engine by `TPURaidenConnector` under `TPUMultiConnector` (which sets no hit source), or tokens of an offload hit that `TPURaidenOffloadingConnector` cannot assign to a tier (for example because the blocks were evicted before the load started). |

It is a counter, so a scrape shows it as `vllm:prompt_tokens_cached_by_source_total`. It counts a request's tokens when the scheduler admits the request, and does not count them again when the request is admitted again after a preemption.

A hit can come from more than one tier:

- **Blocks in different tiers.** Each tier counts the tokens of its own blocks. For example, the first 1024 tokens of a 2048-token hit are in host DRAM and the other 1024 are in storage: `host` and `disk` each grow by 1024.
- **Two kinds of cached data for the same tokens.** A hybrid model caches attention KV and linear-attention state, and a hit needs both. Such tokens are counted once, under the slowest tier that holds a part of them: `disk` is slower than `p2p`, and `p2p` is slower than `host`. For example, the attention KV of a 2048-token hit is in host DRAM and its linear-attention state is in storage: `disk` grows by 2048, and `host` does not grow.

## `vllm:tpu_kv_recall_load_seconds` and `vllm:tpu_kv_recall_blocked_seconds`

When `VLLM_TPU_AGENTIC_TELEMETRY=1`, `TPURaidenOffloadingConnector` exports two Prometheus histograms (in seconds) over vLLM's existing `KVConnectorStats` ZMQ channel, so they work across single-host and multi-node DP without `/dev/shm` files:

- **`vllm:tpu_kv_recall_load_seconds`** (one sample per completed recall load): step-polled wall-clock duration from `submit_load_job()` to `poll_finished_jobs()` in `build_connector_meta()`. Because polling happens on scheduler step boundaries, this captures store recall time rounded up to step granularity rather than raw DMA kernel time.
- **`vllm:tpu_kv_recall_blocked_seconds`** (one sample per completed recall cycle): wall-clock duration a request spent blocked on an async offload recall from admission (including any `deferred_loads` wait and worker completion echo round-trip) until the request is next scheduled onto a forward step (or terminates on a failed load when `kv_load_failure_policy` aborts).

Both histograms share the same labels and second-denominated buckets (`[0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]`):

| Label | Values |
| :--- | :--- |
| `tier` | Outermost offload tier involved in that recall load (`host`, `p2p`, `disk`, or `external_unspecified`), derived from the load job's own `key_sources` via `CacheHitSource.outermost`. |
| `outcome` | `ok` when the load completed, or `failed` when the load failed and fell back to recompute/failure policy. |

Both histograms are strictly flag-gated on `VLLM_TPU_AGENTIC_TELEMETRY=1` (nothing is tracked or registered when off). On `llm_request` OpenTelemetry spans, the per-request sum across recall loads is exported as `vllm.kv_cache.recall_load_ms` and `vllm.kv_cache.recall_blocked_ms`, alongside `vllm.kv_cache.recall_tier`, `vllm.kv_cache.recall_outcome`, and per-tier recalled tokens (`vllm.kv_cache.dram_tokens`, `p2p_tokens`, `ssd_tokens`). The internal wire key `_tpu_agentic_recall` is stripped unconditionally by `OutputProcessor` before HTTP response serialization.

## `tpu_raiden_*` Metrics

When `additional_config.raiden_telemetry_backends` is unset (defaulting to `["buffered"]`) or includes `"buffered"` without `"cloud_logging"`, C++ `BufferedMetricsExporter` samples from both the `EngineCore` scheduler (`KVCacheStore` recall, save, eviction, host-pool block, and storage lookup metrics) and TPU worker processes (`KVCacheManager` H2D/D2H DMA, host memory, and storage I/O metrics) are drained onto vLLM's `/metrics` endpoint alongside `vllm:kv_offload_*`. When `TPURaidenOffloadingConnector` runs alone, it drains both processes; under `TPUMultiConnector`, `TPURaidenConnector` drains the worker processes and `TPURaidenOffloadingConnector` drains the scheduler.

- **Lazy initialization.** Buffered gauges (`tpu_raiden_host_pool_blocks`, `tpu_raiden_storage_filesystem_bytes`, `tpu_raiden_host_memory_breakdown_bytes`, `tpu_raiden_buffer_allocated_bytes`) flush onto `/metrics` once the engine runs its first step. Worker-side gauges carry a `local_rank` label so TP ranks do not overwrite one another.
- **One drain per process.** The C++ sample buffer is process-wide and each read empties it. Under `TPUMultiConnector`, `TPURaidenConnector` reads the worker-process buffer (reporting `KVCacheManager` samples via `TpuKVConnectorStats`) and `TPURaidenOffloadingConnector` reads the scheduler-process buffer, so each sample reaches `/metrics` once.
- **Standalone Prometheus SHM mode.** Setting `additional_config={"raiden_telemetry_backends": ["prometheus"]}` disables buffered `/metrics` collector registration so metrics are served only from Raiden's standalone shared-memory exporter without duplicate scraping. Setting `additional_config={"raiden_telemetry_backends": []}` disables Raiden telemetry completely.
- **Cloud Logging.** `cloud_logging` and `buffered` share one C++ buffer, and a Cloud Logging flush empties it. When `cloud_logging` is in `raiden_telemetry_backends`, vLLM does not read the buffer, so `tpu_raiden_*` metrics go to Cloud Logging and not to `/metrics`.
