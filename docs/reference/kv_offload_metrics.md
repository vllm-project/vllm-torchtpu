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

## `tpu_raiden_*` Metrics

When `additional_config.raiden_telemetry_backends` is unset (defaulting to `["buffered"]`) or includes `"buffered"` without `"cloud_logging"`, C++ `BufferedMetricsExporter` samples from both the `EngineCore` scheduler (`KVCacheStore` recall, save, eviction, host-pool block, and storage lookup metrics) and TPU worker processes (`KVCacheManager` H2D/D2H DMA, host memory, and storage I/O metrics) are drained onto vLLM's `/metrics` endpoint alongside `vllm:kv_offload_*`. When `TPURaidenOffloadingConnector` runs alone, it drains both processes; under `TPUMultiConnector`, `TPURaidenConnector` drains the worker processes and `TPURaidenOffloadingConnector` drains the scheduler.

- **Lazy initialization.** Buffered gauges (`tpu_raiden_host_pool_blocks`, `tpu_raiden_storage_filesystem_bytes`, `tpu_raiden_host_memory_breakdown_bytes`, `tpu_raiden_buffer_allocated_bytes`) flush onto `/metrics` once the engine runs its first step. Worker-side gauges carry a `local_rank` label so TP ranks do not overwrite one another.
- **One drain per process.** The C++ sample buffer is process-wide and each read empties it. Under `TPUMultiConnector`, `TPURaidenConnector` reads the worker-process buffer (reporting `KVCacheManager` samples via `TpuKVConnectorStats`) and `TPURaidenOffloadingConnector` reads the scheduler-process buffer, so each sample reaches `/metrics` once.
- **Standalone Prometheus SHM mode.** Setting `additional_config={"raiden_telemetry_backends": ["prometheus"]}` disables buffered `/metrics` collector registration so metrics are served only from Raiden's standalone shared-memory exporter without duplicate scraping. Setting `additional_config={"raiden_telemetry_backends": []}` disables Raiden telemetry completely.
- **Cloud Logging.** `cloud_logging` and `buffered` share one C++ buffer, and a Cloud Logging flush empties it. When `cloud_logging` is in `raiden_telemetry_backends`, vLLM does not read the buffer, so `tpu_raiden_*` metrics go to Cloud Logging and not to `/metrics`.

## Prefix Lookup Diagnostic Logs (`prefix_lookup_log`)

Setting `"prefix_lookup_log": true` in `kv_connector_extra_config` enables per-request structured JSON diagnostic logs in the `EngineCore` scheduler process (disabled by default, host-only):

```json
{
  "kv_connector": "TPURaidenOffloadingConnector",
  "kv_connector_module_path": "vllm_torchtpu.offload.raiden_connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use": ...,
    "prefix_lookup_log": true
  }
}
```

### `prefix-lookup`

Emitted once per request at its first offload connector lookup (`INFO` log line prefixed with `prefix-lookup `). Unless named `*_tokens`, block counts and boundaries are in scheduler blocks of `block` tokens. Tier keys are probed individually without pinning so eviction gaps do not truncate visibility and LRU order is unchanged.

| Field | Description |
| :--- | :--- |
| `req_id` | Request identifier. |
| `num_tokens` | Total prompt length in tokens. |
| `block` | Tokens per scheduler block (`tokens_per_chunk`). |
| `cap` | Maximum lookup length in blocks: `(num_tokens - 1) // block`. |
| `local_tokens` | HBM prefix-cache hit length passed into the connector lookup. |
| `tier_tokens` | Offload tier hit length returned by the connector (`null` if deferred). |
| `junction_tokens` | Shared-prefix boundary recorded on the request (`0` if unset). |
| `hbm_attn` | Contiguous HBM attention blocks cached from block `0` (`null` if HBM presence was unavailable or block sizes differ). |
| `hbm_ckpts` | Up to the last 8 ascending boundaries (`<= cap`) where every recurrent-state group is cached in HBM (`null` if unavailable). |
| `tier_attn` | End of the contiguous tier attention run starting at `local_tokens // block`. |
| `tier_attn_any` | Total prompt blocks (`< cap`) whose attention groups are resident anywhere in the tier. |
| `tier_ckpts` | Up to the last 8 ascending boundaries (`<= cap`) where every recurrent-state group is resident in the tier. |
| `union_attn` | Contiguous attention blocks from block `0` present in either HBM or the tier (`null` if HBM presence is unavailable). |
| `union_ckpt` | Rightmost boundary within `union_attn` with a checkpoint in either HBM or the tier (`0` if none, `null` if HBM presence is unavailable). |

### `tier-restore`

Emitted once per host-tier load job when the job completes (`INFO` log line prefixed with `tier-restore `). Timestamps are `time.time()` seconds rounded to 4 decimal places.

| Field | Description |
| :--- | :--- |
| `req_id` | Request identifier. |
| `job` | Connector transfer job ID. |
| `keys` | Number of offload keys loaded across all groups. |
| `bytes` | Total offloaded bytes (`keys * bytes_per_block_all_ranks`). |
| `submit` | Time when the scheduler prepared the load (`update_state_after_alloc`). |
| `start` | Time when the store launched the transfer (`submit_load_job`). |
| `end_lo` | Lower bound of completion time: `max(last_poll, start)`. |
| `end` | Time when `poll_finished_jobs` or `drain_jobs` observed job completion. |
| `ok` | Whether the load job succeeded for all keys. |

