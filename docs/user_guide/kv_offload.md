# KV Cache Offloading: Store Policy

`TPURaidenOffloadingConnector` keeps KV blocks in a host DRAM pool so that a later request with the same prefix loads them instead of recomputing them. `store_policy` in `kv_connector_extra_config` decides when a block is written to the host. The other connector keys are listed in [KV Cache Offloading Configuration](../reference/kv_offload_config.md).

## `store_policy`

| Value | Behavior |
| :--- | :--- |
| `"write_through"` (default) | Every computed chunk is stored as soon as it is computed. The host pool mostly mirrors HBM. |
| `"write_back"` or `{"mode": "write_back", ...}` | A running request stores nothing. A finished request is held, and its chunks are stored only when their blocks come near the head of the scheduler's free queue, that is, just before HBM reuses them. |

Holding a request defers only the connector's finish of it, never its blocks: the blocks go back to the free queue as usual and stay usable for prefix hits. If a held block is reallocated before it is stored, its holder no longer stores it: request granularity finishes the held request without a store, and block granularity stops holding that block. Request granularity tells a reallocation from a prefix hit by the block's hash, recorded when the request is held (vLLM resets the hash when it hands the block out again and keeps it on a prefix hit): a held block that a new request takes as a cached prefix hit keeps its contents, so its holder keeps it. Block granularity stops holding a block that a new request takes as a prefix hit too; that request holds it when it finishes.

```bash
vllm serve ... --kv-transfer-config '{
  "kv_connector": "TPURaidenOffloadingConnector",
  "kv_connector_module_path": "vllm_torchtpu.offload.raiden_connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use": 200000000000,
    "store_policy": {"mode": "write_back", "window_blocks": 2048}
  }
}'
```

### Write-back options

| Option | Type | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `window_blocks` | int | `1024` | How many blocks from the head of the free queue count as "near eviction". |
| `max_requests_per_step` | int | `8` | Request granularity: at most this many held requests are stored per step. |
| `granularity` | str | `"request"` | `"request"` stores a held request's whole chain at once. `"block"` stores only the held chunks whose blocks are in the window and keeps the request for the rest, so the host acts as a victim cache of HBM. |
| `hold_all_chunks` | bool | `false` | Block granularity only: hold every storable chunk of the request, not only those past `next_stored_chunk_idx` (vLLM moves that index past the chunks a request hit in HBM when it loaded anything from the host). |
| `late_store` | bool | `false` | Block granularity only: a held chunk whose block is reallocated before the window reaches it is stored in that same step, before the step's forward or a load overwrites the block. |

The values must have the listed types (`"false"` is rejected, not read as false); the server raises at startup otherwise.

Every 30 seconds the scheduler logs a `KV write-back` line with the steps, the blocks allocated per step, and the requests stored, dropped and held. Blocks allocated per step counts the whole block table of each new request, cached prefix blocks included, so it is an upper bound on the eviction rate: `window_blocks` should cover a few steps of the eviction rate.

### Limits

- Write-back raises at startup when an offloaded KV cache group is sliding-window or Mamba.
- Request granularity counts a held block as reallocated, and finishes its holder without a store, when the block also leaves the free queue in the step it is first held (the hash is recorded after that step's allocation; a block an earlier holder still holds keeps that holder's hash), when it is a KV block copy destination, or when it was held without a hash (a chunk the prefix cache never committed).
- `late_store` tells a reallocated held block from a prefix hit by the block's hash, recorded when the request is held: vLLM resets the hash when it hands the block out again and keeps it on a prefix hit. A block held without a hash (a chunk the prefix cache never committed) cannot be a prefix hit, so it counts as reallocated when it leaves the free queue. Three cases skip or cancel the late store instead of saving the chunk:
  - A held block that is a KV block copy destination (its bytes are overwritten by the copy before a late store would read them; the chunk is forgotten).
  - A holder registered in the same step (its last forward may not have been fenced yet; if it is the only holder, the block is forgotten).
  - With `staging_blocks > 0` when not enough free staging rows fit the urgent store job: the job is cancelled instead of packed, and the chunk is lost. The `Raiden staged late stores ... jobs without rows` log line counts these drops; a steady count means `staging_blocks` is too small.
