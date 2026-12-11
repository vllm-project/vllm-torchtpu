# KV Cache Offloading Configuration

`TPURaidenOffloadingConnector` reads its settings from `kv_connector_extra_config`, alone or as a child of `TPUMultiConnector`. This page lists the keys that change how blocks move between HBM and the host DRAM pool. For the metrics of the offload tiers, see [KV Cache Offloading Metrics](kv_offload_metrics.md). For when blocks are written to the host (`store_policy`), see [KV Cache Offloading: Store Policy](../user_guide/kv_offload.md).

## `staging_blocks`

| Type | Default | Applies to |
| :--- | :--- | :--- |
| int | `0` (off) | Multi-shape KV caches |

A multi-shape KV cache (for example, per layer a sparse-attention K/V array, an index-key array and the drafter's K/V) is many separate HBM arrays. Without staging, Raiden registers each array and moves one DMA per array and block. With `staging_blocks: N`, each rank allocates `N` block-major HBM staging rows. A row holds every page of one block back to back. A store packs the block's pages into a row on device and Raiden saves the row. A load lands in a row and the pages are unpacked into the destination block. Each block then moves as one DMA.

```bash
vllm serve ... --kv-transfer-config '{
  "kv_connector": "TPURaidenOffloadingConnector",
  "kv_connector_module_path": "vllm_torchtpu.offload.raiden_connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use": 200000000000,
    "staging_blocks": 128
  }
}'
```

What it costs and changes:

- **HBM on every rank.** One row is the rank's offloaded page bytes of one block (without the drafter's arrays when `skip_draft_kv` is set), rounded up to a multiple of 4096 bytes. The rows take `N` times that on each rank. The KV cache budget reserves them before it sizes the KV pool (`TPUModelRunner.post_profile_hbm_reserves`), so the pool has that much less HBM for KV blocks. The startup log line `staged offload on: ... MiB HBM of ... MiB reserved` gives the figure.
- **Transfer size.** Stores and loads are split into parts of at most `N / 2` blocks, so a load can start while stores hold the other rows. Loads take free rows before stores. Every 60 seconds the scheduler logs a `Raiden staged offload` line with the parts moved, the store parts that were dropped because their blocks were reused while they still waited for rows (a part of a store job that vLLM creates and flushes in the same step never waited and is not counted), the store parts cancelled after their pack, and the free rows. A steady count of dropped parts means `N` is too small for the store traffic.
- **Host memory.** Each rank registers its host blocks at the row size, padding included, and the host pool is sized at that size, so it stays within `cpu_bytes_to_use`. When the payload is not a multiple of 4096 bytes, the same budget holds fewer blocks than without staging.
- **Offload namespace.** A staged host block is one row, not one slot per array, so staging changes the offload namespace. An engine with staging does not hit host, peer or storage blocks that an engine without staging wrote, and the reverse.
- **Memory limits.** These are open follow-ups, tracked in RFC [#4169](https://github.com/vllm-project/vllm-torchtpu/issues/4169):
  - The HBM reserve counts the rows only. The pack and unpack programs also build gathered temporaries, up to their largest bucket of `bucket_len(N)` block-row pairs (precompile and a step that moves more than one part reach it), and the reserve leaves those out.
  - The reserve applies only when the KV cache budget is profiled. With `--kv-cache-memory-bytes` or `--num-gpu-blocks-override`, the KV pool size is set directly and the rows are not taken out of it, so leave room for them yourself.
- **Layouts it refuses.** The connector raises at startup when the layout registers one array per block already (a single-shape cache, see `VLLM_TPU_BLOCK_MAJOR_KV`). The runner raises when the layout reads the KV cache budget while it builds its KV cache specs (hybrid attention plus Mamba).

## Host-store tuning keys

The connector also reads optional host-store tuning keys. Each key is off by default: a config without them keeps the connector's default behavior. The connector parses them into `HostStoreTuning` (`vllm_torchtpu/offload/raiden_store.py`) when it starts, and a bad value or a key whose required key is missing raises at startup.

When any key is set, the scheduler logs `host-store tuning on:` with the keys that differ from their defaults. The nightly `dsv4-offload-correctness-host-store-tuning` integration step runs `scripts/vllm/integration/run_dsv4_offload_correctness.sh` with `STAGING_BLOCKS=64 HOST_STORE_TUNING=1`, which turns every key on and checks that stored blocks reload as the same bytes.

Values can be JSON values or strings as an environment variable would carry them: an integer key takes an int or its decimal string (`3`, `"3"`), and a boolean key takes a bool or one of `true`/`false`, `1`/`0`, `yes`/`no`, `on`/`off`. A missing key, `null` or `""` reads as the default.

```bash
vllm serve ... --kv-transfer-config '{
  "kv_connector": "TPURaidenOffloadingConnector",
  "kv_connector_module_path": "vllm_torchtpu.offload.raiden_connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use": 200000000000,
    "host_order_dma": true,
    "contiguous_alloc_scan_factor": 3
  }
}'
```

### Keys

| Key | Type | Default | Needs | Effect |
| :--- | :--- | :--- | :--- | :--- |
| `host_order_dma` | bool | `false` | | A load's fresh device blocks go to its keys in host-block order, loads run in host-block order and stores in device-block order, so runs that are consecutive on host and device move as one copy per KV array. The device blocks are reordered only when one KV cache group is offloaded; with more groups (attention plus Mamba, for example) they keep allocation order, and the connector logs this once. With `staging_blocks`, a load's keys take their staging rows in host-block order instead (the device blocks keep allocation order), so the copy into the rows coalesces the same way. |
| `contiguous_alloc_scan_factor` | int | `1` (off) | | Above 1, the scheduler's block pool hands out fresh blocks as the longest runs of consecutive block ids among the oldest `min(factor * n, max(n, window))` free blocks, where `n` is the request size and `window` is the write-back window (1024 blocks by default). It evicts no more prefix-cache entries than taking the oldest `n` blocks would. |
| `max_inflight_load_mib` | int | `0` (no bound) | | MiB of one worker's KV that local offload loads can have in flight at once. A larger load lands over several scheduler steps. |
| `max_inflight_store_mib` | int | `0` (no bound) | | MiB of one worker's KV that offload saves can have in flight at once. A store job runs as pieces; the next piece launches while the in-flight amount is below the bound, so the in-flight amount can exceed it by up to one piece. |
| `max_inflight_load_runs` | int | `0` (no bound) | `max_inflight_load_mib` | Raiden copies (runs of host- and HBM-consecutive sub-blocks) that local loads can have in flight at once. A run is consecutive on both the host and the HBM side (the staging rows with `staging_blocks`); the connector looks up the host blocks for this also with `host_order_dma` off. |
| `lru_refresh` | int: 0, 1 or 2 | `0` (off) | | `1`: refresh the host LRU position of the resident keys a store skips, chain head last. `2`: also refresh a finished request's resident leading chain when it finishes. |
| `touch_on_finish` | bool | `false` | | Refresh a finished request's resident leading chain: at its finish with write-through stores, at its write-back flush with `store_policy` write-back. Has no extra effect with `lru_refresh: 2`, which already refreshes at the finish. |
| `flush_real_reuse` | bool | `false` | | Pending offload stores are flushed (a fence-pending store cancelled, a launched one drained) only for blocks this step can write, not for the local prefix-cache hit blocks of new and resumed requests, which vLLM v0.34.0 also counts as allocated. The rule is the one of vllm-project/vllm#67486: blocks below the request's local hit, capped at its computed tokens, are hits. Without it, a prefix hit on a chain whose store is still parked cancels that store, or drains a launched one synchronously. The key goes away once the vLLM pin includes that fix. |
| `staged_rescue` | bool | `false` | `staging_blocks` | On a flush of a staged store job, cancel only the parts that would lose data: a queued part with no reallocated block stays queued, a queued part with one packs before the forward if staging rows are free, and a packed part is kept. |
| `staged_rescue_split` | bool | `false` | `staged_rescue` | Rescue a flushed queued part block by block: only its reallocated blocks pack before the forward, and without enough free rows only the blocks that do not fit are cancelled. |
