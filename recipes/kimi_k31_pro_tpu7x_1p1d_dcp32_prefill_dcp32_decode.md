# Kimi-K3.1-Pro on TPU7x: 1P1D, DCP32 prefill and DCP32 decode, AgentX at concurrency 1 to 32

This recipe serves Kimi-K3.1-Pro with one prefill instance and one decode instance (1P1D), each on its own TPU7x 2x2x4 slice: 4 hosts, 16 chips, 32 devices, tensor parallelism 32 per role. Both roles use the Kimi-K3 megakernel backend of the vllm-torchtpu plugin with presharded weights, DCP32, an FP8 KV cache in 512-token blocks, and the Raiden prefill-to-decode KV transfer. The prefill keeps a host-memory KV store that registers with a global registry on the prefill head, and a store node on each decode host lends host memory to that store as a second tier: blocks that the prefill evicts from its own host store move to the decode hosts. The decode keeps no host store of its own. In the c32 server, whose commands follow, the decode runs up to 16 requests at a time with DSpark speculative decoding on a per-batch-size draft schedule: 7 drafts per step at batch size 1 (B1x8) and 3 drafts at batch sizes 2 to 16 (B2x4 to B16x4), so every decode step speculates; requests above 16 wait for a decode slot. Each run ends with a one-hour AgentX benchmark through the router.

| Server | AgentX concurrency | Decode `--max-num-seqs` | Drafts per batch size | Prefill KV per rank | Decode KV per rank | Prefill host store | Decode-host store nodes |
|---|---|---|---|---|---|---|---|
| c1 | 1 | 1 | 7 | 18 GiB | 18 GiB | 1.5 TiB (48 GiB per rank), and 1.5 TiB on the decode | none |
| c8 | 8 | 8 | 7 at batch 1, 3 at batches 2-8 | 18 GiB | 18 GiB | 1.5 TiB (48 GiB per rank) | 512 GiB per host |
| c16 | 16 | 8 | 7 at batch 1, 3 at batches 2-8 | 18 GiB | 18 GiB | 1.5 TiB (48 GiB per rank) | 512 GiB per host |
| c32 | 32 | 16 | 7 at batch 1, 3 at batches 2-16 | 18 GiB | 38 GiB | 2 TiB (64 GiB per rank) | 512 GiB per host |

The commands below are the c32 server; [Other servers](#other-servers) lists what the c1, c8 and c16 servers change.

**Hardware:** each instance needs its own TPU7x 2x2x4 slice (4 hosts with 4 chips each), so one 1P1D replica needs two slices. The hosts of a slice must reach each other over the data network, and the prefill and decode slices must reach each other for the KV transfer and the host KV store. In addition to what the servers use, each prefill host needs 512 GiB of host memory for the prefill's KV store and each decode host needs 512 GiB for its store node. `$PRESHARDED_DIR`, `$MODEL_DIR`, `$DSPARK_DIR` and the caches must be visible on every host (shared storage, or a copy on each host).

The [README](README.md) holds the setup this recipe shares with the others: placeholders, presharded weights, per-host variables, the shared and decode environments, the shared arguments, the global registry, and the router, smoke test, store nodes and benchmark. Both roles here add `export TPU_RAIDEN_POOL_TAGS_PER_LAYER=1` to the shared environment: with packed KDA states, the DSpark ring's transfer pools are tagged per layer.

## Prefill environment

```bash
export HF_MODULES_CACHE="$HF_HOME_DIR/modules-prefill"
export TPU_RAIDEN_JOB_NAME=k31-mk-prefill-0
export TPU_RAIDEN_ENGINE_ID=k31-mk-prefill-0-engine
export TPU_KV_TRANSFER_NAMESPACE=k31-mk-prefill-0
export TPU_RAIDEN_CONTROLLER_ADDRESS="$HEAD_IP:27340"
export TPU_RAIDEN_RESHARD_PORT_BASE=27340
export TPU_RAIDEN_STORE_DISPATCH_PORT_BASE=27440
export TPU_KV_TRANSFER_PORT=29340
export TPU_SIDE_CHANNEL_PORT=29740
export VLLM_XLA_CACHE_PATH="$CACHE_ROOT/prefill"
export VLLM_CACHE_ROOT="$CACHE_ROOT/prefill/vllm-runtime"
export VLLM_CONFIG_ROOT="$CACHE_ROOT/prefill/vllm-config"
export TORCH_TPU_TIER2_COMPILATION_CACHE="${USER}_k31_prefill"
export TORCH_TPU_INTERNAL_TIER2_COMPILATION_CACHE="${USER}_k31_prefill"
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="$CACHE_ROOT/prefill/torch_tpu_tier3"
export LIBTPU_INIT_ARGS="--xla_tpu_enable_diagnostic_coordinator=false --tpu_hbm_report_enable=false --enable_runtime_uptime_telemetry=false --xla_tpu_dvfs_p_state=7"
```

## Prefill

With the [global registry](README.md#1p1d-global-registry) up, on each prefill host, with the shared and prefill environments. The prefill's host KV store uses 2 TiB over the 32 ranks (64 GiB per rank, 512 GiB per host) and joins the pool group of the decode-host store nodes. The prefill keeps 18 GiB of KV cache per rank in HBM; at 20 GiB its warmup runs out of HBM. `--long-prefill-token-threshold 4096` schedules at most 4096 new tokens of a long prompt per step, and `--numa-bind --numa-bind-nodes 0 0 0 0 1 1 1 1` binds the 8 ranks of each prefill host to NUMA nodes 0 and 1, four ranks each:

```bash
LOADER_CFG=$(printf '{"presharded":"%s","draft":"%s"}' "$PRESHARDED_DIR" "$DSPARK_DIR")
KV_TRANSFER_CFG=$(printf '{"kv_connector":"TPUMultiConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_producer"},{"kv_connector":"TPURaidenOffloadingConnector","kv_connector_module_path":"vllm_torchtpu.offload.raiden_connector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":2199023255552,"raiden_controller_port":27800,"raiden_job_name":"k31-mk-offload-0","store_server_ip":"%s","global_registry_address":"%s:27900","kv_pool_group":"k31-mk-1p1d-host-store"}}]}}' "$HEAD_IP" "$HEAD_IP")
"$VENV/bin/vllm" serve "$MODEL_DIR" --port 18540 "${COMMON_ARGS[@]}" \
  --tensor-parallel-size 32 --block-size 512 --cp-kv-cache-interleave-size 512 \
  --decode-context-parallel-size 32 \
  --load-format megakernel --model-loader-extra-config "$LOADER_CFG" \
  --max-num-seqs 4 --max-num-batched-tokens 8192 --long-prefill-token-threshold 4096 \
  --numa-bind --numa-bind-nodes 0 0 0 0 1 1 1 1 \
  --kv-cache-memory-bytes 19327352832 \
  --kv-transfer-config "$KV_TRANSFER_CFG"
```

## Decode

On each decode host, with the shared and decode environments. The decode has only the Raiden transfer connector and keeps 38 GiB of KV cache per rank in HBM, the most that runs:

```bash
LOADER_CFG=$(printf '{"presharded":"%s","synthetic_acceptance_lengths":{"3":3.006,"7":3.957}}' "$PRESHARDED_DIR")
SPEC_CFG=$(printf '{"method":"dspark","model":"%s","num_speculative_tokens":7,"num_speculative_tokens_per_batch_size":[[1,1,7],[2,16,3]],"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.957}' "$DSPARK_DIR")
KV_TRANSFER_CFG='{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_consumer"}'
"$VENV/bin/vllm" serve "$MODEL_DIR" --port 19540 "${COMMON_ARGS[@]}" \
  --tensor-parallel-size 32 --block-size 512 --cp-kv-cache-interleave-size 512 \
  --decode-context-parallel-size 32 \
  --load-format megakernel --model-loader-extra-config "$LOADER_CFG" \
  --max-num-seqs 16 --max-num-batched-tokens 512 \
  --kv-cache-memory-bytes 40802189312 \
  --speculative-config "$SPEC_CFG" \
  --kv-transfer-config "$KV_TRANSFER_CFG"
```

## Other servers

The c8 and c16 servers run the same commands, which differ from the c32 server's as follows:

- The decode environment adds `export TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT=0`.
- The prefill runs `--max-num-seqs 4 --max-num-batched-tokens 8192` without `--long-prefill-token-threshold` or `--numa-bind`, with `--kv-cache-memory-bytes 19327352832` (18 GiB), and its offloading connector has `"cpu_bytes_to_use":1649267441664` (1.5 TiB over the 32 ranks).
- The decode runs `--max-num-seqs 8 --max-num-batched-tokens 512` with `--kv-cache-memory-bytes 19327352832` (18 GiB) and `"num_speculative_tokens_per_batch_size":[[1,1,7],[2,8,3]]` in its speculative config.

The c1 server has no global registry and no store nodes, and leaves `PYTHONHASHSEED`, `RAIDEN_ENABLE_STORE_MONITOR` and `RAIDEN_ENABLE_EVICT_SWEEP` unset. Each role keeps its own 1.5 TiB host KV store. Its other changes from the c32 server:

- The decode environment adds `export TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT=0`.
- The prefill runs as in the c8 server, with the prefill KV transfer configuration below.
- The decode runs `--max-num-seqs 1 --max-num-batched-tokens 512` with `--kv-cache-memory-bytes 19327352832` (18 GiB), 7 drafts without `num_speculative_tokens_per_batch_size`, and the decode KV transfer configuration below.

Prefill:

```bash
KV_TRANSFER_CFG=$(printf '{"kv_connector":"TPUMultiConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_producer"},{"kv_connector":"TPURaidenOffloadingConnector","kv_connector_module_path":"vllm_torchtpu.offload.raiden_connector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":1649267441664,"raiden_controller_port":27800,"raiden_job_name":"k31-mk-offload-0","store_server_ip":"%s"}}]}}' "$HEAD_IP")
```

Decode:

```bash
KV_TRANSFER_CFG=$(printf '{"kv_connector":"TPUMultiConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_consumer"},{"kv_connector":"TPURaidenOffloadingConnector","kv_connector_module_path":"vllm_torchtpu.offload.raiden_connector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":1649267441664,"raiden_controller_port":28800,"raiden_job_name":"k31-mk-offload-0","store_server_ip":"%s"}}]}}' "$HEAD_IP")
```

## Reference numbers

Measured results of the one-hour AgentX benchmark with each server (columns defined in the [README](README.md)).

| Server | Status | Requests | P90 TTFT (s) | P90 interactivity (tok/s/user) | P90 E2E latency (s) | Total tok/s | Total tok/s per chip |
|---|---|---|---|---|---|---|---|
| c1 | to refresh | 290 | 1.34 | 412.0 | 13.95 | 23,496 | 734.2 |
| c8 | to refresh | 1,385 | 0.90 | 253.1 | 9.21 | 60,336 | 1,885.5 |
| c16 | to refresh | 2,572 | 1.47 | 178.7 | 10.09 | 110,346 | 3,448.3 |
| c32 | to refresh | 4,011 | 4.95 | 90.6 | 25.68 | 181,062 | 5,658.2 |

The c8 and c16 runs served main at 327204a3 with this change. Neither had failed requests, failed host-store loads or degenerate completions. P50 TTFT was 0.45 s (c8) and 0.46 s (c16), and P50 and P90 TPOT were 2.89 and 3.95 ms (c8) and 3.89 and 5.60 ms (c16). Of all prompt tokens the prefill queried during the benchmark, 96.0% (c8) and 94.7% (c16) were served from the HBM prefix cache, 0.3% and 0.9% were loaded from the host KV store, and 3.7% and 4.4% were computed again.

The c32 row is from a run of main at 8e660e96d with the preview DSpark head and 20 GiB of prefill KV cache; #46 has since sped up the DCP32 prefill. The c1 row is from an earlier run at the earlier synthetic acceptance lengths (3.78 with 7 drafts, 2.87 with 3 drafts) and earlier decode kernels.
