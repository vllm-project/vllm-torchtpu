# Kimi-K3.1-Pro on TPU7x: 1P1D to 1P3D, PP4 × PCP8 prefill and attention DP2 decodes, AgentX at concurrency 32 to 200

This recipe serves Kimi-K3.1-Pro with one prefill instance and one decode instance (1P1D), each on its own TPU7x 2x2x4 slice: 4 hosts, 16 chips, 32 devices per role. Both roles use the Kimi-K3 megakernel backend of the vllm-torchtpu plugin with presharded weights, an FP8 KV cache and the Raiden prefill-to-decode KV transfer. The prefill is pipeline parallel: PP4 × PCP8 × TP1, one stage of 24, 24, 24 and 21 layers per host, the 8 devices of a host context parallel, 2048-token rank blocks, async scheduling and 512-token prefix matching. The prefill keeps a host-memory KV store that registers with a global registry on the prefill head, and a store node on each decode host lends host memory to that store as a second tier. The decode runs TP32 with attention DP2 × DCP16 in 512-token blocks, up to 128 requests at a time (up to 64 per attention group). The c72 server decodes without speculative decoding; the c32, c48 and c64 servers run DSpark on a per-batch-size draft schedule, 7 drafts per step at 1 or 2 requests and 3 drafts at 3 to 32, with at most 32 requests decoding at once. The draft count follows the engine's whole batch, so both attention groups verify the same width; at startup the engine checks that each range's widest batch fits one group's verify rows (128 rows with up to 3 drafts, 64 with more). Each run ends with a one-hour AgentX benchmark through the router.

| Server | AgentX concurrency | Decode | Failed host-store load | Decode-host store nodes |
|---|---|---|---|---|
| c32 | 32 | DSpark, 7 drafts at 1-2 requests, 3 at 3-32 | computed again on the prefill | 448 GiB per host |
| c48 | 48 | DSpark, 7 drafts at 1-2 requests, 3 at 3-32 | computed again on the prefill | 448 GiB per host |
| c64 | 64 | DSpark, 7 drafts at 1-2 requests, 3 at 3-32 | computed again on the prefill | 448 GiB per host |
| c64, v2 prefill MoE (with #117 merged) | 64 | DSpark, 7 drafts at 1-2 requests, 3 at 3-32 | computed again on the prefill | 448 GiB per host |
| c72 | 72 | no drafts | computed again on the prefill | 512 GiB per host |
| c100 | 100 | DSpark, 7 drafts at 1-2 requests, 3 at 3-64, none above 64 | computed again on the prefill | 512 GiB per host |
| c150 | 150 | no drafts | computed again on the prefill | 512 GiB per host |
| c200 | 200 | no drafts | computed again on the prefill | 512 GiB per host |
| 1P2D c60 | 60 | two c64 decodes | computed again on the prefill | 448 GiB per host |
| 1P3D c48 | 48 | three c64 decodes | computed again on the prefill | 448 GiB per host |

All keep 34 GiB of KV cache per rank on the decode and 30 GiB on the prefill, the most that runs, except the c32, c48, c64 and c200 servers' prefills, which keep 28 GiB so they can admit 16 requests, and the c32, c48 and c64 servers' decodes, which keep 27.5 GiB beside their hot-expert replicas. The commands below are the c72 server; [Other servers](#other-servers) lists what the others change.

**Hardware:** each instance needs its own TPU7x 2x2x4 slice (4 hosts with 4 chips each), so one 1P1D replica needs two slices. The hosts of a slice must reach each other over the data network, and the prefill and decode slices must reach each other for the KV transfer and the host KV store. In addition to what the servers use, each prefill host needs 512 GiB of host memory for the prefill's KV store and each decode host needs 512 GiB for its store node. `$PRESHARDED_DIR`, `$MODEL_DIR`, `$DSPARK_DIR` (DSpark servers) and the caches must be visible on every host (shared storage, or a copy on each host).

The [README](README.md) holds the setup this recipe shares with the others: placeholders, presharded weights, per-host variables, the shared and decode environments, the shared arguments, the global registry, and the router, smoke test, store nodes and benchmark. Both roles here add `export TPU_RAIDEN_POOL_TAGS_PER_LAYER=1` to the shared environment.

## Prefill environment

`VLLM_PP_LAYER_PARTITION` gives the four pipeline stages 24, 24, 24 and 21 of the 93 layers.

```bash
export VLLM_PP_LAYER_PARTITION=24,24,24,21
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
export TORCH_TPU_TIER2_COMPILATION_CACHE="${USER}_k31_pp4_prefill"
export TORCH_TPU_INTERNAL_TIER2_COMPILATION_CACHE="${USER}_k31_pp4_prefill"
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="$CACHE_ROOT/prefill/torch_tpu_tier3"
export LIBTPU_INIT_ARGS="--xla_tpu_enable_diagnostic_coordinator=false --tpu_hbm_report_enable=false --enable_runtime_uptime_telemetry=false --xla_tpu_dvfs_p_state=7"
```

## Prefill

With the [global registry](README.md#1p1d-global-registry) up, on each prefill host, with the shared and prefill environments. The prefill's host KV store uses 2 TiB over the 32 ranks (64 GiB per rank, 512 GiB per host) and joins the pool group of the decode-host store nodes. A host-store load that fails is computed again on the prefill (`kv_load_failure_policy: recompute`) instead of failing the request: with vLLM's default (`fail`) the decode still receives the request, without its KV, and computes the whole prompt itself one token a step while every other request waits. The prefill keeps 30 GiB of KV cache per rank in HBM, and sends its KV to a decode with DCP16 per attention DP group. `--long-prefill-token-threshold 4096` schedules at most 4096 new tokens of a long prompt per step, `--prefix-match-unit 512` matches cached prefixes in 512-token pages, and `--numa-bind --numa-bind-nodes 0 0 0 0 1 1 1 1` binds the 8 ranks of each prefill host to NUMA nodes 0 and 1, four ranks each:

```bash
LOADER_CFG=$(printf '{"presharded":"%s"}' "$PRESHARDED_DIR")
KV_TRANSFER_CFG=$(printf '{"kv_connector":"TPUMultiConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector","kv_role":"kv_producer","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"connectors":[{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_producer","kv_connector_extra_config":{"destination_decode_context_parallel_size":16}},{"kv_connector":"TPURaidenOffloadingConnector","kv_connector_module_path":"vllm_torchtpu.offload.raiden_connector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":2199023255552,"raiden_controller_port":27800,"raiden_job_name":"k31-mk-offload-0","store_server_ip":"%s","global_registry_address":"%s:27900","kv_pool_group":"k31-mk-1p1d-host-store"}}]}}' "$HEAD_IP" "$HEAD_IP")
"$VENV/bin/vllm" serve "$MODEL_DIR" --port 18540 "${COMMON_ARGS[@]}" \
  --pipeline-parallel-size 4 --prefill-context-parallel-size 8 --tensor-parallel-size 1 \
  --block-size 2048 --cp-kv-cache-interleave-size 2048 \
  --load-format megakernel --model-loader-extra-config "$LOADER_CFG" \
  --max-num-seqs 16 --max-num-batched-tokens 8192 --long-prefill-token-threshold 4096 \
  --async-scheduling --prefix-match-unit 512 \
  --numa-bind --numa-bind-nodes 0 0 0 0 1 1 1 1 \
  --kv-cache-memory-bytes 32212254720 \
  --kv-transfer-config "$KV_TRANSFER_CFG"
```

## Decode

On each decode host, with the shared and decode environments. The decode has only the Raiden transfer connector and keeps 34 GiB of KV cache per rank in HBM:

```bash
LOADER_CFG=$(printf '{"presharded":"%s","attention_dp":2}' "$PRESHARDED_DIR")
KV_TRANSFER_CFG='{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_consumer"}'
"$VENV/bin/vllm" serve "$MODEL_DIR" --port 19540 "${COMMON_ARGS[@]}" \
  --tensor-parallel-size 32 --decode-context-parallel-size 16 \
  --block-size 512 --cp-kv-cache-interleave-size 512 \
  --load-format megakernel --model-loader-extra-config "$LOADER_CFG" \
  --max-num-seqs 128 --max-num-batched-tokens 512 \
  --kv-cache-memory-bytes 36507222016 \
  --kv-transfer-config "$KV_TRANSFER_CFG"
```

## Other servers

The c32, c48 and c64 servers change the c72 server's commands as follows:

- The prefill loads the draft, so its last stage computes the draft's context (the last 2,048 positions' keys and values of its sliding-window layers) and writes it with each request's KDA states: `LOADER_CFG=$(printf '{"presharded":"%s","draft":"%s"}' "$PRESHARDED_DIR" "$DSPARK_DIR")`. Under the stages' default point-to-point hand-off its host-store loads can fail at a burst of long prompts; it keeps the c72 prefill's `kv_load_failure_policy: recompute`, which computes them again.
- The prefill keeps 28 GiB of KV cache per rank (`--kv-cache-memory-bytes 30064771072`) and adds `export TPU_PP_CHUNK_SLACK=3` to the prefill environment: a step may take up to four times a full prefix-free step before the chunk scheduler shortens its chunks (the default, 0.1, shortens chunks behind long cached prefixes).
- Each store node runs with `--dram_budget_bytes=481036337152` (448 GiB).
- The decode runs DSpark at `--max-num-seqs 32` with this loader and speculative configuration, adds `--speculative-config "$SPEC_CFG"` to its command and keeps 27.5 GiB of KV cache per rank (`--kv-cache-memory-bytes 29527900160`). Its MoE runs data-free hot-expert replicas at the B16x4, B24x4 and B32x4 verifies (`routed_expert_replica_shapes`): each EP group's last 16 experts have a copy on another group, and every step all cores pick the same copy of each from the step's routing, which evens out the EP groups' expert work. The copies hold 6.09 GiB more weights per device, hence the smaller KV cache. At the same verifies its routed expert stream runs an expert visit of one or two rows as one narrow pass (`routed_expert_narrow_shapes`, on by default at these verifies for an attention DP2 decode; `[]` turns it off):

```bash
LOADER_CFG=$(printf '{"presharded":"%s","attention_dp":2,"routed_expert_replica_shapes":[[32,4],[24,4],[16,4]],"synthetic_acceptance_lengths":{"3":3.006,"7":3.957}}' "$PRESHARDED_DIR")
SPEC_CFG=$(printf '{"method":"dspark","model":"%s","num_speculative_tokens":7,"num_speculative_tokens_per_batch_size":[[1,2,7],[3,32,3]],"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.957}' "$DSPARK_DIR")
```

The c64, v2 prefill MoE server needs #117 merged. It runs the c64 server's commands with the prefill's routed experts in the v2 prefill MoE, their block scales pre-expanded to u32 words at load: `LOADER_CFG=$(printf '{"presharded":"%s","draft":"%s","prefill_moe_v2":true,"prefill_moe_v2_preexpand_scales":true}' "$PRESHARDED_DIR" "$DSPARK_DIR")`. The pre-expanded scales add about 7.8 GiB of weights per stage, so its prefill keeps 20 GiB of KV cache per rank (`--kv-cache-memory-bytes 21474836480`); at 28 GiB a stage could not load its window program.

The c100 server makes only the draft and DSpark changes above (the prefill loads the draft, the decode runs DSpark with that loader configuration without `routed_expert_replica_shapes` and with `"routed_expert_narrow_shapes":[]`, at 34 GiB of KV cache), with 3 drafts up to 64 requests (`[[1,2,7],[3,64,3],[65,128,0]]` in `SPEC_CFG`, the widest batch whose verify fits one attention group's 128 rows). It keeps the c72 server's `--max-num-seqs 128`, 30 GiB of prefill KV cache and 512 GiB store nodes.

The c150 server runs the c72 server's commands. The c200 server changes the prefill to `--kv-cache-memory-bytes 30064771072` (28 GiB): on #54, at 30 GiB a stage could not load its window program for 16 requests. The c72 and c150 runs below booted at 30 GiB.

## 1P2D and 1P3D servers

The 1P2D c60 and 1P3D c48 servers run the c64, v2 prefill MoE server's prefill and two or three copies of its decode, each decode on its own 2x2x4 slice (48 and 64 chips). Each decode host runs a store node as in 1P1D, and the router spreads requests over the decodes with `--policy consistent_hash`, as in the [PP8 recipe](kimi_k31_pro_tpu7x_1pxd_pp8_prefill_dp2_decode.md). Nothing else changes.

At c32 one decode serves about 1.3 requests a second and the prefill runs well below its limit; the prefill starts to queue at about 3.2 requests a second. With two decodes, c60 serves 2.8 requests a second with about 6 requests running on each decode. With three, c48 serves 2.1 requests a second with about 3 on each, for higher interactivity.

With `--max-num-seqs 16` the prefill fills each pipeline window with up to 8 requests (#73). The chunk scheduler sizes chunks with a per-step cost model; it prices each query's attention at min(context, 2048), the DSA top-k, so chunks behind a long cached prefix are not clipped. A request holds its prefill slot for its chunks plus the three stage steps its last chunk takes to leave the pipeline; with 4 slots the prefill admitted 1.5 to 2.1 requests a second, and from 150 sessions on requests queued in front of it.

## Reference numbers

Measured results of the one-hour AgentX benchmark with each server (columns defined in the [README](README.md)).

| Server | Status | Requests | P90 TTFT (s) | P90 interactivity (tok/s/user) | P90 E2E latency (s) | Total tok/s | Total tok/s per chip |
|---|---|---|---|---|---|---|---|
| c32 | to refresh | 4,639 | 1.87 | 165.1 | 13.12 | 229,559 | 7,173.7 |
| c48 | to refresh | 6,134 | 2.73 | 83.3 | 24.19 | 262,871 | 8,214.7 |
| c64 | to refresh | 9,292 | 6.80 | 91.5 | 26.09 | 348,656 | 10,895.5 |
| c64, v2 prefill MoE (with #117 merged) | to refresh | 10,163 | 5.20 | 108.4 | 21.30 | 388,410 | 12,137.8 |
| c72 | current | 8,080 | 2.87 | 34.9 | 52.13 | 266,793 | 8,337.3 |
| c100 | to refresh | 10,233 | 8.10 | 28.3 | 63.30 | 321,801 | 10,056.3 |
| c150 | current | 10,877 | 29.90 | 24.3 | 95.66 | 329,142 | 10,285.7 |
| c200 | current | 7,471 | 159.19 | 19.6 | 214.34 | 233,613 | 7,300.4 |
| 1P2D c60 | current | 9,973 | 2.36 | 188.8 | 12.44 | 423,681 | 8,826.7 |
| 1P3D c48 | current | 7,387 | 2.01 | 247.3 | 10.01 | 335,986 | 5,249.8 |

The c32 run served 6ae1f956b (#152). It had no failed requests. Its P50 TTFT was 0.87 s and its P50 and P90 TPOT were 4.46 and 6.06 ms. The prefill served 97.3% of the queried prompt tokens from its HBM prefix cache and 0.1% from the host store, and computed 2.6%.

The c48 run served 8c2115fb1 (#98), before this change, which speeds up the B16x4 and B24x4 verifies its decode runs most of the time. It had no failed requests. Its P50 TTFT was 1.24 s and its P50 and P90 TPOT were 9.36 and 12.01 ms. The prefill served 96.7% of the queried prompt tokens from its HBM prefix cache and 0.4% from the host store.

The c64 run served 7d8d8a5ec (#115). It had no failed requests. Its P50 TTFT was 2.20 s and its P50 and P90 TPOT were 10.44 and 10.93 ms. The prefill served 95.5% of the queried prompt tokens from its HBM prefix cache and 0.9% from the host store, and computed 3.6%.

The c64, v2 prefill MoE run served 6ae1f956b (#152) with #117 merged. It had no failed requests. Its P50 TTFT was 1.58 s and its P50 and P90 TPOT were 8.60 and 9.22 ms. The prefill served 94.5% of the queried prompt tokens from its HBM prefix cache and 2.0% from the host store, and computed 3.5%.

The c100 run served 32242943 (#113) with #108, #115 and #116. It had no failed requests. Its P50 TTFT was 2.12 s and its P50 TPOT 28.26 ms. Above c100 the prefill limits the server: on the same code, c128 served 10,130.3 and c150 10,186.5 tok/s per chip at P90 TTFT 23.7 and 44.6 s.

The c72 and c150 runs served 1072c089 (#103) with this change. Neither had failed requests. P50 TTFT was 1.46 s (c72) and 11.05 s (c150), and P50 and P90 TPOT were 23.66 and 28.62 ms (c72) and 38.85 and 41.23 ms (c150). In the same window, the c72 server with the old `--max-num-seqs 4` and cost model served 7,928 requests at 8,152.9 tok/s per chip, P90 TTFT 5.24 s.

The 1P2D c60 and 1P3D c48 runs served 5f80145ca (#173) with the BF16 draft KV cache (the default) at acceptance lengths 3.006 and 3.957. Neither had failed requests. P50 TTFT was 1.29 s (c60) and 1.06 s (c48), and P50 and P90 TPOT were 4.39 and 5.30 ms (c60) and 3.32 and 4.04 ms (c48). Eval-only runs of the same servers on beb2bd1c0 (#169) (drafts verified against the target, so independent of the synthetic acceptance lengths) scored GSM8K 0.9810 (strict) on both and `kimi_tool_call_schema_full` 0.9902 (c60) and 0.9951 (c48).

The c200 run served #54 (2f75a918) with `--max-num-seqs 16` and the old cost model; #49, #55 to #57, #59 to #62 and #64 to #69 have since changed the prefill and the decode. It had no failed requests in the measured hour. P50 TTFT was 73.29 s, and P50 and P90 TPOT were 42.03 and 50.92 ms.
