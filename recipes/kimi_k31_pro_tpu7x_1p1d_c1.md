# Kimi-K3.1-Pro on TPU7x: 1P1D, AgentX at concurrency 1

This recipe serves Kimi-K3.1-Pro with one prefill instance and one decode instance (1P1D), each on its own TPU7x 2x2x4 slice: 4 hosts, 16 chips, 32 devices, tensor parallelism 32 per role. Both roles use the Kimi-K3 megakernel backend of the vllm-torchtpu plugin with presharded weights, DCP32, an FP8 KV cache in 512-token blocks, the Raiden prefill-to-decode KV transfer, and a host-memory KV store. The decode runs one request at a time with DSpark speculative decoding, 7 drafts per step (B1x8: one sequence of 8 rows). The run ends with a one-hour AgentX benchmark through the router at concurrency 1.

**Hardware:** each instance needs its own TPU7x 2x2x4 slice (4 hosts with 4 chips each), so one 1P1D replica needs two slices. The hosts of a slice must reach each other over the data network, and the prefill and decode slices must reach each other for the KV transfer. `$PRESHARDED_DIR`, `$MODEL_DIR`, `$DSPARK_DIR` and the caches must be visible on every host (shared storage, or a copy on each host).

DSpark here uses synthetic acceptance (`rejection_sample_method: synthetic`): the decoder accepts drafts at a fixed mean length per draft width (3.69 with 7 drafts) instead of verifying them against the target, so throughput does not depend on the prompts. Remove those fields to verify drafts for real.

## Placeholders

| Variable | Meaning |
|---|---|
| `$VENV` | Python environment with vLLM 0.32.0 and the vllm-torchtpu plugin and its TPU dependencies |
| `$PLUGIN_SRC` | `src/` of the vllm-torchtpu checkout at this change (put first on `PYTHONPATH`) |
| `$VLLM_RS_BIN` | vLLM's Rust frontend binary `vllm-rs`, built from the `rust/` directory of vLLM v0.32.0 |
| `$ROUTER_BIN` | `vllm-router` from vllm-project/router |
| `$MODEL_DIR` | Hugging Face snapshot of [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) |
| `$DSPARK_DIR` | Hugging Face snapshot of the DSpark head [`Inferact/Kimi-K3.1-Pro-DSpark-preview`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark-preview) |
| `$PRESHARDED_DIR` | Kimi-K3.1-Pro weights presharded for TP32 (below) |
| `$HF_HUB_CACHE_DIR` | Hugging Face hub cache that holds the model, tokenizer and AgentX dataset |
| `$HF_HOME_DIR` | `HF_HOME` for the servers (module caches) |
| `$CACHE_ROOT` | Compilation caches, one tree per role |
| `$AIPERF_CACHE` | aiperf cache directory |
| `$LOG_DIR` | Run directory for TPU logs and benchmark artifacts |
| `$PREFILL_HEAD_IP`, `$DECODE_HEAD_IP` | IP of host 0 of the prefill slice and of the decode slice |

## Presharded weights

The megakernel backend loads weights from a per-rank TP32 layout. Write it once from the Hugging Face checkpoints with the plugin's tool, run from the plugin checkout; it uses only the CPU. `preshard k3` writes the rank cache: run it on each of the 4 hosts of one slice, 8 ranks per host. Then, on one host, `preshard indexer` adds the Kimi-K3.1 indexer to the rank cache, `preshard prefill` and `preshard prefill-experts` write the prefill's projection cache and expert families, and `preshard dspark` writes the DSpark head into `$PRESHARDED_DIR/dspark-<the first 8 characters of the name of $DSPARK_DIR>`, where the decode looks for it.

```bash
cd "$PLUGIN_SRC/.."
export PYTHONPATH="$PLUGIN_SRC:$PWD" JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1
# On each of the 4 hosts, with NODE_RANK 0, 1, 2, 3:
MEGAKERNEL_TOOL_WORKER=1 "$VENV/bin/python" -m tools.megakernel \
  preshard k3 --checkpoint "$MODEL_DIR" --output "$PRESHARDED_DIR" \
  --ranks "$(seq -s, $((8 * NODE_RANK)) $((8 * NODE_RANK + 7)))"
# Then on one host:
"$VENV/bin/python" -m tools.megakernel preshard indexer --checkpoint "$MODEL_DIR" --output "$PRESHARDED_DIR"
"$VENV/bin/python" -m tools.megakernel preshard prefill --checkpoint "$MODEL_DIR" --output "$PRESHARDED_DIR"
"$VENV/bin/python" -m tools.megakernel preshard prefill-experts --source "$PRESHARDED_DIR" --output "$PRESHARDED_DIR"
"$VENV/bin/python" -m tools.megakernel preshard dspark --draft "$DSPARK_DIR" --output "$PRESHARDED_DIR"
"$VENV/bin/python" -m tools.megakernel preshard verify-indexer --against "$PRESHARDED_DIR" --checkpoint "$MODEL_DIR"
```

## Per-host variables

Every server command below runs once on each of the 4 hosts of its role's slice.

```bash
export NODE_RANK=0          # 0, 1, 2, 3 on the 4 hosts of this role's slice
export NODE_IP=10.0.0.10    # this host's IP
export HEAD_IP=10.0.0.10    # IP of host 0 of this role's slice ($PREFILL_HEAD_IP or $DECODE_HEAD_IP)
mkdir -p "$CACHE_ROOT"/{prefill,decode}/{vllm-runtime,vllm-config,torch_tpu_tier3} "$HF_HOME_DIR" "$LOG_DIR/agentx" "$AIPERF_CACHE/dataset_mmap"
```

## Environment shared by both roles

```bash
export PYTHONPATH="$PLUGIN_SRC"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export VLLM_USE_RUST_FRONTEND=1
export VLLM_RUST_FRONTEND_PATH="$VLLM_RS_BIN"
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120
export HF_HOME="$HF_HOME_DIR"
export HF_HUB_CACHE="$HF_HUB_CACHE_DIR"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_TARGET_DEVICE=tpu
export VLLM_NO_USAGE_STATS=1
export VLLM_HOST_IP="$NODE_IP"
export VLLM_SERVER_DEV_MODE=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=10800
export TPU_CHIPS_PER_HOST_BOUNDS="2,2,1"
export TPU_HOST_BOUNDS="1,1,4"
export TPU_NODE_ID="$NODE_RANK"
export TPU_SKIP_MDS_QUERY=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TPU_MOE_HIERARCHICAL_EP=1
export TPU_LATENT_PROJ_INTRA_CHIP_TP=1
export ONEHOT_MOE_PERMUTE_THRESHOLD=32768
export TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1
export TPU_USE_RAIDEN_KV_CACHE_MANAGER=1
export TPU_RAIDEN_KIMIK3_ADMISSION=1
export TPU_KV_RESHARD_TRANSPORT=raiden
export TPU_RAIDEN_RESHARD_IMPL=store
export TPU_RAIDEN_TRANSFER_PARALLELISM=32
export TPU_RAIDEN_PREFIX_AWARE_LOAD=1
export TPU_RAIDEN_TRANSFER_NUM_SLOTS=1
export TPU_RAIDEN_DST_SHARDS=32
export TPU_RAIDEN_POOL_STAGING_LEASES=16
export TPU_P2P_WAIT_PULL_TIMEOUT=900
export RAIDEN_EXPECTED_WORKERS_TIMEOUT_S=1800
export RAIDEN_NUMA_POLICY=bind
export TPU_RAIDEN_ADVERTISE_HOST="$HEAD_IP"
export TPU_RAIDEN_JOB_NAME=k31-mk-0
export TPU_RAIDEN_ENGINE_ID=k31-mk-0-engine
export TPU_KV_TRANSFER_NAMESPACE=k31-mk-0
export TPU_LOG_DIR="$LOG_DIR/tpu"
export TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_LOCAL_BACKUP_TASK=0
export NPROC=2
export TMPDIR=/dev/shm
```

## Prefill environment

```bash
export HF_MODULES_CACHE="$HF_HOME_DIR/modules-prefill"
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

## Decode environment

The decode adds `--xla_tpu_sink_dma_done=true`; the prefill does not use it.

```bash
export HF_MODULES_CACHE="$HF_HOME_DIR/modules-decode"
export TPU_RAIDEN_CONTROLLER_ADDRESS="$HEAD_IP:28340"
export TPU_RAIDEN_RESHARD_PORT_BASE=28340
export TPU_RAIDEN_STORE_DISPATCH_PORT_BASE=28440
export TPU_KV_TRANSFER_PORT=30340
export TPU_SIDE_CHANNEL_PORT=30740
export VLLM_XLA_CACHE_PATH="$CACHE_ROOT/decode"
export VLLM_CACHE_ROOT="$CACHE_ROOT/decode/vllm-runtime"
export VLLM_CONFIG_ROOT="$CACHE_ROOT/decode/vllm-config"
export TORCH_TPU_TIER2_COMPILATION_CACHE="${USER}_k31_decode"
export TORCH_TPU_INTERNAL_TIER2_COMPILATION_CACHE="${USER}_k31_decode"
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="$CACHE_ROOT/decode/torch_tpu_tier3"
export TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT=0
export LIBTPU_INIT_ARGS="--xla_tpu_enable_diagnostic_coordinator=false --tpu_hbm_report_enable=false --enable_runtime_uptime_telemetry=false --xla_tpu_dvfs_p_state=7 --xla_tpu_sink_dma_done=true"
```

## Arguments shared by both roles

The servers run without a reasoning parser or a tool-call parser: AgentX replays fixed trajectories and does not use parsed reasoning or tool calls.

```bash
COMMON_ARGS=(
  --served-model-name moonshotai/Kimi-K3.1-Pro
  --tensor-parallel-size 32 --enable-expert-parallel
  --nnodes 4 --node-rank "$NODE_RANK" --master-addr "$HEAD_IP"
  --distributed-timeout-seconds 1800
  --max-model-len 1048576
  --kv-cache-dtype fp8 --block-size 512
  --decode-context-parallel-size 32 --cp-kv-cache-interleave-size 512
  --trust-remote-code --language-model-only
  --mamba-cache-mode align --enable-prefix-caching
  --enable-prompt-tokens-details
  --tokenizer-mode kimi_k3
)
```

## Prefill

On each prefill host, with the shared and prefill environments:

```bash
LOADER_CFG=$(printf '{"presharded":"%s","draft":"%s"}' "$PRESHARDED_DIR" "$DSPARK_DIR")
KV_TRANSFER_CFG=$(printf '{"kv_connector":"TPUMultiConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_producer"},{"kv_connector":"TPURaidenOffloadingConnector","kv_connector_module_path":"vllm_torchtpu.offload.raiden_connector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":1649267441664,"raiden_controller_port":27800,"raiden_job_name":"k31-mk-offload-0","store_server_ip":"%s"}}]}}' "$HEAD_IP")
"$VENV/bin/vllm" serve "$MODEL_DIR" --port 18540 "${COMMON_ARGS[@]}" \
  --load-format megakernel --model-loader-extra-config "$LOADER_CFG" \
  --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --kv-cache-memory-bytes 19327352832 \
  --kv-transfer-config "$KV_TRANSFER_CFG"
```

## Decode

On each decode host, with the shared and decode environments:

```bash
LOADER_CFG=$(printf '{"presharded":"%s","synthetic_acceptance_lengths":{"3":2.88,"7":3.69}}' "$PRESHARDED_DIR")
SPEC_CFG=$(printf '{"method":"dspark","model":"%s","num_speculative_tokens":7,"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.69}' "$DSPARK_DIR")
KV_TRANSFER_CFG=$(printf '{"kv_connector":"TPUMultiConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_consumer"},{"kv_connector":"TPURaidenOffloadingConnector","kv_connector_module_path":"vllm_torchtpu.offload.raiden_connector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":1649267441664,"raiden_controller_port":28800,"raiden_job_name":"k31-mk-offload-0","store_server_ip":"%s"}}]}}' "$HEAD_IP")
"$VENV/bin/vllm" serve "$MODEL_DIR" --port 19540 "${COMMON_ARGS[@]}" \
  --load-format megakernel --model-loader-extra-config "$LOADER_CFG" \
  --max-num-seqs 1 --max-num-batched-tokens 512 \
  --kv-cache-memory-bytes 19327352832 \
  --speculative-config "$SPEC_CFG" \
  --kv-transfer-config "$KV_TRANSFER_CFG"
```

## Router, smoke test and benchmark

Start the router on the prefill head once both roles report healthy (`curl http://$PREFILL_HEAD_IP:18540/health` and `curl http://$DECODE_HEAD_IP:19540/health`):

```bash
"$ROUTER_BIN" --host 0.0.0.0 --port 18888 \
  --vllm-pd-disaggregation \
  --prefill "http://$PREFILL_HEAD_IP:18540" \
  --decode "http://$DECODE_HEAD_IP:19540" \
  --policy consistent_hash \
  --request-timeout-secs 5000 --worker-startup-timeout-secs 300 \
  --health-check-interval-secs 30 --disable-retries \
  --prometheus-host 0.0.0.0 --prometheus-port 18889
```

Smoke test:

```bash
curl --silent --show-error --fail-with-body --max-time 600 \
  --header 'Content-Type: application/json' \
  --data '{"model":"moonshotai/Kimi-K3.1-Pro","messages":[{"role":"user","content":"What is 2+2? Answer with one number."}],"max_tokens":64,"temperature":0}' \
  "http://$PREFILL_HEAD_IP:18888/v1/chat/completions"
```

One-hour AgentX benchmark at concurrency 1, from the prefill head, with `aiperf` from [agentx-harness](https://github.com/SemiAnalysisAI/agentx-harness) at commit `56a0cf7`:

```bash
HF_HOME="$HF_HUB_CACHE_DIR" HF_MODULES_CACHE="$HF_HOME_DIR/modules-aiperf" \
AIPERF_DATASET_MMAP_CACHE_DIR="$AIPERF_CACHE/dataset_mmap" \
AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
AIPERF_DATASET_PUBLIC_DATASET_TIMEOUT=1800 \
AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
aiperf profile \
  --scenario inferencex-agentx-mvp \
  --url http://localhost:18888 --endpoint /v1/chat/completions \
  --endpoint-type chat --streaming --model moonshotai/Kimi-K3.1-Pro \
  --concurrency 1 --benchmark-duration 3600 \
  --stats-interval 30 --random-seed 42 \
  --failed-request-threshold 0.10 \
  --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 \
  --warmup-grace-period 1800 --use-server-token-count \
  --no-gpu-telemetry --tokenizer "$MODEL_DIR" --tokenizer-trust-remote-code \
  --num-dataset-entries 393 --slice-duration 1.0 \
  --server-metrics http://localhost:18889/metrics \
  --output-artifact-dir "$LOG_DIR/agentx" \
  --export-level raw \
  --public-dataset semianalysis_cc_traces_weka_062126
```

## Reference numbers

Measured result of the one-hour AgentX benchmark with this recipe. P90 interactivity is 1000 / P90 TPOT in ms (aiperf `inter_token_latency`). P90 E2E latency is aiperf's P90 `request_latency`, from request sent to last token. Total tok/s is input plus output tokens per second; per chip divides it by the 32 chips of the two 2x2x4 slices.

These reference numbers are stale: the run used the earlier synthetic acceptance lengths (3.78 with 7 drafts), not this recipe's 3.69.

| AgentX concurrency | Decode | Requests | P90 TTFT (s) | P90 interactivity (tok/s/user) | P90 E2E latency (s) | Total tok/s | Total tok/s per chip |
|---|---|---|---|---|---|---|---|
| 1 | DSpark, DCP32, `--max-num-seqs` 1, 7 drafts | 290 | 1.34 | 412.0 | 13.95 | 23,496 | 734.2 |

The run had no failed requests. Its P50 TTFT was 0.74 s and its P50 and P90 TPOT were 2.285 ms and 2.427 ms. It served this change's decode kernels without the last kernel commit, which reduces the B1x8 decode step by about a further 0.03 ms in the decode microbenchmark.
