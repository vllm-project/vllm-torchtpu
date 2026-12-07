# Kimi-K3.1-Pro on TPU7x: aggregate, AgentX at concurrency 1, 4, 8 and 10

This recipe serves Kimi-K3.1-Pro with one aggregate instance on one TPU7x 2x2x4 slice: 4 hosts, 16 chips, 32 devices, tensor parallelism 32. The same engine runs both the prefill and the decode megakernel programs, so there is no KV transfer, no router and no host-memory KV store. It uses the Kimi-K3 megakernel backend of the vllm-torchtpu plugin with presharded weights, DCP32 and an FP8 KV cache in 512-token blocks. The decode runs DSpark speculative decoding; the servers below differ only in how many requests decode at once and how many drafts each batch size gets. Requests above `--max-num-seqs` wait for a decode slot. Each run ends with a one-hour AgentX benchmark against the server.

| Server | AgentX concurrency | `--max-num-seqs` | `--max-num-batched-tokens` | Drafts per batch size |
|---|---|---|---|---|
| c1 | 1 | 1 | 8200 | 7 |
| c4 | 4 | 2 | 8208 | 7 |
| c4, schedule | 4 | 4 | 8224 | 7 at batch 1, 3 at batches 2-4 |
| c8 | 8 | 4 | 8256 | 7 at batches 1-2, 3 at batches 3-4 |
| c10 | 10 | 4 | 8256 | 7 at batches 1-2, 3 at batches 3-4 |

`--max-num-batched-tokens` is 8192 prompt tokens plus the 8 rows of a 7-draft verify for each request: `--max-num-seqs` requests for c1 and c4, 8 for c8 and c10.

**Hardware:** one TPU7x 2x2x4 slice (4 hosts with 4 chips each). The hosts of the slice must reach each other over the data network. `$PRESHARDED_DIR`, `$MODEL_DIR`, `$DSPARK_DIR` and the caches must be visible on every host (shared storage, or a copy on each host).

The [README](README.md) holds the placeholders, the presharded weights and the notes on synthetic acceptance that this recipe shares with the others.

## Per-host variables

The server command below runs once on each of the 4 hosts of the slice. Pick the server's values from the table above.

```bash
export NODE_RANK=0          # 0, 1, 2, 3 on the 4 hosts of the slice
export NODE_IP=10.0.0.10    # this host's IP
export HEAD_IP=10.0.0.10    # IP of host 0 of the slice
export CONCURRENCY=4 MAX_NUM_SEQS=4 MAX_NUM_BATCHED_TOKENS=8224
export SPEC_SCHEDULE='"num_speculative_tokens_per_batch_size":[[1,1,7],[2,4,3]],'  # empty for the 7-draft servers
mkdir -p "$CACHE_ROOT"/aggregate/{vllm-runtime,vllm-config,torch_tpu_tier3} "$HF_HOME_DIR" "$LOG_DIR/agentx" "$AIPERF_CACHE/dataset_mmap"
```

## Environment

```bash
export PYTHONPATH="$PLUGIN_SRC"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export TCMALLOC_AGGRESSIVE_DECOMMIT=true
export VLLM_USE_RUST_FRONTEND=1
export VLLM_RUST_FRONTEND_PATH="$VLLM_RS_BIN"
export VLLM_ENGINE_READY_TIMEOUT_S=14400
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
export TPU_LOG_DIR="$LOG_DIR/tpu"
export TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_LOCAL_BACKUP_TASK=0
export NPROC=2
export TMPDIR=/dev/shm
export LIBTPU_INIT_ARGS="--xla_tpu_enable_diagnostic_coordinator=false --tpu_hbm_report_enable=false --enable_runtime_uptime_telemetry=false --xla_tpu_dvfs_p_state=7"
export HF_MODULES_CACHE="$HF_HOME_DIR/modules-aggregate"
export VLLM_XLA_CACHE_PATH="$CACHE_ROOT/aggregate"
export VLLM_CACHE_ROOT="$CACHE_ROOT/aggregate/vllm-runtime"
export VLLM_CONFIG_ROOT="$CACHE_ROOT/aggregate/vllm-config"
export TORCH_TPU_TIER2_COMPILATION_CACHE="${USER}_k31_aggregate"
export TORCH_TPU_INTERNAL_TIER2_COMPILATION_CACHE="${USER}_k31_aggregate"
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="$CACHE_ROOT/aggregate/torch_tpu_tier3"
```

## Server

The server runs without a reasoning parser or a tool-call parser: AgentX replays fixed trajectories and does not use parsed reasoning or tool calls. Host 0 serves the API; hosts 1 to 3 run headless. The KV cache takes 14 GiB per rank in HBM, the most that runs under load at these batch sizes.

```bash
LOADER_CFG=$(printf '{"presharded":"%s","synthetic_acceptance_lengths":{"3":3.006,"7":3.957}}' "$PRESHARDED_DIR")
SPEC_CFG=$(printf '{"method":"dspark","model":"%s","num_speculative_tokens":7,%s"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.957}' "$DSPARK_DIR" "$SPEC_SCHEDULE")
if [ "$NODE_RANK" = 0 ]; then HOST_ARGS=(--host 0.0.0.0 --port 8000); else HOST_ARGS=(--headless); fi
"$VENV/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name moonshotai/Kimi-K3.1-Pro \
  --tokenizer-mode kimi_k3 \
  --tensor-parallel-size 32 --enable-expert-parallel \
  --nnodes 4 --node-rank "$NODE_RANK" --master-addr "$HEAD_IP" "${HOST_ARGS[@]}" \
  --distributed-timeout-seconds 1800 \
  --max-model-len 1048576 \
  --kv-cache-dtype fp8 --block-size 512 --cp-kv-cache-interleave-size 512 \
  --trust-remote-code --language-model-only \
  --mamba-cache-mode align --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --decode-context-parallel-size 32 \
  --load-format megakernel --model-loader-extra-config "$LOADER_CFG" \
  --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --kv-cache-memory-bytes 15032385536 \
  --speculative-config "$SPEC_CFG"
```

## Smoke test and benchmark

Once `curl http://$HEAD_IP:8000/health` succeeds:

```bash
curl --silent --show-error --fail-with-body --max-time 600 \
  --header 'Content-Type: application/json' \
  --data '{"model":"moonshotai/Kimi-K3.1-Pro","messages":[{"role":"user","content":"What is 2+2? Answer with one number."}],"max_tokens":64,"temperature":0}' \
  "http://$HEAD_IP:8000/v1/chat/completions"
```

One-hour AgentX benchmark, from host 0, with `aiperf` from [agentx-harness](https://github.com/SemiAnalysisAI/agentx-harness) at commit `56a0cf7`:

```bash
HF_HOME="$HF_HUB_CACHE_DIR" HF_MODULES_CACHE="$HF_HOME_DIR/modules-aiperf" \
AIPERF_DATASET_MMAP_CACHE_DIR="$AIPERF_CACHE/dataset_mmap" \
AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
AIPERF_DATASET_PUBLIC_DATASET_TIMEOUT=1800 \
AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
aiperf profile \
  --scenario inferencex-agentx-mvp \
  --url http://localhost:8000 --endpoint /v1/chat/completions \
  --endpoint-type chat --streaming --model moonshotai/Kimi-K3.1-Pro \
  --concurrency "$CONCURRENCY" --benchmark-duration 3600 \
  --stats-interval 30 --random-seed 42 \
  --failed-request-threshold 0.10 \
  --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 \
  --warmup-grace-period 1800 --use-server-token-count \
  --no-gpu-telemetry --tokenizer "$MODEL_DIR" --tokenizer-trust-remote-code \
  --num-dataset-entries 393 --slice-duration 1.0 \
  --server-metrics http://localhost:8000/metrics \
  --output-artifact-dir "$LOG_DIR/agentx" \
  --export-level raw \
  --public-dataset semianalysis_cc_traces_weka_062126
```

## Reference numbers

Measured results of the one-hour AgentX benchmark with each server (columns defined in the [README](README.md)).

| Server | Status | Requests | P90 TTFT (s) | P90 interactivity (tok/s/user) | P90 E2E latency (s) | Total tok/s | Total tok/s per chip |
|---|---|---|---|---|---|---|---|
| c1 | current | 305 | 0.98 | 472.1 | 11.87 | 26,022 | 1,626.4 |
| c4 | current | 696 | 1.04 | 355.8 | 9.73 | 37,022 | 2,313.9 |
| c4, schedule | to refresh | 692 | 1.08 | 261.8 | 9.69 | 36,472 | 2,279.5 |
| c8 | to refresh | 1,386 | 1.29 | 213.1 | 9.66 | 60,740 | 3,796.3 |
| c10 | to refresh | 1,564 | 1.43 | 209.7 | 10.50 | 70,517 | 4,407.3 |

The c1 and c4 runs served 5f80145ca (#173) with the BF16 draft KV cache (the default) at acceptance lengths 3.006 and 3.957; they had no failed requests, P50 TTFT 0.40 and 0.33 s, and P50 and P90 TPOT 2.02 and 2.12 ms (c1) and 2.11 and 2.81 ms (c4). Eval-only runs of these servers on beb2bd1c0 (#169) (drafts verified against the target, so independent of the synthetic acceptance lengths) scored GSM8K 0.9803 (c1) and 0.9788 (c4) strict and `kimi_tool_call_schema_full` 0.9951 on both. The earlier c1 and c4 runs served main at 327204a3, the c8 run 573b87fd0 with the B4x4 and B2x8 verify changes, and the c10 run 22b40843a with the vectorized batched row entry, the owner embedding rows at B4x4 and B2x8 and the draft and entry ops at the decoder's compile effort (this change without the transposed draft q weight). Those earlier c1 and c4 runs predate the aggregate prefill switches, and the c4 runs also the routed expert stream at their 16-row verifies (2 requests with 7 drafts, 4 requests with 3 drafts), the two-stage combine at 2 requests with 7 drafts and the B4x4 and B2x8 verify changes of 573b87fd0. None had failed requests. The earlier c1 and c4 runs had no degenerate completions; in the c8 run 8 of 1,386 completions (0.6%) and in the c10 run 8 of 1,564 (0.5%) degenerated before their end marker. In those runs P50 TTFT was 0.46, 0.36, 0.35, 0.34 and 0.36 s, and P50 and P90 TPOT were 1.95 and 2.04 ms (c1), 2.05 and 3.21 ms (c4), 2.06 and 3.82 ms (c4, schedule), 3.05 and 4.69 ms (c8) and 3.40 and 4.77 ms (c10).

Accuracy, from an eval-only run of commit 8340c338 with `moonshotai/Kimi-K3.1-Pro` at revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e`, the DSpark head at revision `6a2ef20a05efe88aabbf9ecaa12d020c3b0edf94` and the c4 server, drafts verified against the target (no synthetic acceptance fields) and `--enable-auto-tool-choice --tool-call-parser kimi_k3 --reasoning-parser kimi_k3` added: GSM8K exact match 0.9803 (strict) and 0.9795 (flexible extract) over 1,319 questions, and `kimi_tool_call_schema_full` 0.9926 over 408 samples.
