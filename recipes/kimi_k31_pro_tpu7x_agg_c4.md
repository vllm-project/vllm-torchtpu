# Kimi-K3.1-Pro on TPU7x: aggregate, AgentX at concurrency 4

This recipe serves Kimi-K3.1-Pro with one aggregate instance on one TPU7x 2x2x4 slice: 4 hosts, 16 chips, 32 devices, tensor parallelism 32. The same engine runs both the prefill and the decode megakernel programs, so there is no KV transfer, no router and no host-memory KV store. It uses the Kimi-K3 megakernel backend of the vllm-torchtpu plugin with presharded weights, DCP32 and an FP8 KV cache in 512-token blocks. The decode runs up to 2 requests at a time with DSpark speculative decoding, 7 drafts per step at batch sizes 1 and 2 (B1x8 and B2x8: one or two sequences of 8 rows); requests above 2 wait for a decode slot. The run ends with a one-hour AgentX benchmark against the server at concurrency 4.

**Hardware:** one TPU7x 2x2x4 slice (4 hosts with 4 chips each). The hosts of the slice must reach each other over the data network. `$PRESHARDED_DIR`, `$MODEL_DIR`, `$DSPARK_DIR` and the caches must be visible on every host (shared storage, or a copy on each host).

DSpark here uses synthetic acceptance (`rejection_sample_method: synthetic`): the decoder accepts drafts at a fixed mean length per draft width (3.69 with 7 drafts) instead of verifying them against the target, so throughput does not depend on the prompts. Remove those fields to verify drafts for real.

## Placeholders

| Variable | Meaning |
|---|---|
| `$VENV` | Python environment with vLLM 0.32.0 and the vllm-torchtpu plugin and its TPU dependencies (the measured run used torch_tpu 0.2.0) |
| `$PLUGIN_SRC` | `src/` of the vllm-torchtpu checkout at this change (put first on `PYTHONPATH`) |
| `$VLLM_RS_BIN` | vLLM's Rust frontend binary `vllm-rs`, built from the `rust/` directory of vLLM v0.32.0 |
| `$MODEL_DIR` | Hugging Face snapshot of [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) |
| `$DSPARK_DIR` | Hugging Face snapshot of the DSpark head [`Inferact/Kimi-K3.1-Pro-DSpark-preview`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark-preview) |
| `$PRESHARDED_DIR` | Kimi-K3.1-Pro weights presharded for TP32 (below) |
| `$HF_HUB_CACHE_DIR` | Hugging Face hub cache that holds the model, tokenizer and AgentX dataset |
| `$HF_HOME_DIR` | `HF_HOME` for the server (module caches) |
| `$CACHE_ROOT` | Compilation caches |
| `$LOG_DIR` | Run directory for TPU logs and benchmark artifacts |
| `$HEAD_IP` | IP of host 0 of the slice |

## Presharded weights

The megakernel backend loads weights from a per-rank TP32 layout. Write it once from the Hugging Face checkpoints with the plugin's tool, run from the plugin checkout; it uses only the CPU. `preshard k3` writes the rank cache: run it on each of the 4 hosts of the slice, 8 ranks per host. Then, on one host, `preshard indexer` adds the Kimi-K3.1 indexer to the rank cache, `preshard prefill` and `preshard prefill-experts` write the prefill's projection cache and expert families, and `preshard dspark` writes the DSpark head into `$PRESHARDED_DIR/dspark-<the first 8 characters of the name of $DSPARK_DIR>`, where the decode looks for it.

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

The server command below runs once on each of the 4 hosts of the slice.

```bash
export NODE_RANK=0          # 0, 1, 2, 3 on the 4 hosts of the slice
export NODE_IP=10.0.0.10    # this host's IP
export HEAD_IP=10.0.0.10    # IP of host 0 of the slice
mkdir -p "$CACHE_ROOT"/aggregate/{vllm-runtime,vllm-config,torch_tpu_tier3} "$HF_HOME_DIR" "$LOG_DIR/agentx"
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

The server runs without a reasoning parser or a tool-call parser: AgentX replays fixed trajectories and does not use parsed reasoning or tool calls. Host 0 serves the API; hosts 1 to 3 run headless.

```bash
LOADER_CFG=$(printf '{"presharded":"%s","synthetic_acceptance_lengths":{"7":3.69}}' "$PRESHARDED_DIR")
SPEC_CFG=$(printf '{"method":"dspark","model":"%s","num_speculative_tokens":7,"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.69}' "$DSPARK_DIR")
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
  --max-num-seqs 2 --max-num-batched-tokens 8208 \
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

One-hour AgentX benchmark at concurrency 4, with `aiperf` 0.12.0 (commit `89b2186`, the `utils/aiperf` submodule of [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) at commit `8ba71d0`):

```bash
aiperf profile \
  --scenario agentx \
  --url "http://$HEAD_IP:8000" --endpoint /v1/chat/completions \
  --model moonshotai/Kimi-K3.1-Pro --tokenizer moonshotai/Kimi-K3.1-Pro --tokenizer-trust-remote-code \
  --concurrency 4 --benchmark-duration 3600 \
  --failed-request-threshold 0.10 \
  --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 \
  --warmup-grace-period 3600 \
  --max-context-length 1048576 \
  --server-metrics "http://$HEAD_IP:8000/metrics" \
  --output-artifact-dir "$LOG_DIR/agentx" \
  --public-dataset semianalysis_cc_traces_weka_062126
```

## Reference numbers

Measured result of the one-hour AgentX benchmark with this recipe. P90 interactivity is 1000 / P90 TPOT in ms (aiperf `inter_token_latency`). P90 E2E latency is aiperf's P90 `request_latency`, from request sent to last token. Total tok/s is input plus output tokens per second; per chip divides it by the 16 chips of the 2x2x4 slice.

These reference numbers are stale: the run used the earlier synthetic acceptance lengths (3.78 with 7 drafts), not this recipe's 3.69.

| AgentX concurrency | Decode | Requests | P90 TTFT (s) | P90 interactivity (tok/s/user) | P90 E2E latency (s) | Total tok/s | Total tok/s per chip |
|---|---|---|---|---|---|---|---|
| 4 | DSpark, DCP32, `--max-num-seqs` 2, 7 drafts | 662 | 1.74 | 268.1 | 12.73 | 35,329 | 2,208.1 |

The run used `moonshotai/Kimi-K3.1-Pro` at revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` and the DSpark head at revision `6a2ef20a05efe88aabbf9ecaa12d020c3b0edf94`, and served this branch at commit 8340c338; the later commits (#20, #21) do not change the DCP32 aggregate decode shapes. It had no failed requests. Its P50 TTFT was 0.37 s and its P50 and P90 TPOT were 2.45 ms and 3.73 ms.

Accuracy, from an eval-only run of the same code and checkpoints with this recipe's server, drafts verified against the target (no synthetic acceptance fields) and `--enable-auto-tool-choice --tool-call-parser kimi_k3 --reasoning-parser kimi_k3` added: GSM8K exact match 0.9803 (strict) and 0.9795 (flexible extract) over 1,319 questions, and `kimi_tool_call_schema_full` 0.9926 over 408 samples.
