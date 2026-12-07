# Kimi-K3.1-Pro on TPU7x

These recipes serve Kimi-K3.1-Pro on TPU7x 2x2x4 slices (4 hosts, 16 chips, 32 devices each) with the Kimi-K3 megakernel backend of the vllm-torchtpu plugin, presharded weights and an FP8 KV cache, and end with a one-hour AgentX benchmark. Each recipe lists its servers, their commands and their measured numbers; this page holds what they share.

| Recipe | Layout | Servers (AgentX concurrency) |
|---|---|---|
| [Aggregate](kimi_k31_pro_tpu7x_agg.md) | One slice; one engine runs the prefill and the decode | c1, c4, c8 |
| [DCP32 prefill, DCP32 decode](kimi_k31_pro_tpu7x_1p1d_dcp32_prefill_dcp32_decode.md) | 1P1D: one slice per role | c1, c8, c16, c32 |
| [DCP32 prefill, attention DP2 decode](kimi_k31_pro_tpu7x_1p1d_dcp32_prefill_dp2_decode.md) | 1P1D | c48 |
| [PP4 × PCP8 prefill, attention DP2 decode](kimi_k31_pro_tpu7x_1p1d_pp4_prefill_dp2_decode.md) | 1P1D to 1P3D | c32 to c200; 1P2D c60, 1P3D c48 |
| [PP8 × PCP8 prefill, attention DP2 decodes](kimi_k31_pro_tpu7x_1pxd_pp8_prefill_dp2_decode.md) | 1P2D to 1P4D: a 2x4x4 prefill slice and one 2x2x4 slice per decode | c200, c236, c240, c264, c300 |

DSpark here uses synthetic acceptance (`rejection_sample_method: synthetic`): the decoder accepts drafts at a fixed mean length per draft width (3.957 with 7 drafts, 3.006 with 3 drafts: the [golden acceptance length distribution of `Inferact/Kimi-K3.1-Pro-DSpark`](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/infx/golden_al_distribution/kimi-k3.1-pro__dspark__kimi-k3.1-pro-dspark__probabilistic-block.yaml)) instead of verifying them against the target, so throughput does not depend on the prompts. These are InferenceX's current golden acceptance lengths for the Kimi-K3.1 DSpark draft (probabilistic draft, block verify). Remove those fields to verify drafts for real.

In the reference numbers, P90 interactivity is 1000 / P90 TPOT in ms (aiperf `inter_token_latency`), P90 E2E latency is aiperf's P90 `request_latency`, from request sent to last token, and total tok/s is input plus output tokens per second; per chip divides it by the chips of the slices the recipe uses (16 for the aggregate, 32 for 1P1D). A row whose status is "to refresh" was measured with the preview DSpark head, at earlier synthetic acceptance lengths or with earlier code.

## Placeholders

| Variable | Meaning |
|---|---|
| `$VENV` | Python environment with vLLM 0.32.0 and the vllm-torchtpu plugin and its TPU dependencies, which provide the `global_registry_server` and `kv_cache_host_store_node_main` commands (the measured runs used torch_tpu 0.2.1) |
| `$PLUGIN_SRC` | `src/` of the vllm-torchtpu checkout at this change (put first on `PYTHONPATH`) |
| `$VLLM_RS_BIN` | vLLM's Rust frontend binary `vllm-rs`, built from the `rust/` directory of vLLM v0.32.0 |
| `$ROUTER_BIN` | 1P1D: `vllm-router` from vllm-project/router |
| `$MODEL_DIR` | Hugging Face snapshot of [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) |
| `$DSPARK_DIR` | Hugging Face snapshot of the DSpark head [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) |
| `$PRESHARDED_DIR` | Kimi-K3.1-Pro weights presharded for TP32 (below) |
| `$HF_HUB_CACHE_DIR` | Hugging Face hub cache that holds the model, tokenizer and AgentX dataset |
| `$HF_HOME_DIR` | `HF_HOME` for the servers (module caches) |
| `$CACHE_ROOT` | Compilation caches, one tree per role |
| `$AIPERF_CACHE` | aiperf cache directory |
| `$LOG_DIR` | Run directory for TPU logs, the global registry log and benchmark artifacts |
| `$PREFILL_HEAD_IP`, `$DECODE_HEAD_IP` | 1P1D: IP of host 0 of the prefill slice and of the decode slice |
| `$HEAD_IP` | Aggregate: IP of host 0 of the slice |

## Presharded weights

The megakernel backend loads weights from a per-rank TP32 layout (a PP4 × PCP8 prefill stage device reads four TP32 rank directories). Write it once from the Hugging Face checkpoints with the plugin's tool, run from the plugin checkout; it uses only the CPU. `preshard k3` writes the rank cache: run it on each of the 4 hosts of one slice, 8 ranks per host. Then, on one host, `preshard indexer` adds the Kimi-K3.1 indexer to the rank cache, `preshard prefill` and `preshard prefill-experts` write the prefill's projection cache and expert families, and `preshard dspark` writes the DSpark head into `$PRESHARDED_DIR/dspark-<the first 8 characters of the name of $DSPARK_DIR>`, where the decode looks for it.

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

`preshard dspark` is needed only for the DSpark servers.

## 1P1D: per-host variables

Every server command below runs once on each of the 4 hosts of its role's slice.

```bash
export NODE_RANK=0          # 0, 1, 2, 3 on the 4 hosts of this role's slice
export NODE_IP=10.0.0.10    # this host's IP
export HEAD_IP=10.0.0.10    # IP of host 0 of this role's slice ($PREFILL_HEAD_IP or $DECODE_HEAD_IP)
mkdir -p "$CACHE_ROOT"/{prefill,decode}/{vllm-runtime,vllm-config,torch_tpu_tier3} "$HF_HOME_DIR" "$LOG_DIR/agentx" "$AIPERF_CACHE/dataset_mmap"
```

## 1P1D: environment shared by both roles

`PYTHONHASHSEED=0` gives every store the same block-hash seed, which the global registry needs. `RAIDEN_ENABLE_STORE_MONITOR=1` sends store heartbeats to the global registry, and `RAIDEN_ENABLE_EVICT_SWEEP=1` moves cold blocks from the prefill's host store to the store nodes on the decode hosts.

```bash
export PYTHONPATH="$PLUGIN_SRC"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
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
export RAIDEN_ENABLE_STORE_MONITOR=1
export RAIDEN_ENABLE_EVICT_SWEEP=1
export RAIDEN_NUMA_POLICY=bind
export TPU_RAIDEN_ADVERTISE_HOST="$HEAD_IP"
export TPU_LOG_DIR="$LOG_DIR/tpu"
export TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_LOCAL_BACKUP_TASK=0
export NPROC=2
export TMPDIR=/dev/shm
```

## 1P1D: decode environment

Each role registers its Raiden work units under its own job name, engine id and transfer namespace (the prefill's are in each recipe's prefill environment): with one shared name the decode resolves the prefill's source pools as its own and the first transfer fails. The decode adds `--xla_tpu_sink_dma_done=true`; the prefill does not use it. The decode leaves `TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT` at its default (deferred submit on).

```bash
export HF_MODULES_CACHE="$HF_HOME_DIR/modules-decode"
export TPU_RAIDEN_JOB_NAME=k31-mk-decode-0
export TPU_RAIDEN_ENGINE_ID=k31-mk-decode-0-engine
export TPU_KV_TRANSFER_NAMESPACE=k31-mk-decode-0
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
export LIBTPU_INIT_ARGS="--xla_tpu_enable_diagnostic_coordinator=false --tpu_hbm_report_enable=false --enable_runtime_uptime_telemetry=false --xla_tpu_dvfs_p_state=7 --xla_tpu_sink_dma_done=true"
```

## 1P1D: arguments shared by both roles

The servers run without a reasoning parser or a tool-call parser: AgentX replays fixed trajectories and does not use parsed reasoning or tool calls. Each role adds its parallelism and block size in its own command.

```bash
COMMON_ARGS=(
  --served-model-name moonshotai/Kimi-K3.1-Pro
  --enable-expert-parallel
  --nnodes 4 --node-rank "$NODE_RANK" --master-addr "$HEAD_IP"
  --distributed-timeout-seconds 1800
  --max-model-len 1048576
  --kv-cache-dtype fp8
  --trust-remote-code --language-model-only
  --mamba-cache-mode align --enable-prefix-caching
  --enable-prompt-tokens-details
  --tokenizer-mode kimi_k3
)
```

## 1P1D: global registry

On the prefill head (`NODE_RANK=0`) only, start the global registry before the prefill, and keep it running while the prefill serves:

```bash
"$VENV/bin/global_registry_server" --port=27900 > "$LOG_DIR/global_registry.log" 2>&1 &
```

## 1P1D: router, smoke test, store nodes and benchmark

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

After the smoke test and before the benchmark, start one store node on each of the 4 decode hosts, with that host's `NODE_RANK` and `NODE_IP`, and keep them running until the benchmark ends. Each store node lends 512 GiB of host memory (2 TiB over the 4 hosts) to the prefill's KV store as its second tier, with 16 transport streams. The store nodes do not evict, so once full they refuse writes.

```bash
RAIDEN_NUMA_POLICY=bind "$VENV/bin/kv_cache_host_store_node_main" \
  --dram_budget_bytes=549755813888 \
  --global_registry_address="$PREFILL_HEAD_IP:27900" --kv_pool_group=k31-mk-1p1d-host-store \
  --store_server_ip="$NODE_IP" --job_name=k3-host-store-node --job_replica_id="$NODE_RANK" \
  --parallelism=16
```

One-hour AgentX benchmark at the server's AgentX concurrency (`CONCURRENCY`, from the recipe's server table), from the prefill head, with `aiperf` from [agentx-harness](https://github.com/SemiAnalysisAI/agentx-harness) at commit `56a0cf7`:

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
  --concurrency "$CONCURRENCY" --benchmark-duration 3600 \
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
