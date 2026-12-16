# Serving Amazon-FMR/Ergo (1.1T MoE MXFP4) + Ergo-dspark on Cloud TPU v7x

Verified, reproducible `vllm serve` commands for **Amazon-FMR/Ergo** (lossless MXFP4, 64L 3:1 hybrid SWA-512 / global NoPE, 1M context) with the **5-layer `Amazon-FMR/Ergo-dspark` (`K=8`) block-diffusion drafter** on **Cloud TPU v7x (Ironwood)** (`1` physical chip = `2` TensorCore devices).

All recipes below passed full `4,370`-item quality certification (greedy GSM8K / MATH-500 / HumanEval / MMLU-Pro + `8K–128K` NoPE long-context + `T=1.0, top_p=0.99` sampling) with **`0` preemptions** and **`p90 TTFT < 10.0s`** on official `3600s` SemiAnalysis AgentX `1M` uncapped trace replay.

## Prerequisites

- **Container image:** `vllm/vllm-torchtpu:nightly-20261203-18d2663-v0.34.0` (includes `libtpu 0.0.50`) with this branch (`feat/ergo-onboarding`) overlaid on `PYTHONPATH`.
- **Staged assets on every host (`/dev/shm`):**
  - Tokenizer + chat template in `/dev/shm/ergo_tok/` (`config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`).
  - `Ergo-dspark` weights in `/dev/shm/ergo_dspark/`.
  - For `L_R1` / `P`-slice recipes: copy `examples/ergo/ergo_eplb_coact_tp16.json` to `/dev/shm/ergo_eplb_coact_tp16.json`.
- Set `MODEL_URI` to your local path or GCS bucket (e.g. `gs://<YOUR_BUCKET>/Amazon-FMR/Ergo`).

## Operating-Point Quick Picker

| Target Regime | Topology (Physical Chips) | Recipe | Verified Benchmark (`p90 X` @ `Y/chip`, `TTFT p90`) |
|---|---|---|---|
| **8K/1K Uncached (`c=80`, `X ≥ 50/u`)** | `8c` (`2x2x2`, `TP=16`) | [8K/1K Uncached (`R=2` Half-Cube `EP=8`)](README_8k1k.md) | `c=80`: `50.85/u` @ `515.20 out/s/ch` (`1.094s`, `0%` cached) · `c=16`: `120.17/u` @ `234.00 out/s/ch` (`0.436s`) |
| Peak throughput (`c=32..64`) | `8c` (`2x2x2`, `TP=16`) | [1. `8c` `L_R1` `DCP=2` `O1=0`](#1-8c-colocated-peak-throughput-l_r1-dcp2-o10--c32404864) | `c=48`: `31.3/u` @ `24,288/ch` (`2.79s`) · `c=40`: `37.1/u` @ `21,986/ch` (`2.16s`) · `c=32`: `43.3/u` @ `20,485/ch` (`1.94s`) |
| `X ≈ 50/u` (`c=32`) | `8c` (`2x2x2`, `TP=16`) | [1b. `8c` `L_R1` `SC_AR` `defer=6s`](#1b-8c-l_r1-sc_ar--defer60s--x--50u) | `c=32`: `49.2/u` @ `18,146/ch` (`8.04s`) |
| Disaggregated `X ≈ 65–80/u` | `16c` (`1P:1D`, `2× 2x2x2`) | [5. Raiden `1P:1D` (`P: O1=0, D: SC_AR`)](#5-16c-disaggregated-raiden-1p1d-p-o10-hold1--d-sc_ar--c324048) | `c=48`: `65.1/u` @ `13,472/ch` (`9.49s`) · `c=32`: `78.6/u` @ `11,800/ch` (`2.81s`) |
| Mid interactivity (`c=8..16`) | `8c` (`2x2x2`, `TP=16`) | [2. `8c` `L_R2` `DCP=2` `SC_AR`](#2-8c-colocated-mid-interactivity-l_r2-dcp2-sc_ar--c8101216) | `c=16`: `103.1/u` @ `9,649/ch` (`9.16s`) · `c=12`: `145.3/u` @ `7,094/ch` (`8.76s`) · `c=8`: `167.6/u` @ `5,938/ch` (`6.58s`) |
| High interactivity (`c=2..6`) | `8c` (`2x2x2`, `TP=16`) | [3. `8c` `L_R2` `DCP=1`](#3-8c-colocated-high-interactivity-l_r2-dcp1--c246) | `c=6`: `205.7/u` @ `4,507/ch` (`8.2s`) · `c=4`: `237.5/u` @ `3,920/ch` (`8.2s`) |
| Max interactivity (`c=1`, `c=8`) | `16c` (`2x2x4`, `TP=32`) | [4. `16c` `TP=32` `R=4/R=2` + `SAR32`](#4-16c-colocated-max-interactivity-tp32-r4--r2--sar32--c1-c8) | `c=1` (`R=4`): `298.9 ± 8.3/u` (max `306.7/u`) @ `1,527/ch` (`1.77s`) · `c=8` (`R=2`): `236.3/u` @ `3,173/ch` (`8.41s`) |

---

## Common Environment Variables (All Colocated `8c` / `16c` Recipes)

Run on **every host** in the slice (set `NODE_RANK=0..N-1`, `HEAD_IP=<rank0 pod IP>`, `MY_IP=<this host IP>`):

```bash
# Clear GKE/XLA auto-injected topology env vars before explicit mp launch
unset TORCH_TPU_DEVICES_PER_HOST TORCH_TPU_DP_MASTER_PORT
unset TPU_HOST_BOUNDS TPU_TOPOLOGY TPU_TOPOLOGY_ALT TPU_ACCELERATOR_TYPE \
      TPU_WORKER_HOSTNAMES TPU_WORKER_ID TPU_PROCESS_ADDRESSES TPU_CHIPS_PER_HOST_BOUNDS

export TPU_TOPOLOGY_WRAP=false,false,false
export VLLM_HOST_IP="${MY_IP}"
export VLLM_SERVER_DEV_MODE=1
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=60
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_TPU_FAST_TOKEN_SUBSTITUTION=1
export TPU_PREMAPPED_BUFFER_SIZE=4294967296

# Core Ergo MoE + SP residual + DSpark K=8 lossless stack
export ONEHOT_MOE_PERMUTE_THRESHOLD=512
export RAGGED_GATHER_REDUCE_VERSION=v2
export SPEC_WARMUP=0
export TPU_MOE_SKIP_PADDED_TOKENS=1
export TPU_GREEDY_TOP_TOKENS=1
export TPU_HYBRID_KV_GROUP_SIZE=8
export TPU_BATCHED_RPA_DECODE_BKV_SZ=auto
export TPU_BATCHED_RPA_UNMASKED_INTERIOR=0
export TPU_RPA_MIXED_SPLIT_SPEC_Q_THRESH=16

export ERGO_FUSED_EXPERT_NORM=1
export ERGO_BF16_COMBINE=1
export ERGO_PACK_COLLECTIVES=1
export ERGO_MXFP4_COMPACT_SCALES=1
export ERGO_MXFP8_COMPACT_SCALES=1
export ERGO_SMALL_BATCH_VMEM_MOE=1
export ERGO_VMEM_MOE_MAX_TOKENS=576
export ERGO_VMEM_MOE_SPARSE_ROW=1
export ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS=576
export ERGO_VMEM_MOE_SPARSE_ROW_TILE=auto
export ERGO_VMEM_MOE_SUBTILE=auto
export ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT=auto
export ERGO_VMEM_MOE_W4A8=0
export ERGO_EP_RAGGED_A2A=0
export ERGO_EP_RAGGED_A2A_MIN_TOKENS=64
export ERGO_EP_RAGGED_A2A_FP8=0
export ERGO_SP_RESIDUAL=1
export ERGO_SP_RESIDUAL_MIN_PER_RANK=64
export ERGO_SP_FP8_ATTN_AG=1
export ERGO_SP_HIERRS_TC=1
export ERGO_SP_HIERRS_TC_16=1
export ERGO_SP_HIERAG_TC_16=1
export ERGO_SHARED_EXPERT_W8A16=1
export ERGO_SP_SHARED_ASYNC_RS=0

# DSpark probabilistic rejection sampling + sharded verify
export TPU_SHARDED_SPEC_VERIFY=1
export TPU_BLOCK_REJECTION_SAMPLE=1
export TPU_TOPK_TOPP_RADIX_BITS=4
export TPU_TOPK_TOPP_SPLIT_MASK=1
export TPU_DSPARK_SHARDED_MARKOV=1
export TPU_DSPARK_SHARDED_PROB=1
export TPU_DSPARK_SHARDED_PROB_GUMBEL=1
export TPU_DSPARK_DRAFT_PROBS_DTYPE=float32
export TPU_REJECTION_STATELESS_RECOVER_U=1
export TPU_DFLASH_SHARDED_FC=0
export TPU_DFLASH_FUSE_CTX_KV=0
export TPU_DFLASH_KV_WRITE_SW1=1
export TPU_DFLASH_TPU_LINEAR=1
export TPU_DFLASH_DRAFT_V_SCALE=1024

# ErgoPrefixScheduler (TPU_SCHED_NO_PAD_SPEC_DECODE=1 prevents rem=1 draft_probs drift)
export TPU_SCHED_NO_PAD_SPEC_DECODE=1
export TPU_SCHED_MIN_FIRST_STEP_TOKENS2=0
export TPU_SCHED_COLD_MIN_DECODERS=1
export TPU_SCHED_COLD_CHUNK_CAP=0
export TPU_SCHED_FINISH_DECODE_STEPS=0

export QUANTIZE_ON_LOAD_PREFIXES="wqkv,wo,shared_up_proj,shared_down_proj,feed_forward.up,feed_forward.down,o_proj,gate_up_proj,down_proj"

# Base LIBTPU_INIT_ARGS (DVFS P-state 7; omit --xla_tpu_dvfs_p_state=7 for nominal P3)
export LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7 --xla_tpu_use_minor_sharding_for_major_trivial_input=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true --xla_tpu_ars_combiner_threshold_in_bytes=0 --xla_enable_async_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=262144 --xla_tpu_enable_offloading_copy_to_sparsecore=false"
```

---

## 1. `8c` Colocated Peak Throughput (`L_R1 DCP=2 O1=0` — `c=32, 40, 48, 64`)

Uses `24.0–24.9M` FP8 KV capacity (required for `c ≥ 32`) with `O1=0` (keeps heavy `T=4096` prefill ARs on fast TensorCore) and `coact_tp16` placement (`max/mean = 1.155` on real AgentX prefill).

```bash
# Source Common Environment Variables above, then set:
export ERGO_EXPERT_REPLICAS=1
export ERGO_EXPERT_PLACEMENT=/dev/shm/ergo_eplb_coact_tp16.json
export ERGO_ALLOW_DCP=1
export TPU_DCP_HYBRID_FINE_PREFIX_HITS=1
export ERGO_SPLIT_SHARED_ASYNC_AR=0
export ERGO_PACK_TP_AR_MAX_TOKENS=108
export TPU_SMALL_ALL_REDUCE=1
export TPU_SMALL_ALL_REDUCE_MAX_ROWS=216
export TPU_FP8_LINEAR_W8A16_MAX_ROWS=216
export TPU_SCHED_PREFILL_DEFER_MAX_S=0.0

ROLE_ARGS="--port 8000"
[ "${NODE_RANK}" -gt 0 ] && ROLE_ARGS="--headless"

vllm serve "${MODEL_URI}" \
  --load-format runai_streamer \
  --dtype bfloat16 \
  --kv-cache-dtype fp8 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.92 \
  --async-scheduling \
  --renderer-num-workers 4 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --tensor-parallel-size 16 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 2 \
  --nnodes 2 --node-rank "${NODE_RANK}" \
  --master-addr "${HEAD_IP}" --master-port 29500 \
  --attention-backend CUSTOM \
  --block-size 512 \
  --scheduler-cls vllm_torchtpu.distributed.ergo_prefix_scheduler.ErgoPrefixScheduler \
  --trust-remote-code \
  --tokenizer /dev/shm/ergo_tok \
  --chat-template /dev/shm/ergo_tok/chat_template.jinja \
  --speculative-config '{"method":"dspark","model":"/dev/shm/ergo_dspark","num_speculative_tokens":8,"enable_adaptive_verification":false,"draft_sample_method":"probabilistic"}' \
  --additional-config '{"tpu_rope_in_graph":true}' \
  --compilation-config '{"compile_sizes":[1,8,9,16,18,32,36,48,64,72,96,108,128,144,216,256,288,432,512,576,1024,2048,4096]}' \
  ${ROLE_ARGS}
```

### 1b. `8c` `L_R1` `SC_AR` + `defer=6.0s` (`X ≈ 50/u`)

Same command as Recipe 1 (`--gpu-memory-utilization 0.94`), adding SparseCore async AR offload (`O1_BF16`) and prefill deferral (`49.2/u @ 18,146/ch`, `TTFT p90 = 8.04s`):

```bash
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS} --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=65536 --xla_tpu_disable_sparse_core_collective_offload_remover=true --xla_tpu_enable_sparse_core_hierarchical_all_reduce=true"
export ERGO_SPLIT_SHARED_ASYNC_AR=bf16
export ERGO_PACK_TP_AR_MAX_TOKENS=9
export TPU_SCHED_PREFILL_DEFER_MAX_S=6.0
```

---

## 2. `8c` Colocated Mid-Interactivity (`L_R2 DCP=2 SC_AR` — `c=8, 10, 12, 16`)

Uses `R=2` dynamic replica balancing (`8.80M` FP8 KV, for **`c ≤ 16`** only) + SparseCore async AR (`O1_BF16`, `−18%` decode step latency). Note `min_size_in_bytes=65536` explicitly overrides `env_override.py`'s `64 MiB` default.

- **`c=16` (`103.1/u @ 9,649/ch`) & `c=12` (`145.3/u @ 7,094/ch`):** `TPU_SCHED_PREFILL_DEFER_MAX_S=8.0`
- **`c=8` (`167.6/u @ 5,938/ch`):** `TPU_SCHED_PREFILL_DEFER_MAX_S=6.0`
- **Optional prefill-heavy boost (`0889dda`, `−11.0%` cold `T=4096` prefill):** add `ERGO_R2_PREFILL_BALANCE=1`, `ERGO_R2_PREFILL_MIN_TOK=128`, `ERGO_EXPERT_REPLICAS_MAX_TOKENS=288`.

```bash
# Source Common Environment Variables above, then set:
unset ERGO_EXPERT_PLACEMENT
export ERGO_EXPERT_REPLICAS=2
export ERGO_ALLOW_DCP=1
export TPU_DCP_HYBRID_FINE_PREFIX_HITS=1
export ERGO_SPLIT_SHARED_ASYNC_AR=bf16
export ERGO_PACK_TP_AR_MAX_TOKENS=9
export TPU_SMALL_ALL_REDUCE=1
export TPU_SMALL_ALL_REDUCE_MAX_ROWS=216
export TPU_FP8_LINEAR_W8A16_MAX_ROWS=216
export TPU_SCHED_PREFILL_DEFER_MAX_S=8.0   # 8.0 for c=12/16, 6.0 for c=8
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS} --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=65536 --xla_tpu_disable_sparse_core_collective_offload_remover=true --xla_tpu_enable_sparse_core_hierarchical_all_reduce=true"

ROLE_ARGS="--port 8000"
[ "${NODE_RANK}" -gt 0 ] && ROLE_ARGS="--headless"

vllm serve "${MODEL_URI}" \
  --load-format runai_streamer \
  --dtype bfloat16 \
  --kv-cache-dtype fp8 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.94 \
  --async-scheduling \
  --renderer-num-workers 4 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --tensor-parallel-size 16 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 2 \
  --nnodes 2 --node-rank "${NODE_RANK}" \
  --master-addr "${HEAD_IP}" --master-port 29500 \
  --attention-backend CUSTOM \
  --block-size 512 \
  --scheduler-cls vllm_torchtpu.distributed.ergo_prefix_scheduler.ErgoPrefixScheduler \
  --trust-remote-code \
  --tokenizer /dev/shm/ergo_tok \
  --chat-template /dev/shm/ergo_tok/chat_template.jinja \
  --speculative-config '{"method":"dspark","model":"/dev/shm/ergo_dspark","num_speculative_tokens":8,"enable_adaptive_verification":false,"draft_sample_method":"probabilistic"}' \
  --additional-config '{"tpu_rope_in_graph":true}' \
  --compilation-config '{"compile_sizes":[1,8,9,16,18,32,36,48,64,72,96,108,128,144,216,256,288,432,512,576,1024,2048,4096]}' \
  ${ROLE_ARGS}
```

---

## 3. `8c` Colocated High-Interactivity (`L_R2 DCP=1` — `c=2, 4, 6`)

For **`c ≤ 6`**, `DCP=1` (`4.67M` FP8 KV) avoids 2-rank DCP combine overhead and delivers `1.289×` B200/`$` and `1.257×` GB300/`$` at `c=4` (`237.5/u`).

Use **Recipe 2** with:
- Remove `--decode-context-parallel-size 2` (`DCP=1`), set `ERGO_ALLOW_DCP=0`, `TPU_DCP_HYBRID_FINE_PREFIX_HITS=0`.
- Keep base `LIBTPU_INIT_ARGS` (`O1=0`, `ERGO_SPLIT_SHARED_ASYNC_AR=0`, `ERGO_PACK_TP_AR_MAX_TOKENS=108`), `--max-num-seqs 32`, `--max-num-batched-tokens 2048`, `TPU_SCHED_PREFILL_DEFER_MAX_S=8.0`.

---

## 4. `16c` Colocated Max-Interactivity (`TP=32`, `R=4` / `R=2` + `SAR32` — `c=1, c=8`)

Runs across **4 hosts (`16` physical chips = `32` cores, `2x2x4`)**. Order `NODE_RANK=0..3` monotonically along the Z-axis (`z=0,1,2,3` verified via `TPU_HOST_BOUNDS`) so 32-core Pallas `small_all_reduce` (`SAR32`) maps to contiguous ICI rings.

- **`c=1` (`298.9 ± 8.3/u`, max `306.7/u`):** `ERGO_EXPERT_REPLICAS=4`, `TPU_SMALL_ALL_REDUCE_FORM_32=hier_2stage`, `TPU_SMALL_ALL_REDUCE_MAX_ROWS=64`, `--disable-hybrid-kv-cache-manager` (`1.18M` FP8 KV), `--max-num-seqs 16`.
- **`c=8` (`236.3/u @ 3,173/ch`, beats both B200 & GB300):** `ERGO_EXPERT_REPLICAS=2`, `TPU_SMALL_ALL_REDUCE_FORM_32=auto`, `TPU_SMALL_ALL_REDUCE_MAX_ROWS=96`, keep hybrid KV (`TPU_HYBRID_KV_GROUP_SIZE=8`, `13.26M` FP8 KV), `--max-num-seqs 32`.

```bash
# Source Common Environment Variables above (keep base LIBTPU_INIT_ARGS, NO SC_AR), then set:
unset ERGO_EXPERT_PLACEMENT
export ERGO_EXPERT_REPLICAS=4              # 4 for c=1 (307/u), 2 for c=8 (236/u)
export ERGO_SPLIT_SHARED_ASYNC_AR=0
export ERGO_PACK_TP_AR_MAX_TOKENS=108
export TPU_SMALL_ALL_REDUCE=1
export TPU_SMALL_ALL_REDUCE_ALLOW_32=1
export TPU_SMALL_ALL_REDUCE_FORM_32=hier_2stage   # 'auto' for c=8
export TPU_SMALL_ALL_REDUCE_MAX_ROWS=64           # 96 for c=8
export TPU_FP8_LINEAR_W8A16_MAX_ROWS=144
export TPU_SCHED_PREFILL_DEFER_MAX_S=8.0

ROLE_ARGS="--port 8000"
[ "${NODE_RANK}" -gt 0 ] && ROLE_ARGS="--headless"

vllm serve "${MODEL_URI}" \
  --load-format runai_streamer \
  --dtype bfloat16 \
  --kv-cache-dtype fp8 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.94 \
  --async-scheduling \
  --renderer-num-workers 4 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --disable-hybrid-kv-cache-manager \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --tensor-parallel-size 32 \
  --data-parallel-size 1 \
  --nnodes 4 --node-rank "${NODE_RANK}" \
  --master-addr "${HEAD_IP}" --master-port 29500 \
  --attention-backend CUSTOM \
  --block-size 512 \
  --scheduler-cls vllm_torchtpu.distributed.ergo_prefix_scheduler.ErgoPrefixScheduler \
  --trust-remote-code \
  --tokenizer /dev/shm/ergo_tok \
  --chat-template /dev/shm/ergo_tok/chat_template.jinja \
  --speculative-config '{"method":"dspark","model":"/dev/shm/ergo_dspark","num_speculative_tokens":8,"enable_adaptive_verification":false,"draft_sample_method":"probabilistic"}' \
  --additional-config '{"tpu_rope_in_graph":true}' \
  --compilation-config '{"compile_sizes":[1,8,9,16,18,32,36,48,64,72,96,108,144,256,512,1024,2048,4096]}' \
  ${ROLE_ARGS}
```
*(For `c=8` with `ERGO_EXPERT_REPLICAS=2`, drop `--disable-hybrid-kv-cache-manager` and set `--max-num-seqs 32`.)*

---

## 5. `16c` Disaggregated Raiden `1P:1D` (`P: O1=0 HOLD=1` → `D: SC_AR` — `c=32, 40, 48`)

Runs two `8c` (`2x2x2`) slices (`P_IP` on `:8400`, `D_IP` on `:9400`) behind `examples/disagg/toy_proxy_server.py` (`:8000`, `--decode-routing sticky_session`).

- **`P` (`8c` `L_R1 DCP=1`, `O1=0`, `HOLD_LONG_PREFILL=1`):** keeps heavy prefill on fast TensorCore and prevents single `500K+` cold prompts from HoL-blocking warm turns.
- **`D` (`8c` `L_R1 DCP=2`, `25.9M` KV, `SC_AR O1_BF16`, lean 14 decode buckets):** async SparseCore AR for fast decode with `8 GiB` premapped Raiden transfer buffers.

### 5a. Prefill Slice `P` (`2` hosts, `NODE_RANK=0,1`, `:8400`)

```bash
# Source Common Environment Variables above (base LIBTPU_INIT_ARGS, NO SC_AR), then set:
export TPU_PREMAPPED_BUFFER_SIZE=8589934592
export TPU_USE_RAIDEN_KV_CACHE_MANAGER=1
export TPU_RAIDEN_QWEN35_ADMISSION=1
export TPU_RAIDEN_SOL_MULTI_GROUP=1
export TPU_RAIDEN_RESHARD_IMPL=store
export TPU_RAIDEN_PREFIX_AWARE_LOAD=1
export TPU_RAIDEN_STAGE3_REGISTER_AHEAD=1
export TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1
export TPU_RAIDEN_TRANSFER_PARALLELISM=16
export TPU_RAIDEN_DST_SHARDS=16
export TPU_RAIDEN_JOB_NAME="prefill-ergo"
export TPU_RAIDEN_ENGINE_ID="ergo-prefill-0"
export TPU_RAIDEN_ADVERTISE_HOST="${P_IP}"
export TPU_RAIDEN_RESHARD_PORT_BASE=27000
export TPU_RAIDEN_STORE_DISPATCH_PORT_BASE=27100
export TPU_KV_TRANSFER_PORT=9100
export TPU_P2P_WAIT_PULL_TIMEOUT=900
export TPU_DCP_HYBRID_FINE_PREFIX_HITS=0
export ERGO_ALLOW_DCP=1
export TPU_DFLASH_CTX_KV_MAX_TOKENS=2048

export ERGO_EXPERT_REPLICAS=1
export ERGO_EXPERT_PLACEMENT=/dev/shm/ergo_eplb_coact_tp16.json
export ERGO_SPLIT_SHARED_ASYNC_AR=0
export ERGO_PACK_TP_AR_MAX_TOKENS=108
export TPU_SMALL_ALL_REDUCE=1
export TPU_SMALL_ALL_REDUCE_MAX_ROWS=216
export TPU_FP8_LINEAR_W8A16_MAX_ROWS=216
export TPU_SCHED_PREFILL_DEFER_MAX_S=0.0
export TPU_SCHED_HOLD_LONG_PREFILL=1
export TPU_SCHED_HOLD_LONG_PREFILL_MAX_CONSECUTIVE=6

ROLE_ARGS="--port 8400"
[ "${NODE_RANK}" -gt 0 ] && ROLE_ARGS="--headless"

vllm serve "${MODEL_URI}" \
  --load-format runai_streamer --dtype bfloat16 --kv-cache-dtype fp8 \
  --tensor-parallel-size 16 --data-parallel-size 1 --enable-expert-parallel \
  --distributed-executor-backend mp \
  --nnodes 2 --node-rank "${NODE_RANK}" --master-addr "${P_IP}" --master-port 29500 \
  --host 0.0.0.0 ${ROLE_ARGS} \
  --no-async-scheduling \
  --attention-backend CUSTOM --block-size 512 --renderer-num-workers 4 \
  --scheduler-cls vllm_torchtpu.distributed.ergo_prefix_scheduler.ErgoPrefixScheduler \
  --enable-prefix-caching --enable-prompt-tokens-details --trust-remote-code \
  --tokenizer /dev/shm/ergo_tok --chat-template /dev/shm/ergo_tok/chat_template.jinja \
  --gpu-memory-utilization 0.94 --max-model-len 1048576 \
  --max-num-batched-tokens 4096 --max-num-seqs 64 \
  --kv-transfer-config '{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_producer","kv_port":14579,"kv_connector_extra_config":{"destination_decode_context_parallel_size":2}}' \
  --speculative-config '{"method":"dspark","model":"/dev/shm/ergo_dspark","num_speculative_tokens":8,"enable_adaptive_verification":false,"draft_sample_method":"probabilistic"}' \
  --additional-config '{"tpu_rope_in_graph":true}' \
  --compilation-config '{"compile_sizes":[1,8,16,64,256,512,1024,2048,3072,4096]}'
```

### 5b. Decode Slice `D` (`2` hosts, `NODE_RANK=0,1`, `:9400`)

```bash
# Source Common Environment Variables above, then set:
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS} --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=65536 --xla_tpu_disable_sparse_core_collective_offload_remover=true --xla_tpu_enable_sparse_core_hierarchical_all_reduce=true"
export TPU_PREMAPPED_BUFFER_SIZE=8589934592
export TPU_USE_RAIDEN_KV_CACHE_MANAGER=1
export TPU_RAIDEN_QWEN35_ADMISSION=1
export TPU_RAIDEN_SOL_MULTI_GROUP=1
export TPU_RAIDEN_RESHARD_IMPL=store
export TPU_RAIDEN_PREFIX_AWARE_LOAD=1
export TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1
export TPU_RAIDEN_TRANSFER_PARALLELISM=16
export TPU_RAIDEN_DST_SHARDS=16
export TPU_RAIDEN_JOB_NAME="decode-ergo"
export TPU_RAIDEN_ENGINE_ID="ergo-decode-0"
export TPU_RAIDEN_ADVERTISE_HOST="${D_IP}"
export TPU_RAIDEN_RESHARD_PORT_BASE=28000
export TPU_RAIDEN_STORE_DISPATCH_PORT_BASE=28100
export TPU_KV_TRANSFER_PORT=9200
export TPU_P2P_WAIT_PULL_TIMEOUT=900
export TPU_DCP_HYBRID_FINE_PREFIX_HITS=0
export ERGO_ALLOW_DCP=1
export TPU_DFLASH_CTX_KV_MAX_TOKENS=2048

export ERGO_EXPERT_REPLICAS=1
export ERGO_EXPERT_PLACEMENT=/dev/shm/ergo_eplb_coact_tp16.json
export ERGO_SPLIT_SHARED_ASYNC_AR=bf16
export ERGO_PACK_TP_AR_MAX_TOKENS=9
export TPU_SMALL_ALL_REDUCE=1
export TPU_SMALL_ALL_REDUCE_MAX_ROWS=216
export TPU_FP8_LINEAR_W8A16_MAX_ROWS=216
export TPU_SCHED_PREFILL_DEFER_MAX_S=0.0
export TPU_SCHED_HOLD_LONG_PREFILL=0

ROLE_ARGS="--port 9400"
[ "${NODE_RANK}" -gt 0 ] && ROLE_ARGS="--headless"

vllm serve "${MODEL_URI}" \
  --load-format runai_streamer --dtype bfloat16 --kv-cache-dtype fp8 \
  --tensor-parallel-size 16 --data-parallel-size 1 --decode-context-parallel-size 2 \
  --enable-expert-parallel --distributed-executor-backend mp \
  --nnodes 2 --node-rank "${NODE_RANK}" --master-addr "${D_IP}" --master-port 29500 \
  --host 0.0.0.0 ${ROLE_ARGS} \
  --async-scheduling \
  --attention-backend CUSTOM --block-size 512 --renderer-num-workers 4 \
  --scheduler-cls vllm_torchtpu.distributed.ergo_prefix_scheduler.ErgoPrefixScheduler \
  --enable-prefix-caching --enable-prompt-tokens-details --trust-remote-code \
  --tokenizer /dev/shm/ergo_tok --chat-template /dev/shm/ergo_tok/chat_template.jinja \
  --gpu-memory-utilization 0.94 --max-model-len 1048576 \
  --max-num-batched-tokens 1024 --max-num-seqs 128 \
  --kv-transfer-config '{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_consumer","kv_port":14579,"kv_connector_extra_config":{"destination_decode_context_parallel_size":2}}' \
  --speculative-config '{"method":"dspark","model":"/dev/shm/ergo_dspark","num_speculative_tokens":8,"enable_adaptive_verification":false,"draft_sample_method":"probabilistic"}' \
  --additional-config '{"tpu_rope_in_graph":true}' \
  --compilation-config '{"compile_sizes":[1,8,9,18,36,72,108,144,216,288,360,432,576,1024]}'
```

### 5c. Sticky-Session Proxy (`:8000`)

```bash
python3 examples/disagg/toy_proxy_server.py \
  --host 0.0.0.0 --port 8000 \
  --prefiller-hosts "${P_IP}" --prefiller-ports 8400 \
  --decoder-hosts "${D_IP}" --decoder-ports 9400 \
  --decode-routing sticky_session
```

---

## 6. Official AgentX `1M` Uncapped Benchmark Command

Once `/health` returns `200`, reset prefix cache and run the InferenceX AgentX client (`scripts/vllm/benchmark/inferencex/agentx_client.sh`):

```bash
curl -sf -X POST http://127.0.0.1:8000/reset_prefix_cache

bash scripts/vllm/benchmark/inferencex/agentx_client.sh \
  --server-url http://127.0.0.1:8000 \
  --model "${MODEL_URI}" \
  --tokenizer-dir /dev/shm/ergo_tok \
  --model-prefix ergo \
  --precision fp4 \
  --spec-method dspark \
  --max-model-len 1048576 \
  --chips 8 \
  --conc-list 16 \
  --duration 3600 \
  --fast 0 \
  --gsm8k-limit 100 \
  --results-dir /tmp/agentx_results
```

*(For `16c` colocated or `1P:1D`, pass `--chips 16`; for `1P:1D`, also pass `--engine-url "http://${D_IP}:9400"` and `AIPERF_SERVER_METRICS_URLS="http://${P_IP}:8400/metrics,http://${D_IP}:9400/metrics"`.)*
