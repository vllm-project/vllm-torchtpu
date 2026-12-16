# Amazon-FMR/Ergo 8K/1K Uncached Recipe on 8× Cloud TPU v7x (`2x2x2`)

Reproducible recipe and verified results for serving **Amazon-FMR/Ergo** (1.1T MoE MXFP4, 64L 3:1 hybrid SWA-512 / global NoPE) with **Amazon-FMR/Ergo-dspark** (`K=8` probabilistic block-diffusion drafter + adaptive verification) on **8 physical Cloud TPU v7x (Ironwood) chips** (`2` hosts × `4` chips = `16` TensorCore devices, `TP=16`, `EP=16` with `R=2` Half-Cube `EP=8` prefill).

Achieves **`515.20 out_tok_s/chip`** at `c=80` (`50.85 tok/s/user`, `19.67 ms` TPOT p50, `1.094 s` TTFT p90, `0` preemptions, `0%` prefix cache hit rate — **4.32×** over the `119.13 out_tok_s/chip` baseline) while passing the greedy quality suite (`42/48`, `8/8` LongCtx8K, `0` empty responses).

---

## Verified Benchmark Results (8K Input / 1K Output, Uncached)

Workload: 8,192 prompt tokens / 1,024 output tokens, `temperature=1.0`, `top_p=0.99`, 4 waves per concurrency cell, prefix cache reset before every cell (`0%` cached tokens, `0` prefix cache hits), steady-state middle-wave measurement. SLO gate: `tok/s/user >= 50.0`, `TTFT p90 < 10.0 s`, `0` errors, `0` preemptions.

| Concurrency | Steady `out_tok_s/chip` | Total `out_tok_s` | `tok/s/user` | TPOT p50 | TPOT p90 | TTFT p50 | TTFT p90 | Mean Accept Len | Preemptions | SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `c=16` | `234.00` | `1,871.99` | `120.17` | `8.32 ms` | `9.63 ms` | `0.228 s` | `0.436 s` | `3.725` | `0` | PASS |
| **`c=80`** | **`515.20`** | **`4,121.56`** | **`50.85`** | **`19.67 ms`** | **`23.48 ms`** | **`0.587 s`** | **`1.094 s`** | **`3.462`** | **`0`** | **PASS** |
| `c=82` | `500.19` | `4,001.52` | `49.95` | `20.02 ms` | `22.73 ms` | `0.582 s` | `1.069 s` | `3.428` | `0` | FAIL (`<50/u`) |
| `c=84` | `507.87` | `4,062.93` | `49.21` | `20.32 ms` | `23.56 ms` | `0.586 s` | `1.129 s` | `3.398` | `0` | FAIL (`<50/u`) |

### Greedy Quality Verification (`T=0.0`, 48 Prompts)

| Benchmark | Score | Accuracy | Errors / Empty |
|---|---:|---:|---:|
| GSM8K | `19 / 20` | `95.0%` | `0 / 0` |
| MMLU-Pro | `15 / 20` | `75.0%` | `0 / 0` |
| LongCtx8K | `8 / 8` | `100.0%` | `0 / 0` |
| **Overall** | **`42 / 48`** | **`87.5%`** | **`0 / 0`** |

---

## Prerequisites

1. **Hardware:** 8× Cloud TPU v7x (`2x2x2` topology, 2 hosts × 4 chips = 16 TensorCore devices).
2. **Container image:** `vllm/vllm-torchtpu:nightly-20261203-18d2663-v0.34.0` (includes `libtpu 0.0.50`).
3. **Code overlay:** Checkout this branch and prepend its `src/` directory to `PYTHONPATH` on both hosts:
   ```bash
   export PYTHONPATH="/path/to/vllm-torchtpu/src:${PYTHONPATH:-}"
   ```
4. **Staged local assets on every host (`/dev/shm`):**
   - Tokenizer + chat template in `/dev/shm/ergo_tok/` (`config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`).
   - `Amazon-FMR/Ergo-dspark` draft weights in `/dev/shm/ergo_dspark/`.
   - Expert placement JSON: bundled in-repo at [`examples/ergo/ergo_halfcube_ortho_placement.json`](ergo_halfcube_ortho_placement.json) (automatically resolved by `recipe_8k1k_8c.env`).
5. **Model weights:** Set `MODEL_URI` to your local path or GCS URI (e.g., `gs://<YOUR_BUCKET>/Amazon-FMR/Ergo`).

---

## Quick Start (Reproduce `515.20 out_tok_s/chip`)

Run the following on **both hosts** (`NODE_RANK=0` on the head host, `NODE_RANK=1` on the worker host). Replace `HEAD_IP`, `MY_IP`, and `MODEL_URI` with your environment values:

```bash
# 1. Clear GKE/XLA auto-injected topology env vars before explicit mp launch
unset TORCH_TPU_DEVICES_PER_HOST TORCH_TPU_DP_MASTER_PORT
unset TPU_HOST_BOUNDS TPU_TOPOLOGY TPU_TOPOLOGY_ALT TPU_ACCELERATOR_TYPE \
      TPU_WORKER_HOSTNAMES TPU_WORKER_ID TPU_PROCESS_ADDRESSES TPU_CHIPS_PER_HOST_BOUNDS
unset MEGASCALE_COORDINATOR_ADDRESS MEGASCALE_NUM_SLICES MEGASCALE_PORT MEGASCALE_SLICE_ID TPU_PROCESS_PORT

# 2. Set per-host networking & model paths
export NODE_RANK=0                 # 0 on head host, 1 on worker host
export HEAD_IP="<rank0_host_ip>"
export MY_IP="<this_host_ip>"
export VLLM_HOST_IP="${MY_IP}"
export MASTER_PORT=29500
export MODEL_URI="gs://<YOUR_BUCKET>/Amazon-FMR/Ergo"
export PYTHONPATH="/path/to/vllm-torchtpu/src:${PYTHONPATH:-}"

# (Optional) Speed up cold AOT bucket compilation across local ranks
export TPU_PARALLEL_PRECOMPILE=1
export TPU_PRECOMPILE_BIGGEST_FIRST=1
export TPU_PRECOMPILE_PEER_REPLAY=1
export TPU_PRECOMPILE_TRACE_FIRST=1

# 3. Load the verified 8K/1K 8-chip recipe
source /path/to/vllm-torchtpu/examples/ergo/recipe_8k1k_8c.env

# 4. Launch vLLM (port 8000 on rank 0, headless on rank 1)
ROLE_ARGS=(--host 0.0.0.0 --port 8000)
if [ "${NODE_RANK}" != "0" ]; then
  ROLE_ARGS=(--headless)
fi

vllm serve "${MODEL_URI}" "${VLLM_ARGS[@]}" "${ROLE_ARGS[@]}"
```

Once `http://${HEAD_IP}:8000/health` returns `200`, reset the prefix cache before benchmarking uncached 8K/1K traffic:

```bash
curl -sf -X POST "http://${HEAD_IP}:8000/reset_prefix_cache"
```

> **Note on DVFS P-state:** `recipe_8k1k_8c.env` includes `--xla_tpu_dvfs_p_state=7` in `LIBTPU_INIT_ARGS` (matching the other recipes in [`examples/ergo/README.md`](README.md)). Omit `--xla_tpu_dvfs_p_state=7` if running at nominal P3.

---

## Key Optimizations Enabled by This Recipe

1. **Half-Cube `R=2` `EP=8` Prefill + Orthogonal Placement (`ERGO_R2_HALFCUBE_PREFILL_EP8=1`, `ERGO_PREFILL_HALFCUBE_TP8_SHARED=1`):** Splits the 16-core `2x2x2` slice into two intra-host `2x2x1` Half-Cube EP=8 replicas with zero Z-axis RDMA for MoE AG/RS, paired with 32-row-aligned (`T(32, 128)(4, 1)`) 8-in-16 fused-dequant All-Gather and unrolled-tiled E8M0 Reduce-Scatter.
2. **Zero-Unpack FSDP `Wqkv` + 4D-Hypercube Ulysses Attention (`ERGO_WQKV_FSDP_ZERO_UNPACK=bf16`, `ERGO_ULYSSES_CUBE3D_A2A_16=1`, `ERGO_ULYSSES_WO_FP8_OUT=1`, `ERGO_ULYSSES_WO_RAW_5D=1`):** Eliminates permanent `wqkv_rep` HBM copies via overlapped row-packed `int32` FSDP weight all-gather + direct zero-unpack block-K Pallas matmul, and fuses attention output transpose + 4D-hypercube Ulysses A2A + FP8 requantization directly from raw 4D batched RPA output.
3. **Zero-Spill Small-Batch VMEM MoE + Decoupled SparseCore Col-Split RGR (`ERGO_VMEM_MOE_ZERO_SPILL_V2=full`, `ERGO_VMEM_MOE_FUSED_ROUTE_PREP=1`, `ERGO_SP_SC_COL_SPLIT_DECOUPLED=1`):** Keeps `T <= 768` decode/draft MoE entirely VMEM-resident with fused Pallas route-prep, paired 32-row `uint8` `w2_scale` HBM loads, and direct BF16 output accumulation; on prefill (`T >= 2048`), decouples SparseCore `ragged_gather_reduce_v3` across two halves to overlap with TensorCore Reduce-Scatter and FSDP `Wqkv` prefetch.
4. **Fused Cube3D V3 All-Reduce + Residual RMSNorm (`ERGO_FUSED_AR_RESIDUAL_NORM=1`, `ERGO_CUBE3D_AR_FRN_V3=1`, `ERGO_FRN_V2_FAST=1`, `ERGO_FRN_V2_FUSED_FP8_QUANT=1`):** Combines 1-hop 3D-hypercube E8M0 FP8-wire All-Reduce with norm-preserving gated residual RMSNorm and fused FP8 activation quantization for `T = 256..768` (with zero-copy `hier_3stage` FP8 wire at `T = 144`).
5. **Zero-Spill Batched RPA (`TPU_BATCHED_RPA_ZERO_SPILL_STREAM=prefill`, `TPU_BATCHED_RPA_SKIP_EMPTY_PASS=1`, `TPU_BATCHED_RPA_TRIM_SCHEDULE_FLUSH=1`):** Eliminates prefill VREG spills and empty-pass overhead in hybrid SWA-512 / global NoPE attention.
6. **Fused DSpark `K=8` Drafter & Sharded Verification (`TPU_DSPARK_FUSED_MARKOV_V2=1`, `TPU_DFLASH_DIRECT_KV_WRITE_V2=1`, `TPU_SHARDED_SPEC_VERIFY_FUSED_BONUS=1`, `enable_adaptive_verification=true`):** Weight-stationary fused Pallas Markov stepping, direct multi-layer FP8 KV cache writes, 4-hop tiny VMEM RDMA All-Gather, and fused sharded bonus + rejection verification.
7. **Prefill Coalescing & Anti-Fragmentation Scheduler (`ErgoPrefixScheduler`):** Coalesces uncached 8K prefills (`TPU_SCHED_PREFILL_COALESCE_MIN_REQS=3`, `TPU_SCHED_PREFILL_DEFER_MAX_S=1.0`, `TPU_SCHED_PREFILL_NO_PARTIAL_AFTER_PRIOR=1`) into `9216`/`17408`/`25600` compile buckets to maximize MXU utilization without stalling active decode steps.
