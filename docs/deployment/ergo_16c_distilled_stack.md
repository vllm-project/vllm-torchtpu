# Ergo on 16x TPU v7x: distilled optimization stack

This branch adds a set of opt-in optimizations for `Amazon-FMR/Ergo` on a
16-chip TPU v7x slice (`2x2x4`, `TP=8, DP=4 + EP=32`), on top of the Wave 19
recipes in [v7x_recipes.md](v7x_recipes.md). Every feature is off by default.
With none of the variables below set, the server behaves like the base branch.

## What is in the branch

| Area | Env vars | What it does |
| --- | --- | --- |
| EP all-to-all FP8 wire | `VLLM_TPU_ERGO_EP_A2A_FP8_DISPATCH`, `VLLM_TPU_ERGO_EP_A2A_FP8_COMBINE`, `VLLM_TPU_ERGO_EP_A2A_FP8_DP` | Sends EP dispatch, combine and DP-interleave traffic as int32 block-32 FP8 (see below), with fused Pallas quantize and dequantize kernels |
| SP all-gather FP8 wire | `VLLM_TPU_ERGO_SP_FP8_AG`, `VLLM_TPU_ERGO_FP8_WIRE_PALLAS` | Same wire format for the TP sequence-parallel all-gather; Pallas pack and unpack instead of XLA ops |
| Fused layers | `ERGO_FUSED_RESIDUAL_RMSNORM`, `ERGO_FUSED_RESIDUAL_RMSNORM_V2`, `ERGO_FRN_V2_FAST`, `ERGO_FUSED_QKV_POSTPROC` | Fused residual add + RMSNorm, and fused QKV split + norm + RoPE + KV write |
| batched_rpa | `TPU_BATCHED_RPA_ZERO_SPILL_STREAM`, `TPU_BATCHED_RPA_UNMASKED_INTERIOR`, `TPU_BATCHED_RPA_SKIP_KV_ZERO_INIT`, `TPU_BATCHED_RPA_SKIP_EMPTY_PASS`, `TPU_BATCHED_RPA_SWA_DECODE_HALF_WINDOW_CAP`, `TPU_BATCHED_RPA_PREFILL_BQ_C_SZ_AUTO` | Prefill kernel without register spills, unmasked interior tiles, fewer empty passes, tile size tweaks |
| Speculative decoding | `TPU_SHARDED_SPEC_VERIFY`, `TPU_DSPARK_SHARDED_PROB`, `TPU_DSPARK_SHARDED_PROB_GUMBEL`, `TPU_DSPARK_FUSED_MARKOV_STEP`, `TPU_DSPARK_FUSED_MARKOV_V2`, `TPU_DSPARK_MARKOV_SMALL_AG_8`, `TPU_DSPARK_LM_HEAD_FP8`, `TPU_DSPARK_MARKOV_BF16_W2`, `TPU_DFLASH_FC_FP8` | `ErgoForCausalLM.compute_logits_local` lets the vocab-sharded verify path run for Ergo. Also a fused greedy Markov draft step, an 8-core all-gather for Markov stats, and FP8 draft lm_head and fc |

### int32 block-32 FP8 wire

Each `(M, 4096)` bf16 half is sent as `(M, 1024 + 128)` int32: four FP8 E4M3
values per int32, followed by 128 float32 scales, one per TPU lane. Each scale
covers the 32 values of its lane in that half. That is 9,216 bytes per row
instead of 16,384 (1.78x fewer ICI bytes).

int32 is used instead of uint16 because on libtpu 0.0.50 uint16 and int16
collectives lose async lowering, which costs more than the bytes saved.

## Recipes

Start from the matching Wave 19 recipe in [v7x_recipes.md](v7x_recipes.md)
(same `vllm serve` flags and shared environment) and add the variables below.

### All workloads

```bash
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:+${LIBTPU_INIT_ARGS} }--xla_tpu_dvfs_p_state=7 --xla_tpu_use_minor_sharding_for_major_trivial_input=true --xla_enable_async_all_gather=true --xla_tpu_scheduler_percent_shared_memory_limit=102"

# EP all-to-all FP8 wire (lossless on our quality gate with DP and SP off)
export VLLM_TPU_ERGO_EP_A2A_FP8_DISPATCH=1
export VLLM_TPU_ERGO_EP_A2A_FP8_COMBINE=1
export VLLM_TPU_ERGO_EP_A2A_FP8_DP=0
export VLLM_TPU_ERGO_FP8_WIRE_PALLAS=1

# Fused layers
export ERGO_FUSED_RESIDUAL_RMSNORM=1
export ERGO_FUSED_RESIDUAL_RMSNORM_V2=1
export ERGO_FRN_V2_FAST=1
export ERGO_FUSED_QKV_POSTPROC=1

# batched_rpa
export TPU_BATCHED_RPA_ZERO_SPILL_STREAM=prefill
export TPU_BATCHED_RPA_UNMASKED_INTERIOR=1
export TPU_BATCHED_RPA_SKIP_KV_ZERO_INIT=1
export TPU_BATCHED_RPA_SKIP_EMPTY_PASS=1
export TPU_BATCHED_RPA_SWA_DECODE_HALF_WINDOW_CAP=1
export TPU_BATCHED_RPA_PREFILL_BQ_C_SZ_AUTO=1

export TPU_TOPK_TOPP_RADIX_BITS=4
export TPU_TOPK_TOPP_SPLIT_MASK=1
```

### 8K/1K (`K=0`)

```bash
export VLLM_TPU_ERGO_SP_FP8_AG=0
```

For higher throughput at the cost of per-user latency, also use
`--max-num-batched-tokens 4096 --max-num-seqs 512 --gpu-memory-utilization 0.92`,
`TPU_DP_LB_LEAST_PREFILL_MAX_LOAD=512` and `--max-concurrency 2048` on the client.

### 1K/1K (`K=0`)

```bash
export VLLM_TPU_ERGO_SP_FP8_AG=1
```

### 1K/1K low latency (`K=7` + DSpark)

```bash
export VLLM_TPU_ERGO_SP_FP8_AG=1
export TPU_SHARDED_SPEC_VERIFY=1
export TPU_BLOCK_REJECTION_SAMPLE=1
export TPU_SHARDED_TOPP_RADIX_BITS=3
export TPU_DSPARK_SHARDED_PROB=1
export TPU_DSPARK_SHARDED_PROB_GUMBEL=1
export TPU_DSPARK_FUSED_MARKOV_STEP=1
export TPU_DSPARK_FUSED_MARKOV_V2=1
export TPU_DSPARK_MARKOV_SMALL_AG_8=1
export TPU_DSPARK_MARKOV_BF16_W2=1
export TPU_DSPARK_LM_HEAD_FP8=1
export TPU_DFLASH_FC_FP8=1
```

`TPU_DSPARK_FUSED_MARKOV_V2` fuses only the greedy draft step. With
`temperature > 0` the Gumbel draft step still runs in PyTorch.

## Results

16x TPU v7x (`2x2x4`), 0% prefix cache hits, 0 preemptions. The device step
time comes from XProf at the same concurrency and server flags as the Wave 19
recipe. The throughput numbers come from our own closed-loop load generator
(fixed lengths, 2 waves per worker, `temperature=1.0`), so they are lower than
the `vllm bench serve` numbers in [v7x_recipes.md](v7x_recipes.md). Compare the
relative change, not the absolute values.

| Workload | Base | This branch | Change |
| --- | ---: | ---: | ---: |
| 8K/1K, `c=1024`, device step | 179.6 ms | 147.7 ms | -18% |
| 8K/1K, `c=1024`, output tok/s per chip | 245 | 283 to 294 | +16% to +20% |
| 1K/1K, `c=2048`, device step | 203.2 ms | 160.6 ms | -21% |
| 1K/1K, `c=2048`, output tok/s per chip (steady) | 831 | 917 to 1,012 | +10% to +22% |
| 1K/1K `K=7`, `c=256`, decode step | 172.8 ms | 56.9 ms | 3.0x |
| 1K/1K `K=7`, `c=256`, spec-verify time per step | 7.6 ms | 0.3 ms | 24x |

Quality, greedy, on a 48-item quick gate (20 GSM8K, 20 MMLU-Pro, 8 long-context
8K items): with `VLLM_TPU_ERGO_EP_A2A_FP8_DP=0` and `VLLM_TPU_ERGO_SP_FP8_AG=0`
every run scored 95% / 75-80% / 100%, the same as base. Turning on
`VLLM_TPU_ERGO_SP_FP8_AG=1` or `VLLM_TPU_ERGO_EP_A2A_FP8_DP=1` adds a few
percent of throughput and sometimes flips one GSM8K item (90%). The full
`lm_eval` GSM8K and MMLU-Pro runs have not been done yet.

## Not recommended on this slice

- FP8 dense linear (`QUANTIZE_ON_LOAD_PREFIXES=wqkv,wo,up,down`): lossless, but
  about 2.4 ms per step slower than bf16 at `TP=8`.
- `--xla_tpu_enable_offloading_copy_to_sparsecore=false` and
  `--xla_tpu_ars_combiner_threshold_in_bytes=0`: about 9 ms per step more
  collective time on `2x2x4`.
