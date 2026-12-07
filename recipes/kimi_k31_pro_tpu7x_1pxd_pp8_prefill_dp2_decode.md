# Kimi-K3.1-Pro on TPU7x: 1P2D to 1P4D, PP8 × PCP8 prefill and attention DP2 decodes, AgentX at concurrency 200 to 300

This recipe serves Kimi-K3.1-Pro with one prefill instance on a TPU7x 2x4x4 slice (8 hosts, 32 chips, 64 devices) and two to four decode instances, each on its own 2x2x4 slice. The prefill is PP8 × PCP8 × TP1: one stage per host, the 8 devices of a host context parallel. The stages hold 12, 12, 12, 12, 12, 12, 12 and 9 of the 93 layers. Its 64 ranks send KV to the decodes' 32 head shards. Each decode is the c72 decode of the [PP4 recipe](kimi_k31_pro_tpu7x_1p1d_pp4_prefill_dp2_decode.md): TP32, attention DP2 × DCP16, up to 128 requests, no drafts. The router spreads requests over the decodes.

| Server | AgentX concurrency | Decodes | Chips |
|---|---|---|---|
| 2D c200 | 200 | 2 | 64 |
| 3D c264 | 264 | 3 | 80 |
| 3D c300 | 300 | 3 | 80 |
| 4D c300 | 300 | 4 | 96 |
| 3D c300 DSpark | 300 | 3 | 80 |
| 3D c240 DSpark, v2 prefill MoE (with #117 merged) | 240 | 3 | 80 |
| 3D c236 DSpark | 236 | 3 | 80 |
| 3D c260 DSpark | 260 | 3 | 80 |

The servers without a draft run the same commands; only the number of decodes and the benchmark concurrency differ. 3D c300 DSpark adds the draft and the changes in [3D c300 with DSpark](#3d-c300-with-dspark). 3D c240 DSpark, v2 prefill MoE builds on it with the changes in [3D c240 with DSpark and the v2 prefill MoE](#3d-c240-with-dspark-and-the-v2-prefill-moe). 3D c236 DSpark builds on 3D c300 DSpark with the changes in [3D c236 with DSpark](#3d-c236-with-dspark). 3D c260 DSpark is 3D c236 DSpark at concurrency 260.

**Hardware:** one 2x4x4 slice for the prefill and one 2x2x4 slice per decode. Each prefill host needs 512 GiB of host memory for the prefill's KV store, and each decode host needs 384 GiB for its store node.

The setup follows the [README](README.md) and the PP4 recipe. This page lists only what changes.

**DSpark draft:** the prefill can load the DSpark draft (`"draft":"$DSPARK_DIR"` in its loader config, as in the PP4 recipe) for decodes that speculate with DSpark. The last stage holds 6 of the ring's 15 KDA layers (84 to 90). It writes those slots to their draft rows as PP4 does. The other 9 slots go to the pool of layer 92 at the request's state blocks. The decodes read the ring from there when `TPU_RAIDEN_TRANSFER_PARALLELISM=64`. Both roles need `TPU_RAIDEN_POOL_TAGS_PER_LAYER=1` (set by the PP4 recipe). The DSpark servers use it; the other reference numbers are without the draft.

## Prefill

The PP4 recipe's prefill environment and command, with these changes:

- 8 hosts, `NODE_RANK` 0 to 7: `--nnodes 8` in `COMMON_ARGS`.
- `export TPU_HOST_BOUNDS="1,2,4"` (the 2x4x4 slice).
- `export VLLM_PP_LAYER_PARTITION=12,12,12,12,12,12,12,9`.
- `export TPU_RAIDEN_TRANSFER_PARALLELISM=64` (8 stages × PCP8 source units; `TPU_RAIDEN_DST_SHARDS` stays 32).
- `--pipeline-parallel-size 8`, `--max-num-seqs 16`, `--kv-cache-memory-bytes 57982058496` (54 GiB).
- Host KV store `cpu_bytes_to_use` 4398046511104 (4 TiB over the 64 ranks, 512 GiB per host).

## Decodes

Each decode runs the PP4 recipe's c72 decode command, with these changes:

- `export TPU_RAIDEN_TRANSFER_PARALLELISM=64`. The decode checks the producer's source unit count.
- Each decode registers under its own names: decode *i* sets `TPU_RAIDEN_JOB_NAME=k31-mk-decode-<i>`, `TPU_RAIDEN_ENGINE_ID=k31-mk-decode-<i>-engine` and `TPU_KV_TRANSFER_NAMESPACE=k31-mk-decode-<i>`.

## Router and store nodes

The router passes one `--decode "http://$DECODE_HEAD_IP_<i>:19540"` per decode. Everything else is the README's command, including `--policy consistent_hash`.

A store node runs on every decode host (8 for 2D, 12 for 3D, 16 for 4D) with `--dram_budget_bytes=412316860416` (384 GiB). At 512 GiB, the decode hosts of a 1P3D run went over their host memory and were evicted.

## 3D c300 with DSpark

The 3D c300 server with these changes:

- The prefill loads the draft: `LOADER_CFG=$(printf '{"presharded":"%s","draft":"%s"}' "$PRESHARDED_DIR" "$DSPARK_DIR")`.
- The prefill runs `--max-num-seqs 32`. A request holds its prefill slot until its last chunk leaves the 8 stages, about 1.5 s of its 1.8 s; with 16 slots, 37% of the steps were short of requests. 48 slots ran the prefill hosts out of memory.
- Each decode runs DSpark as the PP4 recipe's c48 decode, with 3 drafts up to 64 requests (the widest batch whose verify fits one attention group's 128 rows):

```bash
LOADER_CFG=$(printf '{"presharded":"%s","attention_dp":2,"synthetic_acceptance_lengths":{"3":3.006,"7":3.957}}' "$PRESHARDED_DIR")
SPEC_CFG=$(printf '{"method":"dspark","model":"%s","num_speculative_tokens":7,"num_speculative_tokens_per_batch_size":[[1,2,7],[3,64,3],[65,128,0]],"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.957}' "$DSPARK_DIR")
```

## 3D c240 with DSpark and the v2 prefill MoE

This server needs #117 merged. It is the 3D c300 DSpark server with these changes:

- The prefill runs its routed experts in the v2 prefill MoE: `LOADER_CFG=$(printf '{"presharded":"%s","draft":"%s","prefill_moe_v2":true}' "$PRESHARDED_DIR" "$DSPARK_DIR")`. The block scales stay as loaded, and the prefill keeps 54 GiB of KV cache per rank. Pre-expanded scales, as in the PP4 recipe's v2 prefill MoE server, ran at 52 GiB but made a full prefill window at most about 2% faster than the scales as loaded.
- Each decode runs the PP4 recipe's c64 decode command: DSpark at `--max-num-seqs 32`, 7 drafts at 1 or 2 requests and 3 at 3 to 32 (`[[1,2,7],[3,32,3]]` in `SPEC_CFG`).
- The benchmark runs at concurrency 240.

## 3D c236 with DSpark

The 3D c300 DSpark server with these changes:

- The prefill hands each step's tokens to the shortest remaining prefill first: `export TPU_PP_PREFILL_ORDER=remaining` in its environment.
- Each decode runs the PP4 recipe's c64 decode command (DSpark at `--max-num-seqs 32` with `[[1,2,7],[3,32,3]]`, hot-expert replicas and narrow passes at the B16x4, B24x4 and B32x4 verifies, 27.5 GiB of KV cache) and exports the four [serve-path switches](#serve-path-switches).
- The benchmark runs at concurrency 236.

3D c260 DSpark runs the same commands with the benchmark at concurrency 260.

## Serve-path switches

Four decode switches, off by default, take host work off the decode's step loop at high P/D concurrency. Each decode adds them to its environment; the prefill and the store nodes ignore them:

```bash
export K3_KVSETUP_ASYNC=1 K3_JOIN_FUSED=1 K3_ENGINE_SWITCH_INTERVAL_US=200 K3_PREPROCESS_YIELD_BLOCKS=64
```

- `K3_KVSETUP_ASYNC=1` runs the KV load-submit consensus on its own thread instead of the step thread.
- `K3_JOIN_FUSED=1` imports a joining request's KDA states and ring rows in one op.
- `K3_ENGINE_SWITCH_INTERVAL_US=200` and `K3_PREPROCESS_YIELD_BLOCKS=64` keep request arrivals from holding the engine core's step loop.

Measured with one-hour AgentX runs of a 3D DSpark build with decodes at 32 requests, the same configuration with the switches off and on:

| Concurrency | Total tok/s per chip | P90 interactivity (tok/s/user) | P90 TTFT (s) |
|---|---|---|---|
| 200 | 13,564.2 -> 13,745.4 (+1.3%) | 112.20 -> 116.69 | 5.25 -> 5.10 |
| 260 | 15,596.8 -> 15,925.1 (+2.1%) | 107.30 -> 113.20 | 13.38 -> 12.80 |

That build is not one of the servers above: its decodes predate 3D c236 DSpark's. Of the servers above only 3D c236 DSpark runs with the switches; the others' commands stay without them, and their reference numbers were measured without them.

## Reference numbers

Measured results of the one-hour AgentX benchmark with each server. Columns are defined in the [README](README.md); per chip divides by all chips of the prefill and decode slices.

| Server | Status | Requests | P90 TTFT (s) | P90 interactivity (tok/s/user) | P90 E2E latency (s) | Total tok/s | Total tok/s per chip |
|---|---|---|---|---|---|---|---|
| 2D c200 | current | 17,405 | 3.43 | 30.5 | 65.87 | 622,009 | 9,719.0 |
| 3D c264 | current | 24,084 | 7.88 | 34.4 | 59.42 | 890,572 | 11,132.1 |
| 3D c300 | current | 25,613 | 13.48 | 32.1 | 64.73 | 910,110 | 11,376.4 |
| 4D c300 | current | 27,436 | 15.43 | 41.6 | 55.00 | 985,539 | 10,266.0 |
| 3D c300 DSpark | to refresh | 26,889 | 15.35 | 34.3 | 58.38 | 963,409 | 12,042.6 |
| 3D c240 DSpark, v2 prefill MoE (with #117 merged) | to refresh | 31,324 | 8.85 | 106.9 | 25.80 | 1,245,095 | 15,563.7 |
| 3D c236 DSpark | to refresh | 32,560 | 5.80 | 121.3 | 23.24 | 1,310,835 | 16,385.4 |
| 3D c260 DSpark | current | 34,589 | 8.91 | 122.5 | 25.05 | 1,373,832 | 17,172.9 |

The runs without a draft served 4ede8ec1 (#107) with #108 and #109, one run per server. The 3D c300 DSpark run served 32242943 (#113) with #108, this change and #116; a second run gave 11,989.2 tok/s per chip (P90 TTFT 16.07 s). None had failed requests.

The 3D c240 DSpark, v2 prefill MoE run served 4cff65128 (#142) with #117 merged. It had no failed requests. The prefill served 95.8% of the queried prompt tokens from its HBM prefix cache and 0.3% from the host store, and computed 3.9%.

The 3D c236 DSpark run served f8762da0 (#156) with the narrow passes and the B24x4 deferred KDA write (#155), the serve-path switches (#160), the shortest-remaining-prefill order (#163) and the lane-order replica masks (#162). It had no failed requests. The prefill served 94.7% of the queried prompt tokens from its HBM prefix cache and 0.3% from the host store, and computed 5.0%.

The 3D c260 DSpark run served 5f80145ca (#173) with the BF16 draft KV cache (the default) at acceptance lengths 3.006 and 3.957. It had no failed requests. Its P90 TPOT was 8.17 ms. An eval-only run of the same server on 2fa5d3f90 (#168) (drafts verified against the target, so independent of the synthetic acceptance lengths) scored GSM8K 0.9795 (strict) and `kimi_tool_call_schema_full` 0.9951. A run at c280 on 8d228c0a (#166) gave 17,232.4 tok/s per chip, 0.9% more than the same code at c260, with P90 TTFT 15.18 s: the extra requests wait at the decodes, which run at `--max-num-seqs 32`.

| Server | P50 TTFT (s) | P50 TPOT (ms) |
|---|---|---|
| 2D c200 | 1.99 | 29.1 |
| 3D c264 | 2.44 | 24.2 |
| 3D c300 | 3.77 | 27.6 |
| 4D c300 | 7.00 | 20.9 |
| 3D c300 DSpark | 5.65 | 22.9 |
| 3D c240 DSpark, v2 prefill MoE (with #117 merged) | 3.04 | 8.8 |
| 3D c236 DSpark | 2.31 | 7.6 |
| 3D c260 DSpark | 2.63 | 7.7 |

The prefill admits up to about 7.5 requests a second (4D c300: 7.56). Three decodes nearly match it (3D c300: 7.06), so 3D gives the most tokens per chip; a fourth decode lowers TPOT to 21 ms at 10% fewer tokens per chip. A 3D run at c340 served 7.42 requests a second, 11,446.3 tok/s per chip, with P90 TTFT 22.62 s: past the prefill's limit. The 3D c240 DSpark, v2 prefill MoE run served 8.63 requests a second, the 3D c236 DSpark run 8.99, and the 3D c260 DSpark run 9.50.
