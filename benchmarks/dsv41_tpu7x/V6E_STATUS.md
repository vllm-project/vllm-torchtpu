# DeepSeek-V4.1-Flash decode on TPU v6e: status and performance work

Status as of 2026-12-04 (after Wave 2 independently verified optimization series `mh9_v1`–`mh9_v4`). All numbers are decode-only, greedy, DSpark `K=5`, on **32 v6e chips** (eight `ct6e-standard-4t` hosts forming one 4x8 block of a 16x16 slice), one engine at DP32/TP1/EP32 (`tile-height ladder off`). Throughput is labelled engine total / per chip (`/32`) / per user.

> [!IMPORTANT]
> **Wave 1 + Wave 2 combined (`mh9_v4`: `cap=512`, `MNBT=768`, tiled `fp8_dot`, opt-in zero-copy `e4m3b11fnuz` MoE)** cuts 32 seqs/rank step time from **185.4 ms (`mh8_l1`) to 108.4 ms** (**+78.6%**, `29,129` tok/s same-text; **103.9 ms**, **`31,925` tok/s** varied-text, `998/chip`, `31.2/user`), pushes 8 seqs/rank per-user speed to **46.1 tok/s** (`64.7 ms/step`, exceeding TPU7x's `42.4 tok/s`), and scales to **54,709 tok/s** (`1,710/chip`, `162.7 ms/step`) at 64 seqs/rank and **55,136 tok/s** (`1,723/chip`, `249.7 ms/step`) at 96 seqs/rank with 0 preemptions.
>
> **Quality gate note:** Tiled `fp8_dot` (`90ce397835`) and `cap=512` are **bit-exact** end-to-end (`sha256 3735fbc3e252`, 50/50 states). `VLLM_TPU_MOE_FP4_B11=1` (`c2557692ee` + `e02966268f`) passes 50/50 states and `2+2` with equal per-layer error vs FP32 (`rel_l2 0.0532` vs `0.0533`), but diverges from `e4m3fn` greedy text (`sha256 4dd1dca1d336`) and remains **opt-in (default OFF)** pending a formal accuracy eval (GSM8K/KL).

## Where it stands (Wave 1 baseline -> Wave 1 peak -> Wave 2 verified peak)

| Load | Wave 1 Baseline (`mh8_l1`) | Wave 1 Peak (`mh8_l5`: `cap=256`, `fp8_dot`) | Wave 2 Bit-Exact (`mh9_v2`: `cap=512`, `MNBT=768`, tiled `fp8_dot`) | Wave 2 Peak (`mh9_v4`: `+ B11=1` zero-copy, opt-in) |
|---|---|---|---|---|
| **8 same (256, 768 out)** | 8,480 (265/chip, 33.1/u, 91.2 ms) | 11,165 (349/chip, 43.6/u, 68.6 ms) | 10,592 (331/chip, 41.4/u, 72.8 ms) | **11,803** (369/chip, **46.1/u**, **64.7 ms**) |
| **16 same (512, 768 out)** | 12,284 (384/chip, 24.0/u, 124.2 ms) | 17,057 (533/chip, 33.3/u, 89.9 ms) | 17,354 (542/chip, 33.9/u, 88.3 ms) | **19,319** (604/chip, **37.7/u**, **79.4 ms**) |
| **32 same (1,024, 768 out)** | 16,307 (510/chip, 15.9/u, 185.4 ms) | 22,719 (710/chip, 22.2/u, 133.0 ms) | 25,417 (794/chip, 24.8/u, 121.0 ms) | **29,129** (910/chip, **28.4/u**, **108.4 ms**) |
| **32 varied (1,024, 2,560 out)** | — (`l2`: 19,297, 161.6 ms) | 28,057 (877/chip, 27.4/u, 118.6 ms) | 28,948 (905/chip, 28.3/u, 116.1 ms) | **31,925** (**998/chip**, **31.2/u**, **103.9 ms**) |
| **64 same (2,048, 6,144 out)** | 33,838 (1,057/chip, 16.5/u, 262.3 ms) | 45,450 (1,420/chip, 22.2/u, 195.9 ms) | `mh9_v1`: 51,024 (1,594/chip, 177.1 ms) | **54,709** (**1,710/chip**, **26.7/u**, **162.7 ms**) |
| **96 same (3,072, 4,096 out)** | — | — | `mh9_v1`: 52,616 (1,644/chip, 252.3 ms) | **55,136** (**1,723/chip**, 18.0/u, **249.7 ms**) |
| **Step fit (`ctx=1000`, 768 out)** | `60.6 + 0.652 * tok/rank` | `47.0 + 0.447 * tok/rank` | `56.4 + 0.336 * tok/rank` | **`50.2 + 0.303 * tok/rank`** |

Reference, TPU7x (4 chips, DP8/TP1/EP8): `21,715 tok/s`, `5,430` per chip, `42.4` per user, `73 ms` step.
First working v6e run (`mh3`), for comparison: `2,657 tok/s` at 8 seqs/rank (`252 ms` step, `ctx=2000`).

## Wave 2 Optimizations & Independent Verification (`mh9_v1`–`mh9_v4`)

1. **`capacity=512` MoE tiles + `MNBT=768` / `MAX_NUM_SEQS=128` (`mh9_v1`, bit-exact `3735fbc3e252`):**
   - Fits in v6e's `125.4 MiB` per-kernel VMEM (`95.8 MiB` est., `prefetch_distance=2 nbuf=3`) with no scoped-VMEM flag change; requires `VLLM_TPU_MOE_MAX_CAPACITY=512 VLLM_DSV41_MOE_V2_CAPACITY=512` and `VLLM_DSV41_CSA_FUSED_MAX_TOKENS=768`.
   - Cuts 64 seqs/rank step from `195.9 -> 177.1 ms` (`51,024 tok/s`, `+12.3%` tau-matched) and scales cleanly to 96 seqs/rank (`52,616 tok/s`, `1,644/chip`, `max KV 94.7%`, 0 preemptions). At 128 seqs/rank (`4,096` concurrent, `ctx=1000, out=3072`), requests exceed the `786K/rank` KV ceiling (`666` preemptions).
2. **Tiled Pallas `fp8_dot` for `>64 MiB` dense FP8 linears (`90ce397835`, `mh9_v2`, bit-exact `3735fbc3e252`):**
   - 1-D N-tiled Pallas grid (`<=48 MiB` VMEM, full-K resident, K never split) covers the 3 remaining `>64 MiB` projections (`[M,6144]@[6144,25600]` x2 + `[M,15360]@[15360,5120]`), leaving TPU7x (`gen >= 7`) untouched.
   - Trace-verified: `util.py:225` drops from **`3.79 -> 0.296 ms` (`-3.50 ms/step`)** at 32 varied (`mh9_v2`) and **`4.33 -> 0.446 ms` (`-3.89 ms/step`)** at 64 same (`mh9_v3`).
3. **Zero-copy v6e-native `float8_e4m3b11fnuz` MoE widening (`c2557692ee` + `e02966268f`, `mh9_v3` -> `mh9_v4`, opt-in `VLLM_TPU_MOE_FP4_B11=1`, `gen >= 7` guarded):**
   - Eliminates Mosaic's emulated `e4m3fn` negative-zero & scale fix-ups by building `e4m3b11fnuz` bytes directly (`base=(t&128)|80; k>=2 ? base+4k : base*k`, 0 extra VALU ops).
   - Initial `mh9_v3` trace caught an un-elided HBM `bitcast-convert` (`layer.py:659`) costing `9.9 ms` @ 32 and `19.7 ms` @ 64. Commit `e02966268f` passed `uint8` `q_g` straight into the Pallas kernel via ref-level `lhs_hbm.bitcast(FP8_B11)` (**0 `bitcast-convert` ops** in optimized HLO & XPlane; byte-identical to V3 `4dd1dca1d336`).
   - Trace-verified net gain (`mh9_v4` vs `mh9_v2`/`mh9_v1`): MoE kernel **`65.2 -> 54.1 ms`** (`-11.1 ms`, `1.300 ms/layer`) at 32 varied (`104.7 ms` period) and **`90.7 -> 77.2 ms`** (`-13.5 ms`) at 64 same (`162.4 ms` period).
4. **Prefix-cache root cause (`be496328d4`) verified 12/12 on 32 chips (`prefix_cache_probe.py`):**
   - `cached_tokens: 0` at `ctx=1000` is expected behavior, not an engine bug: DSv4.1 hybrid KV group sizes `(128, 128, 128, 1024, 64)` give `lcm = 1024`, and the engine never caches the final prompt token (`max_hit = round_down(len - 1, 1024)`). Verified `1000 -> 0`, `1100 -> 1024`, `2100 -> 2048`, `3100 -> 3072` (repeat) / `2048` (other salt). Also added opt-in `MH_TCMALLOC=1` to `launch_dsv41_mh_decode.sh`.

## Wave 2 Step Budget (`mh9_v4` vs Launch 5, 32 varied-text, Python off)

From `results/v6e/mh9/analysis/out_mh9_v4_varied.txt` (rank 0, `104.7 ms` period, `93.8 ms` device work, `10.6 ms` host+skew):

| Component | `mh8_l5` (`cap=256`, `e4m3fn`) | `mh9_v4` (`cap=512`, `fp8-tile`, `B11=1`) | Delta |
|---|---|---|---|
| **Step period (median)** | **118.9 ms** | **104.7 ms** | **-14.2 ms** |
| **Device work** | **106.9 ms** | **93.8 ms** | **-13.1 ms** |
| Fused MoE kernel (`40+3` layers) | 63.1 ms (`1.504 ms`/layer) | **54.1 ms** (`1.300 ms`/layer) | **-9.0 ms** (vs V2 `65.2`: **-11.1 ms**) |
| Attention kernels | 17.8 ms | 17.8 ms | flat |
| MoE all-gathers | 9.4 ms | 9.4 ms | flat |
| `quantized_matmul/util.py` | 6.45 ms (`3.79` XLA fallback) | **~2.9 ms** (`0.30` tiled `fp8_dot`) | **-3.5 ms** |
| MoE glue + `linear_common` + mhc + other | ~10.2 ms | ~9.6 ms | flat (glue `5.18 ms`, 0 bitcast copies) |
| Host + launch skew | 11.9 ms | 10.6 ms | -1.3 ms |

**Remaining next items:**
1. **Formal accuracy eval for `VLLM_TPU_MOE_FP4_B11=1`** (GSM8K / teacher-forced KL vs `e4m3fn`) before considering making `B11=1` default on v6e.
2. **Host-path A/Bs (`10.6–17 ms`):** `MH_TCMALLOC=1` and `VLLM_DSV41_ENGRAM_H2D_PREFIX=1` (separate A/B launches with token-equality checks).
3. **End-to-end 1P1D prefill-to-decode gates on v6e** and publishing a v6e section in `public/README.md`.

## Evidence

In `results/v6e/` next to this file:
- `mh9/v1..v4/` & `mh9/analysis/out_mh9_*.txt`: Wave 2 32-chip sweeps, prefix-cache probe, sanity checks, and independently parsed XPlane budgets.
- `mh8/l1..l5/` & `mh8/analysis/`: Wave 1 32-chip sweeps and XPlane budgets (`pass 1`–`pass 9` + `l5_varied`).
- `single_host/fp8_tile/` & `single_host/moe_b11/`: single-host microbenchmarks, HLO checks, and exactness suites.
