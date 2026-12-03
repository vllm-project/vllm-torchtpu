# DeepSeek-V4.1-Flash decode on TPU v6e: status and performance work

Status as of 2026-12-03 (after 32-chip optimization series `mh8_l1`–`mh8_l5`). All numbers are decode-only, greedy, DSpark `K=5`, on **32 v6e chips** (eight `ct6e-standard-4t` hosts forming one 4x8 block of a 16x16 slice), one engine at DP32/TP1/EP32 (`max_num_batched_tokens=384`, `max_num_seqs=64`, compiled sizes `[16, 48, 96, 192, 256, 384]`, tile-height ladder off). Throughput is labelled engine total / per chip / per user.

> [!IMPORTANT]
> Combining 256-row MoE tiles (`b38482baf9` + env flags) and the single-block Pallas `fp8_dot` linear fix (`9a228cdf6e`) cuts 32 seqs/rank step time from **185.4 ms to 133.0 ms** (**+39.3%**, `22,719` engine tok/s same-text; **118.6 ms**, `28,057` tok/s varied-text) and brings 8 seqs/rank per-user speed (**43.6 tok/s**) slightly above TPU7x (`42.4 tok/s`). At 64 seqs/rank (2,048 concurrent), same-text sustained decode reaches **45,450 tok/s** (`1,420` tok/s per chip, `195.9 ms` step). End-to-end 1P1D prefill-to-decode has not yet been run on v6e.

## Where it stands (Launch 5 combined vs Launch 1 baseline)

| Load | Baseline (`mh8_l1`) | Combined (`mh8_l5`: `256` tiles + `fp8_dot`) | Speedup / Delta |
|---|---|---|---|
| 8 seqs/rank (256 conc, 768 out) | 8,480 tok/s (265/chip, 33.1/user, 91.2 ms) | **11,165 tok/s** (349/chip, **43.6/user**, **68.6 ms**) | **+31.7%**, -22.6 ms |
| 16 seqs/rank (512 conc, 768 out) | 12,284 tok/s (384/chip, 24.0/user, 124.2 ms) | **17,057 tok/s** (533/chip, 33.3/user, **89.9 ms**) | **+38.9%**, -34.3 ms |
| 32 seqs/rank (1,024 conc, 768 out) | 16,307 tok/s (510/chip, 15.9/user, 185.4 ms) | **22,719 tok/s** (710/chip, 22.2/user, **133.0 ms**) | **+39.3%**, -52.4 ms |
| 32 seqs/rank varied-text (2,560 out, pre-cap) | 19,297 tok/s on `l2` (`161.6 ms`, tau `3.14`) | **28,057 tok/s** (877/chip, **27.4/user**, **118.6 ms**, tau `3.22`) | -43.0 ms vs `l2` varied |
| 64 seqs/rank (2,048 conc, 6,144 out, all-live) | 33,838 tok/s (1,057/chip, 16.5/user, 262.3 ms, tau `4.34`) | **45,450 tok/s** (**1,420/chip**, 22.2/user, **195.9 ms**, tau `4.35`) | **+34.3%**, -66.4 ms |
| Linear step-time fit (`ctx=1000`, 768 out) | `60.6 + 0.652 * tokens/rank` | **`47.0 + 0.447 * tokens/rank`** | Intercept -13.6 ms, slope -31% |

Reference, TPU7x (4 chips, DP8/TP1/EP8): `21,715 tok/s`, `5,430` per chip, `42.4` per user, `73 ms` step.
First working v6e run (`mh3`), for comparison: `2,657 tok/s` at 8 seqs/rank (`252 ms` step, `ctx=2000`).

**Correctness & compiler health:** All 5 launches returned **50/50 US states in 1,205 chars**, byte-identical (`sha256 3735fbc3e252...`), with zero Pallas/VMEM compiler errors across all 48 built programs on `d0` (`capacity=256, coalesce_peer_push=False` in Launches 3 & 5). Launches 4 & 5 also standalone-verified 45 + 21 compiled `fp8_dot` cases (`tol=0`) plus 11/11 fp4 MoE tests.

## Full Launch 1–5 Ablation Matrix (`mh8`)

All launches ran on branch `cpk/dsv41-v6e` (`00bd040074` base; `9a228cdf6e` overlay for Launches 4 & 5).

| Launch | Configuration | 8 / 16 / 32 (768 out, step ms) | 32 same / varied (tau ~3.0 / 3.2) | 64 same (6,144 out, tau ~4.3) |
|---|---|---|---|---|
| **L1** Baseline | `cap=128`, coalesced push off | 8,480 / 12,284 / 16,307 (91.2 / 124.2 / 185.4) | 16,954 (`188.2 ms`) / — | 33,838 (`262.3 ms`) |
| **L2** Coalesced push | `VLLM_DSV41_MOE_V2_COALESCED_PUSH=1` | 8,302 / 12,033 / 15,776 (92.0 / 127.3 / 191.6) | 16,337 (`188.5 ms`) / 19,297 (`161.6 ms`) | 32,371 (`270.4 ms`) |
| **L3** 256-row MoE tiles | `VLLM_TPU_MOE_MAX_CAPACITY=256`, `VLLM_DSV41_MOE_V2_CAPACITY=256` | 8,566 / 13,426 / 18,818 (90.1 / 114.2 / 160.3) | 19,954 (`156.5 ms`) / 23,009 (`142.7 ms`) | 39,731 (`222.7 ms`) |
| **L4** Pallas `fp8_dot` linears | `9a228cdf6e` (`fp8_dot`, `cap=128`) | 10,825 / 15,232 / 19,031 (70.8 / 100.5 / 158.9) | 19,416 (`159.8 ms`) / 24,607 (`132.2 ms`) | 37,446 (`237.0 ms`) |
| **L5** Combined | `9a228cdf6e` + `cap=256` | **11,165 / 17,057 / 22,719 (68.6 / 89.9 / 133.0)** | — / **28,057 (`118.6 ms`)** | **45,450 (`195.9 ms`)** |

## Key Optimizations & Findings

1. **Pallas single-block `fp8_dot` for dense FP8 linear matmuls (`9a228cdf6e`):**
   - *Root cause:* `torch_tpu` defaults `torch.tpu.allow_excess_precision` to `False` (unlike JAX's default `True`), forcing XLA `dot_general` on `f8e4m3fn` weights down a slow path (`~90 GB/s`, `240–274 us` per `[64, 5120] @ [5120, 4608]` call vs `30.6 us` with `allow_excess_precision=True`).
   - *Fix:* `fp8_dot` in `src/vllm_torchtpu/kernels/quantized_matmul/util.py` routes dense FP8 dots on TPU gen `< 7` (`<=64 MiB` weight footprint) into a single-block Pallas kernel (`linear_common.py:209`), achieving **`13.7 us/call`** in the engine without changing global numerics (`23.79 ms -> 0.07 ms` in `linear_common.py`; `138` calls in `fp8_dot` cost `1.89 ms`). Disables with `VLLM_TPU_FP8_LINEAR_PALLAS_DOT=0`.
2. **256-row MoE tiles (`b38482baf9` + env flags):**
   - *Root cause:* Earlier 256-tile attempt failed because two clamps (`kernel.py` + `layer.py`) and the 3-D scale-mirror layout above 128 rows were inconsistent.
   - *Fix:* Parameterized all clamps + scale-mirror layout behind `VLLM_TPU_MOE_MAX_CAPACITY` and `VLLM_DSV41_MOE_V2_CAPACITY` (`128` default unchanged; `256` on v6e). Cuts MoE kernel time at 32 seqs/rank from `100.2 -> 74.4 ms` same-text (`62.6 ms` varied-text) and at 64 seqs/rank from `141.3 -> 99.7 ms`.
3. **Why coalesced peer push did not help (`mh8_l2`):**
   - `VLLM_DSV41_MOE_V2_COALESCED_PUSH=1` regressed `1–3%` across all batch sizes (`185.4 -> 191.6 ms` at 32 seqs/rank); keep disabled.
4. **Three measurement & benchmark artifacts identified:**
   - **Prompt similarity concentrates MoE routing:** Same-text prompts with a short trailing salt + greedy decode cause streams to route identically across ranks, adding **14–27 ms/step** to MoE kernel time compared to varied multi-topic prompts (`142.7 vs 156.5 ms` in `l3`; `132.2 vs 159.8 ms` in `l4`).
   - **Speculative acceptance (`tau`) grows with output length:** `tau` rises from `~2.95–3.22` at 768–2,560 tokens to `~4.31–4.35` over 6,144 tokens, inflating long-output tok/s unless normalized by `step_ms`.
   - **Zero prefix-cache hits (`cached_tokens: 0`):** Every request currently prefills its 1,000-token context individually through the 384-token/rank step budget, explaining why 2,048 requests took `200–284 s` to admit (breaking `pd_gates` short runs at 64 seqs/rank).

## Launch 5 Step Budget & Remaining Gaps (32 seqs/rank varied-text, Python off)

From `results/v6e/mh8/analysis/out_mh8_l5_varied.txt` (rank 0, 60 steady steps, `118.9 ms` period, `106.9 ms` device work, `~11.9 ms` barrier/idle/host+skew):

| Component | ms / step | Notes / Remaining Opportunity |
|---|---|---|
| Fused MoE kernel (`40 + 3` layers) | **63.1** | `1.504 ms`/main layer vs `0.96–1.08 ms` on one host -> **`~16–21 ms` remaining** (EP32 rank-sync tail / routing skew) |
| Attention kernels | **17.8** | In line with TPU7x per-weight cost |
| MoE all-gathers (`layer.py:985/989`) | **9.4** | Cross-rank token exchange |
| `quantized_matmul/util.py` | **6.45** | `1.89 ms` = 138 `fp8_dot` calls; **`3.79 ms` = 3 `>64 MiB` calls still hitting XLA fallback** (`util.py:225`) |
| MoE glue (routing/slab/combine) | **5.3** | Routing & buffers |
| `linear_common.py`, `mhc`, `gemm`, other | **~4.9** | `linear_common.py` reduced from `23.8 -> 0.07 ms`; draft/unquantized gemm + mhc |

**Next optimization targets:**
1. **Prefix caching (`cached_tokens: 0`):** Fix why `dp` workers report `0` prefix hits (eliminates 200+ s admission bottleneck at 2,048 concurrent requests and 20s+ idle startup latency).
2. **Tile `>64 MiB` `fp8_dot` shapes in `util.py:225`:** Covers the remaining 3 large dense projections (`[192,6144]@[6144,25600]` x2 + `[192,15360]@[15360,5120]`), worth **~3.3–3.5 ms/step** (inferred).
3. **EP32 tail skew / expert load balancing (`~16–21 ms`):** MoE kernel stays synchronized across all 32 ranks on every layer (slowest rank dictates layer time).
4. **End-to-end 1P1D recipe on v6e:** Validate prefill-to-decode transfer and combined gates cleanly on v6e.

## Why the TPU7x shape does not carry over

| | tpu7x | v6e |
|---|---|---|
| Memory per rank | ~95 GiB per core | 31.2 GiB per chip |
| Decode ranks needed for the weights | 8 (one host) | 32 (eight hosts) |
| Weights + programs per rank | 45.4 GiB | 20.6 GiB, leaving 8.2 GiB for KV cache |
| Native 4-bit float (MXFP4) weights in kernels | yes | no |
| SparseCore vector width / tile memory | 16 lanes / 512 KB | 8 lanes / 256 KB |

## Evidence

In `results/v6e/` next to this file:
- `mh8/l1..l5/`: raw `pd_gates` sweeps, sanity checksums, `bench_long.py` varied-text & 64-seqs/rank summaries.
- `mh8/analysis/trace_analysis.md` & `mh8/analysis/out_*.txt`: xplane step budgets across Launches 1–5 (`pass 1`–`pass 9` + `l5_varied`).
- `mh8/research_v6e_optimizations.md`: v6e optimization survey.
- `mh3_first_correct/` through `mh7_ladder_off/`, `single_host/`, `tools/test_sc_topk.py`: earlier bringup, single-host sweeps, and SparseCore tests.
