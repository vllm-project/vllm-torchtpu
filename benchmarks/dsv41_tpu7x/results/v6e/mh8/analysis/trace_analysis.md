# DSv4.1-Flash decode on v6e: trace analysis

2026-12-03. Section 0 is pass 2 (steady-state raw captures from mh8) and is the current picture. Sections 1-8 are pass 1, from the mh7 summary and the raw mh4 traces, with dated updates in section 5.

Paths: `L/` = `scratch/v6e/logs/`, `A/` = `scratch/v6e/analysis/` (scripts and parsed traces).
**M** = measured in a trace. **I** = inference.

## 0. Pass 2: steady-state captures of the current code (supersedes the host estimate in sections 1, 2 and 5)

Source: mh8 launch 1 (128-row tiles, no coalesced push), 1,024 concurrent, all streams live, 7 s windows, 8 ranks (hosts 0 and 4), 42-43 steps per rank. Python tracing off: `L/mh8_l1/raw/cap1024_pyoff_d{0,4}.tgz`, output `A/out_pyoff.txt`. Python tracing on: `cap1024_pyon_steady_d{0,4}.tgz`, output `A/out_pyon_steady.txt`. Script `A/passx.py`. Everything in this section is measured.

**Correction.** Pass 1 inferred about 32 ms of host and skew per step by subtracting a profiled device time from an unprofiled bench step. Measured in steady state it is 10 ms. The serial host path is real, but every step is issued early, so the all_reduce (median 6-8 ms) and the token sync run under the device step.

| Per step, 192-token program, rank 0 | Python off | Python on |
|---|---|---|
| Step period, median | 177.4 ms | 178.0 ms |
| Device work (modules minus launch wait); same on all 8 ranks | 167.5 | 167.0 |
| Launch wait (`barrier-cores`), median by rank | 1.0-4.3 | 2.8-5.4 |
| Device idle between steps, median by rank | 5.3-8.8 | 5.4-8.0 |
| **Host and skew (period minus work)** | **9.9** | **11.0** |
| Fused MoE kernel (40 main layers + 3 drafter) | 100.2 | 99.7 |
| Linear matmuls `linear_common.py:209` | 23.8 | 23.8 |
| Attention kernels | 17.9 | 17.9 |
| MoE all-gathers `layer.py:985/989` | 9.4 | 9.4 |
| quantized_matmul | 6.2 | 6.2 |
| MoE glue | 5.2 | 5.2 |
| mhc, unquantized gemm, other | 8.6 | 8.6 |

- Python tracing does not disturb a steady window: the two captures agree within 0.6 ms.
- MoE main layers: mean 2.41 ms, fastest 1.44, slowest 3.72; 10 of 40 layers are above 2.8 ms. The single-host figure at the same rows per expert is 0.80 ms (1.00 with skew). Kernel time is again identical across ranks within a host (95.71-95.74 ms on host 0, 95.61-95.63 on host 4 in the same step).
- The mh7b summary gave 2.16 ms per layer and 157 ms of work; this run gives 2.41 and 167.5. The MoE kernel accounts for the whole difference. These windows are later in longer outputs (4,096 tokens); why that makes the kernel slower is not established.

**Ranking at 32 seqs/rank, per 177 ms step**

| # | Item | At stake | Status |
|---|---|---|---|
| 1 | MoE kernel above its single-host time (2.41 vs 0.80-1.00 ms per layer) | 56-64 ms (about a third of the step) | Likely routing concentration from near-identical benchmark prompts (pass 4); varied-prompt run is the check |
| 2 | fp8 linear matmuls and quantized_matmul | about 26 ms of 30 | Cause found (excess-precision switch); targeted fix being validated by tiles |
| 3 | Host and launch skew | 10 ms | Measured; small |
| 4 | MoE all-gathers | 9.4 ms | Unchanged |
| 5 | Attention kernels | 17.9 ms, in line with TPU7x | No action |

### 64 seqs/rank baseline (384-token program, 128-row tiles), for the tile A/B

Source: `L/mh8_l1/raw/cap2048_pyoff_d{0,4}.tgz`, Python off, all 2,048 streams live, 27-28 steps per rank; output `A/out_c2048_pyoff.txt`. Measured.

| Per step, rank 0 | 64 seqs/rank | 32 seqs/rank (above) |
|---|---|---|
| Step period, median | 261.6 ms | 177.4 |
| Device work; same on all 8 ranks | 243.2 | 167.5 |
| Launch wait, median by rank | 2.2-10.6 | 1.0-4.3 |
| Host and skew (period minus work) | 18.4 | 9.9 |
| Fused MoE kernel | 141.3 | 100.2 |
| MoE main layer: mean / fastest / slowest | 3.34 / 2.30 / 5.09 ms | 2.41 / 1.44 / 3.72 |
| Attention kernels | 33.5 | 17.9 |
| Linear matmuls + quantized_matmul | 37.3 | 30.0 |
| MoE all-gathers | 16.7 | 9.4 |
| mhc, glue, gemm, other | 20.2 | 15.8 |

- Single-host figure at 192 rows per expert: 1.47 ms per layer with 128-row tiles (1.79 with skew), 1.03 (1.28) with 256-row tiles. The engine is at 3.34, so the gap is 62-75 ms per step and the harness predicts about 18-20 ms from 256-row tiles.
- In the admission ramp the same program ran the MoE kernel at 4.19 ms per layer (section 5, 10:30 update). Prefill tokens in the batch make the kernel slower than decode tokens at the same program size.
- `gloo:all_reduce` median is 11.3 ms on rank 0 here, against 6-8 ms at 32 seqs/rank.

### Launch 2: coalesced push, 32 seqs/rank (measured)

Source: `L/mh8_l2/raw/cap1024_pyoff_d{0,4}.tgz`, Python off, same position in the run as launch 1's capture, 39 steps per rank; output `A/out_l2_c1024_pyoff.txt`.

| Per step, rank 0 | Launch 1 | Launch 2, coalesced push |
|---|---|---|
| Step period, median | 177.4 ms | 183.3 |
| Device work | 167.5 | 173.6 |
| Fused MoE kernel | 100.2 | 106.3 |
| MoE main layer: mean / fastest / slowest | 2.41 / 1.44 / 3.72 | 2.55 / 1.50 / 3.97 |
| Every other component | 67.3 | 67.1 |
| Host and skew | 9.9 | 9.7 |

- Coalesced push makes the step 6 ms slower, and all of it is in the MoE kernel. Every other component matches launch 1 to 0.1 ms, so the comparison is clean.
- This does not support "many small transfers to 32 peers" as the reason the engine's kernel is slower than the single-host one. The cause of item 1 is still open.

### What the MoE kernel's time depends on (pass 4, raw launch-1 and launch-2 captures)

Scripts `A/moe_dist.py` and `A/passx.py`; rank 0, main layers only. Measured unless marked.

1. **Time comes in steps of about 58 us.** Layer times fall on a grid: 1.58, 1.64, 1.70, 1.76; 1.93, 1.99, 2.05, 2.11, 2.17; 2.98, 3.04, 3.10 ms. At 32 seqs/rank a layer is 24 to 64 such units, mean 41. One host with uniform routing runs 12 experts in 0.72-0.80 ms, which is 60-67 us per expert (I: one unit is one pass over one expert's weights for one tile).
2. **Within a run, each layer's time is fixed.** Across the 41 steps of a 7 s window the spread within a layer is 0.058 ms (one unit); between layers it is 0.56 ms. The per-step total varies by 0.4 ms in 96.
3. **It follows the tokens, not the layer and not the row count.** Launch 2's capture was taken at the same point of the same benchmark as launch 1's: the per-layer times correlate 0.998 (plus a constant 0.146 ms for coalesced push). Between the 192-token and 384-token captures of launch 1, which are different points in different runs, the correlation is 0.27, and doubling the tokens changes a layer by anything from -0.60 to +3.06 ms (mean +0.94). Seven layers are faster with twice the tokens.
4. **No phases are visible inside the kernel.** It is one custom-call op per layer with no sub-events on the TensorCore, SparseCore or TEC lines, on either host.
5. **Hosts 0 and 4 match** to 0.1 ms per step in total kernel time; within a host the four ranks match to 0.03 ms.

Reading (I): the kernel's time is the number of tile passes at the slowest rank, and that is set by how the current tokens route. A constant per-layer floor and a cost proportional to total rows are both ruled out by point 3. The benchmark makes routing unusually concentrated: all 1,024 prompts are the same text except a short salt in the last line (`scripts/pd/pd_gates.py:137-160`, `bench_long.py:234`), decoding is greedy, so the streams produce near-identical text.

Checks, cheapest first:
- On a running engine, no relaunch: repeat the 1,024-concurrent measurement with a different context text per stream. If benchmark concentration is the cause, the step falls by tens of ms; either way it gives the number for varied traffic.
- One host: run the harness with routing concentrated on a few experts per layer and confirm time = 58 us x tiles at the slowest rank.
- Launch 3 (256-row tiles): with concentrated routing the gain should exceed the harness's prediction, also at 32 seqs/rank.

### Varied-text benchmark, launch 2 (coalesced push on), 32 seqs/rank (measured)

Source: `L/mh8_l2/raw/cap1024_varied_d{0,4}.tgz`, Python off, 44-45 steps per rank; output `A/out_l2_c1024_varied.txt`. Compared with the same-text capture of the same launch.

| Per step, rank 0 | Same text | Varied text |
|---|---|---|
| Step period, median | 183.3 ms | 162.2 |
| Device work | 173.6 | 150.3 |
| Fused MoE kernel | 106.3 | 82.8 |
| MoE main layer: mean / fastest / slowest | 2.55 / 1.50 / 3.97 | 1.96 / 1.58 / 2.40 |
| Spread between layers (sd) | 0.56 (launch 1) | 0.23 |
| Every other component | 67.1 | 67.0 |
| Host and skew | 9.7 | 11.9 |

- Routing concentration from near-identical prompts is confirmed: 23.5 ms per step, all in the MoE kernel, nothing else moved.
- With varied text the kernel is still at 1.96 ms per layer, about 1.82 without the coalesced-push penalty (0.146), against 0.80-1.00 on one host. Roughly 33-40 ms per step of gap remains, now nearly uniform across layers (1.58 to 2.40).
- Benchmarks with identical prompts overstate the MoE cost; step times for varied traffic need the varied-text run.

### Launch 3: 256-row tiles, 32 seqs/rank (measured)

Source: `L/mh8_l3/raw/cap1024_pyoff_d{0,4}.tgz` and `cap1024_varied_d{0,4}.tgz`, Python off, 46 and 51 steps on rank 0; outputs `A/out_l3_c1024_pyoff.txt`, `A/out_l3_c1024_varied.txt`.

| Per step, rank 0 | 128 rows, same text (launch 1) | 256 rows, same text | 256 rows, varied text |
|---|---|---|---|
| Step period, median | 177.4 ms | 153.0 | 141.7 |
| Device work | 167.5 | 141.9 | 130.2 |
| Fused MoE kernel | 100.2 | 74.4 | 62.6 |
| MoE main layer: mean / fastest / slowest | 2.41 / 1.44 / 3.72 | 1.79 / 1.18 / 2.58 | 1.49 / 1.28 / 1.70 |
| Every other component | 67.3 | 67.5 | 67.6 |
| Host and skew | 9.9 | 11.1 | 11.5 |

- 256-row tiles save 25.8 ms per step on the same-text benchmark and, against launch 2's varied-text capture (82.8 ms with the coalesced-push penalty of about 6), roughly 14 ms on varied text. The uniform single-host harness had predicted a small loss; real routing has enough hot experts for taller tiles to pay at 32 seqs/rank.
- With varied text and 256-row tiles the kernel is 1.49 ms per layer and nearly flat across layers, against 0.96-1.08 on one host at 256 rows. The remaining gap is about 16-21 ms per step.
- After this, the largest single item left is the fp8 linears: 30.0 ms of the 130 ms of device work, of which about 26 ms is recoverable (launch 4).

### Launch 3: 256-row tiles, 64 seqs/rank (384-token program, same text) (measured)

Source: `L/mh8_l3/raw/cap2048_pyoff_d{0,4}.tgz`, Python off, all 2,048 streams live, 32-33 steps per rank; output `A/out_l3_c2048_pyoff.txt`. Compared with launch 1's 64 seqs/rank capture (`A/out_c2048_pyoff.txt`).

| Per step, rank 0 | 128 rows (launch 1) | 256 rows (launch 3) |
|---|---|---|
| Step period, median | 261.6 ms | 223.2 |
| Device work | 243.2 | 201.8 |
| Launch wait (`barrier-cores`), median by rank | 2.2-10.6 | 7.7-15.0 |
| Host and skew (period minus work) | 18.4 | 21.4 |
| Fused MoE kernel (40 main + 3 drafter) | 141.3 | 99.7 |
| MoE main layer: mean / fastest / slowest | 3.34 / 2.30 / 5.09 | 2.36 / 1.62 / 3.45 |
| Every other component | 101.9 | 102.3 |

- 256-row tiles cut device work by 41.4 ms per step (-39.1 ms in main MoE layers, -2.5 ms in drafter MoE), matching the bench's -39.6 ms step drop; every other device component is unchanged within 0.4 ms.
- `host + skew` rose from 18.4 to 21.4 ms (`barrier-cores` 7.7-15.0 ms across ranks, `gloo:all_reduce` median 16.3 vs 11.3 ms on rank 0).
- At 256-row tiles the layer times step in ~71 us units (1.85, 1.92, 1.99, 2.06, 2.13, 2.20, 2.28, 2.35 ms) vs ~58 us at 128 rows. Against the uniform single-host 256-row harness (1.03 ms, 1.28 with skew), 43-53 ms/step remains on this same-text load.

### Launch 4: linears fix (`9a228cdf6e`, 128-row tiles), 32 seqs/rank (measured)

Sources: `L/mh8_l4/raw/cap1024_pyoff_d{0,4}.tgz` (same text, 53 steps, `A/out_mh8_l4_pyoff.txt`) and `cap1024_varied_d{0,4}.tgz` (varied text, 64 steps, `A/out_mh8_l4_varied.txt`), Python off.

| Per step, rank 0 | Launch 1 (128, same) | Launch 4 (linears, same) | Launch 4 (linears, varied) |
|---|---|---|---|
| Step period, median | 177.4 ms | 154.4 (-23.0) | 133.7 |
| Device work | 167.5 | 143.7 (-23.8) | 122.4 |
| Launch wait (`barrier-cores`), rank 0 / range | 4.2 (1.0-4.3) | 3.9 (3.7-5.1) | 4.3 |
| Host and skew (period minus work) | 9.9 | 10.7 | 11.3 |
| Fused MoE kernel | 100.2 | 100.0 | 78.5 (main 1.86/layer) |
| `linear_common.py:209` | 23.8 | 0.08 | 0.08 |
| `quantized_matmul/util.py` total | 6.2 | 6.43 | 6.40 |
| — `fp8_dot` (`util.py:155`, 138 calls) | — | 1.89 | 1.89 |
| — XLA fallback (`util.py:225`, 3 calls >64 MiB) | 5.42 (20 calls at :109) | 3.79 | 3.79 |
| — rest (`util.py:431`) | 0.62 | 0.63 | 0.63 |
| Every other component (attn, AG, glue, mhc, gemm, other) | 38.0 | 38.0 | 38.0 |

- The linears fix cuts device work by 23.8 ms per step (-23.0 ms period), moving all 121 `linear_common.py:209` dots and 17 of the 20 `util.py:109` dots onto `fp8_dot` (`util.py:155`, 138 calls in 1.89 ms = 13.7 us average). Every other component is untouched.
- Only 3 slow XLA dots remain (`util.py:225`, 3.79 ms/step): two `[192,6144]@[6144,25600]` in the main module (1.52 ms each) and one `[192,15360]@[15360,5120]` in DSpark (`dspark.py:87`, 0.75 ms). They exceed `FP8_PALLAS_DOT_MAX_OPERAND_BYTES = 64 MiB` (`util.py:85`) and fall back to XLA `dot_general`. Adding a tiled/chunked path for >64 MiB shapes is worth about 3.3-3.5 ms/step (I).
- In varied text, MoE without coalesced push is 78.5 ms (1.86 ms/layer) vs 82.8 ms (1.96 ms/layer) in launch 2 with coalesced push.
- What remains on top of launch 5 (256-row tiles + linears fix, predicted varied-text period ~106 ms, I): MoE kernel (~62.6 ms at 256 tiles varied, of which ~16-21 ms is above the single-host 256-row baseline), attention (~17.8 ms), host and skew (~11 ms), MoE all-gathers (9.4 ms), MoE glue (5.3 ms), remaining 3 >64 MiB dots (3.8 ms).

### Launch 4: linears fix at 64 seqs/rank (384-token program, 128-row tiles, same text) (measured)

Source: `L/mh8_l4/raw/cap2048_pyoff_d{0,4}.tgz`, Python off, 30-31 steps per rank; output `A/out_mh8_l4_c2048.txt`.

| Per step, rank 0 | Launch 1 (64 seqs) | Launch 4 (linears, 64 seqs) |
|---|---|---|
| Step period, median | 261.6 ms | 238.7 (-22.9) |
| Device work | 243.2 | 216.5 (-26.7) |
| Host and skew (period minus work) | 18.4 | 22.2 |
| Fused MoE kernel | 141.3 | 141.7 |
| `linear_common.py:209` + `quantized_matmul/util.py` | 37.3 (30.1 + 7.2) | 9.7 (0.1 + 9.6) |
| Every other component | 64.6 | 65.1 |

The 9.6 ms at `util.py` breaks down as: `fp8_dot` (`util.py:155`, 138 calls) 4.03 ms, the 3 >64 MiB XLA fallback dots (`util.py:225`) 4.31 ms, and `util.py:431` 1.09 ms.

## 1. Headline

- Rank 0 device time is 164.4 ms per step, of which 7.1 ms is waiting for the last rank to launch. Real device work is about 157 ms; the other ~32 ms of the 189 ms step is host and launch skew (I: the 189 comes from the unprofiled bench, the 157 from the profile).
- Three components are far out of proportion to TPU7x, and all three are weight passes: the fused MoE kernel, the fp8 linear matmuls at `linear_common.py:209`, and `quantized_matmul`. Together with the unquantized gemm they are 53 of the 69 ms an idle step costs, which is the fit's 57 ms intercept.
- The MoE kernel is rank-synchronized: in the raw mh4 traces every layer takes the same time on all 8 ranks captured, to 10 us. Each layer costs what the slowest of the 32 ranks needs.
- Host-side numbers inside the capture windows are not steady state. The mh7b window ran at 518 ms per step with the device idle 68% of the time, while the same bench run reports 182 ms. Device per-op times are usable; host times from mh6/mh7 are not.

## 2. Per-step budget, current state (M)

Source: `L/mh7/xplane_rank0_b.txt`, rank 0, 14 main-module executions; every figure is the section total divided by 14. Computed by `A/summ.py`.

| Component | ms/step | Share of 164.4 | Evidence (section, line) |
|---|---|---|---|
| Fused MoE kernel, 40 main layers at 2.163 ms | 86.2 | 52% | Framework Name Scope `fused_ep_moe_v2_..._g12_c128_nb3` 1206.8 ms x558 (line 120) |
| Fused MoE kernel, 3 drafter layers at 1.385 ms | 4.2 | 3% | same section, `..._g4_c128_nb3` 58.1 ms x42 (line 124) |
| Linear matmuls | 23.7 | 14% | Source code `linear_common.py:209` 331.9 ms x1688 (line 189) |
| Attention kernels | 16.7 | 10% | Source code: `sparse_mla.py:1634` 4.1, `o_projection.py:1467` 3.7, `mla_swa.py:2611` 2.8, `mla_swa.py:2114` 1.4, `o_projection.py:989` 1.2, `streamindex_topk.py:858` 1.1, `compressor.py:2650` 0.9, rest 1.5 |
| MoE activation all-gather | 8.2 | 5% | Source code `layer.py:978` 114.6 ms x600 (line 190) |
| Wait for the last rank to launch | 7.1 | 4% | XLA TraceMe `barrier-cores` 99.8 ms x27 (line 305); meaning established in section 4 |
| quantized_matmul | 5.9 | 4% | Source code `util.py:109` 74.1 ms, `util.py:315` 8.7 ms |
| MoE glue (quantize, select, slab scatters) | 3.9 | 2% | Source code `layer.py:159/169/870/874`, `host.py:687` |
| Sources below the top 25 | 3.6 | 2% | Source code busy 2208.9 ms minus listed |
| mhc | 2.3 | 1% | Source code `mhc.py:619`, `mhc.py:580` |
| Unquantized gemm (LM head, drafter) | 1.9 | 1% | Source code `utils.py:90` 27.2 ms x84 |
| MoE routing all-gather | 1.2 | 1% | Source code `layer.py:982` 16.8 ms x600 |
| **All XLA modules** | **164.4** | | XLA Modules busy 2301.4 ms (line 144) |

The rows sum to 164.9; the launch wait is measured on a separate trace line and overlaps the op totals by about 0.5 ms.

By module: main forward 153.35 ms (line 145), draft sampling 8.44 ms (line 146, of which 4.2 ms is the drafter MoE above), eleven small modules 2.6 ms.

**SparseCore** is small. Real SparseCore op time is 3.2 ms/step (Sparse Core Ops busy 45.3 ms, line 361: ten `sc_csa_gather` at about 0.18 ms and the top-k kernels). The `OFFLOAD_GATHER` / `OFFLOAD_SCATTER` totals (149 ms/step, lines 242-243) are not SparseCore work: in the raw mh4 trace these events run from one offload to the next and cover the whole MoE kernel, while the actual scatter is 3 us (`A/look2.py`).

**Host and skew** (I): 189 ms bench step minus 157 ms device work is about 32 ms, 17% of the step. This cannot be measured inside the mh7b window (see headline).

### Fixed and per-token parts (M, from three captures)

| ms/step | Idle, 16-token program | 192-token, current | 384-token, ladder on (mh6) |
|---|---|---|---|
| MoE fused kernel | 28.5 (0.70 ms/layer) | 90.4 | 177.8 (4.24 ms/layer) |
| Linear matmuls | 18.5 | 23.7 | 30.0 |
| Attention kernels | 9.8 | 16.7 | 36.1 |
| quantized_matmul | 4.5 | 5.9 | 6.9 |
| Activation all-gather | 1.6 | 8.2 | 14.9 |
| Launch wait (`barrier-cores`) | 1.8 | 7.1 | 12.0 |
| All modules | 68.9 | 164.4 | 290.6 |

Sources: `L/mh7/xplane_rank0.txt` (7 steps, dummy batches), `L/mh7/xplane_rank0_b.txt`, `L/mh6/xplane_rank0.txt` (9 steps).

- Device slope from 16 to 192 tokens is 0.54 ms per token, of which the MoE kernel is 0.35.
- The bench fit is 57 ms + 0.69 ms per token. The device explains the intercept and 0.54 of the slope; the remaining 0.15 ms per token (about 28 ms at 192) is host and skew (I).

## 3. Comparison with TPU7x

TPU7x column: raw trace `scratch/xprof3_trace/rank0.xplane.pb`, 18 steady steps at 48 tokens/rank, DP8/EP8, 28.9 ms period, parsed with `A/budget.py`. The token counts differ, so compare the idle v6e column for fixed costs.

| ms/step | TPU7x, 48 tok | v6e idle, 16 tok | v6e, 192 tok | v6e idle / TPU7x |
|---|---|---|---|---|
| MoE fused kernel | 5.6 (0.13 ms/layer) | 28.5 | 90.4 | 5x |
| Linear matmuls | 0.97 | 18.5 | 23.7 | 19x |
| quantized_matmul | 0.28 | 4.5 | 5.9 | 16x |
| Unquantized gemm | 1.25 | 1.8 | 1.9 | 1.5x |
| MoE all-gathers | 1.3 | 2.7 | 9.4 | 2x |
| MoE glue | 2.5 | 0.6 | 3.9 | in line |
| Attention, mhc, rest | at most 12.8 | 12.5 | 29.2 | in line |
| All modules | 25.6 | 68.9 | 164.4 | 2.7x |

Out of proportion: the MoE kernel, the linear matmuls and quantized_matmul. Attention and the rest are in line.

**Linear matmuls in detail (M, mh4 raw, `A/fam.py`).** 121 calls per step on both chips, same shapes. The largest, `f8e4m3fn[64,5120] x f8e4m3fn[5120,4608]`, takes 249 us on v6e and 15 us on TPU7x. Per step these matmuls read 1.71 GB of fp8 weights in 18.7 ms, about 92 billion weights per second. The MoE kernel on the same chip passes 472 million 4-bit weights per layer in 0.70 ms, about 670 billion per second. So the XLA fp8 matmul runs at about 13% of the per-weight rate the MoE kernel already reaches on v6e (I: the cause is the fp8 operand path in XLA on v6e; not confirmed).

**How the weights reach the matmul differs (M, same traces).** On v6e each fp8 weight is first copied per step in slices of up to 4 MiB (`slice-start` async ops, 359 per step, 59.6 ms of summed async time), joined by a `ConcatBitcast` custom call, and the matmul reads the copy (`%bitcast.NNNN`, layout tagged `S(1)`). On TPU7x the largest matmul reads the parameter directly (`%param.1567`, no `S(1)`, no slices). So the v6e matmul may be waiting on that per-step weight copy rather than on arithmetic (I). The microbench in section 8 separates the two.

**v6e history (M).** MoE kernel per main layer: mh4 float decode 6.0 ms at a 64-token program; mh6 int16 decode, ladder on, 4.24 ms at 384; mh7b ladder off 2.16 ms at 192. Everything outside the MoE kernel was 50 ms in mh4 and is 74 ms in mh7b at three times the tokens.

## 4. What the raw mh4 traces show (M)

Eight ranks: 0-3 on host 0, 16-19 on host 4. Scripts: `A/xrank.py`, `A/gap.py`, `A/moe_x.py`, `A/barrier.py`.

1. **The MoE kernel is rank-synchronized.** For all 40 layers of a step, kernel duration is identical on the 8 ranks to 10 us and the ops end at the same instant (`A/moe_x.py 2`). Durations are layer-specific and cluster at 4.7-5.9 ms and 7.7-8.8 ms. In mh6 and mh7b the same layer ids are slowest (.65 .68 .69 .72 .75 .47), with per-layer means from 1.97 to 3.11 ms in mh7b (lines 161-185).
2. **`barrier-cores` is the launch wait.** It sits at the start of every main module, before the first op, and its length is how much earlier this rank launched than the last one: 1-5 ms in steady steps, 262-951 ms in the one disturbed step.
3. **The step is serial through the host.** The next forward cannot launch until the device finishes, for two reasons:
   - `tpu::engram_cpu_lookup_all` copies device results to CPU. It takes 1.0-1.4 ms on an idle device and 264-288 ms when the forward was issued early, ending when the device step ends. It is a blocked sync, not CPU work.
   - `_dp_coordinated_step` runs a CPU `gloo:all_reduce` over the 32 ranks (`runner/tpu_runner.py:4607`). It takes 4-6 ms at best and returns only when the last rank's engine has issued its step.
4. **Device idle between steps** was 5.1-6.0 ms when every rank had issued early, and 12.7-20.3 ms otherwise, on all 8 ranks. One 12.7 ms gap on rank 0 breaks down as: all_reduce returns 5.9 ms after the device finishes, `_prepare_inputs` 1.4 ms, forward and launch 4.9 ms (engram hash 0.4, engram lookup 1.0, H2D 0.9, compiled call 2.6). These run under Python tracing, so they are upper bounds.
5. **Ranks and hosts are alike.** Idle gaps and kernel times match across the 4 ranks of a host and across hosts 0 and 4. Rank 0 launches 1-4 ms before the others.
6. Each host runs four engine cores, one per rank (`L/mh7/d0_decode.log`: `EngineCore_DP0..3`), so a step waits for the slowest of 32 independent schedulers.

## 5. Ranked improvements

| # | Item | At stake per step | Evidence | Likely cause | Cheapest check |
|---|---|---|---|---|---|
| 1 | MoE kernel above its single-host time | 34 ms (18%) | M: 2.163 ms/layer in the engine vs 1.30 on one host (status doc); kernel is rank-synchronized; same layers always slowest | I: slowest of 32 ranks under real routing, second tiles past 128 rows, row padding at EP32 (researcher, board #5) | One 8-chip host: run the kernel timing harness with one rank's experts overloaded and confirm all ranks slow to it; then the 256-row tile retry from board #4 |
| 2 | Host path and launch skew | 32 ms (17%), of which 7.1 measured | M: `barrier-cores` 7.1 ms; serial path in section 4. I: the 32 ms total | Device-to-CPU token sync, gloo all_reduce (4-6 ms), per-rank Python that grows with sequences, 32 independent engine cores | Log per-rank timestamps around the all_reduce and the launch during any bench run, profiler off |
| 3 | fp8 linear matmuls and quantized_matmul | 16-21 ms plus about 4 (11-13%) | M: 23.7 + 5.9 ms vs 0.97 + 0.28 on TPU7x; 13% of the MoE kernel's per-weight rate | Researcher (board #12, their report section 6): v6e has no native e4m3fn matmul format, so XLA converts the whole weight every call; Mosaic uses a cheaper hardware format. Alternative I: the per-step 4 MiB weight copy seen in the trace | One chip, minutes: time the 5120x4608 matmul as XLA fp8, as bf16 or int8 weights, and as a Pallas streaming kernel (`scratch/v6e/bench_mxu_dtype.py` is a starting point) |
| 4 | MoE kernel base weight pass | 29 ms fixed (15%) | M: 0.70 ms/layer with no tokens | Decoding and passing all 12 experts' weights per layer | Covered by the researcher's widening question; no trace check |
| 5 | MoE activation all-gather | 8.2 ms (4%) | M: `layer.py:978`, 0.19 ms/layer, grows with tokens x ranks | Every rank receives all 6,144 rows; it needs about 17% of them (I) | Single-host timing of the all-gather alone at 192 tokens |
| 6 | Attention kernels | 16.7 ms, in line with TPU7x | M | No single outlier | None now |

Items 1 and 2 are per-token costs; items 3 and 4 are fixed costs and matter most at low load.

### Update, 08:50: items 1 and 3 may share one cause (I)

- linears reproduced item 3 on one chip (board #24, #27): the same matmul graph takes 28-31 us from `jax.jit` and 255-290 us through torch_tpu, and every HBM read in the torch_tpu program is about 9x slower, in proportion to weight bytes. Flags, the prefetch copy and fp8 arithmetic are ruled out there. The engine trace agrees: all three shapes run at about 90 GB/s of weight whether the weight is prefetched or read from HBM (`A/slices.py`: 252 vs 243 us, 132 vs 129 us).
- tiles' single-host MoE timings (board #17, #23) are from a jax harness: 0.77 ms per layer at 192 tokens (0.96 with skew), against 2.16 ms in the engine, which runs through torch_tpu. That gap is 48-56 ms per step, larger than the 34 ms in item 1.
- The MoE kernel also streams its weights from HBM. If the slow-HBM effect applies to it, part of item 1 is the same problem and not routing skew. Check: time the MoE kernel on one host through the torch_tpu entry point and compare with the jax harness on identical inputs.
- Until that is run, item 1's cause is open between routing skew across 32 ranks and slow HBM reads under torch_tpu.

### Update, 09:05: the shared-cause idea is refuted for the MoE kernel; the harness is smaller than the engine

- tiles ran the MoE kernel through torch_tpu on one host (board #32): 0.81 and 1.45 ms per layer compiled, against 0.76 and 1.40 in jax. The slow-HBM effect does not reach the MoE weight stream. Item 3 stands on its own.
- The single-host harness is not the engine's layer (M). `scratch/v6e/time_moe_stride.py:21` and `time_moe_torch.py:29` use `INTER = 2048`; the engine builds the kernel with `inter=2560` (`L/mh6/moe_program.txt`, `L/mh7/d0_decode.log` "built program"). The engine's expert weights are 1.25x the harness's (472M vs 377M values per rank per layer). The engine also runs `silu_and_mul_with_clamp` with `requantize_mid=True` at `ep=32`; the harness runs plain silu at EP8.
- So the "engine 2.16 vs harness 0.77" gap overstates what skew and EP32 cost. Rerun the harness with `INTER=2560` (it reads the `INTER` env var) and the engine's activation before sizing item 1.

### Update, 09:15: sizing item 1 against the engine-shape harness

- tiles reran the harness at the engine's kernel shape (board #42). At the current operating point, the 192-token program with a mean of 96 rows per expert, one host gives 0.80 ms per layer uniform and 1.00 with skew, against 2.163 in the engine. The gap is 1.16-1.36 ms per layer, 46-54 ms per step.
- The gap is on every layer, not only the skewed ones (M, `L/mh7/xplane_rank0_b.txt` lines 161-185 and line 120): the 25 slowest main layers average 2.38 ms and the other 15 average 1.77 ms, so even the fastest layers run at about twice the single-host time. Skew explains the spread between layers (1.77 to 3.11 ms); it does not explain the floor.
- What differs for every layer is EP32 across eight hosts: 32 destinations per expert instead of 8, with the row padding and four times the remote transfers the researcher described (board #5), and transfers that cross hosts (I).
- Consequence for the 32-chip A/Bs: at 32 seqs/rank the harness predicts 256-row tiles are neutral or slightly worse (0.96 vs 0.80 uniform, 1.08 vs 1.00 skew) and help only at 64 seqs/rank (1.03 vs 1.47). The coalesced-push A/B is the one that tests the EP32 explanation at the current operating point.

### Update, 09:25: item 3 root cause (linears, board #47)

Measured on one v6e chip: with XLA's `allow_excess_precision` off, which is torch_tpu's default, the [5120,4608] fp8 matmul takes 274-275 us; with it on, 30-31 us, in both jax and torch.compile. That matches the engine's 249 us and the per-weight-byte cost seen in the trace. The prefetch copy is not the cause. Exact alternatives measured under the slow setting: a single-block Pallas dot (18.8 us) and e4m3b11fnuz weights (18.5 us). Exactness against engine output and the other shapes are still being checked. If it holds for all 121 calls, item 3 is worth about 25 ms per step (I, from 29.6 ms today at roughly one eighth the cost).

### Update, 09:55: item 3 final (linears, board #50) and its scope in the engine

- Two bit-exact fixes measured inside torch.compile: `torch.tpu.allow_excess_precision = True` (274 to 30.6 us for the largest shape) and a single-block Pallas dot (18.8 us). Write-up: `scratch/v6e/lin/RESULTS_linears.md`. Neither has been run in the engine.
- Scope (M, mh4 raw, rank 0, one step): the only XLA ops with an fp8 operand that run at the slow rate are the 121 `convolution fusion` ops at `linear_common.py:209` (20.2 ms, 97 GB/s of weight) and the 20 at `quantized_matmul/util.py:109` (5.4 ms, 99.5 GB/s). Same rate, so the same cause covers both.
- Expected recovery at the current state (I): 23.7 + 5.3 ms today, falling to about 3 ms, so about 26 ms of the 189 ms step. The Pallas dot as written covers only `_prequant_matmul_jax`; the process-wide switch covers both groups but changes rounding in every XLA fusion and needs the 50-states and token-equality checks.

### Update, 10:30: first raw capture of the current code (mh8 launch 1, admission ramp) (M)

Source: `L/mh8_l1/raw/cap1024_pyon_d{0,4}.tgz`, 8 ranks, 25-26 steps each, Python tracing on; output of `A/passx.py` in `A/out_pyon_ramp.txt`. The window fell in the admission ramp, so every step ran the 384-token program. It is not the 32 seqs/rank steady state, but stepping inside the window was regular.

| Per step, 384-token program | Value |
|---|---|
| Step period, median (8 ranks) | 289-292 ms |
| Device work (modules minus launch wait) | 271.5 ms on host 0, 272.1 ms on host 4 |
| Launch wait (`barrier-cores`), median by rank | 3.6-10.5 ms |
| Device idle between steps, median by rank | 8.7-15.4 ms |
| Host and skew (period minus work) | about 19 ms |
| Fused MoE kernel | 171.4 ms; main layers mean 4.19 ms, fastest layer 2.69, slowest 6.78 |
| Linear matmuls / quantized_matmul | 30.0 / 7.2 ms |
| Attention kernels | 39.2 ms |
| MoE all-gathers | 16.5 ms |
| `gloo:all_reduce`, median by rank | 8.8-13.6 ms (p90 12-18) |

- The MoE kernel is again identical across the 8 ranks (sum 170.29-170.35 ms in the same step).
- At 192 rows per expert the single-host figure is 1.47 ms (1.79 with skew, board #42) against 4.19 ms here; the fastest layer is still 2.69 ms.
- Every step in this window was issued early: the engram lookup waited a median 260-262 ms for the device, and the all_reduce ran under the device step. The all_reduce is about twice as slow as in mh4 (4-6 ms).

### MoE program per token bucket (M)

From the "built program" lines in `L/mh7/d0_decode.log` (all `ep=32`, `inter=2560`, `hidden=5120`). For the 12-expert builds, `ragged_rows_alloc` = tokens x 32 x 6 + 512.

| Tokens/rank | Mean rows per expert | Main layers (12 experts): capacity, rows_alloc | Drafter (4 experts): capacity, rows_alloc |
|---|---|---|---|
| 16 | 8 | 64, 3520 | 64, 1728 |
| 48 | 24 | 128, 9728 | 128, 4096 |
| 96 | 48 | 128, 18944 | 128, 7936 |
| 192 (mh7b, 32 seqs/rank) | 96 | 128, 37376 | 128, 15616 |
| 256 | 128 | 128, 49664 | 128, 23296 |
| 384 | 192 | 128, 74240 | 128, 30976 |

The drafter column is matched to buckets by size order (I); the log does not name the bucket.

## 6. Capture requests

1. **No chips needed if the pods are alive:** copy `/dev/shm/profiles_c1024` from decode hosts 0 and 4 (`L/mh7/profile.txt` shows it was saved there). Only a text summary of mh7b was kept. The raw files give per-layer, per-step MoE times at the current state (item 1), `barrier-cores` on 8 ranks, and the async weight-copy ops behind item 3.
2. **Otherwise, one 32-chip capture:** 32 seqs/rank (1,024 concurrent), current settings, start at least 30 s after load begins, 3 s window, keep the raw `xplane.pb` of all four ranks on hosts 0 and 4. Run it twice: once as today, once with Python tracing off (device and runtime planes only). The second decides how the 32 ms host gap splits between the all_reduce, the token sync and per-rank Python, which today's captures cannot show.

## 7. Tooling notes

- The `xprof` Python package is not installed here. `A/xp.py` is a dependency-free reader for `xplane.pb`; parsed traces are in `A/pkl/`.
- The `pt.trace.json.gz` files are not valid JSON (unescaped quotes in op names). The xplane host plane carries the same Python events on the device's clock, so I used that.
- The local `L/mh4/prof_d4.tgz` is truncated (124,753,408 bytes; the pod's was 126,904,246). The four xplane files extracted intact; rank 16's torch trace did not.
- Each rank's xplane has its own time base. Align ranks on the all_reduce exit, not on absolute timestamps.

## 8. Microbench spec for item 3 (one v6e chip)

Goal: find out whether the 249 us is the fp8 arithmetic or the per-step weight copy, and which operand form is fastest.

- Call under test: `_prequant_matmul_jax(x_q, x_scale, w_q, w_s)` in `src/vllm_torchtpu/layers/adapter/linear_common.py` (the `dot_general` at line 209, `preferred_element_type=float32`).
- Shapes per step in the engine (M, mh4 raw): 40 x `f8e4m3fn[64,5120] @ f8e4m3fn[5120,4608]` (249 us each), 40 x `[64,2304] @ [2304,5120]` (131 us), 32 x `[64,5120] @ [5120,1792]` (112 us); `x_scale` is `f32[64,1]`, `w_s` is `f32[n_out]`. Rows were 64 in mh4; use 192 as well.
- Method: one jitted function that applies 40 distinct weight arrays in sequence (distinct so nothing is reused), timed over repeated calls after warm-up; report ms per call divided by 40. Engine today: 40 x 249 us = 10 ms for the largest shape.
- Variants (merged with the researcher's list, board #12): XLA e4m3b11fnuz and e5m2 weights, and a single-block Pallas `jnp.dot` with e4m3fn and with e4m3b11fnuz, in addition to: (a) as today, fp8 x fp8; (b) weights as bf16; (c) int8 x int8 to int32; (d) fp8 weights passed as jit arguments vs closed-over constants, to see whether the `slice-start` + `ConcatBitcast` copy appears (dump the compiled HLO or take an xplane of the bench); (e) the existing Pallas path, `_quantized_matmul_jax` with rank-4 `w_s` (gmm_v2).
- Decision: if any variant is at or below about 40 us for the largest shape, item 3 is worth about 20 ms per step and the change is in how these weights are stored and passed.
