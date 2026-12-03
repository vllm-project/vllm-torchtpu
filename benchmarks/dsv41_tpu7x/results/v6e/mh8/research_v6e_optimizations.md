# TPU v6e optimization research for DeepSeek-V4.1-Flash decode

Researcher report, 2026-12-03. Read-only: nothing here was run on a TPU. Every claim is tagged:

- **[V]** verified from a source I read (file:line or doc given).
- **[I]** my inference or arithmetic from verified facts. Treat as a hypothesis until measured.

Paths: `REPO` = `scratch/port/vtt-main` (branch `cpk/dsv41-v6e`), `MOE` = `REPO/src/vllm_torchtpu/kernels/fused_moe/v2`,
`G3` = `/google/src/files/head/depot/google3` (HEAD; the deployed libtpu may be older), `V6E` = `scratch/v6e`.

## Summary

1. **The 256-row tile "core halt" is very likely an artifact of the experiment, not a v6e limit.** Only one of three
   128-row clamps was lifted, so the layer planned for 256-row tiles while the kernel was built for 128.
2. **The engine pays the slowest of 32 ranks on every MoE layer**, and per-layer cost is bimodal (analyst, board #6).
   That fits "one or two weight passes per expert". Larger tiles and per-layer expert balancing both attack it.
3. **The existing v6e matmul and widening microbenchmarks measured the call floor, not the hardware.** Their
   conclusions ("the dot alone is as slow as the decode", "fp8 storage would not help") are not supported.
4. **On v6e, `float8_e4m3fn` is not a native MXU format.** Mosaic runs it through the `e4m3b11 -> bf16` hardware
   format plus an extra vector op on every weight register and a multiply on every result register. The native v6e
   formats are bf16, int8, int4, e5m2 and e4m3b11.
5. **Widening is not the main cost.** From the single-host timings, all of the 4-bit widening is worth at most about
   0.2-0.25 ms per layer (about 10 ms of a 189 ms step). Tile count, batch size and host time are each larger.

## 1. Facts about v6e that matter here

| Fact | Source |
|---|---|
| v6e: generation 6, 2 MXUs, MXU column 256, **no matmul result accumulators** (tpu7x has 128), VMEM **128 MiB** per core (tpu7x 64 MiB), SMEM 1 MiB, HBM bandwidth 1.64 TB/s | [V] `G3/third_party/py/jax/_src/tpu_info.py:449-475` |
| Peak ops/s per v6e chip: bf16 0.92e15, fp8 0.92e15, **int8 1.84e15, int4 3.68e15**. tpu7x per chip: bf16 2.31e15, fp8 4.60e15, int8 not available, HBM 7.4 TB/s | [V] same file, v6e and 7x cases |
| v6e MXU data formats: f32, bf16, s8, u8, s4, u4, `F8E5M2ToBf16`, `F8E4M3B11ToBf16`. No `F8E4M3Fn`, no f4 | [V] `G3/platforms/xla/service/jellyfish/target/ghostlite/target_ghostlite.h:759-775` |
| Format table by generation (GLC = v6e): MXU has e5m2 and e4m3b11, not e4m3b7 (= `e4m3fn`); VPU is native f32/bf16 only | [V] `G3/platforms/xla/g3doc/tpu_numerics.md:320-333, 356-368` |
| On a target without native `e4m3fn`, Mosaic lowers an `e4m3fn` matmul operand as `F8E4M3B11ToBf16` with scale 16 and "uz adjustment": a `ConvertVectorF8NegativeZeroToZero` op on **every LHS vector and every RHS (weight) latch vector**, and a `VectorMulF32` by the scale on **every result vector** | [V] `G3/platforms/xla/xir/dialect/transforms/lower_to_llo.cc:489-498, 680-693, 1004-1010, 1388-1394, 1466-1469` |
| `e4m3b11fnuz` operands on v6e take the same hardware format with no scale and no fix-up | [V] `lower_to_llo.cc:499-509` and the b11 branch after `:693` |
| Mosaic converts integer matmul inputs to float only for generation >= 7. On v6e int8 x int8 -> i32 and int4 x int4 -> i32 stay integer; mixed int/int is not implemented | [V] `G3/platforms/xla/xir/dialect/transforms/canonicalize_mosaic.cc:878-980` |
| In a Mosaic matmul the RHS is latched into the MXU as "gains" and the LHS vectors are streamed | [V] `lower_to_llo.cc:985-1016` (latch loop), `:1388-1440` (LHS loop) |
| Internal deck: "TPU v6e: peak int8 1836 TOPs vs 918 TFLOPs bf16; no hardware support for FP8"; the work targeted "hardware supported INT8 and emulated FP8" for Qwen3-32B | [V] "Quantization for LLM Inference on Trillium (TPU v6e)", drive id `13pYD1ivcU1juI4wAFXoqJameUZVf6IfpsjfyChC0VHo`, slides 2 and 7 |
| TPU perf curriculum: v6e FP8 peak equals BF16 peak (918 TFLOPs); "the casting overhead may result in slower performance compared to BF16" | [V] `G3/platforms/deepsea/ffds/curriculum/g3doc/gf-glp.md` |
| A Pallas kernel's `vmem_limit_bytes` must be covered by `--xla_tpu_scoped_vmem_limit_kib`; the default is 65000 KiB and it can be raised to 128000 on v6e, at the cost of VMEM left for parameter prefetch | [V] `G3/third_party/py/jax/_src/pallas/mosaic/core.py:98-100`; go/wiz-py-mixed-inference (VMEM OOM section) |
| A 4x8 block has no wraparound links (only a full 16-wide dimension wraps) | [V] same deck, slide 9 |

What this repo already does differently on v6e [V]:

- Quantized linear kernel: all 319 v6e tuned entries are **int8 x int8**; the tpu7x entries are `e4m3fn` (`REPO/src/vllm_torchtpu/kernels/quantized_matmul/tuned_block_sizes.py:42-360`). VMEM budget 96 MiB on v6e vs 48 MiB on 7 (`:539`).
- FP8 KV cache uses **e5m2** automatically on v6e (`REPO/src/vllm_torchtpu/platforms/tpu_platform.py:773-778`).
- Ragged paged attention: int16 length math on generation >= 6, smaller prefill blocks on 5/6 (`kernels/ragged_paged_attention/v3/kernel.py:497-502, 1572-1594`).
- VMEM table: v6e 128 MiB, tpu7x 64 MiB (`REPO/src/vllm_torchtpu/env_override.py:95-105`).
- The fused MoE kernel declares `MIN_GENERATION = 7` (`MOE/host.py:1293`): its tuning constants (128-row tile, 256-column fp4 chunk, prefetch distance 2) were all chosen on tpu7x.

Other stacks [V]:

- MaxText reorders a 1-D ring on a v6e 2x4 host so ring neighbours are physical neighbours (`G3/third_party/py/maxtext/src/maxtext/utils/max_utils.py:668-689`), has online hot-expert replication (`expert_replicas_per_device`, `configs/types.py:1544-1553`), and experimental TensorCore MoE combine/permute kernels for v6e (`configs/base.yml:439-446`).
- tpu_inference W4A16: `gmm_v2` dequantizes a 4-bit weight tile in VMEM before the matmul when the quant group is narrower than the MXU column (256 on v6e) (`G3/third_party/py/tpu_inference/layers/jax/quantization/wna16.py:60-81`).
- I found no internal or public record of a 4-bit, expert-parallel, multi-host MoE on v6e. Public v6e MoE recipes are fp8/bf16 on one or two hosts (`REPO/docs/deployment/v6e_recipes.md`).

## 2. Reading of the existing v6e measurements

Shapes [V] (`V6E/time_moe_kernel.py:21`): hidden 5120, inter 2048, top-6, 43 layers, 12 experts per rank at EP32.

[I] One expert is 5120x4096 + 2048x5120 = 31.5 M weights = 15.7 MB packed. One rank passes 377 M weights (189 MB) per
layer. At 1.64 TB/s that is 0.115 ms per layer; at peak fp8 rate 128 rows x 12 experts is about 0.105 ms. The measured
1.1-2.2 ms per layer is 10-20x above both rooflines, so the layer is bound by neither HBM bandwidth nor MXU flops.

Single-host kernel timings [V] (`REPO/benchmarks/dsv41_tpu7x/results/v6e/single_host/moe_rungs.out`, `moe_stride2.out`):

| Weights | Experts/rank | 8 tok/rank | 48 | 192 | 384 |
|---|---|---|---|---|---|
| fp4, int16 widen, 1 rung | 12 | | 1.10 ms | 1.30 | 1.91 |
| fp8 (inter 2560) | 6 | 0.80 | 0.73 | 0.88 | 1.17 |
| fp8 (inter 2560) | 12 | 0.86 | 0.91 | 1.26 | 1.16 |

[I] Three things follow:

- **Large fixed cost per call.** Doubling fp8 experts from 6 to 12 (236 M more weights) adds only 0.07-0.18 ms at 8-48
  tokens. That puts roughly 0.55-0.7 ms per call outside the weight pass (routing plan, barrier over all ranks, token
  gather, pushes, combine, and the harness's own dispatch). Two data points, so confirm with a sweep over `g_local`.
- **Widening is bounded.** fp4 at 12 experts costs 1.10 ms; fp8 at 12 experts costs 0.91 ms with 25% more weights.
  Removing widening entirely is worth at most about 0.2-0.25 ms per layer, about 10 ms per step.
- **Tile count is the visible step.** fp4 goes 1.30 -> 1.91 ms from 192 to 384 tokens/rank, where a uniform expert
  goes from 96 to 192 rows (one tile to two).

The microbenchmarks are floor-dominated [V numbers, I cause]. `V6E/bench_mxu_dtype.py` reported 2.5-3.2 us per block
for N = 256, 1024 and 2048, for fp8, bf16, int8 and f32, and `bench_mxu_order` the same for 16 to 256 rows
(coordinator transcript steps 12150-12174). Work varied 8x and time did not. With 64 blocks per call that is a constant
0.16-0.2 ms per call, which is a dispatch floor. They need thousands of blocks per call before they say anything
about dtype, operand order or widening cost.

Engine versus harness [V] (analyst, board #6): per-layer MoE duration is identical on all ranks to 10 us (the kernel
is rank-synchronized), durations cluster in two groups, and the same layers are slowest in mh6 and mh7.

[I] At EP32 each rank's 12 experts send to 32 destinations: 384 (expert, destination) runs per layer, each padded up
to `ROWBLK = 2` rows (`MOE/host.py:84-91, 563`). At 32 seqs/rank a run averages 3 rows, so padding alone lifts the
mean expert from 96 to about 112 rows before any routing skew. The single-host harness (EP8, 12-row runs) sees almost
none of this. So the 2.16 vs 1.30 ms gap is most likely "some expert on some rank needs a second 128-row tile, and
all 32 ranks wait for it".

## 3. Why 256-row tiles halted

[V] The experiment (coordinator transcript step 12331) replaced one line, `MOE/layer.py:492`
(`capacity = min(int(capacity), 128)`), with an env-controlled cap, and ran with `VLLM_TPU_MOE_MAX_CAPACITY=256`.

[V] Two more clamps were left in place:

- `MOE/kernel.py:780`: `capacity = min(int(capacity), HIDDEN_LANE_BLOCK)` inside `_build_fused_ep_moe_kernel`.
- `MOE/kernel.py:2699`: the same clamp in the coalesce bound of `build_fused_ep_moe_kernel`.

[V] So the layer sized the ragged stride (`layer.py:493`), passed `capacity=256` to the builder (`:591`), built
routing tables with `tile_m=256` (`:807`) and padded the gather table for 256 (`:850`), while the kernel computed
`tile_m = 128`, `tile_shift = 7` and its mirror shapes from 128 (`kernel.py:1014-1020, 2513-2527`). The kernel is built
with bounds checks disabled (`kernel.py:2963`).

[I] Layer and kernel then disagree on every tile-unit offset (mirror sublane index, run start within a tile, arrival
mirror shape), which produces out-of-range DMAs and a core halt. That explains "halts on the first call" without any
hardware limit.

What a consistent attempt has to check [I unless tagged]:

- One shared maximum for all three clamps.
- The scale mirror is `[sublanes, tile_m]` and one tile's scales move as one row. The comment at `MOE/host.py:170-180`
  assumes that row is one 128-lane register (512 bytes). At 256 it is two registers. `oscl_vm` is
  `(parities, 1, capacity)` (`host.py:1451-1455`). This is the one place I would expect a real Mosaic refusal.
- `_tile_row_scales` (`kernel.py:711-732`) and `act_scale_window_rows` (`host.py:254-256`) are written for any tile
  height [V].
- VMEM: my sum of `vmem_scratch_arrays` + `vmem_tile_body_arrays` is about 79 KB per tile row (10 MB at 128, 20 MB at
  256, 40 MB at 512) plus 15.7 MB per weight slot and about 5 MB of widened blocks. With prefetch distance 2 (3 slots,
  `REPO/src/vllm_torchtpu/envs.py:255`) that is about 72 MB at 256 rows and 92 MB at 512, inside v6e's 128 MiB.
  `fit_weight_slots` will give the real figure. Above about 63 MiB the scoped VMEM flag may need raising (section 1).
- 128 is described in the experiment's own comment as "the tpu7x tile ceiling"; tpu7x has half the VMEM.

## 4. Ranked ideas

Gains are per step at 32 seqs/rank (189 ms, 16.0K tok/s) unless stated. "Guess" means I have no measurement.

| # | Idea | Expected gain | Confidence |
|---|---|---|---|
| 1 | Tiles of 256 (then 512) rows, all clamps lifted together | MoE 2.16 -> about 1.3-1.5 ms/layer: 28-37 ms, +15-20% | Medium: cause verified, gain inferred |
| 2 | Run 64 seqs/rank (MNBT 768 / 128 seqs) once 1 lands | +40-80% tok/s per chip at about 12-14 tok/s/user | Guess |
| 3 | Per-layer expert placement that balances rows across ranks | 5-15% with 128-row tiles, less after 1 | Guess |
| 4 | Host step: CPU DP all-reduce and lockstep waits | up to 35 ms upper bound; 10-15 ms plausible | Low-medium |
| 5 | Fixed per-layer kernel cost at EP32 (pushes, barrier) | unknown; about 0.5 ms/layer is at stake (20 ms) | Low |
| 6 | Cheaper widening: v6e-native target format | part of a 10 ms ceiling; 3-6 ms | Low-medium |
| 7 | Operand order / int8 path | unknown | Speculative |
| 8 | Different DP/TP/EP shape | none found that beats EP32 | Medium |

### 1. Larger tiles

- Evidence: section 3; the 192 -> 384 token step in the harness; bimodal per-layer times in the engine.
- Code: `MOE/layer.py:492`, `MOE/kernel.py:780, 2699`; mirror comments in `MOE/host.py:170-180`; possibly
  `VLLM_DSV41_MOE_V2_VMEM_MB` and the scoped VMEM flag.
- Cheap test (one 8-chip host): `V6E/time_moe_stride.py` at capacity 128/256/512 and 192/384/768 tokens/rank. Success
  is 384 tokens/rank at 256 rows costing about what 192 at 128 costs (1.3 ms). Then the fp4 kernel tests
  (`single_host/moe_fp4_tests.out` ran 9) at capacity 256 for exactness.
- Add a skewed case: the harness draws uniform gate logits (`time_moe_kernel.py:49`). Bias a few experts on one rank
  and check that all ranks slow to it, as the analyst suggested.

### 2. Larger batch

- Evidence: the v6e fit is 57 ms + 0.69 ms per token per rank; the fixed part does not grow with batch. tpu7x gained
  46% from MNBT 384 -> 768 with 128 seqs (`REPO/benchmarks/dsv41_tpu7x/BEST_DECODE_RECIPES.md:10-12, 51`). 64 seqs/rank
  on v6e already showed 82.8 ms per token per user, which would be about 24.7K tok/s if it held in steady state [I].
- [I] About half of the 0.69 ms slope is MoE tile growth (1.1 -> 2.16 ms/layer over 144 tokens is 0.32 ms per token),
  so this depends on idea 1.
- Limits: 8.2 GiB of KV per rank; `VLLM_DSV41_CSA_FUSED_MAX_TOKENS=768` was needed on tpu7x (same file, line 32).
- Test: needs the 32-chip engine; no single-host proxy for the whole step.

### 3. Balanced expert placement per layer

- Evidence: every rank pays the slowest rank each layer and the slow layers are the same across runs (board #6).
  MaxText has hot-expert replication for the same problem.
- Mechanism: permute experts within each layer at load time (expert weights, scales and router output columns
  together) so each rank's expected row count is even. No runtime cost. `_relabel_expert_ids_to_mesh_order`
  (`MOE/layer.py:247-274`) already permutes at rank-block granularity.
- Test: log per-layer expert histograms for a few hundred steps on any run, simulate max-over-ranks tile count offline
  for the current and a balanced assignment. No TPU needed for the decision.

### 4. Host step

- [V] Each step runs a CPU `torch.distributed` all-reduce over the DP group for token and chunk counts
  (`REPO/src/vllm_torchtpu/runner/tpu_runner.py:4607-4640`). On v6e that is 32 ranks over eight hosts; the analyst
  measured 4-6 ms at best, and the long cases are waits for a rank that has not issued its step. The long
  `engram_cpu_lookup_all` and `aten::to` times are blocked device syncs, not CPU work (board #6).
- [I] The 35 ms outside device time is therefore mostly lockstep and scheduling, not computation. Candidates: carry
  the counts on a device collective the step already runs, or fix the bucket per step so no sync is needed.
- Test: needs multi-host; the analyst's timeline gaps are the measure.

### 5. Fixed kernel cost at EP32

- [I] About 768 small remote DMAs per rank per layer at EP32 (384 row runs plus 384 scale-mirror rows) against about
  192 at EP8. The coalesced push was tried only on one host at EP8, where runs are 4x fewer and 4x longer
  (`single_host/moe_push.out`), so "no effect" does not transfer.
- Test: A/B `VLLM_DSV41_MOE_V2_COALESCED_PUSH=1` during any 32-chip run (env only). On one host, sweep `g_local` at
  fixed tokens to split fixed from per-expert cost.

### 6. Cheaper widening

Ceiling about 10 ms per step (section 2). In order of effort:

- **Build e4m3b11 bytes instead of e4m3fn, and quantize activations to `float8_e4m3b11fnuz`.** Same int16 op count:
  the magnitude byte becomes `80*k` for k < 2 and `80 + 4*k` otherwise (today 48 and 48 + 4k, `MOE/kernel.py:98-101`)
  [I]. It removes the negative-zero fix on every weight and activation register and the result multiply [V section 1].
  0x80 is NaN in this format, so the -0 code (nibble 8) must be cleared, once at load. Results are not bit-identical
  to the e4m3fn path (different row-scale grid, max 30 vs 448), same precision class [I]. Whether Mosaic accepts mixed
  e4m3fn x e4m3b11 operands is unknown; using b11 for both avoids the question.
- **Build bf16 directly** (`0x3F00*k` for k < 2, `0x3F00 + 0x40*k` otherwise, sign in bit 15) and feed bf16
  activations [I]. Drops the narrowing step and all fp8 handling; doubles the weight registers the MXU latches and
  the activation wire. Could go either way.
- **e5m2 weights**: every e2m1 value is exact in e5m2 and e5m2 is native on both chips [V table, I exactness], but
  activations would also have to be e5m2 (2 mantissa bits), which costs accuracy.
- Pre-widened copies of the hottest experts in spare HBM: 15.7 MB extra per expert-layer; only worthwhile if KV is
  not the limit.
- Test: fix `V6E/bench_fp4_widen.py` first (at least 4096 blocks per call, check time scales with blocks), then
  compare e4m3fn / e4m3b11 / bf16 targets on one chip.

### 7. Speculative

- Operand order: weights are the latched operand today. Streaming weights against a latched activation tile needs a
  transposed weight layout. Only worth trying after the fixed microbenchmark shows a difference.
- int8 x int8 is the v6e-native quantized path (2x bf16 peak) and what this repo's quantized linear kernel uses on
  v6e. For the MoE it changes activation quantization and still needs the 4-bit widening, and the MXU is not the
  bottleneck, so I would not start here.
- Native int4 MXU input (4x peak) cannot take e2m1 codes: the code-to-value map is not linear [I].

### 8. Shapes other than DP32/TP1/EP32

[I] From 20.6 GiB per rank and 8.1 GiB of expert weights per rank (12 x 43 x 15.7 MB), dense weights plus programs
are about 12.5 GiB per rank.

| Shape | Per-rank HBM | Verdict |
|---|---|---|
| Two engines, DP16/EP16 on 16 chips each (24 experts/rank) | 12.5 + 16.2 = 28.7 GiB, 2.5 GiB for KV | Does not fit usefully |
| DP16/TP2/EP32 (dense split over 2 chips) | about 6.3 + 8.1 = 14.4 GiB, about 16 GiB for KV | Fits; adds a collective per dense layer. Only helps if KV limits batch |
| 8-bit experts on 64 chips | measured: at most 2x on the MoE layer for 2x chips (status doc) | Worse per chip |
| EP32 with mesh order matched to the 4x8 grid | unchanged | Small, unmeasured; MaxText precedent on 2x4 |

EP32 is forced by HBM, so the levers are inside it: tile size, batch, placement.

## 5. Suggested order

1. Single-host: tiles 256/512 with all clamps lifted, uniform and skewed routing, plus exactness tests.
2. Single-host: `g_local` sweep to split fixed from per-expert cost; repaired widening microbenchmark.
3. Offline: placement simulation from logged expert histograms.
4. One 32-chip session: 256-row tiles at 32 and 64 seqs/rank, coalesced-push A/B, expert histogram logging.

## 6. Addendum: the fp8 linear matmuls outside the MoE kernel

Raised by the analyst (board #9): the fp8 x fp8 dots at `linear_common.py:209` plus `quantized_matmul` cost 29.6 ms
per step on v6e against 1.25 ms on tpu7x; one `[64,5120] x [5120,4608]` dot takes 249 us against 15 us, and most of
it does not depend on rows.

- [V] That call is a plain XLA `lax.dot_general` on `e4m3fn` operands, not a Pallas kernel
  (`REPO/src/vllm_torchtpu/layers/adapter/linear_common.py:199-212`).
- [V] v6e has no `e4m3fn` matmul format and no `e4m3fn` vector unpack. XLA's `e4m3fn -> f32` on such a target unpacks
  the bytes as e4m3b11 into f32 and then repairs them with an abs, a compare, an is-NaN, a multiply and two selects
  per f32 register (`G3/platforms/xla/service/jellyfish/llo/llo_region_builder.cc:16164-16172, 16251-16285`). One fp8
  register becomes four f32 registers, so that is roughly 25-30 vector ops per fp8 weight register.
- [I] So the likely cause is that XLA converts the whole 23.6 M-element weight on every call, which is a fixed cost
  per call that does not scale with rows, as observed. I did not trace the exact HLO pass that inserts the convert.
- [V] By contrast Mosaic (Pallas) handles `e4m3fn` on v6e with the hardware `e4m3b11 -> bf16` matmul format and one
  fix-up op per register (section 1). This is why the MoE kernel reaches a much higher per-weight rate with the same
  dtype on the same chip.

Options, cheapest first [I]:

1. **Route these linears through a Pallas kernel on v6e**, keeping `e4m3fn`. No numerics change. The repo already has
   `pallas::quantized_matmul_kernel` (`linear_common.py:150-197`); a 23.6 MB weight fits v6e VMEM in one block.
2. **Re-encode the weights once at load as `float8_e4m3b11fnuz`**: the same bytes read as b11 are exactly value / 16,
   so clear the -0 byte (0x80) and fold x16 into the per-channel scale `w_s`. Lossless. Quantize the activation side
   to b11 too. Whether XLA then uses the native format for a b11 x b11 dot needs the microbenchmark.
3. int8 x int8 through the v6e-tuned quantized matmul tables (section 1): native and 2x peak, but a different
   quantization of an fp8 checkpoint, so it needs a quality check.

Precedent [V]: the platform already switches the fp8 KV cache to e5m2 on v6e for the same reason
(`REPO/src/vllm_torchtpu/platforms/tpu_platform.py:773-778`).

One-chip microbenchmark to hand to the tile experimenter: `x_q [64,5120]` and `[192,5120]` against `w_q [5120,4608]`,
f32 result, at least 200 calls inside one jitted loop so the call floor is not what is timed. Variants: XLA
`e4m3fn x e4m3fn` (today); XLA `e4m3b11fnuz x e4m3b11fnuz`; XLA `bf16 x bf16` (ceiling); XLA `e5m2 x e5m2`; a
single-block Pallas `jnp.dot` with `e4m3fn`; the same with `e4m3b11fnuz`.

If this holds, it is worth up to about 25 ms per step (13%), which would rank it next to idea 1 in section 4.

**Update 08:20, after the first measurements (board #15, #17, #20).**

- The cause proposed above is **not supported**. On one v6e chip the XLA `e4m3fn` dot alone takes about 30 us
  (b11 20-22, int8 about 20, bf16 40, single-block Pallas `e4m3fn` 18), not 249 us. The engine figure looks like the
  dot plus one full pass over the weight, and the trace shows each weight copied HBM -> VMEM in 4 MiB slices first.
  That is XLA Memory Space Assignment (MSA) sliced prefetch [I]. The conversion code I cited is real but is not what
  costs the time.
- Relevant XLA flags, set through `LIBTPU_INIT_ARGS` [V names and defaults at HEAD in
  `G3/platforms/xla/service/jellyfish/tpu_compilation_environment.cc:3306, 3361-3369, 3674-3678`; not verified against
  the deployed libtpu]: `xla_tpu_sliced_prefetch_max_slices` (0 disables slicing), `xla_tpu_sliced_prefetch_min_bytes`,
  `xla_tpu_sliced_prefetch_preferred_slice_size`, and `xla_tpu_msa_inefficient_use_to_copy_ratio` (default 0.5; MSA
  drops a VMEM placement when use bytes < ratio x copy bytes,
  `G3/platforms/xla/service/jellyfish/memory_space_assignment/algorithm.cc:5715-5752`).
- [I] The MoE kernel claims 0.98 x 128 MiB of VMEM as scoped memory on v6e (`MOE/host.py:1275-1284`,
  `MOE/kernel.py:2575`), so nothing MSA places in VMEM can survive a MoE call; each linear's weight would be fetched
  again every layer. Lowering `VLLM_DSV41_MOE_V2_VMEM_MB` is a cheap A/B.
- Option 1 above (a Pallas kernel for these linears) still stands as the exact fix, for a different reason: it does
  its own DMA and bypasses MSA. Options 2 and 3 are worth at most about 10 us per call.
- Tiles (section 3): confirmed not a hardware limit. 256 and 512 rows run bit-exact against 128. The first consistent
  attempt failed in Mosaic exactly at the scale-mirror row flagged above (a one-row slice of a `[rows, 256]` mirror is
  not tile-aligned) and was fixed with the 3-D mirror layout.

**Update 09:25: what the experiments settled (board #23, #42-#47). This supersedes the gain estimates in section 4.**

- **fp8 linears: root cause found by `linears` (#47).** It is XLA's `allow_excess_precision`. torch_tpu defaults it to
  False; plain jax runs with XLA's default True. Measured both ways on one chip: jax 31 us -> 275 us with
  `--xla_allow_excess_precision=false`; torch 274 us -> 30.6 us with `torch.tpu.allow_excess_precision = True` set
  before the first compile. With excess precision disallowed, XLA on v6e does the full `e4m3fn` conversion pass over
  the weight on every call (the mechanism at the top of this section), so the 08:20 note withdrawing it was wrong
  about the mechanism and right that the prefetch copy is not the cause.
  Fixes measured: the switch itself (changes rounding behaviour everywhere, so needs an output check); a
  single-block Pallas `e4m3fn` dot, 18.8 us, unaffected by the switch; XLA dot on `e4m3b11fnuz` weights, 18.5 us and
  bit-equal in jax. Exactness on real data was still being checked at the time of writing.
  torch_tpu's own benchmark harness turns the switch on (`G3/third_party/py/torch_tpu/google/examples/benchmarks/e2e/performance_utils.py:319`) [V].
- **Tiles: my 15-20% estimate at 32 seqs/rank was wrong.** With the call floor removed, 128-row tiles are already the
  best height at 96 rows per expert (0.80 ms; 256 is 0.96). 256 rows wins only from about 192 rows per expert
  (384-token steps: 1.47 -> 1.03 ms), so it matters for 64 seqs/rank, not for today's operating point (#42, #44).
- **The engine-versus-harness MoE gap (2.16 vs 0.80-1.00 ms per layer) is not explained by tile count or skew.** Even
  the least skewed layers run at about twice the single-host time (#45). What remains is EP32 across eight hosts:
  32 destinations per expert and about 4x the remote transfers (idea 5 in section 4), which the coalesced-push
  launch tests. That explanation is still inference.
- The old single-host figures (1.10 / 1.30 / 1.91 ms) contained about 0.5 ms of per-call floor (#23), so the "fixed
  cost per call" I inferred in section 2 was mostly the harness, not the kernel.

Revised order of the ideas in section 4: fp8 linears fix (up to about 25 ms per step, cause measured) first; then
the EP32 transfer cost (coalesced push A/B); then larger batch with 256-row tiles; placement, host step and widening
as before.

## 7. Why the MoE kernel is 2.4 ms per layer in the 32-rank engine and 0.8-1.0 ms on one host

Written 12:20 for board #75, using the analyst's pass 4 (#76). Tags as before.

### What the kernel does per unit of work [V]

- One **tile pass** = one expert's weights widened and contracted against up to `tile_m` rows, then shipped. A
  multi-tile visit repeats the whole pass per tile; the weight slab is re-read every tile (`MOE/kernel.py:925-928`,
  tile loop `:1872-2166`).
- Per tile the kernel walks all `ep` destinations in unrolled code and starts up to two remote DMAs per destination
  (rows and one scale-mirror sublane) (`ship_tile`, `:1775-1870`; two-hop form `push_expert`, `:2216-2277`).
- Two all-pairs barriers per call, each two rounds of `ep` remote semaphore signals (`:683-705`, `:1291`, `:2406`).
- Every rank waits for every other rank's rows before the closing barrier (`drain_transport`, `:2367-2405`), so the
  call lasts as long as the slowest rank.
- The coalesced push still sends one remote scale-mirror DMA per (expert, destination) (`push_scales_only`,
  `:2279-2304`, called for every visit at `:2343-2347`) and adds a local commit per (tile, destination)
  (`commit_tile`, `:1730-1773`). So that A/B roughly halved remote DMAs and moved them to the end of the call; it did
  not remove the per-destination work.

### Ranked causes

| # | Cause | Estimate at 32 seqs/rank | Evidence |
|---|---|---|---|
| 1 | Tile passes at the slowest rank, driven by routing concentration | about 1.4-1.6 ms of the 2.4 | Measured by the analyst: time is quantized in 58 us steps, 24-64 per layer, mean 41 |
| 2 | Fixed EP32 cost per call (barriers, about 770 small remote DMAs, hop latency on a 4x8 mesh without wraparound) | at most 0.7 ms; likely much less | Bound only: fastest layer 1.44 ms minus 12 passes |
| 3 | ICI bytes across the middle of the long dimension | 0.1-0.5 ms, doubling at 64 seqs/rank | Arithmetic only |
| 4 | `ROWBLK` padding at EP32 (96 -> about 112 rows per expert) | under 0.1 ms uniform | Arithmetic only |
| 5 | Other ops competing for DMA or VMEM during the call | about 0 | Analyst #22: prefetch slices never overlap the kernel |

**Cause 1.** [V, #76] The 58 us unit equals one expert's pass on one host (0.72-0.80 ms for 12 experts). Each layer's
time is constant across steps and follows the tokens, not the layer id or total rows. [I] So a layer costs
58 us x (sum over the slowest rank's experts of ceil(rows / 128)). A mean of 41 passes on a rank with 12 experts
means its hot experts hold several hundred rows each. The benchmark sends 1,024 near-identical prompts (#76), so the
same tokens pick the same experts on every stream; that concentration is a property of the load, and uniform routing
in the harness (12 passes) cannot show it. Nothing else in the kernel is of that size: DMAs and barriers are
microseconds.

**Cause 2.** [I] A fixed cost `c` would show as time = c + 58 us x passes. The fastest layer (1.44 ms) and the
12-pass minimum give c <= 0.74 ms; if that layer has more than 12 passes, c is smaller. The coalesced-push result
(+6 ms) fits a small `c`.

**Cause 3.** [I] At 32 seqs/rank a rank sends about 5.7 MB per layer to other ranks. All-to-all traffic over the cut
between columns 4 and 5 of the 4x8 block is about 47 MB per layer per direction over 4 links. The two sources
disagree on link speed: 90 GB/s per link (`gf-glp.md`) gives 0.13 ms, 800 Gb/s for 4 links (the Trillium deck,
slide 7) gives about 0.47 ms. Wraparound links, which this sub-block does not have, would halve it.

### What follows for the kernel [I]

- Larger tiles should gain much more under concentrated routing than the uniform harness showed. Using the
  single-host per-pass costs (58 us at 128 rows, about 77 at 256, about 92 at 512; #23, #42): a rank with 8 cold
  experts and 4 hot ones of about 1,000 rows goes from 40 passes (2.3 ms) to 24 (1.85 ms) at 256 and 16 (1.5 ms) at
  512. Illustration, not a prediction for a specific layer.
- A two-height build (128 and 512) fits this load: cold experts take the short pass, hot ones the tall one. On
  uniform routing two rungs measured worse (#23), so judge it on concentrated routing.
- The extra cost of a second tile is the full pass (widen, latch and stream), not only the widening, so "widen once,
  reuse for all tiles" would recover at most about a third of a repeated pass; a taller tile recovers all of it.
- Per-layer static placement cannot fix this: the hot experts follow the tokens (192- and 384-token captures
  correlate 0.27 layer by layer).

### Experiments, cheapest first

1. **No relaunch: varied prompts on the live engine** (analyst's (a), already ordered in #77). If cause 1 holds, MoE
   time falls towards 12-20 passes per layer (0.7-1.2 ms) and the step by tens of ms. What remains above
   58 us x passes is cause 2 plus 3.
2. **No relaunch: active-rank A/B.** Padding rows are masked out of routing
   (`REPO/src/vllm_torchtpu/layers/adapter/fused_moe_ep.py:964-970`), so load pinned to 16 of the 32 ranks at
   64 seqs/rank keeps total rows and passes equal to 32 seqs/rank on all ranks while halving destinations per
   expert. A change in MoE time measures cause 2; choosing the 16 ranks on one side of the block versus alternating
   measures cause 3. Needs the client to pin DP ranks.
3. **One host: concentrated routing in the harness.** Bias the gate logits so 2-4 experts on one rank get 500-1,000
   rows; check time = 58 us x passes at the slowest rank, then repeat at 256 and 512 rows and with two rungs.
4. **One host: cost per remote DMA and per byte.** Same rows per expert, three routings: all rows to the token's own
   rank, all to one far rank, spread over all 8. The differences give microseconds per remote DMA and per MB, which
   can be scaled to 31 destinations.
5. **Only if 1-4 leave a gap: kernel-only run on the 32 chips** (the torch harness from #32 with 32 processes, no
   checkpoint), uniform and concentrated routing, about 20 minutes of chips.

**Update 13:40, after launches 2 and 3 (board #81-#86).**

- **Routing concentration confirmed.** Varied prompts (per-stream shuffled context and distinct questions) cut
  launch 2's step from 188.5 to 161.6 ms (-26.9 ms, 19,297 tok/s) and the MoE kernel by 23.5 ms (#81, #82).
- **256-row tiles confirmed at 32 seqs/rank too** (launch 3, #84-#86): same-text sweep went 185.4 -> 160.3 ms
  (16,307 -> 18,818 tok/s, MoE 100.2 -> 74.4 ms); varied-text went to 142.7 ms (23,009 tok/s, 719/chip, MoE
  62.6 ms = 1.49 ms/layer, range 1.28-1.70). The prediction from section 7 held: under real concentrated routing,
  256-row tiles gained ~25.8 ms (same text) and ~14 ms (varied text) where the uniform harness showed a small loss.
- The remaining MoE gap to one host at 256 rows (1.49 vs 0.96-1.08 ms/layer, 16-21 ms/step) sits within section 7's
  bounds for EP32 fixed overhead plus ICI cut plus residual routing skew.

## Not covered

- I did not read the go/glc-tc-isa ISA document itself; format support is from the compiler target and the numerics doc.
- Prefill on v6e and the 25 s idle-request latency were out of scope.
- No public source added anything beyond the Trillium peak figures already in the internal table.
