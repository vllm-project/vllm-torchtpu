# Fused MoE fp4 on v6e: e4m3b11fnuz instead of e4m3fn (`VLLM_TPU_MOE_FP4_B11=1`)

v6e's MXU has no e4m3fn format. Mosaic lowers an e4m3fn operand as
`F8E4M3B11ToBf16` plus a negative-zero fix on every lhs/rhs vector and a scale
multiply on every result vector. `float8_e4m3b11fnuz` is the native format,
with no fix-ups. With the flag on, the four-bit form:

- widens e2m1 weights straight to b11 bytes. The magnitude is `80*k` for k<2 and
  `80+4k` above that. The sign is folded in before the select, so e2m1 -0
  (nibble 0x8) maps to 0x00 and never to the b11 NaN 0x80. This is the same
  eight int16 ops as the e4m3fn build.
- row-quantizes token rows and the FFN intermediate to b11 against max 30.
- keeps the wire (result rows) as e4m3fn.
- carries b11 rows across the all_gather and the torch route/compute boundary
  as uint8, all the way into the kernel. The kernel views its token HBM ref as
  b11 (`lhs_hbm.bitcast`). An e4m3fn container is not safe: b11's ±30
  (0x7F/0xFF) are e4m3fn NaNs, and XLA canonicalized them. That bug showed up
  as rel_l2 0.14-0.77 before the fix. An XLA `bitcast-convert` back to b11
  before the kernel is not elided either: it ran as a full HBM copy of the
  gathered rows, 0.23 ms/layer on 32 chips (mh9_v3, board #154). Fixed in the
  follow-up commit; `fix1.out` shows the HLO, old tree vs new.

The default (0) is byte-for-byte the old program. tpu7x is untouched.

## Setup

One v6e host with 4 chips (v6e-256 node, `TPU_HOST_BOUNDS=1,1,1`), EP=4,
**12 experts/rank** (the same per-rank work as EP32), hidden 5120, inter 2560
(engine pad), top-6, qb 512, act `silu_and_mul_with_clamp`, sharded plan,
`MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE=1`, `VLLM_TPU_MOE_MAX_CAPACITY=512`.
ms/layer = (t[23 layers] - t[3 layers]) / 20 of a jitted fori_loop (min of 7).
fn was run before and after the b11 runs. The table shows the later run;
the two agree within 0.008 ms in every row (both are in the logs). Skew = 4
hot experts at 3x the mean load. Script: `time_moe_b11.py`. Log: `full3.out`.

## Follow-up: no HBM bitcast copy (`fix1.out`, `probe_hlo.py`)

Optimized HLO on EP4, compute stage (the engine's split path):

- 72bfec4336 has a top-level `bitcast-convert u8→f8e4m3b11fnuz[768,40,128]`
  on the gathered rows, and the kernel took a b11 operand.
- The new tree has 0 bitcast-converts on u8/b11 arrays, and the kernel takes
  `u8[768,40,128]`.
- In the fused stage the same post-all_gather copy is gone. Only this rank's
  route-side quantize (`[192,5120]`, unchanged) remains.

Numerics are byte-identical to 72bfec4336. Speed at cap 512 improves further,
because the EP4 fused-path copy is gone too:

| tok/rank | routing | e4m3fn | b11 (old) | b11 (new) | Δ new vs fn |
|---|---|---|---|---|---|
| 192 | uniform | 1.250 | 1.065 | 1.042 | **−0.208** |
| 192 | skew | 1.253 | 1.067 | 1.050 | **−0.203** |
| 768 | uniform | 1.411 | 1.259 | 1.197 | **−0.214** |
| 768 | skew | 1.761 | 1.551 | 1.495 | **−0.266** |

## Speed (ms/layer, 72bfec4336)

| cap | tok/rank | routing | e4m3fn | b11 | Δ |
|---|---|---|---|---|---|
| 512 | 192 | uniform | 1.244 | 1.065 | **−0.180** |
| 512 | 192 | skew | 1.249 | 1.067 | **−0.182** |
| 512 | 384 | uniform | 1.281 | 1.112 | **−0.169** |
| 512 | 384 | skew | 1.457 | 1.257 | **−0.200** |
| 512 | 768 | uniform | 1.411 | 1.259 | **−0.152** |
| 512 | 768 | skew | 1.760 | 1.551 | **−0.208** |
| 256 | 192 | uniform | 0.916 | 0.821 | −0.096 |
| 256 | 192 | skew | 1.043 | 0.928 | −0.115 |
| 256 | 384 | uniform | 0.952 | 0.852 | −0.100 |
| 256 | 384 | skew | 1.205 | 1.068 | −0.137 |
| 256 | 768 | uniform | 1.833 | 1.653 | −0.180 |
| 256 | 768 | skew | 2.211 | 1.970 | −0.241 |

At cap=512 the saving is 12-15%, 0.15-0.21 ms per MoE layer. The same table
from a variant that relied on weights cleared of -0 at load gave identical
numbers (b11m2 column in `full3.out`), so the in-kernel fold costs nothing.

Rejected variants, measured in `full1.out` and `full2.out`: clearing -0 with
two extra int16 ops after unpacking, or with four u32 ops on the packed words
before unpacking, cost about 0.15 ms/layer each. The widening is VALU-bound,
so any extra op eats the whole gain.

## Numerics (192 tok/rank, cap 512, vs a dense f32 reference on the decoded fp4 weights, act silu)

| input | format | rel_l2 | worst-token rel_l2 | cos | min token cos | max abs err |
|---|---|---|---|---|---|---|
| N(0, 0.1) | e4m3fn | 0.05328 | 0.0569 | 0.998580 | 0.99839 | 1.95e-3 |
| N(0, 0.1) | b11 | 0.05324 | 0.0559 | 0.998582 | 0.99844 | 1.70e-3 |
| + 32 outlier channels x30 | e4m3fn | 0.05199 | 0.0626 | 0.998650 | 0.99804 | 1.52e-2 |
| + 32 outlier channels x30 | b11 | 0.05132 | 0.0654 | 0.998683 | 0.99821 | 1.81e-2 |

b11 vs fn: rel_l2 0.074-0.076. That is two independent fp8 roundings, each about
0.053 from the reference. b11 on the raw weights (5.4% -0 nibbles) is
bit-exact with b11 on the same weights with the -0 nibbles cleared.

Component probes on v6e (`probe_b11.py`, `probe_max.py`, `probe_ffn.py`):

- XLA and Mosaic bf16→b11 converts are byte-exact against ml_dtypes, including
  the region near max (>=31 → NaN, the same rule as e4m3fn above 464).
- The Mosaic b11×b11 dot is exact against the decoded f64 product, and keeps
  subnormals.
- The b11 widening equals the e4m3fn widening value for value, with no NaNs.
- The FFN body in Mosaic matches the XLA run of the same body (fn 0.0460, b11 0.0458 rel_l2).

## Tests

`test_fp4_b11_activations_track_the_dense_reference` (new) passes on EP=4 via
`run_test4.py`, which runs the module's 8-device test body with `EP=4`. It covers
the dense-reference bands, that b11 is not fn, the -0 control, and route→compute
split stages carrying uint8, checked bit-exact against fused.
`test_fp4_block512_tracks_dense_reference_and_routing_plan` still passes with
the flag off.

## Files

- `time_moe_b11.py`: speed and numerics harness. In the earlier logs the mode
  names were `b11m1` and `b11m2`, from before the flag was simplified to 0/1.
- `smoke2.out`: the e4m3fn-container bug, with b11 at rel_l2 0.14 and 0.77
  (outliers).
- `num1.out`: the same run after the uint8 container fix.
- `full1.out`: b11m1 = in-kernel int16 −0 mask (rejected); b11m2 = weights
  cleared of −0.
- `full2.out`: b11m1 = u32 packed-word −0 mask (rejected; partial run).
- `full3.out`: b11m1 = the final folded widening on raw weights; b11m2 =
  cleared weights. This is the table above.
- `final.out`: the committed code (modes fn / b11 / b11c), the probes and the
  device tests.
- `test5.out`: the device tests including the split-stage check.
- `probe2.out` / `probe3.out` / `probe4.out`: the component probes (`probe_b11.py`,
  `probe_max.py`, `probe_ffn.py`).
- `fix1.out`: HLO old vs new, device tests and bench for the no-copy follow-up.
- `podenv.sh`: env used to run one 4-chip host of a v6e-256 slice standalone.
