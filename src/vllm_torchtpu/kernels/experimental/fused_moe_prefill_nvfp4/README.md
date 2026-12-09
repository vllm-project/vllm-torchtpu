# FP4-block512 Fused MoE Prefill Kernel (W4A8)

The routed experts are requantized once at load to FP4 with one `f32` scale per
512 elements (`MOE_REQUANTIZE_WEIGHT_DTYPE=fp4`, `MOE_REQUANTIZE_BLOCK_SIZE=512`).
The kernel (`fused_moe_prefill_nvfp4`) computes in that FP4-block512 format.

FP4-block512 counterpart of `fused_moe_prefill_kernel_v2` (Stage A) for prefill and
mixed-step MoE blocks whose routed weights are K-major `float4_e2m1fn` with
block `float32` scales and whose shared expert weights are per-channel
`float8_e4m3fn`.

Designed for **`EP x TP` (`expert_start`)** and **`TP8` (`expert_start=None`)**
on TPU v7x (`64 MiB` VMEM), sharing the exact weight buffers of
`moe_tp_decode_nvfp4` with zero weight duplication.

## API

```python
from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
    can_use_fused_moe_prefill_nvfp4,
    fused_moe_prefill_nvfp4,
    fused_moe_prefill_nvfp4_stage_a,
    fused_moe_prefill_nvfp4_unsupported_reason,
)

out = fused_moe_prefill_nvfp4(
    x,                        # [T, H] bf16, replicated across ranks
    w1, w2,                   # [E_local, H, 2*I] / [E_local, I, H] float4_e2m1fn
    w1_scale, w2_scale,       # [E_local, B13, 1, 2*I] / [E_local, B2, 1, H] f32
    shared_w1, shared_w1_scale,  # [H, 2*I_s] float8_e4m3fn / [2*I_s] f32
    shared_w2, shared_w2_scale,  # [I_s, H] float8_e4m3fn / [H] f32
    None,                     # shared_gate_weight (must be None)
    topk_weights, topk_ids,   # [T, K] bf16/f32, int32 (global expert IDs)
    axis_name="d",            # 8-rank mesh axis for combine + RS/AG
    expert_start=e0,          # int32 scalar (ep_rank * E_local) or None for TP
    routed_scale=2.5,         # scales routed experts only (never shared)
    act_mode="w4a8",          # only "w4a8" (per-row FP8 activations) is supported
)  # -> [T, H] bf16, all-reduced, identical on every rank
```

Pre-quantized activations can be passed as `x_q` (`[T, H // 128, 128]` FP8) and
`x_scale` (`[T]` f32); `scatter=True` drops the trailing all-gather
(`TPU_PREFILL_SEQ_PARALLEL`), and `core_major` / `rank` / `rs_table` / `cs_table`
select the rotated reduce-scatter and combine-scatter paths.

## Activation Mode

`act_mode="w4a8"`: quantizes token rows once in XLA via per-row `FP8`
(`_quantize_rows`), gathers `FP8` rows, widens `float4_e2m1fn -> float8_e4m3fn`
in VMEM, and runs `FP8 x FP8 -> F32` MXU dots with per-row `FP8` SwiGLU
requantization. The shared-expert visit reuses the same pre-quantized rows.

## Design Highlights

- **Whole-expert Stage-A ring (`nb = 4`)**: Routed block scales stay 4D
  (`[E_local, B, 1, cols]`) across the `pallas_call` HBM operands and VMEM ring
  slots so the size-1 sublane-guard dimension (`T(1, 128)`) is preserved
  without an XLA boundary reshape+copy. Shapes whose VMEM plan exceeds the
  admission budget are refused by `can_use_fused_moe_prefill_nvfp4`.
- **`w2_n_chunk = 2048` N-chunked down projection**: prevents a full
  `[256, H] float32` accumulator from materializing in VMEM and writes
  `256`-column BF16 pairs directly into `out_vmem` via `pltpu.pack_elementwise`.
- **Rung selection**: `4` rungs (`[32, 64, 96, 128]` at `tile_rows = 128`, and
  `[64, 128, 192, 256]` at `tile_rows = 256` for `T >= 4096`).
- **Single cross-rank reduction**: under `EP x TP`, `expert_start` filters
  non-local routes, every rank computes its slice of the TP-sharded
  `shared_experts`, and one chunked `reduce-scatter + all-gather` reduces the
  disjoint expert groups, TP `I` partials, and shared-expert partials together
  (counting the shared expert once, with `routed_scale` applied only to routed
  experts).
- **Adapter integration (`FUSED_MOE_PREFILL_NVFP4_KERNEL`, default off)**: When
  enabled alongside `USE_MOE_TP_DECODE_NVFP4_KERNEL=1` and
  `FUSED_MOE_PREFILL_NVFP4_ACT_MODE=w4a8`, `layers/adapter/moe_tp_decode_nvfp4.py`
  dispatches buckets above the `n >= 512` cutoff to
  `fused_moe_prefill_nvfp4_stage_a` inside the same `jax_op`, and logs once per
  layer shape if prefill admission is refused.

## Per-layer latency

8-rank TPU7x per-layer benchmark, GLM-5.2 shapes (`H = 6144`, `E = 256`,
`topk = 8`), full MoE layer (routing + Stage-A + combine), ms per step across
75 layers:

| Tokens | EP2xTP4 kernel W4A8 (uniform / skewed) | EP2xTP4 gmm_v2 W4A8 | TP8 kernel W4A8 |
| --: | :-- | :-- | :-- |
| 512 | 32.2 / 32.5 | 48.8 / 49.5 | 38.8 |
| 1024 | 41.5 / 41.7 | 60.5 / 61.6 | 48.3 |
| 2048 | 60.1 / 61.9 | 80.3 / 81.3 | 69.7 |
| 4096 | 93.5 / 97.8 | 130.2 / 135.1 | 111.1 |
