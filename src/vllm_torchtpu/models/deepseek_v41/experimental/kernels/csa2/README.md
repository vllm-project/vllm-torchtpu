# CSA2 kernel

`csa2.py:csa2` is the single attention entry point for decode and both prefill
stages. Callers supply request starts `[B+1]`, per-token positions `[T]`, packed
main KV, FP32 scales, SWA word-row pages and visibility metadata directly.
There are no decode adapters, query-compaction passes or output-reordering passes.

Encoder/decoder identify the first and last 20 layers of the 40-layer DSV41
configuration; they do not identify causal/noncausal visibility modes.
Optional `swa_bounds` independently controls explicit visibility.

Both 32- and 64-token SWA pages, ragged requests, repeated request boundaries,
output padding and split SWA banks are supported. The page size comes from the
native owner shape. Six-query decode uses `bq=6`; longer queries use `bq=8` or
`bq=16`, subject to the accumulator capacity for the number of heads.

The kernel builds query tiles in SMEM. Four Q/KV/SWA buffers overlap DMA and
compute; two output buffers carry PV across tiles. Valid output rows are written
directly to their original token positions, with padding zeroed in the kernel.
Each 64-row packed-KV read is unpacked in two 32-row FP8 slices shared by QK/PV;
the MXU takes FP8 RHS directly, so main KV is never widened to BF16 in VMEM.
FP32 scale and inverse-RoPE tables remain resident when they fit within a quarter
of core VMEM; larger tables are streamed through bounded buffers. Query, packed
KV and SWA owners are constrained to HBM so the compiler does not copy a complete
owner into another memory space before entering the kernel.

`cache.py` provides cache publication and SparseCore gathers. `paged_swa.py`
provides shared SWA word-pool publication. `pipeline.py` overlaps those gathers
with calls to the same `csa2` kernel and retains gathered KV for reuse within a
model stage. `reference.py` contains independent attention math for correctness
checks. Benchmark-only mathematical ablations are not part of the production
kernel.

## Main KV Quantization Layout & Measured Error

| Stack | Record size | Payload layout | Scales |
| --- | --- | --- | --- |
| Legacy `cache/kernel.py` (`pack_fp8_kv_rows`) | 640 B | 448 NoPE dims in FP8 E4M3FN (`int32[T,128]`) + 64 RoPE dims in BF16 (`int32[T,32]`) | 64 UE8M0 groups (7 dims/group) |
| `csa2/cache.py` (`encode_csa2_kv`) | 516 B | All 512 post-RoPE dims in FP8 E4M3FN (`int32[T,128]`, byte `g` of lane `l` = feature `g*128+l`) | 1 FP32 per-record scale (`max(absmax, 1e-4) / 448`) |

Quantizing all 512 dims with one FP32 scale preserves higher precision than the
native FP4 KV design of DeepSeek-V4.1-Flash, cuts KV HBM footprint by 19.4%,
eliminates the separate RoPE pool, and allows direct FP8 RHS MXU matmuls
without widening KV to BF16 in VMEM.

- **Kernel-level error** (`test_encode_csa2_kv_round_trip_and_attention_error`):
  KV round-trip (`N=1024, sigma=0.5`) mean abs error `0.0089`, max abs error
  `0.0859`, mean relative L2 error `2.62%` (max `3.04%`); attention output vs
  unquantized BF16 main KV (`T=16, H=64, K=512, sigma=0.2`) mean abs error
  `0.00019`, max abs error `0.00095`, relative L2 error `2.61%`.
- **End-to-end serving accuracy** (`deepseek-ai/DeepSeek-V4.1-Flash` on TPU v7x):
  BabyVision (388 items, 1M context, `max_tokens=262,144`) `91.49% (355/388)`
  vs `89.6%` official model card baseline; DeepSWE-Bench v1.1 (113 items,
  air-gapped, 512K context) `69.91%–71.68% (79–81/113)` vs `72.57% (82/113)` on
  4x NVIDIA GB200 (`fp8_ds_mla`, same harness).

## Coexistence & Legacy Stack Removal

Tracked in RFC #4825. This directory lives under
`models/deepseek_v41/experimental/kernels/csa2/` and coexists temporarily with
the legacy `kernels/experimental/deepseek_v41/{sparse_mla,cache}` stack while
the v2 kernel and adapter stack lands (#4467 CSA2 kernels, #4468 packed FP8
indexer kernels, #4469/#4470 TorchTPU adapters). Once the model integration
switch-over PR (#1459) replaces the `attention_op.py` and `cache_op.py` callers
and TPU v7x verification confirms performance targets, green CPU/TPU CI, and
end-to-end accuracy (BabyVision / DeepSWE-Bench), the legacy `sparse_mla/` and
`cache/` directories will be removed in a dedicated follow-up cleanup PR.
