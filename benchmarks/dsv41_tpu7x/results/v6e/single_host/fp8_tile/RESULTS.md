# Tiled `fp8_dot` for >64 MiB FP8 linears on v6e (single chip)

One chip of a 4-chip v6e host (pod deleted after the run). Engine path = `torch.compile(backend="tpu")` on the torch
entry points (`quantized_matmul` = `quant`, `quantized_matmul_prequant` = `prequant`), loop-slope timing, 8 distinct
weights, activations change every pass (`fp8_tile_check.py`, as `lin_fix_check.py`). D = `[6144, 25600]` (main
module, 2 calls/step), E = `[15360, 5120]` (DSpark, 1 call/step).

## Engine path, us per matmul (`out_engine2.txt`)

| shape | rows | XLA fallback (kernel off) | tiled kernel (block_n) | speedup |
|---|---|---|---|---|
| D | 64 | 1396.9 | 136.3 (1280) | 10.2x |
| D | 192 | 1512.8 | 166.6 (1280) | 9.1x |
| D | 384 | 1752.7 | 210.9 (1280) | 8.3x |
| D | 768 | 2405.1 | 346.1 (1280) | 6.9x |
| E | 64 | 658.7 | 59.4 (512) | 11.1x |
| E | 192 | 799.6 | 71.4 (512) | 11.2x |
| E | 384 | 1199.7 | 96.2 (512) | 12.5x |
| E | 768 | 1698.4 | 179.4 (512) | 9.5x |

At 192 rows (the 32 seqs/rank bucket) the three calls go from 2 x 1.513 + 0.800 = 3.83 ms to 2 x 0.167 + 0.071 =
0.40 ms, which is -3.42 ms/step. Launch 5 trace: 3.79 ms.

## Exactness

- Plain jax, kernel f32 output vs `jax.lax.dot_general` f32 (`out_jax.txt`, `EXACT`): 28/28 BITEXACT (D and E, rows
  8/16/64/192/384/768/1024, Gaussian-quantized and random-byte data).
- Plain jax, whole `_prequant_matmul_jax` bf16 output with the kernel off vs on (`out_engine2.txt`, `EPI`): 6/6 BITEXACT
  (D and E, 16/64/192 rows).
- Engine path, compiled bf16 outputs with the kernel off vs on (`out_engine.txt`, `CMP`): 21/23 BITEXACT. The two that
  differ are both D at 64 rows (prequant and quant): 10 of 6,553,600 outputs, 1 bf16 ulp (max|d| 0.0078). The plain-jax
  f32 accumulator and the whole function both match at 64 rows, so this is attributed to XLA's own fusion of the old
  dot with its scale epilogue inside this compiled graph. That attribution is inferred, not traced.
- Single-block controls are unchanged and BITEXACT (A@64, B@1536). Prefill-sized A@2048 now takes the tiled kernel
  (block_n 768) and is BITEXACT.

## Block size (`out_tune.txt`)

block_n is the widest lane divisor of n with a weight slice <= 8 MiB and double-buffered blocks <= 48 MiB: 1280 for D
and 512 for E. In the sweep from 1.5 to 18.8 MiB slices it is the fastest or within noise for every row count. The
`xla dot_general` lines in `out_jax.txt` are not valid timings: XLA computes only the 8x128 slice the harness reads.
Use the engine-path table instead.
