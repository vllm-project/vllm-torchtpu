# Route A: PP4 prefill into an unchanged TP8xDCP8 decode (GLM-5.2 FP4 P/D)

A PP4xTP2xDCP2 prefill emulates the TP8xDCP8 (interleave 4) KV layout, so the
decode of j-83aa632f pulls KV through its identity path with no decode change.

## P/D correctness gate: PASSED on hardware (2026-12-08 23:49 UTC)

- Job: `j-9a4a6058-74f8-4728-b1fb`, cluster `cloud-tpu-shared-capacity-cdk`,
  recipe `glm52-fp8-pd-agentx-hillclimb` (cloud-devkit-recipes PR 414 @5520c455),
  c54, 1P1D, `GATE_STRICT=false` (the gate ran and passed before the replay).
- Prefill: this branch at `e2a5af6`, PP4xTP2xDCP2, `VLLM_PP_LAYER_PARTITION=18,20,20,20`,
  block 256, 16 seqs, `PREFILL_KV_OFFLOAD_GIB=400`, `TPU_RAIDEN_GLM_PP_IDENTITY=1`,
  image `harut-glm-agentx-tt030-lt050-ts1117-flat@sha256:0021ac7d`.
- Decode, proxy, benchmark: chidubem's tree `eed1342b` and image, unchanged.

| Check | Prompt tokens | Decode KV loaded | Result |
| --- | --- | --- | --- |
| capital | 5 | 4 | OK, " Paris. The population of France is " = decode-local |
| needle / needle_reuse | 7,272 / 7,275 | 7,271 / 7,274 | OK, " 7429..." = decode-local |
| long | 119,612 | 119,611 | OK, " 5813. Note 217" = decode-local |
| long_reuse | 119,615 | 119,614 | OK (118,784 before `639519b`) |
| DPC repeat | 8,292 | - | OK, max abs dlogprob 0.000000 |
| DPC turn2 / full_hit | 16,426 / 6,145 | - | OK / exact |
| CHAT | 7,442 | 7,441 | OK (0 / 6,144 before `639519b`) |
| affinity | - | - | OK |
| proxy overhead short / needle / long | - | - | +2.1 / -1.9 / -1.8 ms |

## Fixes that made it pass

- `639519b`: PP identity staging pool leak. Ranks 0-5 held `finish_pending`
  forever, the pool filled after the third 119K send, and later requests got no
  KV transfer.
- `e2a5af6`: MoE counting sort capped at 16,384 routed rows. Its rank matmul
  returns wrong positions at 32,768 rows (4096 tokens x top-8), which every
  4096-token PP prefill step hit (no token split under PP).

## Throughput

Pending: the c54 replay of `j-9a4a6058` runs after the gate.
Baseline `j-83aa632f`: 1.585 req/s, TTFT mean 8.06 s / p90 11.72 s, TPOT 10.1 ms.
