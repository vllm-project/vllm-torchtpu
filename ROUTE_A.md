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

## Pending runs (status at 2026-12-09 00:28 UTC)

| Job | Cluster | Config | Measures | Status |
| --- | --- | --- | --- | --- |
| `j-9a4a6058-74f8-4728-b1fb` | shared-capacity-cdk | this branch @`e2a5af6`, c54, 400 GiB offload, gate non-strict | Route A c54 throughput, TTFT and TPOT against `j-83aa632f` (the first run whose gate passed) | Running: gate passed 23:49, replay to about 00:55 |
| `j-dabcd6e2-34c7-47c1-87b5` | shared-capacity-gsc | same as above, gsc weight loading | Second sample of the same config: run-to-run noise for the comparison | Running: servers up after 3 node evictions, gate not yet read |
| `j-d72c8cd4-1404-423f-9fed` | inference-test | same as above | Third copy, submitted before the other two got capacity | Queued: redundant if either run above finishes |
| `j-63c95ba0-fccc-41eb-bf32` | inference-test | `639519b` only, `USE_MOE_SPARSE_CORE=0`, strict gate, short replay | The staging-leak fix on its own, without the counting-sort fix | Running after 2 restarts (prefill failed twice) |

Related prefill-only measurements (no decode), c54, same PP4 prefill as `j-e3baf156`:

| Job | Config | Input tok/s/chip | Note |
| --- | --- | --- | --- |
| `j-e3baf156-a7c9-43f7-907b` | original code | 99,831 | long prompts corrupted (before `e2a5af6`) |
| `j-5a67b81b-fc48-4173-8d12` | `USE_MOE_SPARSE_CORE=0` | 97,091 | correct; the workaround costs about 2.7%, within run-to-run spread |

Still to measure: the cost of the `e2a5af6` argsort fallback at the 4096-token bucket
(queued kernel timing `j-986a5c96`), and a prefill-only rerun of the best PP4 config on `e2a5af6`.
