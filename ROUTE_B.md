# Route B: PP4 prefill into a resharding TP8xDCP8 decode (GLM-5.2 FP4 P/D)

Both routes put our PP4xTP2xDCP2 prefill in front of a TP8xDCP8 decode. They
differ in who reshapes the KV from the prefill's layout into the decode's.

## The common problem

- The prefill splits the 78 layers across 4 pipeline stages, and each stage
  splits tokens 2 ways (DCP2).
- The decode (chidubem's baseline `j-83aa632f`) holds all 78 layers on each
  rank, with tokens split 8 ways at interleave 4.
- So no prefill rank holds what any decode rank needs, and the KV has to be
  regrouped somewhere.

## Route A vs Route B

| | Route A: the prefill adapts | Route B: the decode adapts (this branch) |
| --- | --- | --- |
| Idea | The prefill pretends to be a TP8xDCP8 producer, so the decode needs no changes | The decode accepts the PP x DCP2 layout and reshards the KV itself (the Qwen approach) |
| Where the reshape happens | On the prefill: a cross-stage exchange rebuilds each request's KV into decode-rank pages in an HBM staging pool, then Raiden's identity path transfers whole pages | On the decode: Raiden pulls many small spans straight from each stage's KV pages and scatters them into the decode's own pages |
| Decode changes | None: chidubem's image, code `eed1342b`, interleave 4, `sal` indexer, identity path | Five: PP image, this branch's code, interleave 256, `has` indexer, `TPU_RAIDEN_GLM_DCP_IDENTITY=0` with `TPU_RAIDEN_POOL_TAGS_PER_LAYER=1` |
| Prefill-side cost | Exchange plus staging copy, 3-6 GB of HBM per worker for the pool, a sync before each send | None beyond normal prefill |
| Decode-side cost | None: it pulls whole pages; first token in about 0.9 s when KV is sent | Absorbing fragmented KV: large loads stall the device for tens to 150+ ms. Also a slower forward pass (PP image + `has`: about 33-35 ms vs about 28 ms) and about 4 ms of eager glue per step |
| Main weakness | The staging pool: too small and held too long, so it overflowed under AgentX load (prompts average 226K tokens) and transfers dropped. The deferral code then leaked and hung; fixed in `c8dc128` (pending hardware verification) | Slower decode: about 40 ms per step vs 29.9 ms, so decode seats stay occupied longer and TTFT grows through proxy queueing |
| P/D correctness gate | Passed (`j-9a4a6058`, `j-575c9bd4`) | Passed (`j-9138f339`) |
| Best throughput so far | None yet: the staging problems invalidated every run's number | 0.80x baseline: 186-187K vs 233,199 total tok/s (two perf runs, `j-26a76a29` and `j-c7fe453e`, within 0.7%) |
| Branch | `pridon/routeA-allfix` (+ local `pridon/routeA-morefix`) | `pridon/routeB-allfix` (route B's own change is `b6242be`) |

Shared by both routes:
- the same prefill code base;
- the long-prompt corruption fix (`2124ac6`, MoE counting sort capped at 16,384 rows; free);
- the 400-590 GiB host prefix cache;
- the same proxy and the AgentX c54 workload.

Trade-off: route A keeps the decode at baseline speed but has to manage a
staging pool; route B has no staging but makes the decode slower.

## Route B configuration (c54, 1P1D)

- Recipe `glm52-fp8-pd-agentx-hillclimb` (cloud-devkit-recipes PR 414 @5520c455).
- Prefill: PP4xTP2xDCP2, `VLLM_PP_LAYER_PARTITION=18,20,20,20`, interleave 256,
  block 256, 16 seqs, `--no-async-scheduling`, `TPU_MOE_EP_TP_SIZE=2`,
  `PREFILL_KV_BYTES=31e9`, 590 GiB host offload, `has` indexer.
- Decode: TP8xDCP8, interleave 256, max-num-seqs 24, mnbt 256, 38 GB KV,
  MTP K=3 (synthetic acceptance), `has` indexer, identity off, pool tags per layer.
- Image (both legs): `harut-glm-agentx-tt030-lt050-ts1117-flat@sha256:0021ac7d`
  (torch-tpu 0.3.0, libtpu 0.0.50). Code: this branch at `2124ac6`.

## Results at c54 (total tok/s, 8 chips)

| Run | Total tok/s | vs baseline | Req/s | TTFT mean / p90 (s) | TPOT |
| --- | --- | --- | --- | --- | --- |
| Baseline `j-83aa632f` | 233,199 | 1.00x | 1.585 | 8.06 / 11.72 | 10.1 ms |
| Route B before `2124ac6` (`j-ab72abd7`, perf; long prompts corrupted) | 122,576 | 0.53x | 0.922 | 24.34 / 43.5 | 23.8 ms |
| Route B at `2124ac6` (`j-9138f339`, profiling; indicative only) | 173,136 | 0.74x | 1.308 | 13.67 / 20.66 | 14.1 ms |
| **Route B at `2124ac6` (`j-26a76a29`, perf, shared-capacity-cdk)** | **187,376** | **0.80x** | 1.388 | 11.11 / 15.97 | 13.2 ms |
| **Route B at `2124ac6` (`j-c7fe453e`, perf, inference-test)** | **186,153** | **0.80x** | 1.345 | 13.55 / 19.71 | 11.9 ms |

Decode step anatomy in `j-9138f339` (xprof, rank 0): main forward 32.6-34.7 ms,
rest of model 1.7 ms, about 50 eager glue programs 0.3 ms, idle about 4 ms; KV
ingress averages 0.3-1.5 ms per step, with stalls up to +158 ms on large loads.

## Pending

- Decode upgrades suggested by dongruizi's 1P2D run `j-fe7e47aa` (TPOT 8.2 ms):
  chidubem's decode image, the h2dpace Raiden wheel (`TPU_RAIDEN_KV_H2D_PACING=1`),
  decode batch 16, prefix-hash proxy routing, and `sal` with per-stage tags
  (which their code allows only for a PP8xTP1 producer).
- Possible next steps: split large KV loads, fold the eager glue programs into
  the compiled graph, and the `has` vs `sal` indexer (about 1.5 ms per step).
