# Cosmos3-Super on TPU v6e-4

A serving recipe for `nvidia/Cosmos3-Super` on one TPU v6e-4 (2x2) slice.
The model is Qwen3-VL: a 32B text decoder plus a ViT encoder. The workload is
16-frame video clips and still images with JSON structured output.

Configuration: INT8 weights, FP8 KV cache, TP=2 x DP=2 with no lockstep
between the two DP replicas.

## Result

| Workload | Concurrency | Throughput per chip |
|---|---|---|
| Clips (16 frames, ~11.6k prompt tokens) | 27 | **0.54 clips/s** |
| Stills (~2.4k prompt tokens) | 80 | 4.15 stills/s |

For comparison, the plain INT8 baseline does 0.21 clips/s per chip and BF16
TP=4 does 0.17.

**How it was measured:**

- Clips: 180 s ramp, then 300 s steady. Stills: 60 s ramp, then 300 s steady.
- Requests were uniquified, so the multimodal cache hit rate was 0%.

**What held during the run:**

- No KV preemptions.
- 100% of clips outputs were valid JSON.
- Greedy outputs matched the BF16 reference within the parity gates on 32
  stills and 32 clips (see Limits for the clips motion label).
- Speculative decoding accepted about 3 tokens per step.

## What the stack does

### Weights and memory

- `TPU_STREAMING_INT8_LOAD` quantizes the decoder and lm_head to INT8 on the
  host while loading, so the BF16 weights never land in HBM.
- `TPU_TRANSIENT_DEEPSTACK` and `TPU_ZERO_DEEPSTACK_DECODE_CACHE` shrink the
  deepstack buffers.
- `TPU_SHARDED_STRUCTURED_GREEDY_PALLAS_SINGLE_COPY` keeps a single copy of
  the lm_head weight.

### Prefill

- `TPU_SP_INT8_MIN_TOKENS` / `TPU_SP_INT8_RING_V2` run INT8 sequence-parallel
  prefill. Each rank keeps M/2 rows. The ring collectives overlap with the
  GEMMs.
- Fused Pallas kernels:
  - `TPU_V6E_FUSED_NORM_QUANT` / `TPU_V6E_FUSED_ADD3_NORM_QUANT`: add +
    RMSNorm + INT8 quant.
  - `TPU_V6E_FUSED_QKV_QK_NORM_ROPE` / `TPU_V6E_FUSED_QKV_HEAD_MAJOR`: QKV +
    QK-norm + M-RoPE.
  - `TPU_V6E_FUSED_INT8_MLP_V2` / `TPU_V6E_SPLIT_RING_MLP`: INT8 MLP.
  - `TPU_V6E_FUSED_INT8_PREFILL`: W-pinned INT8 matmuls.
- `TPU_V6E_HEADMAJOR_MIXED_PREFILL` handles batches with one long prefill.
  It writes KV pages and runs causal flash attention on head-major Q/K/V,
  with no relayout.

### Vision

- `TPU_LOCAL_VIT_NO_COLLECTIVES` replicates the ViT so it runs without
  collectives.
- `TPU_CHUNK_PARALLEL_VIT` splits a video's chunks across the TP ranks.
- `TPU_VIT_SP_LOCAL_HALO` keeps the video embeddings sharded for the SP
  prefill and exchanges only a 256-row halo.
- `TPU_V6E_VISION_BACKBONE_FUSION` replaces each ViT block with two fused
  Pallas ops.

### Decode

- `TPU_XGRAMMAR_JUMP_SPEC` drafts tokens from the xgrammar jump-forward
  string. `TPU_XGRAMMAR_SUFFIX_TRIE` adds an n-gram cache of recent responses
  as a fallback. The target model verifies every draft.
- `TPU_SHARDED_STRUCTURED_GREEDY` applies the grammar mask and argmax on the
  vocab-sharded lm_head. It exchanges only the winning token ids, never the
  full logits.
- The batched RPA decode kernel is tuned for v6e with `TPU_RPAD_*`, and
  shared-prefix cascade decode is on via `TPU_CASCADE_*`.

### Host

- `TPU_WORKER_CPU_PIN` pins worker threads to CPU cores.
- `TPU_AOT_SKIP_GUARD_CHECK` skips AOT guard checks.
- `TPU_HOST_GREEDY_SPEC_VERIFY` verifies speculative tokens on the host.
- `TPU_DP_PREFILL_LB` balances DP replicas by their prefill backlog.

## Run

```bash
# Image: vllm/vllm-torchtpu:nightly-20261201-a1000e0-v0.34.0, this branch
# checked out at /workspace/vllm-torchtpu.
bash examples/cosmos3_super_v6e4/serve.sh /path/to/Cosmos3-Super
```

The first start compiles every LM and ViT bucket, which takes about 25 min.

## Limits

- The kernels are tuned for Qwen3-VL-32B shapes at TP=2 on v6e. Other shapes
  fall back to the generic paths.
- At `--gpu-memory-utilization 0.91` each DP replica gets 727 KV blocks.
  Clips concurrency 27 sits at that limit: one of two full runs had a single
  KV preemption (on one replica, out of ~7,100 requests). Use concurrency 26
  or lower if zero preemptions is a hard requirement.
- Clips `ego_motion` agreement with the BF16 reference is at the 93% gate:
  30/32 in three runs and 29/32 in one, with the same build. Greedy outputs
  are not bit-stable across runs (batching changes INT8 numerics), and the
  "accelerating" label is borderline. This needs a fix before the numbers are
  quoted as quality-neutral.
