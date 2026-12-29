# Cosmos3-Super on vllm-torchtpu: the optimized branch

This branch, `cust/resync`, serves NVIDIA Cosmos3-Super (the reasoner, text
output) on a TPU v7x-8 with every optimization we built for it. It is `main`
plus the changes that are not in `main` yet.

## What is in it

The branch is `main` (`722c4d7c1e`, vLLM v0.34.0) plus three groups of
changes. The multimodal and sequence-parallel pull requests of the previous
branch (#3673, #3677, #3678, #3679, #3680, #3681, #3682, #3772) are all in
`main` now.

1. **The megakernel serving layer**: `main` holds the megakernel framework's
   core library but not the layer that serves a model through vLLM's runner.
   One commit carries it as a snapshot of `nanwei/mk-dev` (`4313ca915e`); it
   goes away once that work lands in `main`.
2. **The decode megakernel for Cosmos3-Super**: one TPU program per decode
   step, from the token embedding through the LM head, for the Qwen3-VL text
   decoder Cosmos3-Super uses, built on `main`'s framework. On top of it:
   greedy token steps, steady decode steps that derive their inputs on the
   device, and an on-device n-gram drafter whose verify steps also run on the
   megakernel (opt-in, below). The megakernel runs alongside the
   sequence-parallel prefill and vision tower.
3. **Changes not yet proposed to `main`**: the vision flash attention that
   walks each query block's segment window, RPA v3 launch tuning on v7x (4 MiB
   decode KV block, per-launch VMEM limit, no empty launches in 1-token steps),
   batched RPA steps below the causal diagonal without the mask, stage timings
   only when a KV connector reads them, block table upload reuse, FP32 NeoX
   rotary over whole heads, warm-up in serving's grad mode so nothing
   re-traces when served, and three kernel and runtime changes by Ilya
   Stsiapanau (paired PjRt bootstrap for TP=1 x DP=2N, TP=1/TP=2 FP8 batched
   RPA fast paths, BF16 ViT flash attention fast paths).

## How to run it

On a v7x-8 (TP=8), from a checkout of this branch installed in the
vllm-torchtpu image with vLLM v0.34.0:

```bash
export VLLM_KV_CACHE_LAYOUT=HND VLLM_TPU_MEGAKERNEL=qwen3_vl
export TPU_TOKEN_BUCKET_EXTRA=1 TPU_TOKEN_BUCKET_LINEAR=1
export TPU_GREEDY_TOP_TOKENS=1 VLLM_TPU_FAST_TOKEN_SUBSTITUTION=1
export VLLM_TPU_ONE_PASS_VIDEO_DECODE=1
export LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"

vllm serve nvidia/Cosmos3-Super --tensor-parallel-size 8 \
  --attention-backend CUSTOM \
  --compilation-config '{"cudagraph_mm_encoder": true}' \
  --additional-config '{"tpu_sequence_parallel_prefill": true, "tpu_sequence_parallel_vision": true}' \
  --max-num-batched-tokens 8192 --enable-shm-tensor-arena \
  --no-enable-prefix-caching --mm-processor-cache-gb 0
```

Sequence parallelism is now switched on through `--additional-config`; the
`TPU_SP_PREFILL_MIN_TOKENS` and `TPU_SP_VISION` variables of the previous
branch no longer exist. `--enable-shm-tensor-arena` needs at least 2 GiB of
`/dev/shm`. The two cache flags at the end are how we measured; drop them if
your traffic reuses prompts or media.
`VLLM_TPU_ONE_PASS_VIDEO_DECODE=1` reads a video once instead of checking
its frame count with a second read first (about 46 ms of a short clip's first
token); a variable-rate clip whose header miscounts its frames is then read
twice.

The on-device n-gram drafter is lossless under greedy decoding and helps most
when the answer repeats text from the prompt. Do not enable it yet with
several requests in flight: on the previous branch one concurrent check
(video, five requests at once) diverged from the reference at token 51;
single requests matched.

```bash
  --speculative-config '{"method": "ngram_gpu", "num_speculative_tokens": 7, "prompt_lookup_max": 4, "prompt_lookup_min": 2}'
```

## Measured

v7x-8, TP=8, one request at a time, warm medians in ms, both measured on
2026-12-29 with the same vLLM v0.34.0 image and the command above (the
previous branch with its own `TPU_SP_*` interface), requests sent back to
back. Text, video, the 6k prompt and multi-image run to their natural end;
the 64k prompt decodes 64 tokens.

| request | previous branch TTFT | this branch TTFT | previous branch TPOT | this branch TPOT |
|---|---|---|---|---|
| image, 128 tokens | 37.2 | 37.6 | 2.46 | 2.42 |
| text | 15.4 | 15.7 | 2.47 | 2.41 |
| video | 135.5 | 153.0 | 2.47 | 2.44 |
| long prompt (6k) | 116.5 | 123.0 | 2.51 | 2.44 |
| multi-image | 258.2 | 286.6 | 2.51 | 2.46 |
| 64k prompt | 2199.0 | 2262.2 | 2.88 | 2.76 |

Answers match the fp32 reference on all 10 checks (text, image, multi-image,
video, long; alone and together).

## Known limits

- The megakernel serving layer is a snapshot of work that is not in `main`
  yet; it is replaced when that work lands.
- The vision flash attention walk is tuned for Cosmos3-Super's encoder
  buckets; on other models' vision shapes it measured slower than `main`'s
  kernel, which is why it is not proposed to `main` in this form.
- First tokens of the longer prompts are 3–11% behind the previous branch.
  That branch carried earlier revisions of the multimodal and
  sequence-parallel pull requests; `main` landed them differently. In the
  traces: the multimodal processor runs at 1 torch thread instead of 8
  (multi-image, video); the sequence-parallel linears multiply by the other
  ranks' weights as one wide matmul instead of a batched one (a 3072-token
  prefill takes 6 ms longer, 681 vs 818 TF/s); and the vision tower's GELU
  is no longer fused into its matmul (1.5 ms per video).
- Measured on v7x-8 only.
