# Cosmos3-Super on vllm-torchtpu: the optimized branch

This branch, `dev/cosmos-3-super-reasoner`, serves NVIDIA Cosmos3-Super (the
reasoner, text output) on a TPU v7x-8 with every optimization we built for it.
It is the source of truth for this work: pull requests to `main` are cut from
it, and review fixes made in a pull request are brought back here.

## What is in it

The branch is `main` (`a1000e03b7`, vLLM v0.34.0) plus three groups of changes.

1. **Pull requests on their way to `main`**, each commit identical to its
   pull request:
   - #3679 multimodal host work: one-pass video decode, pooled pixel copies
   - #3680 multimodal processing: threaded processor and resize, no discarded
     HF text
   - #3681 encoder inputs and pixel upload at the budget's shapes
   - #3682 encoder outputs as row handles, merged per token bucket
   - #3677 sequence-parallel prefill with replicated dense weights
   - #3678 sequence-parallel vision tower
   - #3772 RPA v3 calls carry only the step's live request rows
   (#3673, the video prompt format fix, is already in `main`.)
2. **The decode megakernel**: one TPU program per decode step, from the token
   embedding through the LM head, for the Qwen3-VL text decoder that
   Cosmos3-Super uses. It is built on a snapshot of the megakernel framework
   (`nanwei/mk-dev` at `1120bb9a0`), which is not in `main` yet. On top of it:
   greedy token steps, steady decode steps that derive their inputs on the
   device, and an on-device n-gram drafter whose verify steps also run on the
   megakernel (opt-in, below).
3. **Changes not yet proposed to `main`**: the vision flash attention that
   walks each query block's segment window, RPA v3 launch tuning on v7x (4 MiB
   decode KV block, per-launch VMEM limit, no empty launches in 1-token steps),
   batched RPA steps below the causal diagonal without the mask, stage timings
   only when a KV connector reads them, block table upload reuse, FP32 NeoX
   rotary over whole heads, and warm-up in serving's grad mode so nothing
   re-traces when served.

## How to run it

On a v7x-8 (TP=8), from a checkout of this branch installed in the
vllm-torchtpu image with vLLM v0.34.0 (`nightly-20261201` or later):

```bash
export VLLM_KV_CACHE_LAYOUT=HND VLLM_TPU_MEGAKERNEL=qwen3_vl
export TPU_TOKEN_BUCKET_EXTRA=1 TPU_GREEDY_TOP_TOKENS=1 VLLM_TPU_FAST_TOKEN_SUBSTITUTION=1
export TPU_SP_PREFILL_MIN_TOKENS=1024 TPU_TOKEN_BUCKET_LINEAR=1 TPU_SP_VISION=1
export LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"

vllm serve nvidia/Cosmos3-Super --tensor-parallel-size 8 \
  --attention-backend CUSTOM \
  --compilation-config '{"cudagraph_mm_encoder": true}' \
  --max-num-batched-tokens 8192 --enable-shm-tensor-arena \
  --no-enable-prefix-caching --mm-processor-cache-gb 0
```

`--enable-shm-tensor-arena` needs at least 2 GiB of `/dev/shm`. The two cache
flags at the end are how we measured; drop them if your traffic reuses
prompts or media.

The on-device n-gram drafter below is lossless under greedy decoding and
helps most when the answer repeats text from the prompt (measured on the
previous update). Do not enable it yet with several requests in flight:
on this update one concurrent check (video, five requests at once) diverges
from the reference at token 51; single requests match. A fix is in progress:

```bash
  --speculative-config '{"method": "ngram_gpu", "num_speculative_tokens": 7, "prompt_lookup_max": 4, "prompt_lookup_min": 2}'
```

## Measured

v7x-8, TP=8, one request at a time, warm medians (ms; E2E in s). `main` is
`main` with its best configuration for this model (sequence-parallel prefill,
P7, no megakernel), measured 2026-11-30 on `main` `33cfdacd16` (vLLM v0.33.0);
this branch runs the command above, measured 2026-12-01 on vLLM v0.34.0 (the
`nightly-20261201` image), requests sent back to back. The branch numbers
were taken just before the image resize learned transformers 5.22's tensor
layout (same pixels, resized on several threads again), so image first-token
times can only drop from them.

| request | main TTFT | branch TTFT | main TPOT | branch TPOT | main E2E | branch E2E |
|---|---|---|---|---|---|---|
| image, 128 tokens | 41.7 | 35.3 | 5.64 | 2.41 | 0.759 | 0.342 |
| text, 512 tokens | 15.8 | 15.1 | 5.65 | 2.40 | 2.903 | 1.242 |
| video | 314.3 | 131.0 | 5.64 | 2.42 | 0.794 | 0.293 |
| long prompt (6k) | 194.5 | 115.0 | 5.65 | 2.45 | 0.488 | 0.431 |
| multi-image | 481.5 | 259.9 | 5.67 | 2.40 | 0.799 | 0.399 |
| 64k prompt | 3279.5 | 2196.2 | 6.10 | 2.78 | 3.664 | 2.371 |

Answers match the fp32 reference on all 10 checks (text, image, multi-image,
video, long; alone and together).

Requests sent back to back now decode at the same speed as a request after an
idle period (image 2.39–2.41 ms per token over two runs). On the previous
update's image (vLLM v0.33.0) back-to-back requests settled at 3.8–3.9 ms,
time spent waiting for each step's sampled tokens to come back from the TPU;
that wait is gone on the v0.34.0 image. P7 (`--xla_tpu_dvfs_p_state=7`)
measured better than the default clock setting either way and stays in the
command above.

## Known limits

- The megakernel framework snapshot replaces `main`'s partial copy of it. The
  framework's own unit tests run against the snapshot; `main`'s megakernel
  advisor and template-surface tests that check it against `main`'s copy
  (`tests/megakernel/test_advisor_bounds.py`, the core-limits sync cases) fail
  here until the framework lands in `main`.
- The vision flash attention walk is tuned for Cosmos3-Super's encoder
  buckets; on other models' vision shapes it measured slower than `main`'s
  kernel, which is why it is not proposed to `main` in this form.
- Measured on v7x-8 only.
