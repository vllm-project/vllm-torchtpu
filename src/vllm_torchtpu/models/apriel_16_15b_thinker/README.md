# Apriel-1.6-15B-Thinker (`apriel_16_15b_thinker`)

TPU model directory for ServiceNow's
[Apriel-1.6-15B-Thinker](https://huggingface.co/ServiceNow-AI/Apriel-1.6-15b-Thinker),
a 15B multimodal reasoning model: a Mistral decoder (48 layers, hidden size
5120, 32 query and 8 KV heads of 128, rope_theta 1e9) with a Pixtral vision
tower, published as `LlavaForConditionalGeneration`.

vLLM's own `LlavaForConditionalGeneration` serves the checkpoint; the decoder
runs vllm-torchtpu's shared layers (ragged paged attention, XLA matmuls). This
directory holds no model code and registers nothing: it records the supported
plan and how it was validated.

- **Support tier**: `Experimental`
- **Supported**: the text path (`--language-model-only`). The vision tower has
  not been run on TPU.

## Serving

The `tp8` plan ([plans.py](plans.py)) on one tpu7x 2x2x1 host (8 devices):

```bash
vllm serve ServiceNow-AI/Apriel-1.6-15b-Thinker \
    --tensor-parallel-size 8 --language-model-only --kv-cache-dtype fp8 \
    --max-model-len 131072 --max-num-seqs 32 --max-num-batched-tokens 8192 \
    --block-size 128
```

`model.serve_args("tp8")` returns the plan's flags. The command above is
the validated one. vllm-torchtpu's benchmark harness also passes
`--attention-backend CUSTOM` (the batched ragged paged attention backend);
that backend has not been validated for this model yet. The chat template always
reasons ("Here are my reasoning steps:" ... `[BEGIN FINAL RESPONSE]`), so give
requests room for the reasoning (a few thousand tokens on math problems).

## Validation

Measured on the `tp8` plan with the published bf16 weights and an fp8 KV
cache, on base `d4aa85a685`:

- **Blocks**: the embedding, RMSNorm, QKV/O projections, attention (ragged
  paged attention over the fp8 KV cache), MLP and LM head, run on TPU at the
  served per-rank shapes with real layer weights, each match a float64
  reference within 4x the served-format noise; so does one whole decoder layer
  at TP8. Fourteen injected faults (swapped gate/up, wrong GQA head map, wrong
  RoPE theta, dropped causal mask, norm weight or residual, ...) all fail the
  same check.
- **Full model**: the served model's prompt logprobs over 26,007 positions (13
  prompts: prose, code, chat, four languages) against an independent float32
  JAX implementation: cosine distance 1.79e-3, within a 3.69e-3 bound set at
  twice the reference's own bf16-weight, fp8-KV distance (1.84e-3). The fp8
  KV cache dominates that noise; bf16 weights alone give 1.6e-4.
- **GSM8K** (lm-eval, chat template, 5-shot as multi-turn, greedy,
  `max_gen_toks=8192`, n=1319): flexible-extract 0.9333 served, 0.9280 for the
  float32 reference answering the same requests; strict-match 0.7657 and
  0.7384.

## Directory layout

- `model.py`: `serve_args(plan)`, the `vllm serve` flags of a plan.
- `plans.py`: parallel plans as plain data; each is pinned by
  `validation/plan_snapshots/<plan>.json`, and
  `tests/models/apriel_16_15b_thinker/` checks they agree.
- `variants.py`: the supported variants.
- `kernels/`: none; every block is a shared vllm-torchtpu kernel or op.
- `experimental/`: a sandbox nothing else imports. Its profiles are meant to be
  chosen with `--additional-config '{"model_plan": {"profile": "<name>"}}'`;
  nothing reads that key for this model yet.
