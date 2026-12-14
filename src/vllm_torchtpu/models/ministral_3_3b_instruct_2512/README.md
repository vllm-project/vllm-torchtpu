# Ministral 3 (`ministral_3_3b_instruct_2512`)

TPU model directory for
[`mistralai/Ministral-3-3B-Instruct-2512`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512)
(`Mistral3ForConditionalGeneration`, FP8 weights), served text-only.

vLLM's own `Mistral3ForConditionalGeneration` and `MistralForCausalLM` serve
the checkpoint on the library's TPU layers: FP8 linear layers, ragged paged
attention and YaRN RoPE. No layer or kernel is replaced.

## Directory layout

- `config.py`: `TPUMinistral3Config`, the config hook `register()` installs.
- `model.py`: the one piece of model wiring. The Hugging Face `config.json`
  stores Ministral 3's position-dependent query scaling (Llama 4 attention
  scaling) under `rope_parameters`, where `MistralAttention` does not look,
  so the hook copies it to `llama_4_scaling`. Without it the scale is 1 at
  every position, which is exact only below 16384 tokens.
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variant and parallel plan; each plan equals its snapshot.
- `experimental/`: a sandbox nothing else imports.

## Serving

The plan in `plans.py`, on one tpu7x 2x2x1 host:

```bash
vllm serve mistralai/Ministral-3-3B-Instruct-2512 --language-model-only \
    --tensor-parallel-size 4 --data-parallel-size 2 --kv-cache-dtype fp8 \
    --block-size 128 --max-num-batched-tokens 8192 --max-num-seqs 32
```

`--language-model-only` skips the Pixtral vision tower; image inputs are
not supported on TPU yet.
