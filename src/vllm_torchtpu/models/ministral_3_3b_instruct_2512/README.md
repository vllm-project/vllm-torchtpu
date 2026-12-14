# Ministral 3 (`ministral_3_3b_instruct_2512`)

TPU model directory for
[`mistralai/Ministral-3-3B-Instruct-2512`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512)
(`Mistral3ForConditionalGeneration`, FP8 weights), served text-only.

vLLM serves the checkpoint on the library's TPU layers (FP8 linear layers,
ragged paged attention, YaRN RoPE); no layer or kernel is replaced. The
published repository holds both formats, and vLLM picks the Mistral one
(`params.json`, `consolidated.safetensors`, `tekken.json`) by default, as
the model card recommends: `PixtralForConditionalGeneration` over
`MistralForCausalLM`. A copy with only the Hugging Face files (a fine-tune
saved by transformers, for one) loads as `Mistral3ForConditionalGeneration`.

## Directory layout

- `config.py`: `TPUMinistral3Config`, the config hook `register()` installs
  for `Mistral3ForConditionalGeneration`.
- `model.py`: the one piece of model wiring, for Hugging Face-format
  configs. They store Ministral 3's position-dependent query scaling (Llama
  4 attention scaling) under `rope_parameters`, where `MistralAttention`
  does not look, so the hook copies it to `llama_4_scaling`, the key the
  Mistral-format `params.json` uses. Without it the scale is 1 at every
  position, which is exact only below 16384 tokens.
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variant and parallel plan; each plan equals its snapshot.
- `experimental/`: a sandbox nothing else imports.

## Serving

The plan in `plans.py`, on one tpu7x 2x2x1 host:

```bash
vllm serve mistralai/Ministral-3-3B-Instruct-2512 --language-model-only \
    --tokenizer-mode mistral --config-format mistral --load-format mistral \
    --tensor-parallel-size 4 --data-parallel-size 2 --kv-cache-dtype fp8 \
    --block-size 128 --max-num-batched-tokens 8192 --max-num-seqs 32
```

`--language-model-only` skips the Pixtral vision tower; image inputs are
not supported on TPU yet. The three format flags make vLLM's default
explicit.
