# Mistral 3 (`mistral3`)

TPU model directory for Mistral 3 checkpoints in Hugging Face format
(`Mistral3ForConditionalGeneration`, `text_config.model_type: ministral3`),
served text only.

Models:

- [mistralai/Mistral-Medium-3.5-128B](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B):
  dense, 88 layers, hidden 12288, GQA 96/8 (head_dim 128), SiLU MLP 28672,
  vocab 131072 (untied), YaRN RoPE (theta 1e6, factor 64 over 4096),
  static per-tensor FP8 linears (bf16 embedding, lm_head and norms).
  Served at TP8 on one tpu7x 2x2x1 host (`plans.py`).

- **Support tier**: `Experimental`

## Serve

```bash
vllm serve mistralai/Mistral-Medium-3.5-128B --tensor-parallel-size 8 \
  --language-model-only --config-format hf --load-format safetensors --tokenizer-mode hf \
  --max-model-len 8192 --max-num-batched-tokens 8192 --max-num-seqs 32
```

The repository ships both the Hugging Face files and Mistral's native
`consolidated*.safetensors` / `params.json` / `tekken.json`; with `auto`
formats vLLM picks the native ones. The three format flags select the Hugging
Face config, weights and tokenizer (with its `chat_template.jinja`), which is
what this directory and its tests cover.

The chat template answers directly by default (`reasoning_effort: "none"`);
pass `chat_template_kwargs={"reasoning_effort": "high"}` to reason.

## What the code covers

vLLM's own `Mistral3ForConditionalGeneration` (text model `MistralForCausalLM`)
serves the checkpoint unchanged: nothing here is registered, and `model.py`
only names that class. On TPU the FP8 linears load through the TPU `fp8`
quantization config (`layers/adapter/quantization/fp8.py`), which dequantizes
the per-tensor weights and requantizes them per output channel; activations
are quantized dynamically, so the checkpoint's static activation scales are
not used. YaRN RoPE uses the TPU rotary embedding path.

## Directory layout

- `model.py`: the served class.
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variant and parallel plan as data, pinned by snapshots for review; no
  serving code reads them.
- `experimental/`: a sandbox for variants; nothing outside it imports it.
