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
- [mistralai/Ministral-3-8B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512):
  dense, 34 layers, hidden 4096, GQA 32/8 (head_dim 128), SiLU MLP 14336,
  vocab 131072 (untied), YaRN RoPE (theta 1e6, factor 16 over 16384) with
  llama-4 attention scaling (beta 0.1), static per-tensor FP8 linears. Served
  at TP8 with an fp8 KV cache, from the Hugging Face files (the config hook
  below applies) or, with vLLM's `auto` formats, from Mistral's native
  `params.json` / `consolidated.safetensors` (which carry the scaling
  themselves):

  ```bash
  vllm serve mistralai/Ministral-3-8B-Instruct-2512 --tensor-parallel-size 8 \
    --kv-cache-dtype fp8 --language-model-only --tokenizer-mode mistral \
    --config-format hf --load-format safetensors
  ```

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
serves the checkpoint: `model.py` only names that class, and nothing here
registers a model. `config.py` registers one config hook: upstream
`MistralAttention` applies the llama-4 attention scaling only when its config
has `llama_4_scaling`, which vLLM sets for Mistral-format `params.json` only;
the hook copies `rope_parameters.llama_4_scaling_beta` and
`original_max_position_embeddings` there, so a `config.json` checkpoint
scales positions past 16384 (Ministral 3). A beta of 0 (Mistral-Medium-3.5)
leaves the config alone. On TPU the FP8 linears load through the TPU `fp8`
quantization config (`layers/adapter/quantization/fp8.py`), which dequantizes
the per-tensor weights and requantizes them per output channel; activations
are quantized dynamically, so the checkpoint's static activation scales are
not used. YaRN RoPE uses the TPU rotary embedding path.

## Directory layout

- `model.py`: the served class.
- `config.py`: `TPUMistral3Config`, the llama-4 scaling config hook.
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variant and parallel plan as data, pinned by snapshots for review; no
  serving code reads them.
- `experimental/`: a sandbox for variants; nothing outside it imports it.
