# Mistral 3 (`mistral3`)

TPU model directory for Mistral 3 checkpoints
(`Mistral3ForConditionalGeneration`, `text_config.model_type: ministral3`;
`PixtralForConditionalGeneration` when loaded from the Mistral-format files),
served text only.

Models:

- [mistralai/Mistral-Medium-3.5-128B](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B):
  dense, 88 layers, hidden 12288, GQA 96/8 (head_dim 128), SiLU MLP 28672,
  vocab 131072 (untied), YaRN RoPE (theta 1e6, factor 64 over 4096),
  static per-tensor FP8 linears (bf16 embedding, lm_head and norms).
  Served at TP8 on one tpu7x 2x2x1 host (`plans.py`).
- [mistralai/Ministral-3-14B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512):
  dense, 40 layers, hidden 5120, GQA 32/8 (head_dim 128), SiLU MLP 16384,
  vocab 131072 (untied), YaRN RoPE (theta 1e9, factor 16 over 16384) with
  Llama 4 attention-temperature scaling (beta 0.1), static per-tensor FP8
  linears. Served from its Mistral-format files (below) at TP8 with an FP8
  KV cache (`plans.py`, plan `tp8_kv_fp8`).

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

### Ministral-3-14B-Instruct-2512: serve the Mistral-format files

```bash
vllm serve mistralai/Ministral-3-14B-Instruct-2512 --tensor-parallel-size 8 \
  --language-model-only --config-format mistral --load-format mistral --tokenizer-mode mistral \
  --max-model-len 131072 --max-num-batched-tokens 8192 --max-num-seqs 32 \
  --block-size 128 --kv-cache-dtype fp8
```

Its `config.json` keeps the Llama 4 scaling as `rope_parameters.llama_4_scaling_beta`
(0.1), which vLLM's Hugging Face path does not read: `MistralAttention` scales
queries only when the config has a `llama_4_scaling` attribute, and only the
Mistral-format parser (`params.json`) sets it. Served from the Hugging Face
files, positions from 16384 on would skip the scaling. Through the Mistral
tokenizer, chat requests must not carry `chat_template` or
`chat_template_kwargs` (send neither, or `null`), and no default system prompt
is added. The benchmark config is
`scripts/vllm/benchmarking/configs/ministral-3-14b-fp8-tp8.sh`.

## What the code covers

vLLM's own `Mistral3ForConditionalGeneration` (text model `MistralForCausalLM`)
serves the checkpoint unchanged: nothing here is registered, and `model.py`
only names that class. On TPU the FP8 linears load through the TPU `fp8`
quantization config (`layers/adapter/quantization/fp8.py`), which dequantizes
the per-tensor weights and requantizes them per output channel; activations
are quantized dynamically, so the checkpoint's static activation scales are
not used. YaRN RoPE uses the TPU rotary embedding path.

## Directory layout

- `model.py`: the served class (Hugging Face format; the Mistral format
  builds vLLM's `PixtralForConditionalGeneration`, whose text model is the
  same `MistralForCausalLM`).
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variants and parallel plans as data, pinned by snapshots for review; no
  serving code reads them.
- `experimental/`: a sandbox for variants; nothing outside it imports it.
