# Mistral Small 4 (`mistral4`)

TPU model directory for Mistral Small 4 (`Mistral3ForConditionalGeneration`,
`text_config.model_type: mistral4`), served text only.

Models:

- [mistralai/Mistral-Small-4-119B-2603](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603):
  119B total / 6.5B active, 36 layers, hidden 4096, MLA (32 heads,
  q_lora_rank 1024, kv_lora_rank 256, qk_nope 64 + qk_rope 64, v_head 128),
  MoE in every layer (128 routed experts, top-4 softmax with renormalisation,
  expert FFN 2048, one shared expert), vocab 131072 (untied), YaRN RoPE
  (theta 1e4, factor 128 over 8192) with Llama 4 query scaling (beta 0.1),
  static per-tensor FP8 linears and experts (bf16 embedding, lm_head and norms).
  Served at TP8 with expert parallelism on one tpu7x 2x2x1 host (`plans.py`).

- **Support tier**: `Experimental`

## Serve

```bash
vllm serve mistralai/Mistral-Small-4-119B-2603 --tensor-parallel-size 8 \
  --enable-expert-parallel --language-model-only \
  --config-format mistral --load-format mistral --tokenizer-mode hf \
  --max-model-len 8192 --max-num-batched-tokens 8192 --max-num-seqs 32
```

The repository ships Mistral's native files (`params.json`,
`consolidated*.safetensors`, `tekken.json`) next to the Hugging Face ones.
vLLM has no text model for the Hugging Face config (`mistral4`), so the
config and weights are read in the native format. The tokenizer is the
Hugging Face one, whose `chat_template.jinja` answers directly by default
(`reasoning_effort: "none"`); pass
`chat_template_kwargs={"reasoning_effort": "high"}` to reason.

## What the code covers

vLLM maps `params.json` to `PixtralForConditionalGeneration` around
`MistralLarge3ForCausalLM`, a `DeepseekV3ForCausalLM` (MLA, MoE with a
shared expert, Llama 4 query scaling), and serves it unchanged: nothing here
is registered, and `model.py` only names those classes. `params.json` sets
`yarn.apply_scale: false`, so the MLA softmax scale stays
`qk_head_dim ** -0.5` (vLLM's `deepseek_llama_scaling`); Hugging Face
transformers' `Mistral4` multiplies it by YaRN's `mscale ** 2` (2.2x), which
fits the checkpoint worse (higher float64 next-token loss on natural text and
lower GSM8K).

On TPU, MLA runs on the shared MLA attention path (`kernels/mla`), the FP8
linears and experts load through the TPU `fp8` quantization config
(`layers/adapter/quantization/fp8.py`), and YaRN RoPE uses the TPU rotary
embedding path.

## Directory layout

- `model.py`: the served classes.
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variant and parallel plan as data, pinned by snapshots for review; no
  serving code reads them.
- `experimental/`: a sandbox for variants; nothing outside it imports it.
