# Magistral Small 2509 (`magistral_small_2509`)

TPU model directory for
[`mistralai/Magistral-Small-2509`](https://huggingface.co/mistralai/Magistral-Small-2509)
(`Mistral3ForConditionalGeneration`, `model_type: mistral3`): a 24B dense
reasoning model built on Mistral Small 3.2, with a Pixtral vision encoder.

- **Support tier**: `Experimental`
- **Served**: text only (`--language-model-only`); the vision encoder is not
  loaded and image inputs are not validated on TPU.

## How it runs

vLLM's own `Mistral3ForConditionalGeneration` serves the checkpoint. Its
language model is vLLM's `MistralForCausalLM`, which runs on vllm-torchtpu's
reference dense path: Ragged Paged Attention for the 40 full-attention layers
(32 query heads, 8 KV heads, head dim 128) and XLA matmuls for the
projections, the MLP and the LM head. No block needs a kernel of its own.

```bash
vllm serve mistralai/Magistral-Small-2509 \
  --tensor-parallel-size 8 \
  --tokenizer-mode mistral --config-format hf --load-format safetensors \
  --language-model-only \
  --max-model-len 131072 --max-num-seqs 32 --max-num-batched-tokens 8192 \
  --block-size 128 --gpu-memory-utilization 0.92
```

- `--tokenizer-mode mistral`: the checkpoint ships only `tekken.json`, no
  Hugging Face tokenizer files.
- `--config-format hf --load-format safetensors`: the checkpoint holds both
  the Hugging Face shards and Mistral's `consolidated.safetensors` with
  `params.json`. With `auto`, vLLM picks the Mistral format whenever
  `consolidated.safetensors` is present, so naming the format keeps every
  deployment on the same weights and config path.

## Directory layout

- `model.py`: which vLLM class serves the model, and why no new block is
  needed.
- `variants.py`, `plans.py`: the supported variant and parallel plan (`tp8` on
  one tpu7x 2x2x1 host); each plan equals its snapshot under
  `validation/plan_snapshots/`.
- `kernels/`: empty; every block reuses a shared kernel or XLA op.
- `experimental/`: a sandbox that nothing outside it imports.
