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

## Validation

Measured on one tpu7x 2x2x1 host at `tp8` with the serve command above
(vllm-torchtpu at this directory's first commit, vLLM 0.34.0).

- **Logits**: on 40 real-text prompts (41 to 4,050 tokens, 240 positions),
  the served full-vocabulary log-probabilities stay within 3x the distance
  a bf16 run of an independent float32 JAX implementation shows from its own
  float32 run (cosine distance at most 0.041 against a 0.105 bound); greedy
  next tokens agree on 237 of 240 positions, the 3 others being near ties.
- **Accuracy** (lm-eval, greedy), each against the same requests replayed
  through the float32 JAX implementation (a standalone script written for
  this validation, not part of this repository; it shares no code with vLLM):

  | task | protocol | served | float32 reference |
  | :--- | :--- | ---: | ---: |
  | `gsm8k` | chat, 5-shot as multi-turn, 256 tokens; flexible-extract | 0.8241 | 0.8249 |
  | `mmlu_pro` | chat, 5-shot CoT as multi-turn, 2048 tokens; custom-extract | 0.6628 | 0.6646 |
  | `longbench2` | log-likelihood over A-D, context left-truncated to 130,000 tokens | 0.3698 | 0.3777 |

  Chat requests must not carry `chat_template_kwargs`: vLLM refuses them for
  the Mistral tokenizer.
- **Long context**: a passphrase hidden in 4.6k to 110k tokens of real text
  is returned, and the answer ends on its own (greedy, EOS honoured).
- **Throughput** (`vllm bench serve`, random prompts, ISL 4958 / OSL 925,
  `--ignore-eos`, concurrency 32, mean of two server boots): 1,927 output
  tokens/s, median TPOT 16.2 ms, P90 TTFT 634 ms.

## Directory layout

- `model.py`: which vLLM class serves the model, and why no new block is
  needed.
- `variants.py`, `plans.py`: the supported variant and parallel plan (`tp8` on
  one tpu7x 2x2x1 host); each plan equals its snapshot under
  `validation/plan_snapshots/`.
- `kernels/`: empty; every block reuses a shared kernel or XLA op.
- `experimental/`: a sandbox that nothing outside it imports.
