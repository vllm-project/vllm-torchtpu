# OLMo 3 (`olmo_31_32b_think`)

TPU model directory for Ai2's dense OLMo 3 text models (`Olmo3ForCausalLM`,
`model_type: olmo3`), validated on
[`allenai/Olmo-3.1-32B-Think`](https://huggingface.co/allenai/Olmo-3.1-32B-Think).
vLLM serves this architecture only through its Transformers backend; this
directory registers a native model over that mapping.

- **Support tier**: `Experimental`

## Directory Layout

- `model.py`: the model, following the layer structure and parameter names of
  the native OLMo 2/3 model vLLM shipped until v0.20. The Q/K RMSNorms span all
  heads, so each TP rank all-reduces its per-token sums of squares instead of
  all-gathering Q and K. Sliding-window layers use unscaled RoPE and
  full-attention layers YaRN, from `rope_parameters` per layer type.
- `config.py`: `TPUOlmo3Config`, which rejects unsupported layouts (pipeline
  parallelism, a TP size that does not divide the KV heads) before the weights
  load.
- `variants.py`, `plans.py` and `validation/plan_snapshots/`: the supported
  variant and the reviewed parallel plans (`tp8` on a v7x 2x2x1).
- `experimental/`: a sandbox nothing else imports.

## Serving

```bash
vllm serve allenai/Olmo-3.1-32B-Think --tensor-parallel-size 8 \
    --max-model-len 65536
```

The KV cache stays bf16: at TP8 each rank holds one KV head, where an fp8 page
takes the same HBM as a bf16 one, and fp8 KV lowered LongBench-v2 accuracy by
about 2 points at up to 65k tokens of context. The chat template always opens a
`<think>` block.
