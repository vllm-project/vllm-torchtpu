# Seed-OSS (`seed_oss_36b`)

TPU model directory for ByteDance's Seed-OSS dense models
(`SeedOssForCausalLM`, `model_type: seed_oss`), such as
[Seed-OSS-36B-Instruct](https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct).

Upstream vLLM serves this architecture through its Transformers backend. This
directory registers a native class instead: vLLM's Llama decoder with
Seed-OSS's attention biases (q/k/v from `attention_bias`, o_proj from
`attention_out_bias`). Every block is a library block.

## Serving

```bash
vllm serve ByteDance-Seed/Seed-OSS-36B-Instruct \
    --tensor-parallel-size 8 --kv-cache-dtype fp8 --max-model-len 131072
```

The model reasons before it answers by default. Its chat template takes a
`thinking_budget` (not `enable_thinking`); `0` turns reasoning off:
`"chat_template_kwargs": {"thinking_budget": 0}`.

## Directory Layout

- `model.py`: the model class.
- `plans.py`, `validation/plan_snapshots/`: the layouts it is baselined with
  (`tp8`: one tpu7x 2x2x1 host, fp8 KV cache), as data with a reviewed
  snapshot each. The server takes its layout from its flags, not from here.
- `variants.py`: the supported variants.
- `experimental/`: experimental variants and profiles (none yet); nothing
  outside it imports it.
