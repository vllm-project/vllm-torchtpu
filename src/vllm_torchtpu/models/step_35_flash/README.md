# Step-3.5-Flash (`step_35_flash`)

TPU model directory for
[`stepfun-ai/Step-3.5-Flash`](https://huggingface.co/stepfun-ai/Step-3.5-Flash)
(`Step3p5ForCausalLM`, `model_type: step3p5`): 196B parameters, 11B active.
45 decoder layers, a full-attention layer (64 query heads, partial RoPE with
llama3 scaling) every fourth layer and sliding-window attention (96 query heads,
window 512) on the rest, 8 KV heads, a head-wise sigmoid attention gate, and
288 routed experts (top-8, sigmoid router with bias) plus one shared expert on
layers 3-44.

- **Support tier**: `Experimental`

## Directory Layout

- `model.py`: vLLM's `Step3p5ForCausalLM`, with the SwiGLU clamp limit of the
  routed experts of layers 43 and 44 passed to the TPU MoE kernel. Every block
  is a shared one: attention runs the ragged paged attention kernel, the MoE
  layers vLLM's TPU fused-MoE backend.
- `plans.py`, `variants.py`, `validation/plan_snapshots/`: the served parallel
  plan (TP8 with expert parallelism on one tpu7x 2x2x1 host, fp8 KV cache) as
  plain data, pinned by its reviewed snapshot.
- `experimental/`: no experimental variants yet.

## Serving

```bash
vllm serve stepfun-ai/Step-3.5-Flash \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --kv-cache-dtype fp8 --block-size 128 \
    --max-num-batched-tokens 8192 --max-num-seqs 32 --max-model-len 131072
```

The multi-token prediction layers (`num_nextn_predict_layers`) are not served
yet; vLLM's `Step3p5MTP` draft model would need the same SwiGLU limit handed to
its MoE layers.
