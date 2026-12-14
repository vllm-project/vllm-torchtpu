# Amazon Ergo (`ergo`)

TPU model directory for `Amazon-FMR/Ergo-mxfp8` (`ErgoForCausalLM`): 64
layers (48 sliding-window RoPE, 16 global NoPE), one dense ReLU² layer, then
256-expert top-8 MoE layers with MXFP8 routed experts, a per-expert output
RMSNorm and a shared expert.

## Directory layout

- `model.py`: the TPU model, following the layer structure, parameter names
  and rounding points of upstream vLLM's `vllm/models/ergo/nvidia/`.
- `ops.py`: PyTorch versions of upstream's fused CUDA ops, and the host twin
  of the routed-experts kernel.
- `kernels/routed_experts.py`: the MXFP8 routed experts with their output
  norm and top-k sum, in JAX on `gmm_v2`; `kernels/vllm_adapter.py` binds it.
- `hf_config.py`: `ErgoConfig`, which transformers and vLLM v0.34.0 lack.
- `quantization.py`: the checkpoint's `quant_method: "mxfp8"` (BF16 except the
  routed experts).
- `parser.py`: the `ergo` reasoning parser (`--reasoning-parser ergo`).
- `config.py`: `TPUErgoConfig`, which rejects unsupported configurations
  before the weights load.
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variant and parallel plans. `experimental/` holds only the baseline profile
  so far; nothing outside it imports it.

## Serving

TP16 with expert parallelism (16 experts per device) on a 16-device tpu7x
slice:

```bash
vllm serve <checkpoint> --tensor-parallel-size 16 --enable-expert-parallel \
    --kv-cache-dtype fp8 --block-size 128 --max-model-len 131072 \
    --reasoning-parser ergo
```

The tokenizer is the checkpoint's `tokenizer.json` through vLLM's HF
tokenizer, and chat requests use its `chat_template.jinja`. Generation stops
on the generation config's EOS ids. Strict thinking is on for Ergo (a shared
feature, `shared_features()`): while a request reasons, `<ctrl2>` is the only
special token it may sample, and not as its first token.
