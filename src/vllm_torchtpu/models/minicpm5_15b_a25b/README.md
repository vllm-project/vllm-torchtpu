# MiniCPM5 MoE (`minicpm5_15b_a25b`)

TPU model directory for openbmb's MiniCPM5 MoE
([MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B):
15B total, 2.5B active, bf16). Each layer is GQA (32 query heads, 2 KV heads,
full RoPE, no QK norm) with a per-head sigmoid output gate, then a dense SwiGLU
MLP on the first layer and, on the other 27, 160 routed experts (top 16,
sigmoid `noaux_tc` routing in fp32, scaled by 3.66) plus one shared expert.

The checkpoint loads as published: `MiniCPM5MoEForCausalLM`,
`model_type: minicpm5_moe`, no `--trust-remote-code`.

- **Support tier**: `Experimental`

## Directory Layout

- `hf_config.py`: `MiniCPM5MoeConfig` (transformers adds one in 5.25; the
  pinned release has none) and its `AutoConfig` registration, which
  `models/vllm.register_models()` runs.
- `config.py`: `TPUMiniCPM5Config`, the vLLM config hook that rejects what the
  model does not implement.
- `model.py`: the model, a port of upstream vLLM's
  `vllm/models/minicpm5_moe/nvidia/model.py` (after v0.34.0) on the stock vLLM
  attention, linear, router-gate and fused MoE layers.
- `variants.py`, `plans.py`, `validation/plan_snapshots/`, `experimental/`,
  `kernels/`: the per-model folder layout the onboarding lint
  (`onboard check-model`) checks: the supported variant, its parallel plan
  (TP 8 + EP 8 on a tpu7x 2x2x1) equal to its snapshot, and empty
  experimental profiles. Nothing in vllm_torchtpu reads them yet.
