# MiMo-V2 (`MiMoV2ForCausalLM`) on vllm-torchtpu

Serves the text backbone of the MiMo-V2.x checkpoints that declare
`MiMoV2ForCausalLM` (`model_type: mimo_v2`):
[XiaomiMiMo/MiMo-V2.6-Flash-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL)
(48 layers, 256 experts; plan `tp8_ep8` on tpu7x 2x2x1) and
[XiaomiMiMo/MiMo-V2.6-Pro-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL)
(70 layers, 384 experts; plan `tp16_ep16` on tpu7x 2x2x2). Every shape comes
from the config, so both use the same code.

Supported: the `default` variant ([variants.py](variants.py)) with the plans in
[plans.py](plans.py), each pinned by a snapshot under `validation/plan_snapshots/`.

## Serving

```bash
vllm serve XiaomiMiMo/MiMo-V2.6-Flash-RL \
    --trust-remote-code \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --max-model-len 131072
```

MiMo-V2.6-Pro-RL is the same command with `--tensor-parallel-size 16` on two
hosts (tpu7x 2x2x2).

- `--trust-remote-code` is required: transformers has no `mimo_v2` config
  class, so the checkpoint's `configuration_mimo_v2.py` provides it.
- Use the default attention backend (Pallas RPA v3). The batched-RPA backend
  (`--attention-backend CUSTOM`) has no attention sinks, which the SWA layers
  need.
- Image, audio, speech embeddings and the MTP drafter are not served; their
  tensors are skipped at load. vLLM renames the architecture of a checkpoint
  with a `vision_config` to `MiMoV2OmniForCausalLM`; this package serves that
  name with the same text model.

## How the model maps onto TPU

[model.py](model.py) subclasses vLLM's `mimo_v2` classes and replaces only
the attention and the qkv loading:

| piece | TPU path |
|---|---|
| attention, SWA (window 128, per-head sinks) and full | the model's copy of Pallas RPA v3 ([kernels/ragged_paged_attention_v3.py](kernels/ragged_paged_attention_v3.py), wired by [adapter/attention.py](adapter/attention.py)); sinks start each query block's online softmax at `m = sink, l = 1` |
| `v_head_dim` < QK head dim | V zero-padded to the QK head dim before attention, output sliced back |
| fused fp8 `qkv_proj`, pre-sharded into `num_key_value_heads` chunks | this rank's Q, K, V rows dequantized to bf16 at load ([weights.py](weights.py)), served unquantized |
| full-attention layers with fewer KV heads than ranks | KV heads replicated, as `QKVParallelLinear` does |
| dense MLP (layer 0) | fp8 block-128 linear |
| routed experts, `store_dtype: mxfp4` | `VllmSplitMxfp4MoEMethod` ([adapter/quantization.py](adapter/quantization.py), enabled for MiMo-V2 by [patch.py](patch.py)): the checkpoint's E2M1 codes as native fp4 with exact block-32 scales (no requantization) in the GMM kernel, plain SiLU |
| router | sigmoid scores + `e_score_correction_bias`, top-k, renormalized |

## Experimental profiles

Experimental work lives in `experimental/`, which nothing outside it imports.
Select an experimental profile at launch, never with a new environment variable:

```bash
vllm serve <checkpoint> --additional-config '{"model_plan": {"profile": "<name>"}}'
```

Profiles are listed in `experimental/profiles.py`. Promote a profile by moving
its variant into `variants.py`, adding its plan to `plans.py` and committing the
plan's snapshot; `onboard check-model` must pass before review.
