# NVIDIA Nemotron-3-Nano-30B-A3B (`nvidia_nemotron_3_nano_30b_a3b`)

TPU model directory for
[`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)
(`NemotronHForCausalLM`): 52 layers, of which 23 are Mamba-2 mixers, 23 are
MoE layers (128 non-gated relu2 experts, top-6 sigmoid routing, one shared
expert) and 6 are GQA attention layers without positional embedding.

- **Support tier**: `Experimental`

`register()` routes every `NemotronHForCausalLM` checkpoint here; only the one
above is tested.

## How it runs

vLLM's own `NemotronHForCausalLM` builds on the TPU layers:

- Mamba-2 mixers: `VllmMambaMixer2` (`models/mamba/`).
- Routed experts: the unquantized GMM MoE path, with the non-gated activation
  between the two grouped GEMMs (`layers/core/fused_moe_gmm.py`,
  `NON_GATED_ACTIVATIONS`).
- Attention: ragged paged attention.

`model.py` only declares the float32 conv state the TPU Mamba-2 layer
allocates.

## Serving

```bash
vllm serve nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --no-enable-prefix-caching
```

Plan `tp8_ep8` (one tpu7x 2x2x1 host) is pinned in `plans.py` and
`validation/plan_snapshots/`. Limits are those of the TPU Mamba-2 layer:
no prefix caching, no speculative decoding, no context parallelism and no
unified KV block pool.

`experimental/` holds no experimental variant yet.
