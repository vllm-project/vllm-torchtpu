# Inkling (`inkling`)

TPU model directory for
[`thinkingmachines/Inkling-NVFP4`](https://huggingface.co/thinkingmachines/Inkling-NVFP4)
(`InklingForConditionalGeneration`, 975B MoE, ModelOpt NVFP4 routed experts),
served text-only by `model.py:InklingForConditionalGeneration`.

- **Support tier**: `Experimental`
- **Owners**: TBD
- **Tracking issue**: TBD

## Supported

The `default` variant ([variants.py](variants.py)) with the plans in
[plans.py](plans.py), each pinned by a snapshot under
`validation/plan_snapshots/`: TP16 + EP16 on a tpu7x `2x2x2` (16 devices),
bf16 activations, NVFP4 routed experts as W4A16 (the TPU NVFP4 GMM).

    vllm serve <checkpoint> --tensor-parallel-size 16 --enable-expert-parallel \
        --no-enable-prefix-caching --language-model-only --max-model-len 8192

vLLM parses `model_type: inkling_mm_model` with its own config classes and
resolves the checkpoint's `hf_quant_config.json` to `modelopt_fp4`; do not pass
`--quantization`. Every layer but the routed experts is bf16; layer 2's routed
experts are bf16 too (excluded in `hf_quant_config.json`).

Per rank both layer kinds hold the same KV heads (at TP16 one: the 16 sliding
KV heads split, the 8 global ones replicated twice); where they differ (TP8:
2 and 1) the kind with fewer repeats its heads, so all layers share one KV
page layout.

Not supported: images and audio (towers not loaded), MTP / speculative
decoding, prefix caching (the conv states live in per-request runner slots),
LoRA, pipeline or context parallelism, prompt embeddings.

## Known differences

- vLLM's native Inkling chat renderer renders `reasoning_effort` "none" as
  `Thinking effort level: 0.0`, while the checkpoint's `chat_template.jinja`
  renders `0`; an independent float32 reference scores gsm8k strict-match
  0.883 with the jinja rendering and 0.842 with the native one
  (flexible-extract 0.958 vs 0.948).

## Layout

- `config.py`: `TPUInklingConfig`, the config hook (also imported by
  `register()`).
- `model.py`: the decoder (rel-bias attention with per-head q/k RMSNorm, log
  scaling on global layers, four short convs per layer, dense SwiGLU or
  sigmoid-routed MoE with shared sink experts, muP-scaled head) and the
  checkpoint loader; `conv_state.py`: the per-layer conv-state pool.
- `quant.py`: the stacked expert tensors into vllm_torchtpu's NVFP4 and bf16
  MoE methods (w13 de-interleaved, per-expert `scale2`).
- `ops/`: the attention (vectorized XLA over the paged KV cache, with the
  `kernels/rel_bias.py` Pallas kernel), the short conv (`kernels/short_conv.py`:
  a tiled kernel, and for steps of up to 256 tokens one with the state moved
  in place by DMA) and the fp32-accumulate matmul of the router and the head.

## Experimental levers

- W4A8 fused EP (`USE_MOE_FUSED_EP_KERNEL=1 MOE_FUSED_EP_ENABLE_W4A8=1`) does
  not engage as built: the kernel routes with its own top-k and refuses the
  layer's `custom_routing_function`, so the experts stay on the W4A16 GMM. The
  routing is the kernel's (sigmoid + bias top-k, renormalized, times
  `route_scale * global_scale`) up to one factor per token,
  `sum(routed sigmoids) / sum(routed + shared sigmoids)`, applied to the routed
  output: a profile could arm the kernel that way.

Experimental work lives in `experimental/`, which nothing outside it imports.
`experimental/variants.py` lists the variants of each slot (`attention`:
`xla`, `short_conv`: `pallas`, the `ops/` entry points) and
`experimental/profiles.py` the profiles (`baseline`, the default). Nothing
reads a profile at launch yet: the baseline is what runs. Promote a profile
by moving its variants into `variants.py`, adding its plan to `plans.py` and
committing the plan's snapshot; `onboard check-model` must pass before
review.
