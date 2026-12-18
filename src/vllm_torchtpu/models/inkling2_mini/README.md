# inkling_2_mini: thinkingmachines/Inkling-2-Mini on vllm-torchtpu

TPU model directory for
[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(`Inkling2LoopForConditionalGeneration`: a looped Inkling2 with NVFP4 / MXFP8
routed experts), served text-only by
`model.py:Inkling2LoopForConditionalGeneration`.

- **Support tier**: `Experimental`
- **Owners**: TBD
- **Tracking issue**: TBD

## Supported

The `default` variant ([variants.py](variants.py)) with the plans in
[plans.py](plans.py), each pinned by a snapshot under
`validation/plan_snapshots/`: TP8 + EP8 on a tpu7x `2x2x1` (8 devices: one of
the 8 KV heads, 3 of the 24 query heads and 16 of the 128 experts per
device), bf16 activations.

    vllm serve <checkpoint> --tensor-parallel-size 8 --enable-expert-parallel \
        --no-enable-prefix-caching --max-model-len 8192 \
        --max-num-batched-tokens 8192 --max-num-seqs 32

The checkpoint's `config.json` declares a ModelOpt NVFP4 stub; its real
precisions are in `hf_quant_config.json` (`quant_method: inkling2`), which
`TPUInkling2LoopConfig` loads and serves as `inkling2_loop`. Do not pass
`--quantization`.

The loop: layers 6-17 run three passes with shared weights, so a token visits
48 layers. Each visit owns a KV cache (40 with a 1024-token window, 8 full)
and a conv-state slot. A `text_config` without `loop_config` is served as a
plain stack (each layer once), for test models cut from the checkpoint.

Attention runs a Pallas ragged paged-attention kernel with the relative bias
and sink (`kernels/rel_sink_attention.py`) over the paged KV cache of a stock
`Attention` layer; `ops/attention.py` keeps the XLA reference it is tested
against. Each layer input's block attention residual, loop message gates
and RMSNorms run as one Pallas kernel (`kernels/attn_res_mix.py`, through
`ops/attn_res.py`) on every bucket. On a row-half step the second half's
input kernel also sums the residual add's terms (h + attention + MoE
output) and returns the sum.
Sampling defaults to vocabulary-parallel (`tpu_vocab_parallel_sampling`
`"all"`, set by `TPUInkling2LoopConfig` unless the launch passes a mode): each
rank samples from its LM-head shard and only per-row pairs cross TP.
The TP all-reduces of decode-sized activations run a Pallas all-reduce
(`kernels/direct_all_reduce.py`, installed by `ops/all_reduce.py` through the
runner's model all-reduce hook); prefill chunks keep XLA's.

Not supported: images (the vision tower is not loaded), MTP / speculative
decoding, prefix caching (the conv states live in per-request runner slots),
LoRA, pipeline or context parallelism, prompt embeddings, EPLB.

## Layout

- `config.py`: `TPUInkling2LoopConfig`, the config hook (also imported by
  `register()`); `hf_config.py`: the HF config classes (`model_type:
  inkling2_loop` / `inkling2_loop_text`), registered by
  `models/vllm.register_models()`.
- `quant.py`: the checkpoint format: bf16 linears, NVFP4 experts on the TPU
  NVFP4 GMM method, MXFP8 experts on the FP8 GMM path (exact).
- `model.py`: the looped decoder (block attention residuals, loop messages,
  rel-bias + sink attention, short convs, sigmoid-routed MoE with the
  softcapped SwiGLU), the per-visit cache owners and the checkpoint loader;
  `conv_state.py`: the conv-state pool of one visit.
- `ops/`: the attention, short-conv, attention-residual and fp32-logit
  unembedding ops.

Experimental work lives in `experimental/`, which nothing outside it imports.
Select an experimental profile at launch, never with a new environment
variable:

    vllm serve thinkingmachines/Inkling-2-Mini --additional-config '{"model_plan": {"profile": "<name>"}}'

`experimental/variants.py` lists the variants of each slot (`attention`:
`pallas_kernel`, the `ops/attention.py` entry) and `experimental/profiles.py`
the profiles, each picking one variant per slot (`baseline`, the default).
Promote a profile by moving its variants into `variants.py`, adding its plan
to `plans.py` and committing the plan's snapshot; `onboard check-model` must
pass before review.
