# MiniMax M3 (`minimax_m3`)

TPU model directory for the MiniMax M3 family
(`MiniMaxM3SparseForConditionalGeneration` / `MiniMaxM3SparseForCausalLM`,
`model_type: minimax_m3_vl`), e.g.
[`MiniMaxAI/MiniMax-M3`](https://huggingface.co/MiniMaxAI/MiniMax-M3) (bf16).
Only the text model is served; the vision tower's weights are skipped.

- **Support tier**: `Experimental`
- **Owners**: `@DRZDONG`, `@caojx-google`, `@qizzzh`
- **Tracking issue**:
  [#2765](https://github.com/vllm-project/vllm-torchtpu/issues/2765)

## Directory Layout

- `__init__.py`: import-free `register()` (architectures, config hook and the
  swigluoai_uninterleave patch).
- `config.py`: the text-config fields under both config schemas (the
  checkpoint's and transformers' `MiniMaxM3VLTextConfig`) and the config
  hook that refuses unsupported settings.
- `model.py`: decoder layers, dense SwiGLU-OAI MLPs, sigmoid-routed MoE with
  a shared expert (vLLM's fused MoE layer); its w13 is `[all gates; all ups]`
  (`activation="swigluoai_uninterleave"`), unlike gpt-oss's interleaved
  layout.
- `adapter/quantization.py`, `patch.py`: the unquantized MoE kernel's
  `swigluoai_uninterleave` handling, installed only for this architecture
  (`patch.py`, via `register()`) so the shared
  `layers/adapter/quantization/unquantized.py` stays unmodified for every
  other model. Lives under `adapter/` (not loose in the directory) so the TPU
  compile-cache key, which hashes `kernels/`, `ops/` and `adapter/` under
  every model directory, covers it.
- `attention.py`: per-head Gemma QK norm, partial NeoX RoPE and, on sparse
  layers, the lightning indexer.
- `kernels/msa.py`: MiniMax Sparse Attention (top-k block selection and
  block-sparse attention) in plain JAX; `ops/msa.py` is its Torch bridge.
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variant and parallel plans; `experimental/` is the sandbox (nothing outside
  it imports it).

## How sparse layers run

`attn` (the TPU paged attention) writes K/V and computes dense causal
attention. A token whose context holds at most `topk_blocks` sparse blocks
selects all of them, so its MSA output is the dense one; the MSA op writes
the index keys into `index_cache`'s pool (same spec and block table as
`attn`) and recomputes only the other tokens over their selected blocks.

Costs of this layout, for later work: `index_cache` is a full attention pool
that stores one `head_dim` key per token, so with one KV head per device half
of it is unused and each sparse layer takes twice the KV memory of `attn`; and
`attn` computes the dense output for every token, also those MSA recomputes.
MSA reads head-along-sublane KV pages whose page divides the 128-token sparse
block, so serve with `--block-size 128` and the default KV cache layout.

## Serving

```bash
vllm serve MiniMaxAI/MiniMax-M3 --tensor-parallel-size 8 \
    --data-parallel-size 2 --enable-expert-parallel --block-size 128
```

on tpu7x 2x2x2 (plan `tp8_dp2_ep16`). Supported: bf16 weights and KV cache;
no speculative decoding, pipeline or context parallelism yet.

The compile cache key covers every `kernels/`, `ops/` and `adapter/`
directory under `vllm_torchtpu/models/`, so keep custom-op bridges and kernel
copies in those directories.

## Coordination

Check and claim work items on
[#2765](https://github.com/vllm-project/vllm-torchtpu/issues/2765) before
starting bring-up or optimization work. Changes that require hooks in shared
core directories (`runner/`, `platforms/`, `layers/`) must land first as
standalone shared PRs.
