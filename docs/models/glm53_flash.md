# GLM-5.3-Flash

| | |
|---|---|
| Hugging Face repo | `zai-org/GLM-5.3-Flash` |
| Architecture classes | `Glm5NextForConditionalGeneration`, `Glm5NextForCausalLM`, `Glm5NextMTPModel` (`model_type: glm5_next`) |
| Code | `src/vllm_torchtpu/models/vllm/glm5_next/`, `src/vllm_torchtpu/layers/adapter/custom_ops/glm53_*`, `src/vllm_torchtpu/kernels/glm53_dsa/` |

## Model summary

- **45 decoder layers**: 34 Kimi Delta Attention (KDA, linear attention with a
  fixed-size `[H, 128, 128]` recurrent state and a 4-tap causal short
  convolution) and 11 NoPE Multi-head Latent Attention (MLA) layers (`q_lora_rank=1536`,
  `kv_lora_rank=512`, `qk_nope_head_dim=256`, `qk_rope_head_dim=0`).
- **4-stream Manifold-Constrained Hyper-Connections (mHC)** around every
  attention and FFN sublayer (`hc_mult=4`, 20-step Sinkhorn-Knopp doubly
  stochastic projection), reusing the DeepSeek-V4 Pallas mHC ops with each
  post-sublayer stream update fused into the next pre-collapse.
- **Hybrid FFN schedule**: 3 dense clamped-SwiGLU MLP layers followed by 42
  sparse MoE layers (288 routed FP8 experts, top-8 `noaux_tc` sigmoid routing +
  1 shared FP8 expert, `swiglu_limit=10.0`) on `FusedMoE`.

## Serving on TPU v7x (`TP=8`)

By default (`VLLM_TPU_GLM53_MLA_IMPL=auto`), checkpoints with `index_topk` run
DeepSeek-style sparse attention (`dsa`) and automatically select the `fp8` KV
cache when `--kv-cache-dtype` is left at `auto`:

```bash
vllm serve zai-org/GLM-5.3-Flash   --tensor-parallel-size 8   --mamba-cache-mode align   --max-model-len 200000   --max-num-seqs 64
```

## Sparse attention (`VLLM_TPU_GLM53_MLA_IMPL=dsa`, default)

`VLLM_TPU_GLM53_MLA_IMPL` selects the MLA implementation: `auto` (default,
which selects `dsa` when the checkpoint defines `index_topk` and `absorbed`
otherwise), `dsa` (the checkpoint's DeepSeek-style sparse attention), or
`absorbed` (dense absorbed MLA over the cached latent). Under `dsa`, every MLA
layer loads its `.self_attn.indexer.*` tensors and runs the kpool indexer:

- **Indexer**: `wq_b` / `wk` / `weights_proj` projections, an fp32 head gate,
  a LayerNorm on the key and the gated `index_kpool` (4-token) compression with
  learned position embeddings. Each completed pool is written as a packed FP8
  Index-K record (128 FP8 bytes plus an fp32 scale); the not-yet-complete tail
  tokens wait in a per-block tail ring. Queries are Hadamard-rotated and FP8
  quantized, scored against every visible pool by the packed FP8 MQA kernel
  with an FP32 head reduction (bf16 MXU operands), and the top 512 pools plus
  the trailing tokens are expanded into prefix-packed `[T, 2176]` token rows.
- **Sparse MLA**: the rows feed the NoPE-only sparse MLA kernel
  (`qk_rope_head_dim=0`): a SparseCore gather of the 512-byte FP8 latent rows
  and attention over the 512-wide latent, with no RoPE cache, RoPE query or
  zero rope padding. Sequences of at most `2,051` tokens select every token.
- **Unified `main + aux` pool**: sparse MLA and KDA layers share the unified
  block pool at `block_size=1024` (TP=8; 2048 at TP=4). Each region is backed
  by two owners whose pages add up to the unified block page:

  | owner | MLA block | KDA block |
  |---|---|---|
  | `main` (1024 rows of 512 B) | FP8 latent, one row per token | fp32 recurrent state |
  | `aux` (74 rows with MTP `k=3`, 72 without) | 256 Index-K records (66 rows), then the tail ring | fp32 short-conv state |

- **Compile buckets**: token buckets are multiples of 16 for the sparse MLA
  kernel; the SparseCore gather steps its atoms per batch down to a divisor of
  every bucket.

## Limitations

- **Dense causal MLA (`absorbed`)**: setting `VLLM_TPU_GLM53_MLA_IMPL=absorbed`
  skips the checkpoint's `.self_attn.indexer.*` tensors and runs dense causal
  absorbed MLA. Outputs match the sparse indexer while a sequence fits in its
  top-k budget (`<= 2,051` tokens); longer sequences attend over all prior tokens.
- **`dsa` restrictions**: decode and prefill context parallelism (DCP/PCP),
  KV transfer connectors, the block-major pool and masked-dense routing are not
  supported. Pipeline parallelism needs a sparse MLA layer on every stage: the
  default partitions at PP=2, 4 and 8 qualify, while PP=16 or a custom
  `VLLM_PP_LAYER_PARTITION` that leaves a stage with only KDA layers is
  rejected at startup.
- **Text-only VLM wrapper**: `Glm5NextForConditionalGeneration` skips multimodal
  vision-tower checkpoint weights and serves text inputs only.
- **Unsupported features**: Dynamic EPLB (`--enable-eplb`) and disaggregated KV
  transfer connectors over the unified KV+KDA pool are rejected at startup.
