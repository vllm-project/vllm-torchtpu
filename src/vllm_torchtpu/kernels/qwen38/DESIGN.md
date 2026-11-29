# Qwen3.8-Flash 8k prefill in JAX (tpu7x 2x2x1, 8 devices)

```
residual (HC 4 streams x 2560)  SP: tokens/8 per device, all HC math local
        |
  HC input mix -> RMSNorm -> x (T/8, 2560)
        |  all-gather tokens (bf16 or fp8)
        v
  mixer, head-parallel (TP8):
    GDN  : 6 v-heads / 2 k-heads per device, chunked delta rule (Pallas)
    QSA  : q38mm baseline kernels (baseline_kernels/), sequence-parallel: all 24 q-heads on
           each device's tokens, replicated KV / indexer caches; SC top-512 over two group
           halves -> keep-list merge -> SC selection bitset -> gated attention: the
           block-sparse tile kernel, or the gathered-KV compact kernel (qsa_compact) when
           the selections scatter over most tiles
        |  reduce-scatter back to SP
  HC inject
        |
  MoE, EP8: 64 experts per device; tokens SP -> dispatch -> gmm (fp8) -> combine
  shared expert: SP-local, overlapped with dispatch
```

Roofline (per 8k chunk, all 48 layers): ~87 TFLOP, ~11 TFLOP and ~15 GB fp8 weights
per device -> ~15-20 ms floor. Baseline served stack: ~122 ms @ ctx~0.
