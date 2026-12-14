# MiniMax-M2 (`minimax_m2`)

TPU support for the `MiniMaxM2ForCausalLM` architecture
(`model_type: minimax_m2`), served by vLLM's own model class.

## Directory layout

- `model.py`: the architectures this directory serves.
- `qk_norm.py`: the QK RMSNorm over all heads with its tensor-parallel
  all-reduce as plain torch, in place of upstream's opaque
  `minimax_qk_norm_fusion` op (CUDA / Triton kernels), so the compiled TPU
  graph lowers it.
- `patch.py`: installs `qk_norm.forward_qkv` when the architecture loads
  (`platform_activation`, `model_load`). `register()` in `__init__.py` adds it
  to the TPU patch registry at plugin load.
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  checkpoints and their parallel plans as plain data, each plan equal to its
  snapshot. The server does not read them; they record the reviewed serving
  layout for the onboarding checks and campaigns that reproduce it.
- `experimental/`: a sandbox (no experimental variant yet) that nothing outside
  it imports. `kernels/`: model-owned kernels (none yet).

Every other block runs a shared kernel: block-FP8 (128x128) linear layers,
the fused MoE with sigmoid routing and its score-correction bias, ragged paged
attention with partial NeoX RoPE (64 of 128 dims). The checkpoint's MTP layers
are not loaded.

## Supported checkpoints

| variant | checkpoint | plan | serve |
| --- | --- | --- | --- |
| `minimax_m27` | `MiniMaxAI/MiniMax-M2.7` (230B, FP8) | `tp8_ep8` (tpu7x 2x2x1) | TP 8, EP, `--kv-cache-dtype auto` (bf16) |

The model always opens its reply with `<think>`; serve it with
`--reasoning-parser minimax_m2` to return the reasoning apart from the answer.
