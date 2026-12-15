# MiniMax-M2 / M2.5 tests (`tests/models/minimax_m25`)

CPU tests for `src/vllm_torchtpu/models/minimax_m25/`:

- Model directory registration (`MiniMaxM2ForCausalLM` resolves to
  `vllm_torchtpu.models.minimax_m25.model.MiniMaxM2ForCausalLM`).
- `MiniMaxM2Attention.forward` traced under `torch.compile(backend="eager",
  fullgraph=True)` against an eager reference with full-width Q/K RMSNorm
  before partial RoPE.
- `qk_rms_norm_tp` across TP sizes 1, 2, 4, and 8 and replicated KV heads at TP=16,
  verifying the float32 `[tokens, 2]` collective input per rank and reducing
  the captured inputs.
- `MiniMaxM2ForCausalLM.load_weights` on a tiny FP8 block-quantized model
  covering stacked `q_proj`/`k_proj`/`v_proj` weights and `weight_scale_inv`,
  MoE experts/router/bias, and MTP layer dropping (`num_mtp_modules > 0` and
  `num_mtp_modules == 0`).
