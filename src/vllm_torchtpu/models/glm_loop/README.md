# GLM-Loop (`glm_loop`)

Self-contained TPU model directory for GLM-5.4 / GLM-Loop
([`zai-org/GLM-5.4`](https://huggingface.co/zai-org/GLM-5.4),
[`zai-org/GLM-5.4-FP8`](https://huggingface.co/zai-org/GLM-5.4-FP8),
[`zai-org/GLM-5.4-BF16`](https://huggingface.co/zai-org/GLM-5.4-BF16);
`GlmLoopForCausalLM` / `GlmLoopForConditionalGeneration` / `GlmLoopMTPModel`,
`model_type: glm_loop`, upstream
[vllm-project/vllm#77220](https://github.com/vllm-project/vllm/pull/77220)).

- **Support tier**: `Experimental`
- **DRI**: `@CarmenDong`
- **Owners**: `@CarmenDong`, `@cjx0709`, `@qizzzh`, `@Nanfang-Li`
- **Tracking issue**:
  [#5227](https://github.com/vllm-project/vllm-torchtpu/issues/5227)

## Directory Layout

- `__init__.py`, `entry.py`, `config.py`, `kv_config.py`, `layout.py`,
  `weights.py`, `layers.py`: framework-free plugin registration
  (`MODEL_DIRECTORIES`), import-clean `VerifyAndUpdateConfig` hook
  (`entry.py`), HF config and control-plane hooks (`config.py`), runtime SWA
  KV-cache options (`kv_config.py`), loop layer/weight layout expansion
  (`layout.py`), checkpoint remapping (`weights.py`), and shared loop layers
  (`layers.py`).
- `model.py`, `modeling_generic.py`, `mtp.py`: thin vLLM entrypoint selecting
  the decoder backbone once at `__init__`, clean generic linear bring-up
  backbone, and MTP drafter wiring on TPU.
- `ops/`, `adapter/`: model-scoped JAX/Pallas op implementations and custom-op
  bridges (e.g. `ops/dual_bank_mla.py`, `adapter/dual_bank_mla.py`), hashed by
  `compilation/tpu_compiler.py`.
- `experimental/`: declarative TPU-tuned execution plans (`profiles.py`,
  `variants.py`, `plan.py`, `hooks.py`) and specialized serving backbones
  (Folded PP4×DP4/EP4 Prefill in `modeling_prefill_pp4.py`, `parallel/`,
  `adapter/`, `ops/`).

The compile cache key covers `_RUNTIME_CACHE_KEY_PATHS` plus every `kernels/`,
`ops/`, and `adapter/` directory under `vllm_torchtpu/models/`. Any additional
graph-affecting module or setting enters the key through
`register_compile_cache_key` (`compilation/tpu_compiler.py`) from runner-side
initialization (`experimental/hooks.py:setup_runner`), not from `register()`.
