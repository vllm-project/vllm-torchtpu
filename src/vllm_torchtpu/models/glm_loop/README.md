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

- `__init__.py`, `entry.py`, `config.py`, `kv_config.py`, `layout.py`:
  framework-free plugin registration (`MODEL_DIRECTORIES`), import-clean
  `VerifyAndUpdateConfig` hook (`entry.py`), HF config and control-plane hooks
  (`config.py`), runtime SWA KV-cache options (`kv_config.py`), and loop
  layer/weight layout expansion (`layout.py`).
- `model.py`, `mtp.py`: Loop Transformer decoder and MTP drafter wiring on TPU.
- `ops/`: model-scoped JAX/Pallas op implementations and custom-op bridges
  (e.g. `ops/dual_bank_mla.py`), hashed by `compilation/tpu_compiler.py`
  alongside `kernels/` and `adapter/`.
- `adapter/`: model-owned dual-bank MLA attention adapter and runner bridges
  (e.g. `adapter/dual_bank_mla.py`).
- `kernels/` *(planned)*: model-owned specialized JAX/Pallas kernels for
  post-bring-up optimizations (each copied file records its source path and
  commit hash in its header per R-3.2).
- `experimental/` *(optional / planned)*: opt-in performance experiments
  isolated from the core model layers.

The compile cache key covers `_RUNTIME_CACHE_KEY_PATHS` plus every `kernels/`,
`ops/`, and `adapter/` directory under `vllm_torchtpu/models/`. Any additional
graph-affecting module or setting enters the key through
`register_compile_cache_key` (`compilation/tpu_compiler.py`) from runner-side
initialization, not from `register()`.

## Coordination

Check and claim work items on
[#5227](https://github.com/vllm-project/vllm-torchtpu/issues/5227) before
starting bring-up or optimization work. Changes that require hooks or shared
primitives in core directories (`runner/`, `platforms/`, `layers/`,
`distributed/`) land first as standalone shared PRs.
