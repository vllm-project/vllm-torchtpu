# GLM-Loop (`glm_loop`)

Self-contained TPU model directory for GLM-Loop
(`GlmLoopForCausalLM` / `GlmLoopForConditionalGeneration` / `GlmLoopMTPModel`,
`model_type: glm_loop`, upstream vLLM PR #77220).

- **Support tier**: `Experimental`
- **DRI**: `@CarmenDong`
- **Owners**: `@CarmenDong`, `@cjx0709`, `@qizzzh`, `@Nanfang-Li`
- **Tracking issue**:
  [#5227](https://github.com/vllm-project/vllm-torchtpu/issues/5227)

## Directory Layout

- `__init__.py`, `config.py`, `kv_config.py`, `layout.py`, `patch.py`:
  framework-free plugin registration (`MODEL_DIRECTORIES`), HF config and
  `VerifyAndUpdateConfig` hook, loop layer/weight layout, and control-plane
  patches.
- `model.py`, `mtp.py`: Loop Transformer decoder and MTP drafter wiring on TPU.
- `layers/`: pure PyTorch/vLLM layer modules (no direct JAX/Pallas imports).
- `ops/`: pure stateless PyTorch ops.
- `adapter/`: model-owned dual-bank MLA and runner hook bridges.
- `kernels/`: model-owned specialized JAX/Pallas kernels (each copied file
  records its source path and commit hash in its header per R-3.2).
- `experimental/`: opt-in performance experiments isolated from the core model
  layers.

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
