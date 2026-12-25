# MiniMax-M3.1-Flash (`minimax_m3`)

Self-contained TPU model directory for
[`MiniMaxAI/MiniMax-M3.1-Flash`](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)
(`MiniMaxM3SparseForConditionalGeneration` / `MiniMaxM3SparseForCausalLM`,
`model_type: minimax_m3_vl`).

- **Support tier**: `Experimental`
- **Owners**: `@DRZDONG`, `@caojx-google`, `@qizzzh`
- **Tracking issue**:
  [#2765](https://github.com/vllm-project/vllm-torchtpu/issues/2765)

## Directory Layout

- `model.py`, `attention.py`, `moe.py`, `quant.py`: TPU model wiring,
  block-sparse attention, MoE layers, and `mxfp8` / `NVFP4` weight loading.
- `kernels/`: model-owned copies of specialized JAX/Pallas kernels (each file
  records its upstream reference path and commit hash in its header).
- `ops/`: Torch-to-JAX custom op bridges scoped to `minimax_m3`.
- `hooks.py`, `settings.py`: shared-core interface hooks and model-scoped
  configuration.
- `validation/`: serving configs, golden checks, and accuracy/performance
  baselines.
- `experimental/`: hill-climbing code, not in the support matrix.
  `experimental/kernels/dcp_draft_attention.py` and
  `experimental/ops/dcp_draft_attention.py` hold the DCP-sharded
  sliding-window attention of the DSpark drafter. Caller: the drafter's
  `MiniMaxDraftDcpAttention` (#3136). They are removed if #3136 drops the
  DCP-sharded draft KV. Sizing: with `kv_head_replicas == 1` each rank stores
  all `dcp` KV heads of its group for `1/dcp` of the tokens, as many K/V
  pairs as an unsharded cache of its own head.

The compile cache key covers the paths in `_RUNTIME_CACHE_KEY_PATHS` plus
every `kernels/`, `ops/` and `adapter/` directory under `vllm_torchtpu/models/`, so keep
custom-op bridges and kernel copies in those directories. Another file the graphs
depend on, or a model setting that changes a graph, enters the key through
`register_compile_cache_key` (`compilation/tpu_compiler.py`), called from
runner-side code that runs before the first compile, such as the runner's
`__init__`, not from `register()`.

## Coordination

Check and claim work items on
[#2765](https://github.com/vllm-project/vllm-torchtpu/issues/2765) before
starting bring-up or optimization work. Changes that require hooks in shared
core directories (`runner/`, `platforms/`, `layers/`) must land first as
standalone shared PRs.
