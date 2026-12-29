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

`__init__.py` is import-free and registers the model at plugin load
(`models.vllm.register_model_directories`). Hill-climbing work lives under
`experimental/` (Experimental tier: not in the support matrix, must not
change any supported configuration):

- `experimental/model.py`, `attention.py`, `moe.py`, `quant.py`, `dspark.py`:
  TPU model wiring, block-sparse (MSA) attention, MoE layers, `mxfp8` /
  `NVFP4` weight loading, and the DSpark draft.
- `experimental/kernels/`: model-owned JAX/Pallas kernels (MSA attention,
  indexer, selection, DCP candidate merge, 4-bit caches, cache writes).
- `experimental/ops/`: Torch-to-JAX custom op bridges scoped to `minimax_m3`.
- `experimental/kernels/dcp_draft_attention.py` and
  `experimental/ops/dcp_draft_attention.py` hold a DCP-sharded
  sliding-window attention for the DSpark drafter. Nothing in the tier calls
  them yet: the follow-up that shards the draft KV over DCP adds the caller,
  and they are removed if that follow-up is dropped. The drafter's DCP
  attention today is `draft_dcp.MiniMaxCpDraftAttention` (from
  `dspark.make_draft_dcp_attention`), built on `experimental/cp_draft_attention.py`.
  Sizing of the sharded form: with `kv_head_replicas == 1` each rank stores
  all `dcp` KV heads of its group for `1/dcp` of the tokens, as many K/V
  pairs as an unsharded cache of its own head.
- `experimental/hooks.py`: the vLLM config hook (block size, KV cache dtype,
  DCP, speculative decoding checks).
- `experimental/variants.py`, `profiles.py`, `plan.py`: the model plan. The
  default profile is the proven-best served recipe, so `vllm serve` needs no
  extra flags; `--additional-config '{"model_plan": {"profile": "<name>"}}'`
  picks another profile.
- `experimental/settings.py`, `envs.py`: the tier's settings (the served
  reference config's flag names, parsed by `envs`). No environment variable
  is read: the defaults are the served r5 values, and a profile changes
  some (`settings.PROFILE_SETTINGS`).
- `experimental/validation/`: serving configs and the default plan snapshot.

Shared-core hooks it uses: `register_tpu_quant_config`, `TpuOwnedKVCache`,
`register_kv_head_spanning_dcp_architectures`, and the model's
`get_model_all_reduce` (`all_reduce.MiniMaxPallasAllReduce`).

## Serving (Experimental)

TP8 with expert parallelism and the DSpark draft, as the served AgentX
configs run it:

- c32 (r5): `--decode-context-parallel-size 2`, `--kv-cache-dtype
  int4_per_token_head`, KV offload; the default profile `agentx` (its
  settings are `settings.SERVED`).
- c4: the same without KV offload and
  `--additional-config '{"model_plan": {"profile": "agentx-c4"}}'`.
- 4-bit MSA caches come from `--kv-cache-dtype int4_per_token_head` (the
  DSpark draft's KV stays fp8). The `agentx-int4` profile only picks the
  plan's `msa_cache` slot, which no model code reads.

Tests: `tests/models/minimax_m3/experimental/` (microbenchmarks under
`benchmarks/`).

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
