# MiniMax-M3.1-Flash (`minimax_m3`)

Self-contained TPU model directory for
[`MiniMaxAI/MiniMax-M3.1-Flash`](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)
(`MiniMaxM3SparseForConditionalGeneration` / `MiniMaxM3SparseForCausalLM`,
`model_type: minimax_m3_vl`).

- **Support tier**: `Experimental`
- **Owners**: see `.github/CODEOWNERS`
- **Tracking issue**:
  [#2765](https://github.com/vllm-project/vllm-torchtpu/issues/2765)

## Directory Layout

The model is Experimental tier, so its whole implementation lives in
`experimental/`. This outer directory only holds the import-free entry point
(`__init__.py`: `_ARCHITECTURES` and `register()`, which imports
`experimental` lazily) and this README. Graduating a piece to the Supported
side is a `git mv` out of `experimental/` plus a plan flip.

- `experimental/model.py`, `attention.py`, `moe.py`, `quant.py`, `dspark.py`:
  TPU model wiring, block-sparse (MSA) attention, MoE layers, `mxfp8` /
  `NVFP4` weight loading, and the DSpark draft model.
- `experimental/kernels/`: model-owned JAX/Pallas kernels.
- `experimental/ops/`: Torch-to-JAX custom op bridges scoped to `minimax_m3`.
- `experimental/hooks.py`: shared-core interface hooks (config hook).
- `experimental/validation/`: serving configs and baselines.

## Profiles

Implementation choices and tuning values are plan slots
(`experimental/variants.py`), grouped into profiles
(`experimental/profiles.py`) and resolved by `experimental/plan.py`. Every
profile pins every slot. Pick one with:

```
--additional-config '{"model_plan": {"profile": "agentx-disagg-decode"}}'
```

| Profile | Use |
| --- | --- |
| `default` | Defaults of the former `TPU_MINIMAX_M3_*` variables |
| `agentx-disagg-prefill` | PD disaggregation, prefill server |
| `agentx-disagg-decode` | PD disaggregation, decode server |
| `agentx-mixed` | Mixed (non-disaggregated) server |

The `TPU_MINIMAX_M3_*` environment variables are gone; if one is still set
at startup, one WARNING names it and says it is ignored. Shared (non-MiniMax)
`TPU_*` variables are unchanged.

## Imports

One-way: nothing outside `experimental/` imports it, except this package's
`register()` (lazily). Experimental code may import shared code.

The compile cache key covers the paths in `_RUNTIME_CACHE_KEY_PATHS`
(`compilation/tpu_compiler.py`), which list `experimental/kernels/` and the
SP custom-op bridges, so keep kernel copies and op bridges there.

## Coordination

Check and claim work items on
[#2765](https://github.com/vllm-project/vllm-torchtpu/issues/2765) before
starting bring-up or optimization work. Changes that require hooks in shared
core directories (`runner/`, `platforms/`, `layers/`) land as separate,
default-off hook commits.
