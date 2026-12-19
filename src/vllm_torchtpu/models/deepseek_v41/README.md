# DeepSeek-V4.1 (`deepseek_v41`)

TPU model directory for the DeepSeek-V4.1 checkpoints (`DeepseekV41ForCausalLM`,
with the DSpark draft `DSparkV41DraftModel`), such as
`deepseek-ai/DeepSeek-V4.1-Flash`.

- **Support tier**: `Experimental`
- **Owners**: `@yuyanpeng-google`, `@fro11o`, `@wenqini`

## Directory Layout

- `experimental/`: the experimental serving track: the model (`v2/`, `common/`),
  its serving policy (`config.py`), runner hooks (`runner_hooks.py`), custom-op
  bridges (`ops/`), layer adapters (`adapter/`) and kernels (`kernels/`).
  Files copied from shared code name their source path and commit in their
  header; graduation merges them back.
- `experimental/{variants,profiles,plan}.py`: the model plan. A profile picks
  the feature values the experimental code and its shared features serve.

## Serving

The serving policy is set per deployment with
`--additional-config '{"deepseek_v41": {"execution": "ced", "moe": "fused_ep_w4a8"}}'`
and the model plan with `"model_plan": {"profile": "<name>"}` in the same
object. `reference` (the default) serves every feature at its default;
`agentx-dp8-ep-dspark` is the agentx benchmark server (one host of 4 TPU v7x
chips, DP8 + EP, DSpark with 5 draft tokens, 1M context).
