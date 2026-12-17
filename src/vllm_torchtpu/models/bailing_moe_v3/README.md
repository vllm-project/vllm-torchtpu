# Bailing MoE V3 (`bailing_moe_v3`)

TPU support for inclusionAI's Ling 3.x family (`BailingMoeV3ForCausalLM` and
`BailingMoeV3VLForConditionalGeneration`): hybrid stacks of Kimi delta
attention (KDA) and gated MLA layers with a sigmoid-routed MoE. vLLM's own
model classes serve them; this directory swaps in the TPU KDA core and holds
the family's checkpoints and parallel plans.

- **Support tier**: `Experimental`

## Directory Layout

- `model.py`: the architectures the directory serves.
- `config.py`: `TPUBailingMoeV3Config`, the config hook that rejects layouts the
  TPU path does not implement (Raiden P/D admission, PCP) and fills
  `layer_types` for Hub text configs.
- `attention.py`: `TpuBailingKimiDeltaAttention`, the out-of-tree KDA layer on
  the shared conv1d/GDN TPU kernels.
- `patch.py`: the KDA layer, routing and MLA block-size installs
  (`platform_activation`, `model_load`) and a `plugin_load` backport of vLLM
  main's M-RoPE section default, without which vLLM 0.34.0 cannot parse the
  Ling-3.2 `config.json`s.
- `adapter/routing.py`: sort-free grouped top-k (`TPU_MOE_ROUTER_TOPK=rowmax`),
  selecting the experts vLLM's `grouped_topk` does; installed for Bailing only.
  Under `adapter/` because it is traced into the graph: the TPU compile cache
  key hashes a model directory's `kernels/`, `ops/` and `adapter/`.
- `variants.py`: the supported checkpoints. `plans.py`: their parallel plans,
  each equal to its snapshot under `validation/plan_snapshots/`.
- `experimental/`: profiles chosen with
  `--additional-config '{"model_plan": {"profile": "<name>"}}'`; nothing outside
  it imports it. `kernels/`: model-owned kernels (none yet) and
  `mla_tuned_params.py`, the shared MLA v2 kernel's block sizes for Ling-3.2's
  mixed batches, installed for Bailing only.

## Supported checkpoints

| variant | checkpoint | plan | serve |
| --- | --- | --- | --- |
| `ling_32_flash` | `inclusionAI/Ling-3.2-flash` (560B, FP8) | `tp16_ep16` (tpu7x 2x2x2) | `--language-model-only`, TP 16, EP |
| `ling_32_air` | `inclusionAI/Ling-3.2-air` (124B, FP8) | `tp8_ep8` (tpu7x 2x2x1) | `--language-model-only`, TP 8, EP |

Another checkpoint of the same architecture (Ling-3.1-flash) adds a `VARIANTS`
entry, a plan sized to its weights and that plan's snapshot;
`onboard check-model` must pass.
