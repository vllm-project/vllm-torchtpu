# K2-Horizon (`k2_horizon`)

TPU model directory for IFM's K2-Horizon family (`K2HorizonForCausalLM`,
`model_type: k2_horizon`). The checkpoints ship their config class as remote
code, so serve them with `--trust-remote-code`.

Models:

- [IFM/K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B): dense,
  36 layers, hidden 4096, GQA 32/8, bf16.
- [IFM/K2-Horizon-32B](https://huggingface.co/IFM/K2-Horizon-32B): dense,
  64 layers, hidden 5120, GQA 64/8, bf16 (70 GB of weights).

Both are served at TP8 on one tpu7x 2x2x1 host (`plans.py`): one KV head
per device.

- **Support tier**: `Experimental`

## What the code covers

The dense checkpoints are Llama with one difference: every RMSNorm normalizes
`layernorm_num_groups` equal slices of the hidden state on its own
(`GroupedRMSNorm` in `model.py`, vLLM's `RMSNormGated` with a `group_size`).
`K2HorizonForCausalLM` is vLLM's `LlamaForCausalLM` with those norms.

The larger K2-Horizon checkpoints use features that `config.py` rejects until
they land here, each in the class it changes:

| feature | config field | where it goes |
|---|---|---|
| MoE MLP (sigmoid router, shared experts) | `num_experts`, `mlp_only_layers` | an MoE block next to `LlamaMLP` in `K2HorizonDecoderLayer` |
| MoVA attention (routed value experts) | `mova_num_experts` | an attention class for the sparse layers |
| per-head Q/K norm (one weight per head) | `query_key_norm` | a `LlamaAttention` subclass |
| attention output gate (`silu`, `softplus`) | `attention_gate_func` | the same subclass |
| partial RoPE on interleaved pairs | `rope_head_dim` | the same subclass |

## Directory layout

- `model.py`: `GroupedRMSNorm` and the model.
- `config.py`: the vLLM config hook that rejects the unsupported features.
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variant and parallel plan as data, pinned by snapshots for review; no
  serving code reads them.
- `experimental/`: a sandbox for variants; nothing outside it imports it.
