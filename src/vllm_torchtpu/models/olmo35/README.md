# OLMo 3.5 (`olmo35`)

TPU model directory for Ai2's OLMo 3.5 hybrid models: Kimi Delta Attention on
seven of every eight layers, NoPE full attention with scalable softmax on the
rest, and a latent mixture of experts. It loads two checkpoint formats:

- Ai2's release format (`Olmo3MoeForCausalLM`, `model_type: olmo3moe`), as
  is: no `--trust-remote-code`, and the remote code it ships is not used.
- `Olmo35ForCausalLM`, `model_type: olmo35`, converted from the MaxText
  training checkpoint (`decoder_block: olmoe3`).

Models:

- OLMo 3.5 Small (72.6B total, 4.1B active). No public checkpoint yet.

- **Support tier**: `Experimental`
- **Owners**: `@sierraisland`, `@wenxindongwork`
- **Tracking issue**:
  [#3956](https://github.com/vllm-project/vllm-torchtpu/issues/3956)

## Directory Layout

- `config.py`: the HF config classes (transformers has none for this
  architecture yet): `Olmo35Config` and `Olmo3MoeConfig`, which reads Ai2's
  release config into the same fields and rejects settings the model does not
  implement; their `AutoConfig` registration; and `TPUOlmo35Config`, the vLLM
  config hook that turns prefix caching off on the compact layout
  (`TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0`; the unified block pool is the
  default) and rejects the features the model does not support.
- `model.py`: the model and its checkpoint loader, which also renames Ai2's
  release tensor names. The KDA, latent-MoE and
  MLP layers are the shared ones in `layers/adapter/` (`kda_attention.py`,
  `latent_moe.py`, `gated_mlp.py`), also used by Kimi K3.

The compile cache key covers the paths in `_RUNTIME_CACHE_KEY_PATHS` plus
every `kernels/` and `ops/` directory under `vllm_torchtpu/models/`, so keep
custom-op bridges and kernel copies in those directories.
