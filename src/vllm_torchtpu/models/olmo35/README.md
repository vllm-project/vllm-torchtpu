# OLMo 3.5 (`olmo35`)

TPU model directory for Ai2's OLMo 3.5 hybrid models
(`Olmo35ForCausalLM`, `model_type: olmo35`): Kimi Delta Attention on seven of
every eight layers, NoPE full attention with scalable softmax on the rest, and
a latent mixture of experts.

- OLMo 3.5 Small (72.6B total, 4.1B active). No public checkpoint yet. Two
  checkpoint layouts load:
  - weights converted from the MaxText training checkpoint
    (`decoder_block: olmoe3`), `model_type: olmo35`;
  - Ai2's release layout (`Olmo3MoeForCausalLM`, `model_type: olmo3moe`),
    as shipped: its config fields and tensor names are mapped at load time.
    Serve it without `--trust-remote-code`, which would select the config
    class shipped in the checkpoint instead of the TPU one.

- **Support tier**: `Experimental`
- **Owners**: `@sierraisland`, `@wenxindongwork`
- **Tracking issue**:
  [#3956](https://github.com/vllm-project/vllm-torchtpu/issues/3956)

## Directory Layout

- `config.py`: the HF config class (transformers has none for this
  architecture yet), `Olmo3MoeConfig` for Ai2's release config, their
  `AutoConfig` registration, and `TPUOlmo35Config`,
  the vLLM config hook that turns prefix caching off and rejects the features
  the model does not support.
- `model.py`: the model and its checkpoint loader. The KDA, latent-MoE and
  MLP layers are the shared ones in `layers/adapter/` (`kda_attention.py`,
  `latent_moe.py`, `gated_mlp.py`), also used by Kimi K3.

The compile cache key covers the paths in `_RUNTIME_CACHE_KEY_PATHS` plus
every `kernels/` and `ops/` directory under `vllm_torchtpu/models/`, so keep
custom-op bridges and kernel copies in those directories.
