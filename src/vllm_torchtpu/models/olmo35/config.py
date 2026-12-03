# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""HF config for Ai2's OLMo 3.5 hybrid KDA / attention / latent-MoE models.

transformers has no class for this architecture yet. The fields mirror the
MaxText `decoder_block: olmoe3` configs; the defaults are OLMo 3.5 Small
(72.6B total, 4.1B active).

Ai2's release checkpoints carry a config with other field names
(`model_type: olmo3moe`); `Olmo3MoeConfig` reads it as an `Olmo35Config`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from transformers import PretrainedConfig
from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class Olmo35Config(PretrainedConfig):
    model_type = "olmo35"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 100352,
        hidden_size: int = 1536,
        num_hidden_layers: int = 40,
        # Full attention (every `full_attention_interval`-th layer): GQA,
        # NoPE, per-head QK RMSNorm, scalable softmax, sigmoid output gate.
        num_attention_heads: int = 8,
        num_key_value_heads: int = 4,
        head_dim: int = 256,
        full_attention_interval: int = 8,
        use_scalable_softmax: bool = True,
        # Kimi Delta Attention on every layer that is not full attention.
        linear_num_heads: int = 8,
        linear_key_head_dim: int = 256,
        linear_value_head_dim: int = 512,
        linear_conv_kernel_dim: int = 4,
        # beta = linear_beta_scale * sigmoid(b); 2.0 is OLMo-core's
        # allow_neg_eigval.
        linear_beta_scale: float = 2.0,
        linear_norm_eps: float = 1e-5,
        # FFN: the first `first_k_dense_replace` layers are dense SwiGLU of
        # width `intermediate_size`; the rest run a shared SwiGLU expert plus
        # routed experts in a `moe_latent_size` latent space.
        intermediate_size: int = 12288,
        first_k_dense_replace: int = 1,
        shared_expert_intermediate_size: int = 3072,
        moe_intermediate_size: int = 3072,
        moe_latent_size: int = 768,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        # Top-k softmax weights are renormalized and then multiplied by this
        # (OLMo-core rescales them to sum to top_k).
        routed_scaling_factor: float | None = None,
        hidden_act: str = "silu",
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 65536,
        tie_word_embeddings: bool = False,
        layer_types: list[str] | None = None,
        **kwargs,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.full_attention_interval = full_attention_interval
        self.use_scalable_softmax = use_scalable_softmax
        self.linear_num_heads = linear_num_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_beta_scale = linear_beta_scale
        self.linear_norm_eps = linear_norm_eps
        self.intermediate_size = intermediate_size
        self.first_k_dense_replace = first_k_dense_replace
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.routed_scaling_factor = (
            float(num_experts_per_tok)
            if routed_scaling_factor is None
            else routed_scaling_factor
        )
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        if layer_types is None:
            # MaxText: full attention where (layer + 1) % interval == 0.
            layer_types = [
                "full_attention"
                if (i + 1) % full_attention_interval == 0
                else "linear_attention"
                for i in range(num_hidden_layers)
            ]
        if len(layer_types) != num_hidden_layers:
            raise ValueError("layer_types needs one entry per layer")
        unknown = sorted(set(layer_types) - {"full_attention", "linear_attention"})
        if unknown:
            raise ValueError(
                f"Unknown layer_types {unknown}; expected 'full_attention' or "
                "'linear_attention'"
            )
        self.layer_types = layer_types
        if tie_word_embeddings:
            # The model has its own lm_head and the loader has no tied path.
            raise ValueError("OLMo 3.5 does not support tie_word_embeddings=True")
        super().__init__(**kwargs)
        self.tie_word_embeddings = tie_word_embeddings


# Fields of Ai2's release config that differ from an Olmo35Config field in
# name only.
_RELEASE_RENAMED_FIELDS = {
    "dense_mlp_intermediate_size": "intermediate_size",
    "latent_moe_dim": "moe_latent_size",
    "n_routed_experts": "num_experts",
    "scalable_softmax": "use_scalable_softmax",
}

# Release settings the TPU model has one implementation of, with the value it
# implements. Any other value is rejected instead of silently ignored.
_RELEASE_FIXED_FIELDS = {
    "use_peri_ln": True,
    "embed_norm": True,
    "use_rope": False,
    "gating_function": "softmax",
    "original_num_experts_per_tok": None,
    "attention_gate_type": "elementwise",
    "attention_bias": False,
    "use_head_qk_norm": True,
    "qk_norm_per_head_gains": True,
    "latent_moe_bias": False,
    "latent_moe_up_proj_input_norm": False,
}


def _from_release_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """`Olmo35Config` arguments for the fields of an Ai2 release config.

    Only the release-only fields are translated, so a config that already
    uses the `Olmo35Config` names (e.g. one saved from an `Olmo3MoeConfig`)
    passes through unchanged. Fields the model does not read, such as the
    training-time `emo_*` ones, stay on the config as plain attributes.

    Raises:
        ValueError: The release config asks for something the TPU model does
            not implement.
    """
    fields = dict(fields)
    unsupported = {
        name: fields[name]
        for name, implemented in _RELEASE_FIXED_FIELDS.items()
        if name in fields and fields[name] != implemented
    }
    if unsupported:
        raise ValueError(
            f"OLMo 3.5 on TPU does not implement {unsupported}; it implements "
            f"{ {name: _RELEASE_FIXED_FIELDS[name] for name in unsupported} }"
        )
    for name in _RELEASE_FIXED_FIELDS:
        fields.pop(name, None)
    for release_name, name in _RELEASE_RENAMED_FIELDS.items():
        if release_name in fields:
            fields[name] = fields.pop(release_name)

    if "linear_num_key_heads" in fields or "linear_num_value_heads" in fields:
        key_heads = fields.pop("linear_num_key_heads", None)
        value_heads = fields.pop("linear_num_value_heads", None)
        if key_heads is None or key_heads != value_heads:
            raise ValueError(
                "OLMo 3.5 on TPU needs as many KDA value heads as key heads; got "
                f"linear_num_key_heads={key_heads}, "
                f"linear_num_value_heads={value_heads}"
            )
        fields["linear_num_heads"] = key_heads
    if "linear_allow_neg_eigval" in fields:
        # beta = 2 * sigmoid(b) lets the delta-rule transition have negative
        # eigenvalues; without it beta = sigmoid(b).
        fields["linear_beta_scale"] = (
            2.0 if fields.pop("linear_allow_neg_eigval") else 1.0
        )
    if "dense_layers_indices" in fields:
        dense = list(fields.pop("dense_layers_indices"))
        if dense != list(range(len(dense))):
            raise ValueError(
                "OLMo 3.5 on TPU supports dense FFN layers only as the first "
                f"layers of the model; got dense_layers_indices={dense}"
            )
        fields["first_k_dense_replace"] = len(dense)
    if "normalize_expert_weights" in fields or "restore_weight_scale" in fields:
        # The release router L`normalize_expert_weights`-normalizes the top-k
        # weights, then multiplies them by top_k under `restore_weight_scale`.
        norm = fields.pop("normalize_expert_weights", None)
        restore = fields.pop("restore_weight_scale", False)
        if norm != 1.0:
            raise ValueError(
                "OLMo 3.5 on TPU renormalizes the top-k router weights to sum "
                f"to one (normalize_expert_weights=1.0); got {norm}"
            )
        if not restore:
            fields["routed_scaling_factor"] = 1.0
        # Otherwise Olmo35Config's default applies: top_k.
    hidden_size = fields.get("hidden_size", 1536)
    if "embed_scale" in fields:
        embed_scale = fields.pop("embed_scale")
        if not math.isclose(embed_scale, math.sqrt(hidden_size), rel_tol=1e-6):
            raise ValueError(
                "OLMo 3.5 on TPU scales the token embedding by sqrt(hidden_size)"
                f" = {math.sqrt(hidden_size)}; got embed_scale={embed_scale}"
            )
    if "attention_hidden_size" in fields:
        attention_hidden_size = fields.pop("attention_hidden_size")
        heads = fields.get("num_attention_heads", 8) * fields.get("head_dim", 256)
        if attention_hidden_size != heads:
            raise ValueError(
                f"attention_hidden_size={attention_hidden_size} is not "
                f"num_attention_heads * head_dim = {heads}"
            )
    return fields


class Olmo3MoeConfig(Olmo35Config):
    """Ai2's release config (`model_type: olmo3moe`), read as an `Olmo35Config`.

    The release checkpoints name `configuration_olmo3moe.Olmo3MoeConfig` in
    `auto_map`. With this class registered, `AutoConfig` resolves the model
    type locally, so they load without `--trust-remote-code`. The release
    settings `attention_gate_full_precision` and `moe_use_core_numerics`
    (float32 gate and expert activation in Ai2's reference code) are accepted
    and not acted on: the TPU model computes both in the model dtype.
    """

    model_type = "olmo3moe"

    def __init__(self, **kwargs) -> None:
        super().__init__(**_from_release_fields(kwargs))


def _register_config(config_class: type[Olmo35Config]) -> bool:
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    try:
        registered = CONFIG_MAPPING[config_class.model_type]
    except KeyError:
        AutoConfig.register(config_class.model_type, config_class)
        return True
    if registered is config_class:
        # `register_models()` can run more than once per process.
        return True
    logger.warning(
        "model_type %r is already registered to %s.%s; not registering the TPU %s.",
        config_class.model_type,
        registered.__module__,
        registered.__qualname__,
        config_class.__qualname__,
    )
    return False


def register_olmo35_config() -> bool:
    """Make `AutoConfig` (and so vLLM) resolve `model_type: olmo35` and Ai2's
    release `model_type: olmo3moe`.

    Runs for every model at plugin load, so a clash (e.g. a transformers
    release that ships its own `olmo35` config) logs and skips instead of
    failing every model. The OLMo 3.5 model itself then refuses a config that
    is not `Olmo35Config` (`model._config`). Returns whether ours are in place.
    """
    in_place = [_register_config(cls) for cls in (Olmo35Config, Olmo3MoeConfig)]
    return all(in_place)


class TPUOlmo35Config(VerifyAndUpdateConfig):
    """Reject or turn off what the TPU OLMo 3.5 model does not support yet."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        from vllm_torchtpu.gdn_pool_layout import (
            unified_kv_layout_enabled_for_architecture,
        )

        # The KDA state lives in per-layer slot arrays, not the unified pool,
        # so it cannot be prefix-cached. The platform would otherwise demand
        # the unified pool for a hybrid model with prefix caching on.
        cache_config = vllm_config.cache_config
        if cache_config.enable_prefix_caching:
            logger.warning(
                "OLMo 3.5 on TPU does not support prefix caching; turning it "
                "off. Pass --no-enable-prefix-caching to silence this."
            )
            cache_config.enable_prefix_caching = False
        if unified_kv_layout_enabled_for_architecture(
            vllm_config.model_config.architecture
        ):
            raise NotImplementedError(
                "OLMo 3.5 on TPU has no unified-pool KDA path; set "
                "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0."
            )
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                "OLMo 3.5 on TPU has no speculative decoding; remove "
                "--speculative-config."
            )
        kv_transfer = vllm_config.kv_transfer_config
        if kv_transfer is not None and kv_transfer.kv_connector != (
            "DecodeBenchConnector"
        ):
            raise NotImplementedError(
                "OLMo 3.5 on TPU supports no KV connector except "
                f"DecodeBenchConnector (got {kv_transfer.kv_connector}); remove "
                "--kv-transfer-config."
            )
        parallel = vllm_config.parallel_config
        if (
            parallel.prefill_context_parallel_size > 1
            or parallel.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "OLMo 3.5 on TPU has no context parallelism; set "
                "--prefill-context-parallel-size 1 and "
                "--decode-context-parallel-size 1."
            )
