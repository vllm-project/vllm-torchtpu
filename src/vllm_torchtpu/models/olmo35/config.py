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
"""HF configs for Ai2's OLMo 3.5 hybrid KDA / attention / latent-MoE models.

transformers has no class for this architecture yet. `Olmo35Config`'s fields
mirror the MaxText `decoder_block: olmoe3` configs; its defaults are OLMo 3.5
Small (72.6B total, 4.1B active). `Olmo3MoeConfig` reads Ai2's release format
(`model_type: olmo3moe`) into the same fields.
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


# Defaults of Ai2's `Olmo3MoeConfig` (`configuration_olmo3moe.py`, shipped with
# the release checkpoint) for the fields `Olmo3MoeConfig` reads, so a field a
# config.json leaves out means what it means to Ai2's code.
_AI2_DEFAULTS: dict[str, Any] = {
    "vocab_size": 50304,
    "hidden_size": 4096,
    "attention_hidden_size": 4096,
    "head_dim": None,
    "dense_mlp_intermediate_size": 11008,
    "moe_intermediate_size": 2048,
    "shared_expert_intermediate_size": 2048,
    "n_routed_experts": 64,
    "num_experts_per_tok": 4,
    "original_num_experts_per_tok": None,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": None,
    "hidden_act": "silu",
    "restore_weight_scale": True,
    "max_position_embeddings": 2048,
    "rms_norm_eps": 1e-5,
    "scalable_softmax": False,
    "linear_num_key_heads": None,
    "linear_num_value_heads": None,
    "linear_key_head_dim": None,
    "linear_value_head_dim": None,
    "linear_conv_kernel_dim": 4,
    "linear_allow_neg_eigval": False,
    "linear_norm_eps": 1e-5,
    "latent_moe_dim": None,
    "layer_types": None,
    "dense_layers_indices": None,
    "embed_scale": 1.0,
}

# Ai2 settings the TPU model implements one way only:
# name -> (Ai2's default, the value the TPU model implements).
_AI2_FIXED: dict[str, tuple[Any, Any]] = {
    "gating_function": ("softmax", "softmax"),
    "normalize_expert_weights": (1.0, 1.0),
    "use_rope": (True, False),
    "attention_gate_type": (None, "elementwise"),
    "attention_bias": (False, False),
    "use_head_qk_norm": (False, True),
    "qk_norm_per_head_gains": (False, True),
    "use_peri_ln": (False, True),
    "embed_norm": (False, True),
    "latent_moe_bias": (False, False),
    "latent_moe_up_proj_input_norm": (False, False),
}

# Fields Ai2's defaults leave unset that the TPU model needs.
_AI2_REQUIRED = (
    "layer_types",
    "latent_moe_dim",
    "shared_expert_intermediate_size",
    "linear_num_key_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
)


class Olmo3MoeConfig(Olmo35Config):
    """Ai2's release config for OLMo 3.5 (`model_type: olmo3moe`).

    Reads the fields of Ai2's `Olmo3MoeConfig`, which the checkpoint ships as
    remote code, into `Olmo35Config`'s, so the checkpoint loads without
    `--trust-remote-code`. Raises `ValueError` for settings the TPU model
    does not implement (sliding-window or RoPE attention, sigmoid routing,
    non-latent MoE, ...). Fields that only change training or the reference
    implementation's rounding (`moe_use_core_numerics`, `emo_*`,
    `global_load_balancing`, `attention_gate_full_precision`) are kept as
    attributes and not used.
    """

    model_type = "olmo3moe"
    # Ai2's defaults alternate sliding-window and full attention, which this
    # class rejects, so transformers must not build a default instance to diff
    # against in `to_diff_dict()`.
    has_no_defaults_at_init = True

    def __init__(self, **kwargs) -> None:
        values = {name: kwargs.pop(name, d) for name, d in _AI2_DEFAULTS.items()}
        for name, (default, supported) in _AI2_FIXED.items():
            value = kwargs.get(name, default)
            if value != supported:
                raise ValueError(
                    f"OLMo 3.5 on TPU needs {name}={supported!r}; got {value!r}"
                )
        for name in _AI2_REQUIRED:
            if values[name] is None:
                raise ValueError(f"OLMo 3.5 on TPU needs {name} set")
        if "sliding_attention" in values["layer_types"]:
            raise ValueError(
                "OLMo 3.5 on TPU has no sliding-window attention layers; "
                f"got layer_types {values['layer_types']}"
            )
        # Applies only to sliding_attention layers, rejected above. vLLM would
        # read it as a window for every attention layer.
        kwargs.pop("sliding_window", None)
        key_heads = values["linear_num_key_heads"]
        value_heads = values["linear_num_value_heads"]
        if value_heads is not None and value_heads != key_heads:
            raise ValueError(
                "OLMo 3.5 on TPU needs as many KDA value heads as key heads; got "
                f"linear_num_key_heads={key_heads}, "
                f"linear_num_value_heads={value_heads}"
            )
        dense_layers = values["dense_layers_indices"]
        if dense_layers is None:
            dense_layers = [0]
        if list(dense_layers) != list(range(len(dense_layers))):
            raise ValueError(
                "OLMo 3.5 on TPU needs the dense layers to be the first ones; "
                f"got dense_layers_indices={dense_layers}"
            )
        if not math.isclose(values["embed_scale"], math.sqrt(values["hidden_size"])):
            raise ValueError(
                "OLMo 3.5 on TPU scales the embedding by sqrt(hidden_size) = "
                f"{math.sqrt(values['hidden_size'])}; got embed_scale="
                f"{values['embed_scale']}"
            )
        top_k = values["num_experts_per_tok"]
        original_top_k = values["original_num_experts_per_tok"]
        if original_top_k is not None and original_top_k != top_k:
            raise ValueError(
                "OLMo 3.5 on TPU does not rescale routing weights for a changed "
                f"top-k; got original_num_experts_per_tok={original_top_k}, "
                f"num_experts_per_tok={top_k}"
            )
        num_heads = values["num_attention_heads"]
        head_dim = values["head_dim"]
        if head_dim is None:
            head_dim = values["attention_hidden_size"] // num_heads
        kv_heads = values["num_key_value_heads"]
        super().__init__(
            vocab_size=values["vocab_size"],
            hidden_size=values["hidden_size"],
            num_hidden_layers=values["num_hidden_layers"],
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads if kv_heads is None else kv_heads,
            head_dim=head_dim,
            use_scalable_softmax=values["scalable_softmax"],
            linear_num_heads=key_heads,
            linear_key_head_dim=values["linear_key_head_dim"],
            linear_value_head_dim=values["linear_value_head_dim"],
            linear_conv_kernel_dim=values["linear_conv_kernel_dim"],
            # Ai2's linear_allow_neg_eigval doubles sigmoid(beta).
            linear_beta_scale=2.0 if values["linear_allow_neg_eigval"] else 1.0,
            linear_norm_eps=values["linear_norm_eps"],
            intermediate_size=values["dense_mlp_intermediate_size"],
            first_k_dense_replace=len(dense_layers),
            shared_expert_intermediate_size=values["shared_expert_intermediate_size"],
            moe_intermediate_size=values["moe_intermediate_size"],
            moe_latent_size=values["latent_moe_dim"],
            num_experts=values["n_routed_experts"],
            num_experts_per_tok=top_k,
            # The top-k softmax weights are L1-normalized
            # (normalize_expert_weights=1.0), then multiplied by top_k when
            # restore_weight_scale is set.
            routed_scaling_factor=float(top_k)
            if values["restore_weight_scale"]
            else 1.0,
            hidden_act=values["hidden_act"],
            rms_norm_eps=values["rms_norm_eps"],
            max_position_embeddings=values["max_position_embeddings"],
            layer_types=values["layer_types"],
            **kwargs,
        )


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
    `model_type: olmo3moe`.

    A registered class that is not from transformers wins over the
    checkpoint's `auto_map` even with `--trust-remote-code`, so Ai2's
    remote-code config is never used.

    Runs for every model at plugin load, so a clash (e.g. a transformers
    release that ships its own `olmo35` or `olmo3moe` config) logs and skips
    instead of failing every model. The OLMo 3.5 model itself then refuses a
    config that is not an `Olmo35Config` (`model._config`). Returns whether
    both of ours are in place.
    """
    return all([_register_config(Olmo35Config), _register_config(Olmo3MoeConfig)])


class TPUOlmo35Config(VerifyAndUpdateConfig):
    """Reject or turn off what the TPU OLMo 3.5 model does not support yet."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        from vllm_torchtpu.gdn_pool_layout import (
            unified_kv_layout_enabled_for_architecture,
        )

        # Prefix caching needs the KDA state in the unified pool, where the
        # gather/scatter pooled KDA path reads and writes it per block. The
        # default compact layout keeps the state in per-layer slot arrays,
        # which cannot be prefix-cached, so prefix caching stays opt-in:
        # TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1 --enable-prefix-caching.
        cache_config = vllm_config.cache_config
        unified = unified_kv_layout_enabled_for_architecture(
            vllm_config.model_config.architecture
        )
        if cache_config.enable_prefix_caching and not unified:
            logger.warning(
                "OLMo 3.5 on TPU caches prefixes only with the unified block "
                "pool; turning prefix caching off. Set "
                "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1 to enable it, or pass "
                "--no-enable-prefix-caching to silence this."
            )
            cache_config.enable_prefix_caching = False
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
