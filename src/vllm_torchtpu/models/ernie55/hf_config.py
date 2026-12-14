# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""HF config for ERNIE 5.5 (``Ernie5_5_MoeForCausalLM``, ``model_type: ernie5_5_moe``).

Ported from the vLLM-ERNIE plugin (``vllm_ernie/models/ernie5_5/config.py``).
transformers has no class for this model type; ``register_ernie55_config``
makes ``AutoConfig`` resolve it.

The HCA layers run DeepSeek-V4's attention, which reads ``layer_types`` and
``compress_rates``; both are derived here from ``compress_ratios``.
"""

from typing import Any

# vllm.config before the module-level registration below: importing vLLM's
# arch-config convertors first is a circular import.
import vllm.config  # noqa: F401
from transformers import PretrainedConfig

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# ERNIE's `quantization_config.expert_dtype` -> DeepSeek-V4's `expert_dtype`.
EXPERT_DTYPES = {"mxfp4": "fp4", "fp8": "fp8"}


# transformers' layer-type vocabulary (DeepSeek-V4's names for its layers).
HCA_LAYER_TYPE = "heavily_compressed_attention"
DSA_LAYER_TYPE = "indexed_attention"


class Ernie5_5Config(PretrainedConfig):
    """Config for ERNIE 5.5 hybrid HCA/DSA (`Ernie5_5_MoeForCausalLM`)."""

    model_type = "ernie5_5_moe"

    def __init__(
        self,
        vocab_size: int = 201216,
        hidden_size: int = 4096,
        num_hidden_layers: int = 43,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 1,
        head_dim: int = 512,
        q_lora_rank: int = 1024,
        kv_lora_rank: int = 512,
        qk_nope_head_dim: int = 448,
        qk_rope_head_dim: int = 64,
        o_groups: int = 8,
        o_lora_rank: int = 1024,
        sliding_window: int = 128,
        compress_ratios: list[int] | None = None,
        hybrid_mla_num_attention_heads: int = 64,
        hybrid_mla_q_lora_rank: int = 1024,
        hybrid_mla_kv_lora_rank: int = 512,
        hybrid_mla_qk_nope_head_dim: int = 192,
        hybrid_mla_qk_rope_head_dim: int = 64,
        hybrid_mla_v_head_dim: int = 256,
        index_n_heads: int = 64,
        index_head_dim: int = 128,
        index_topk: int = 2048,
        max_position_embeddings: int = 200192,
        rope_theta: float = 2500000.0,
        compress_rope_theta: float = 160000.0,
        rope_scaling: dict[str, Any] | None = None,
        rope_parameters: dict[str, Any] | None = None,
        rms_norm_eps: float = 1e-6,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        intermediate_size: int = 14336,
        moe_intermediate_size: int = 2048,
        moe_latent_size: int = 2048,
        n_routed_experts: int = 512,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 10,
        first_k_dense_replace: int = 1,
        routed_scaling_factor: float = 3.0,
        norm_topk_prob: bool = True,
        moe_split_feature_routing: bool = True,
        routed_scaling_factor_learnable: bool = True,
        n_group: int = 1,
        topk_group: int = 1,
        scoring_func: str = "sigmoid",
        topk_method: str = "noaux_tc",
        hidden_act: str = "situ",
        activation_situ_beta: float = 4.0,
        activation_situ_linear_beta: float = 25.0,
        multimax: str | None = "lm_head",
        num_nextn_predict_layers: int = 0,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.o_groups = o_groups
        self.o_lora_rank = o_lora_rank
        self.sliding_window = sliding_window
        self.compress_ratios = (
            list(compress_ratios)
            if compress_ratios is not None
            else [128] * num_hidden_layers
        )
        self.hybrid_mla_num_attention_heads = hybrid_mla_num_attention_heads
        self.hybrid_mla_q_lora_rank = hybrid_mla_q_lora_rank
        self.hybrid_mla_kv_lora_rank = hybrid_mla_kv_lora_rank
        self.hybrid_mla_qk_nope_head_dim = hybrid_mla_qk_nope_head_dim
        self.hybrid_mla_qk_rope_head_dim = hybrid_mla_qk_rope_head_dim
        self.hybrid_mla_v_head_dim = hybrid_mla_v_head_dim
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.compress_rope_theta = compress_rope_theta
        # Consumed by the HCA layers only; DSA layers use mla_rope_parameters.
        rope = dict(rope_parameters or rope_scaling or {"rope_type": "default"})
        if "type" in rope:
            rope.setdefault("rope_type", rope.pop("type"))
        self.rope_parameters = rope
        self.rms_norm_eps = rms_norm_eps
        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.hc_eps = hc_eps
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.first_k_dense_replace = first_k_dense_replace
        self.routed_scaling_factor = routed_scaling_factor
        self.norm_topk_prob = norm_topk_prob
        self.moe_split_feature_routing = moe_split_feature_routing
        self.routed_scaling_factor_learnable = routed_scaling_factor_learnable
        self.n_group = n_group
        self.topk_group = topk_group
        self.scoring_func = scoring_func
        self.topk_method = topk_method
        self.hidden_act = hidden_act
        self.activation_situ_beta = activation_situ_beta
        self.activation_situ_linear_beta = activation_situ_linear_beta
        self.multimax = multimax
        self.num_nextn_predict_layers = num_nextn_predict_layers

        # DeepSeek-V4 attention's view of the layer stack.
        hca_ratios = {r for r in self.compress_ratios[:num_hidden_layers] if r > 0}
        if len(hca_ratios) > 1:
            raise NotImplementedError(
                f"ERNIE 5.5 HCA layers with several compress ratios {hca_ratios}"
            )
        self.layer_types = [
            DSA_LAYER_TYPE if self.is_dsa_layer(i) else HCA_LAYER_TYPE
            for i in range(num_hidden_layers)
        ]
        self.compress_rates = {HCA_LAYER_TYPE: hca_ratios.pop()} if hca_ratios else {}

        quant = kwargs.get("quantization_config")
        if isinstance(quant, dict) and "expert_dtype" in quant:
            expert_dtype = quant["expert_dtype"]
            if expert_dtype not in EXPERT_DTYPES:
                raise ValueError(
                    f"ERNIE 5.5 expert_dtype {expert_dtype!r} is not supported; "
                    f"expected one of {sorted(EXPERT_DTYPES)}."
                )
            # Where DeepSeek-V4's quant config reads it.
            self.expert_dtype = EXPERT_DTYPES[expert_dtype]
        # The trainer computes logits (and multimax) in fp32.
        kwargs.setdefault("head_dtype", "float32")
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def is_dsa_layer(self, layer_id: int) -> bool:
        return (
            layer_id < len(self.compress_ratios) and self.compress_ratios[layer_id] <= 0
        )

    # DSA layer dims, kept apart from the HCA fields of the same names.
    @property
    def mla_num_heads(self) -> int:
        return self.hybrid_mla_num_attention_heads

    @property
    def mla_q_lora_rank(self) -> int:
        return self.hybrid_mla_q_lora_rank

    @property
    def mla_kv_lora_rank(self) -> int:
        return self.hybrid_mla_kv_lora_rank

    @property
    def mla_qk_nope_head_dim(self) -> int:
        return self.hybrid_mla_qk_nope_head_dim

    @property
    def mla_qk_rope_head_dim(self) -> int:
        return self.hybrid_mla_qk_rope_head_dim

    @property
    def mla_v_head_dim(self) -> int:
        return self.hybrid_mla_v_head_dim

    @property
    def mla_rope_parameters(self) -> dict[str, Any]:
        # YaRN is HCA-only (at compress_rope_theta); DSA and its indexer use
        # plain RoPE at rope_theta.
        return {"rope_type": "default", "rope_theta": self.rope_theta}


def register_ernie55_config() -> bool:
    """Make `AutoConfig` (and so vLLM) resolve `model_type: ernie5_5_moe`, and
    vLLM treat it as a DeepSeek MLA family model (as upstream does for
    `deepseek_v4`): its attention is MLA with latent KV caches.

    Logs and skips on a clash, e.g. a transformers release that ships its own
    class for this model type. Returns whether ours is in place.
    """
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.transformers_utils.model_arch_config_convertor import (
        MODEL_ARCH_CONFIG_CONVERTORS,
        ModelArchConfigConvertorBase,
    )

    class Ernie55ModelArchConfigConvertor(ModelArchConfigConvertorBase):
        def is_deepseek_mla(self) -> bool:
            return True

    MODEL_ARCH_CONFIG_CONVERTORS.setdefault(
        Ernie5_5Config.model_type, Ernie55ModelArchConfigConvertor
    )

    try:
        registered = CONFIG_MAPPING[Ernie5_5Config.model_type]
    except KeyError:
        AutoConfig.register(Ernie5_5Config.model_type, Ernie5_5Config)
        return True
    if registered is Ernie5_5Config:
        return True
    logger.warning(
        "model_type %r is already registered to %s.%s; not registering ERNIE 5.5's.",
        Ernie5_5Config.model_type,
        registered.__module__,
        registered.__qualname__,
    )
    return False


# At import too: a spawned engine core or worker imports this module when it
# unpickles the config, before anything there reads the checkpoint's config.
register_ernie55_config()
