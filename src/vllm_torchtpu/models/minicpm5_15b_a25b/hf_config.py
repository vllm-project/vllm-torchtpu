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
"""HF config for MiniCPM5 MoE (`model_type: minicpm5_moe`).

transformers adds `MiniCPM5MoeConfig` in 5.25; the pinned 5.22 has none, so
this one reads the released config.json with transformers' field names and
defaults (`configuration_minicpm5_moe.py`, v5.25.0).
"""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class MiniCPM5MoeConfig(PretrainedConfig):
    """GQA with a per-head sigmoid output gate, then a dense SwiGLU MLP on the
    first `first_k_dense_replace` layers and a sigmoid `noaux_tc` MoE with
    one shared expert on the rest."""

    model_type = "minicpm5_moe"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 130560,
        hidden_size: int = 2048,
        intermediate_size: int = 8192,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 2,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 524288,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 5000000.0,
        rope_parameters: dict[str, Any] | None = None,
        attention_bias: bool = False,
        use_gated_attention: bool = True,
        moe_intermediate_size: int = 512,
        num_experts_per_tok: int = 16,
        n_shared_experts: int = 1,
        n_routed_experts: int = 160,
        routed_scaling_factor: float = 3.66,
        n_group: int = 1,
        topk_group: int = 1,
        norm_topk_prob: bool = True,
        first_k_dense_replace: int = 1,
        tie_word_embeddings: bool = False,
        **kwargs,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.rope_parameters = rope_parameters or {
            "rope_type": "default",
            "rope_theta": rope_theta,
        }
        self.attention_bias = attention_bias
        self.use_gated_attention = use_gated_attention
        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group
        self.norm_topk_prob = norm_topk_prob
        self.first_k_dense_replace = first_k_dense_replace
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)


def register_minicpm5_config() -> bool:
    """Make `AutoConfig` (and so vLLM) resolve `model_type: minicpm5_moe`.

    Runs for every model at plugin load, so a transformers release that ships
    its own `minicpm5_moe` config logs and keeps it instead of failing.
    Returns whether ours is the registered class.
    """
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    try:
        registered = CONFIG_MAPPING[MiniCPM5MoeConfig.model_type]
    except KeyError:
        AutoConfig.register(MiniCPM5MoeConfig.model_type, MiniCPM5MoeConfig)
        return True
    if registered is MiniCPM5MoeConfig:
        return True
    logger.info(
        "model_type %r is already registered to %s.%s; keeping it.",
        MiniCPM5MoeConfig.model_type,
        registered.__module__,
        registered.__qualname__,
    )
    return False
