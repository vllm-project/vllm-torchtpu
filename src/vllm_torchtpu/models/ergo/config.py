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
"""Hugging Face config of the Ergo checkpoints.

Field names are the released ``config.json``'s (``model_type: ergo``).

TODO: Delete this module and ``register_hf_config`` once the pinned vLLM
accepts a transformers release that ships ``ErgoConfig`` (transformers
v5.25.0 added it; vLLM v0.34.0 requires transformers < 5.23).
"""

from typing import Any

from transformers import AutoConfig, PreTrainedConfig


class ErgoConfig(PreTrainedConfig):
    """Ergo text model.

    The first ``num_dense_blocks`` layers have a dense MLP, the others a
    mixture of experts. Every ``global_attention_every_n_layers``-th layer
    (1-indexed) attends to the whole context without position encoding; the
    others attend to the last ``local_attention_window`` tokens with RoPE.
    """

    model_type = "ergo"

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 8192,
        num_hidden_layers: int = 64,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        max_position_embeddings: int = 1048576,
        rope_theta: float = 1_000_000.0,
        rms_norm_eps: float = 1e-12,
        global_attention_every_n_layers: int = 4,
        local_attention_window: int = 512,
        global_attention_scale: float | None = None,
        num_dense_blocks: int = 1,
        first_dense_intermediate_size: int = 32768,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        moe_intermediate_size: int = 4096,
        shared_intermediate_size: int = 8192,
        moe_routed_scaling_factor: float = 8**0.5,
        moe_routing_method: str = "sigmoid_topk",
        moe_expert_output_rms_norm: bool = True,
        moe_latent_size: int = 0,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.local_attention_window = local_attention_window
        self.global_attention_scale = global_attention_scale
        self.num_dense_blocks = num_dense_blocks
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        self.moe_routing_method = moe_routing_method
        self.moe_expert_output_rms_norm = moe_expert_output_rms_norm
        self.moe_latent_size = moe_latent_size
        self.tie_word_embeddings = tie_word_embeddings
        super().__init__(**kwargs)

    def is_local_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.global_attention_every_n_layers != 0

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx >= self.num_dense_blocks


def register_hf_config() -> None:
    """Make ``AutoConfig`` resolve ``model_type: ergo`` to ``ErgoConfig``."""
    AutoConfig.register(ErgoConfig.model_type, ErgoConfig, exist_ok=True)
