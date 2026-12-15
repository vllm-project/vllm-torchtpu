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
"""OLMo 3 text model (`Olmo3ForCausalLM`) for TPU.

Follows the layer structure and parameter names of the native OLMo 2/3 model
that vLLM shipped until v0.20 (`vllm/model_executor/models/olmo2.py`); vLLM
v0.34 serves `Olmo3ForCausalLM` only through the Transformers backend.

Two differences from that model:

- The Q/K RMSNorms span the whole projection (all heads), which TP shards by
  head. Instead of all-gathering Q and K, each rank all-reduces its per-token
  sums of squares (`[T, 2]` in float32) and normalizes its own shard.
- RoPE follows `rope_parameters` per layer type: unscaled on the
  sliding-window layers, YaRN on the full-attention layers.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import cast

import torch
from torch import nn
from transformers import Olmo3Config
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    maybe_prefix,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.sequence import IntermediateTensors


def _olmo3_config(vllm_config: VllmConfig) -> Olmo3Config:
    return cast(Olmo3Config, vllm_config.model_config.hf_config)


def tp_qk_rms_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    *,
    q_size: int,
    k_size: int,
    eps: float,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm over the full Q and K widths of TP-sharded `q` and `k`.

    `q_size` and `k_size` are the unsharded widths; `q`, `k` and the weights
    are this rank's shards. Computes in float32 and scales by the weight
    before the cast, as HF's `Olmo3RMSNorm` does.
    """
    q32 = q.float()
    k32 = k.float()
    sum_sq = torch.stack((q32.square().sum(-1), k32.square().sum(-1)), dim=-1)
    if tp_size > 1:
        sum_sq = tensor_model_parallel_all_reduce(sum_sq)
    q_scale = torch.rsqrt(sum_sq[:, 0:1] / q_size + eps)
    k_scale = torch.rsqrt(sum_sq[:, 1:2] / k_size + eps)
    q_out = (q32 * q_scale * q_weight.float()).to(q.dtype)
    k_out = (k32 * k_scale * k_weight.float()).to(k.dtype)
    return q_out, k_out


class Olmo3Attention(nn.Module):
    """GQA with full-width Q/K RMSNorm, then RoPE and (sliding) attention."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = _olmo3_config(vllm_config)
        self.tp_size = get_tensor_model_parallel_world_size()
        total_num_heads = config.num_attention_heads
        total_num_kv_heads = config.num_key_value_heads
        # TPUOlmo3Config checks that TP divides the KV heads, so every rank
        # holds whole, distinct Q and KV heads and the norm sums add up.
        self.num_heads = total_num_heads // self.tp_size
        self.num_kv_heads = total_num_kv_heads // self.tp_size
        self.head_dim = config.hidden_size // total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.total_q_size = total_num_heads * self.head_dim
        self.total_kv_size = total_num_kv_heads * self.head_dim
        self.rms_norm_eps = config.rms_norm_eps
        quant_config = vllm_config.quant_config

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            total_num_heads,
            total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_q_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        # Weight holders for this rank's shard of the full-width norms;
        # tp_qk_rms_norm applies them, their forward() is never called.
        self.q_norm = RMSNorm(self.q_size, eps=self.rms_norm_eps)
        self.k_norm = RMSNorm(self.kv_size, eps=self.rms_norm_eps)
        for norm in (self.q_norm, self.k_norm):
            set_weight_attrs(norm.weight, {"weight_loader": sharded_weight_loader(0)})

        layer_type = config.layer_types[extract_layer_index(prefix)]
        is_sliding = layer_type == "sliding_attention"
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters[layer_type],
            is_neox_style=True,
        )
        # Backends interpret `sliding_window` as `(q - k) <= sliding_window - 1`,
        # HF's window. Full-attention layers get None, and the engine leaves
        # `cache_config.sliding_window` unset for interleaved `layer_types`.
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            scale=self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=config.sliding_window if is_sliding else None,
            prefix=f"{prefix}.attn",
        )

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = tp_qk_rms_norm(
            q,
            k,
            self.q_norm.weight,
            self.k_norm.weight,
            q_size=self.total_q_size,
            k_size=self.total_kv_size,
            eps=self.rms_norm_eps,
            tp_size=self.tp_size,
        )
        q, k = self.rotary_emb(positions, q, k)
        out, _ = self.o_proj(self.attn(q, k, v))
        return out


class Olmo3MLP(nn.Module):
    """SwiGLU MLP."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = _olmo3_config(vllm_config)
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act_fn = SiluAndMul()
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(self.act_fn(gate_up))
        return out


class Olmo3DecoderLayer(nn.Module):
    """Post-norm block: `x + norm(attn(x))`, then `h + norm(mlp(h))`."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = _olmo3_config(vllm_config)
        self.self_attn = Olmo3Attention(vllm_config, f"{prefix}.self_attn")
        self.mlp = Olmo3MLP(vllm_config, f"{prefix}.mlp")
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        attn_out = self.self_attn(positions, hidden_states)
        hidden_states = hidden_states + self.post_attention_layernorm(attn_out)
        mlp_out = self.mlp(hidden_states)
        return hidden_states + self.post_feedforward_layernorm(mlp_out)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class Olmo3Model(nn.Module):
    """OLMo 3 decoder stack; returns the final-normed hidden states."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _olmo3_config(vllm_config)
        # Names the compile cache directory (see
        # _patch_vllm_compile_prefix_isolation).
        self.prefix = prefix
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            Olmo3DecoderLayer(vllm_config, prefix=f"{prefix}.layers.{idx}")
            for idx in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        hidden_states = inputs_embeds
        for layer in cast(Sequence[Olmo3DecoderLayer], self.layers):
            hidden_states = layer(positions, hidden_states)
        return self.norm(hidden_states)


class Olmo3ForCausalLM(nn.Module):
    """OLMo 3 causal LM on TPU. Not SupportsPP, SupportsLoRA or quantized."""

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            # weight_name: (param_name, shard_id)
            ".self_attn.q_proj": (".self_attn.qkv_proj", "q"),
            ".self_attn.k_proj": (".self_attn.qkv_proj", "k"),
            ".self_attn.v_proj": (".self_attn.qkv_proj", "v"),
            ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
            ".mlp.up_proj": (".mlp.gate_up_proj", 1),
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _olmo3_config(vllm_config)
        self.model = Olmo3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert intermediate_tensors is None, "TPUOlmo3Config rejects PP"
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
