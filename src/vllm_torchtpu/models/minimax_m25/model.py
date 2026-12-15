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
"""MiniMax-M2 / M2.5 text model for TPU.

Follows the layer structure and parameter names of upstream
vllm/model_executor/models/minimax_m2.py. Upstream normalizes Q and K over all
heads with ``torch.ops.vllm.minimax_qk_norm_fusion``, an opaque custom op that
runs Triton or a CUDA all-reduce kernel; here the same math is plain torch
around ``tensor_model_parallel_all_reduce`` so it traces into the TPU graph.
The MoE block (fp32 router, sigmoid scores with a correction bias), attention,
linear layers and LM head are the stock vLLM layers. Left out: pipeline
parallelism, EAGLE-3 aux hidden states and the MTP modules (their checkpoint
weights are skipped).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.minimax_m2 import (
    MiniMaxM2Attention as _UpstreamAttention,
)
from vllm.model_executor.models.minimax_m2 import MiniMaxM2MoE
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors


def qk_rms_norm_tp(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm of Q and K over all heads when each rank holds a slice of them.

    Each rank's per-token mean of squares is all-reduced and divided by the TP
    size, which gives the mean over every head because the slices are equal
    (with replicated KV heads every K slice appears ``tp_size / num_kv_heads``
    times, so the average is still the mean). Accumulates in float32, as
    upstream's eager path does.
    """
    q32 = q.float()
    k32 = k.float()
    var = torch.stack((q32.pow(2).mean(dim=-1), k32.pow(2).mean(dim=-1)), dim=-1)
    if tp_size > 1:
        var = tensor_model_parallel_all_reduce(var) / tp_size
    inv = torch.rsqrt(var + eps)
    q_out = (q32 * inv[:, 0:1] * q_weight).to(q.dtype)
    k_out = (k32 * inv[:, 1:2] * k_weight).to(k.dtype)
    return q_out, k_out


class MiniMaxM2Attention(_UpstreamAttention):
    """Upstream's attention with the traceable Q/K norm.

    The construction (projections, partial RoPE, sharded norm weights and
    their loaders) is upstream's; only ``forward`` changes.
    """

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = qk_rms_norm_tp(
            q,
            k,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.variance_epsilon,
            self.q_norm.tp_world,
        )
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class MiniMaxM2DecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.layer_idx = extract_layer_index(prefix)
        max_position = max(
            config.max_position_embeddings, vllm_config.model_config.max_model_len
        )
        rope_parameters: dict[str, Any] | None = getattr(
            config, "rope_parameters", None
        )
        self.self_attn = MiniMaxM2Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rotary_dim=config.rotary_dim,
            rope_parameters=rope_parameters,
            max_position_embeddings=max_position,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, "attention_bias", False),
            head_dim=getattr(config, "head_dim", None),
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.block_sparse_moe = MiniMaxM2MoE(
            config=config,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.block_sparse_moe(hidden_states)
        return hidden_states, residual


@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": 0, "inputs_embeds": 0}
)
class MiniMaxM2Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        # Names the compile cache directory (see
        # _patch_vllm_compile_prefix_isolation).
        self.prefix = prefix
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            MiniMaxM2DecoderLayer(vllm_config, prefix=f"{prefix}.layers.{idx}")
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
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


def _mtp_mapper(config: Any) -> WeightsMapper:
    """Drops the MTP layers that follow the decoder layers, as upstream does:
    they have no destination in the main model."""
    base = config.num_hidden_layers
    num_mtp = getattr(config, "num_mtp_modules", 0) or 0
    return WeightsMapper(
        orig_to_new_prefix={f"model.layers.{base + i}.": None for i in range(num_mtp)}
    )


class MiniMaxM2ForCausalLM(nn.Module):
    """MiniMax-M2 causal LM on TPU; not SupportsPP, SupportsLoRA or SupportsEagle3."""

    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            # weight_name: (param_name, shard_id)
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
        }
    )
    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.model = MiniMaxM2Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.hf_to_vllm_mapper = type(self).hf_to_vllm_mapper | _mtp_mapper(config)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        assert intermediate_tensors is None, "pipeline parallelism is not supported"
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
