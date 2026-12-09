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
"""MiniCPM5 MoE (openbmb/MiniCPM5-15B-A2.5B) on TPU.

Follows upstream vLLM's vllm/models/minicpm5_moe/nvidia/model.py (vLLM main,
after v0.34.0), whose CUDA kernels for the attention gate and the strided RoPE
are plain PyTorch here. Attention, linear layers, the fp32 router gate, the
fused MoE and the LM head are the stock vLLM layers.

The checkpoint's `q_proj` holds, per head, the query and then its output
gate (`[heads, 2 * head_dim]` rows), so the merged QKV projection is built
with twice the query heads: a TP shard of it holds whole (query, gate) pairs.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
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
from vllm.model_executor.models.interfaces import SupportsQuant
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.models.minicpm5_15b_a25b.hf_config import MiniCPM5MoeConfig


def _hf_config(vllm_config: VllmConfig) -> MiniCPM5MoeConfig:
    return cast(MiniCPM5MoeConfig, vllm_config.model_config.hf_config)


def apply_attention_gate(out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """`out * sigmoid(gate)` over [tokens, heads * head_dim], as the reference.

    The reference rounds the sigmoid to the activation dtype before the
    multiply; so does this.
    """
    return out * gate.reshape(out.shape).sigmoid()


class MiniCPM5Attention(nn.Module):
    """GQA with full neox RoPE, no QK norm and a per-head sigmoid output gate."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = _hf_config(vllm_config)
        tp_size = get_tensor_model_parallel_world_size()
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        quant_config = vllm_config.quant_config
        # 2x query heads: each (query, gate) pair is two head_dim-wide rows.
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            2 * config.num_attention_heads,
            config.num_key_value_heads,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        # The cache covers max_model_len, not the 512K max_position_embeddings.
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=min(
                config.max_position_embeddings,
                vllm_config.model_config.max_model_len,
            ),
            is_neox_style=True,
            rope_parameters=config.rope_parameters,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            scale=self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(x)
        q_gate, k, v = qkv.split([2 * self.q_size, self.kv_size, self.kv_size], -1)
        q, gate = q_gate.unflatten(-1, (self.num_heads, 2 * self.head_dim)).chunk(
            2, dim=-1
        )
        q, k = self.rotary_emb(positions, q.flatten(-2), k)
        out = apply_attention_gate(self.attn(q, k, v), gate)
        out, _ = self.o_proj(out)
        return out


class MiniCPM5MLP(nn.Module):
    """SwiGLU MLP: the dense layers and the shared expert."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        intermediate_size: int,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        hidden_size = _hf_config(vllm_config).hidden_size
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=vllm_config.quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(self.act_fn(gate_up))
        return out


class MiniCPM5MoE(nn.Module):
    """Sigmoid `noaux_tc` routing in fp32, plus one always-on shared expert.

    Top-k picks on `sigmoid(logits) + e_score_correction_bias`, weighs with the
    renormalized sigmoid scores times `routed_scaling_factor`.
    """

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = _hf_config(vllm_config)
        # A bf16 checkpoint weight is exact in the fp32 gate, so the logits are
        # the reference's fp32 `x @ W.T`.
        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            params_dtype=torch.float32,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.zeros(config.n_routed_experts, dtype=torch.float32),
            requires_grad=False,
        )
        # Registered before the runner so its parameters keep these names.
        self.shared_experts = MiniCPM5MLP(
            vllm_config,
            config.moe_intermediate_size * config.n_shared_experts,
            prefix=f"{prefix}.shared_experts",
            reduce_results=False,
        )
        self.experts = FusedMoEFactory(
            gate=self.gate,
            shared_experts=self.shared_experts,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=vllm_config.quant_config,
            scoring_func="sigmoid",
            e_score_correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=config.routed_scaling_factor,
            router_logits_dtype=self.gate.out_dtype,
            prefix=f"{prefix}.experts",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Given a gate, the runner computes the router logits from x itself.
        return self.experts(hidden_states=x, router_logits=x)


class MiniCPM5DecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = _hf_config(vllm_config)
        self.self_attn = MiniCPM5Attention(vllm_config, f"{prefix}.self_attn")
        self.mlp: nn.Module = (
            MiniCPM5MLP(vllm_config, config.intermediate_size, f"{prefix}.mlp")
            if extract_layer_index(prefix) < config.first_k_dense_replace
            else MiniCPM5MoE(vllm_config, f"{prefix}.mlp")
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
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class MiniCPM5Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _hf_config(vllm_config)
        # Names the compile cache directory (_patch_vllm_compile_prefix_isolation).
        self.prefix = prefix
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            MiniCPM5DecoderLayer(vllm_config, prefix=f"{prefix}.layers.{idx}")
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
        hidden_states, residual = inputs_embeds, None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class MiniCPM5MoEForCausalLM(nn.Module, SupportsQuant):
    """MiniCPM5 MoE causal LM on TPU. Not SupportsPP (TPUMiniCPM5Config rejects
    PP), MixtureOfExperts (EPLB is rejected) or SupportsEagle3."""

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
            # `.mlp.experts.N.gate_proj` matches neither of these, so expert
            # weights fall through to `MoERunner.load_weights` (EP-aware).
            ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
            ".mlp.up_proj": (".mlp.gate_up_proj", 1),
            ".mlp.shared_experts.gate_proj": (".mlp.shared_experts.gate_up_proj", 0),
            ".mlp.shared_experts.up_proj": (".mlp.shared_experts.gate_up_proj", 1),
        },
    )
    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _hf_config(vllm_config)
        self.model = MiniCPM5Model(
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
        assert intermediate_tensors is None, "TPUMiniCPM5Config rejects PP"
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
