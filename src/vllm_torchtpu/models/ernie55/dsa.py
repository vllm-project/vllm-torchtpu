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
"""ERNIE 5.5 DSA layer: sparse MLA with a lightning indexer, a sliding window
and an attention sink, plus ERNIE's output gate and VHA.

Per layer (vLLM-ERNIE ``Ernie5_5DSAAttention``)::

    q_c, [kv_c, k_pe] = q_a_proj x, kv_a_proj x
    q_c, kv_c = q_a_layernorm(q_c), kv_a_layernorm(kv_c)
    q = q_b_proj(q_c)                     # [T, H, 192 nope + 64 rope]
    RoPE (interleaved, rope_theta) on q[..., 192:] and k_pe
    idx = topk_2048(indexer over tokens older than the window) | window(128)
    o = sparse MLA(q, kv_c, k_pe, idx) with a per-head sink
    out = wo_b(VHA(o) * sigmoid(o_gate(q_c)))

The indexer and the window merge are in ``indexer.py``. The sink is applied
from the sparse kernel's log-sum-exp (``sparse_mla_attention``).
"""

from __future__ import annotations

import copy
from typing import Any, cast

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmTPUMLAAttention,
)

from .hca import VHAPostMix
from .indexer import Ernie55Indexer
from .ops.sink_sparse_mla import build_sink_sparse_mla_op


class Ernie55SparseMLABackend(PallasMLAttentionBackend):
    """The TPU MLA backend in the block-outermost layout DeepSeek-V4's
    caches need, so one model can hold both.

    The TPU allocates every sparse MLA cache as arrays of its own, so vLLM's
    layout choice does not reach them.
    """

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.BLHNC,)


class Ernie55SparseMLAAttention(VllmTPUMLAAttention):
    """The TPU sparse MLA with a per-head attention sink.

    The base impl calls ``layer.sparse_mla_op``; this layer builds that op
    with its sink folded in, so the rest of the MLA path is shared.
    """

    attn_sink: torch.Tensor

    def process_weights_after_loading(self, *args: Any, **kwargs: Any) -> None:
        super().process_weights_after_loading(*args, **kwargs)
        # Same call contract as the base op; it forwards the arguments as *args.
        # pyrefly: ignore[bad-override-param-name]
        self.sparse_mla_op = build_sink_sparse_mla_op(self, self.attn_sink)


def _fp8_cache_config(vllm_config: VllmConfig) -> Any:
    """The cache config with the plain fp8 KV dtype the sparse MLA kernel
    stores; DeepSeek-V4's HCA layers rewrite the shared one to their packed
    ``fp8_ds_mla`` record format."""
    cache_config = copy.copy(vllm_config.cache_config)
    if cache_config.cache_dtype == "fp8_ds_mla":
        cache_config.cache_dtype = "fp8"
    return cache_config


class Ernie55DSAAttention(nn.Module):
    """One ERNIE 5.5 DSA layer; ``forward(positions, x) -> [T, hidden]``,
    all-reduced over TP."""

    def __init__(self, vllm_config: VllmConfig, prefix: str, vha_rank: int) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        tp_size = get_tensor_model_parallel_world_size()
        self.prefix = prefix
        self.num_heads = config.mla_num_heads
        if self.num_heads % tp_size:
            raise ValueError(f"{prefix}: TP {tp_size} must divide {self.num_heads}")
        self.num_local_heads = self.num_heads // tp_size
        self.q_lora_rank = config.mla_q_lora_rank
        self.kv_lora_rank = config.mla_kv_lora_rank
        self.qk_nope_head_dim = config.mla_qk_nope_head_dim
        self.qk_rope_head_dim = config.mla_qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.mla_v_head_dim
        hidden = config.hidden_size
        eps = config.rms_norm_eps

        self.fused_qkv_a_proj = MergedColumnParallelLinear(
            hidden,
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fused_qkv_a_proj",
            disable_tp=True,
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=eps)
        # BF16: it only seeds the absorbed W_UK / W_UV, which the MLA path
        # keeps in BF16; the loader dequantizes the checkpoint's FP8.
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_gate = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_gate",
        )
        self.wo_b = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            hidden,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wo_b",
        )
        self.vha = VHAPostMix(self.num_heads, vha_rank)
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=False,
            rope_parameters=config.mla_rope_parameters,
        )
        self.attn_sink = nn.Parameter(
            torch.empty(self.num_local_heads, dtype=torch.float32), requires_grad=False
        )
        self.attn_sink.weight_loader = self._load_sink  # type: ignore[attr-defined]

        self.indexer = Ernie55Indexer(vllm_config, config, prefix=f"{prefix}.indexer")
        self.mla_attn = Ernie55SparseMLAAttention(
            num_heads=self.num_local_heads,
            scale=self.qk_head_dim**-0.5,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            kv_b_proj=self.kv_b_proj,
            cache_config=_fp8_cache_config(vllm_config),
            quant_config=None,
            prefix=f"{prefix}.attn",
            attn_backend=Ernie55SparseMLABackend,
            use_sparse=True,
        )
        # Not a submodule: the parameter is registered on this layer.
        object.__setattr__(self.mla_attn, "attn_sink", self.attn_sink)

    @staticmethod
    def _load_sink(param: nn.Parameter, loaded: torch.Tensor) -> None:
        rows = param.shape[0]
        start = get_tensor_model_parallel_rank() * rows
        param.data.copy_(loaded[start : start + rows].to(param.dtype))

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if positions.ndim > 1:
            positions = positions.flatten()
        q_c, kv_lora = self.fused_qkv_a_proj(hidden_states)[0].split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1
        )
        q_c = self.q_a_layernorm(q_c)
        q = self.q_b_proj(q_c)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        kv_c = self.kv_a_layernorm(kv_c)
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], -1)
        q_pe, k_pe = self.rotary_emb(
            positions, q_pe.contiguous(), k_pe.unsqueeze(1).contiguous()
        )
        q_pe = q_pe.reshape(-1, self.num_local_heads, self.qk_rope_head_dim)
        k_pe = k_pe.reshape(-1, 1, self.qk_rope_head_dim)

        topk_indices = self.indexer(hidden_states, q_c, positions)
        attn = self.mla_attn(
            (q_nope, q_pe),
            kv_c,
            k_pe,
            output_shape=(q.shape[0], self.num_local_heads * self.v_head_dim),
            topk_indices=topk_indices,
        )
        o = attn.view(-1, self.num_local_heads, self.v_head_dim)
        gate = torch.sigmoid(cast(torch.Tensor, self.o_gate(q_c)))
        o = self.vha(o).flatten(1)
        return cast(torch.Tensor, self.wo_b(o * gate))
