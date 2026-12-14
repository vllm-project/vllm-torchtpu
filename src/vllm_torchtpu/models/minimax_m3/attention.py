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
"""MiniMax M3 attention: per-head Gemma QK norm, partial NeoX RoPE, and on
sparse layers the lightning indexer with block-sparse attention (MSA)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch
from torch import nn
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MinimaxM3QKVParallelLinearWithIndexer,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope

from vllm_torchtpu.block_major_pool import unified_block_major_enabled
from vllm_torchtpu.kernels.experimental.batched_rpa.configs import KVLayout
from vllm_torchtpu.layers.adapter.attention import KV_LAYOUT_BY_VLLM_LAYOUT
from vllm_torchtpu.models.minimax_m3.ops.msa import msa_attention

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import CacheConfig
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_torchtpu.models.minimax_m3.config import MiniMaxM3Fields


class _MSAAttnMetadata(Protocol):
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_tables: torch.Tensor


class MiniMaxM3Attention(nn.Module):
    """GQA attention; a sparse layer adds the indexer branch.

    Both layer types write K/V through ``attn`` (the TPU paged attention). On
    sparse layers the projection also emits ``index_q`` (one head per KV head)
    and ``index_k`` (one shared head), normed and rotated like q and k; MSA
    (`ops/msa.py`) stores the index keys in ``index_cache``'s pool and
    recomputes the output of the tokens whose context exceeds the top-k
    budget.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        fields: MiniMaxM3Fields,
        *,
        sparse: bool,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        total_heads = config.num_attention_heads
        total_kv_heads = config.num_key_value_heads
        if total_heads % tp_size:
            raise ValueError(f"{total_heads} heads do not divide TP {tp_size}")
        if (
            (total_kv_heads % tp_size)
            if total_kv_heads >= tp_size
            else (tp_size % total_kv_heads)
        ):
            raise ValueError(
                f"{total_kv_heads} KV heads do not shard over TP {tp_size}"
            )
        self.num_heads = total_heads // tp_size
        self.num_kv_heads = max(1, total_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.sparse = sparse
        if sparse:
            _check_msa_pool_layout(self.head_dim)
            if fields.index_heads != total_kv_heads:
                raise NotImplementedError("MSA needs one index head per KV head")
            if fields.index_head_dim != self.head_dim:
                raise NotImplementedError("MSA needs index_head_dim == head_dim")
            self.index_q_size = self.num_kv_heads * self.head_dim
            self.block_size = fields.block_size
            self.topk_blocks = fields.topk_blocks
            self.local_blocks = fields.local_blocks
            # One GEMM emits [q | k | v | index_q | index_k].
            self.qkv_proj = MinimaxM3QKVParallelLinearWithIndexer(
                config.hidden_size,
                self.head_dim,
                total_heads,
                total_kv_heads,
                fields.index_heads,
                fields.index_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
        else:
            self.qkv_proj = QKVParallelLinear(
                config.hidden_size,
                self.head_dim,
                total_heads,
                total_kv_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
        self.o_proj = RowParallelLinear(
            total_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters={
                "rope_theta": fields.rope_theta,
                "partial_rotary_factor": fields.partial_rotary_factor,
            },
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        if sparse:
            self.index_q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.index_k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            # Same spec as attn, so the index keys share its cache group and
            # block table. Never called: MSA writes its pool directly.
            self.index_cache = Attention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.index_cache",
            )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        index_q: torch.Tensor | None = None
        index_k: torch.Tensor | None = None
        if self.sparse:
            q, k, v, index_q, index_k = qkv.split(
                [
                    self.q_size,
                    self.kv_size,
                    self.kv_size,
                    self.index_q_size,
                    self.head_dim,
                ],
                dim=-1,
            )
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self._norm_heads(self.q_norm, q)
        k = self._norm_heads(self.k_norm, k)
        q, k = self.rotary_emb(positions, q, k)
        out = self.attn(q, k, v)
        if self.sparse:
            assert index_q is not None and index_k is not None
            out = self._msa(positions, q, out, index_q, index_k)
        out, _ = self.o_proj(out)
        return out

    def _norm_heads(self, norm: GemmaRMSNorm, x: torch.Tensor) -> torch.Tensor:
        """Per-head norm of [T, heads * head_dim] rows."""
        return norm(x.reshape(-1, self.head_dim)).reshape(x.shape)

    def _msa(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        dense_out: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
    ) -> torch.Tensor:
        main_pool = self.attn.kv_cache
        if main_pool.numel() == 0:
            # Profiling run: no caches bound yet.
            return dense_out
        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        metadata: _MSAAttnMetadata = attn_metadata[self.attn.layer_name]
        index_q = self._norm_heads(self.index_q_norm, index_q)
        index_k = self.index_k_norm(index_k)
        index_q, index_k = self.rotary_emb(positions, index_q, index_k)
        out = msa_attention(
            q=q.reshape(-1, self.num_heads, self.head_dim),
            index_q=index_q.reshape(-1, self.num_kv_heads, self.head_dim),
            index_k=index_k,
            dense_out=dense_out.reshape(-1, self.num_heads, self.head_dim),
            positions=positions,
            query_start_loc=metadata.query_start_loc,
            seq_lens=metadata.seq_lens,
            block_tables=metadata.block_tables,
            main_pool=main_pool,
            index_pool=self.index_cache.kv_cache,
            num_kv_heads=self.num_kv_heads,
            block_size=self.block_size,
            topk_blocks=self.topk_blocks,
            local_blocks=self.local_blocks,
            scale=self.scaling,
        )
        return out.reshape(-1, self.q_size)


def _check_msa_pool_layout(head_dim: int) -> None:
    """MSA reads the KV pools as [pages, page, heads / pack, pack, head_dim]."""
    if head_dim == 64:
        # Such pages pack K and V along head_dim instead of along heads.
        raise NotImplementedError("MiniMax M3 MSA does not support head_dim 64.")
    vllm_config = get_current_vllm_config()
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if KV_LAYOUT_BY_VLLM_LAYOUT[layout] is not KVLayout.HEAD_ALONG_SUBLANE:
        raise NotImplementedError(
            f"MiniMax M3 MSA reads head-along-sublane KV pages; the {layout.name} "
            "KV cache layout is not supported (unset VLLM_KV_CACHE_LAYOUT=HND)."
        )
    if unified_block_major_enabled(vllm_config):
        raise NotImplementedError(
            "MiniMax M3 MSA does not support block-major unified KV pools; "
            "unset VLLM_TPU_BLOCK_MAJOR_KV."
        )
