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
"""ERNIE 5.5 DSA lightning indexer and its sliding-window merge.

Each token attends to the ``index_topk`` highest-scoring tokens older than
its sliding window plus the whole window (vLLM-ERNIE's indexer scores only
``[0, seq - window)`` and ``merge_swa_topk`` appends the window):

    score[t, s] = sum_h w[t, h] * relu(q[t, h] . k[s])
    w = weights_proj(x) * head_dim^-0.5 * n_heads^-0.5
    q = RoPE(wq_b(q_c)), k = RoPE(LayerNorm(wk(x)))   # NeoX RoPE on dims [0, 64)

The TPU top-k kernel scores every causal position, so it is asked for
``index_topk + window`` candidates with their scores; dropping the window's
positions and re-ranking leaves the exact top ``index_topk`` older tokens.
q and k pass through an orthonormal Hadamard transform before their fp8
quantization (scores are unchanged; it spreads outliers, as the reference
does for its FP4 cache).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.layers.adapter.attention import VllmTPUDeepseekV32IndexerBackend
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmTPUIndexerCache,
    VllmTPUSparseAttnIndexer,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.layers.core.quantization import quantize_tensor

from .ops.indexer_topk import build_indexer_topk_op


def hadamard_matrix(n: int) -> torch.Tensor:
    """The orthonormal ``n x n`` Sylvester Hadamard matrix (``n`` a power of 2)."""
    if n & (n - 1):
        raise ValueError(f"Hadamard size {n} is not a power of two")
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def merge_window_topk(
    ids: torch.Tensor,
    scores: torch.Tensor,
    positions: torch.Tensor,
    topk: int,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The DSA attention rows from ``topk + window`` causal candidates.

    Args:
        ids: ``[T, topk + window]`` request-local positions, -1 padded.
        scores: their scores, -inf where unfilled.
        positions: ``[T]`` token positions.

    Returns:
        ``(rows, selected)``: ``rows`` ``[T, topk + window]`` is
        ``[top older tokens | positions seq-w .. seq-1 | -1 ...]`` with
        ``seq = position + 1`` and ``w = min(seq, window)``, left-packed as the
        sparse MLA kernel requires; ``selected`` ``[T, topk]`` is the indexer
        selection alone, -1 padded.
    """
    width = ids.shape[1]
    pos = positions.to(torch.int32)[:, None]
    older = (ids >= 0) & (ids <= pos - window)
    best, slot = torch.topk(torch.where(older, scores, -torch.inf), topk, dim=-1)
    selected = torch.where(torch.isfinite(best), torch.gather(ids, 1, slot), -1).to(
        torch.int32
    )
    # Every older token is a candidate when there are at most `topk` of them.
    num_older = torch.clamp(pos + 1 - window, 0, topk)
    num_window = torch.clamp(pos + 1, max=window)
    cols = torch.arange(width, dtype=torch.int32, device=ids.device)[None, :]
    window_ids = pos + 1 - num_window + (cols - num_older)
    padded = F.pad(selected, (0, width - topk), value=-1)
    rows = torch.where(
        cols < num_older,
        padded,
        torch.where(cols < num_older + num_window, window_ids, -1),
    )
    return rows.to(torch.int32), selected


class Ernie55IndexerBackend(VllmTPUDeepseekV32IndexerBackend):
    """The TPU indexer backend in DeepSeek-V4's block-outermost layout; see
    ``dsa.Ernie55SparseMLABackend``."""

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.BLHNC,)


class Ernie55IndexerCache(VllmTPUIndexerCache):
    def get_attn_backend(self) -> type[VllmTPUDeepseekV32IndexerBackend]:
        return Ernie55IndexerBackend


class Ernie55Indexer(nn.Module):
    """Top-k token selection of one DSA layer (``attn.indexer.*``)."""

    def __init__(self, vllm_config: VllmConfig, config: Any, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.mla_qk_rope_head_dim
        self.topk = config.index_topk
        self.window = config.sliding_window
        self.wq_b = ReplicatedLinear(
            config.mla_q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wk = ReplicatedLinear(
            config.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.wk",
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.n_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.weights_proj",
        )
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.rotary_emb = get_rope(
            self.rope_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=True,
            rope_parameters=config.mla_rope_parameters,
        )
        self.register_buffer(
            "hadamard", hadamard_matrix(self.head_dim), persistent=False
        )
        self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5
        # fp8 key bytes plus one e8m0 scale byte per token.
        self.k_cache = Ernie55IndexerCache(
            head_dim=self.head_dim + 1,
            dtype=torch.uint8,
            prefix=f"{prefix}.k_cache",
            cache_config=vllm_config.cache_config,
        )
        # Built eagerly: pallas.jax_op inspects signatures Dynamo cannot trace.
        self.topk_op = build_indexer_topk_op(
            self.k_cache.prefix, self.topk + self.window
        )

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() @ self.hadamard.float()).to(x.dtype)

    def forward(
        self, hidden_states: torch.Tensor, q_c: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """``[T, index_topk + window]`` int32 attention rows (see
        ``merge_window_topk``)."""
        width = self.topk + self.window
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, dict):
            metadata = metadata.get(self.k_cache.prefix)
        kv_cache = self.k_cache.kv_cache
        if not isinstance(metadata, AttentionMetadata) or kv_cache.numel() == 0:
            # Memory profiling, before the caches are bound; attention ignores it.
            return torch.zeros_like(positions, dtype=torch.int32)[:, None].expand(
                -1, width
            )

        q = self.wq_b(q_c)[0].view(-1, self.n_heads, self.head_dim)
        k = F.layer_norm(
            self.wk(hidden_states)[0].float(),
            (self.head_dim,),
            self.k_norm.weight.float(),
            self.k_norm.bias.float(),
            self.k_norm.eps,
        ).to(q.dtype)
        q_pe, q_nope = q.split([self.rope_dim, self.head_dim - self.rope_dim], -1)
        k_pe, k_nope = k.split([self.rope_dim, self.head_dim - self.rope_dim], -1)
        q_pe, k_pe = self.rotary_emb(
            positions, q_pe.contiguous(), k_pe.unsqueeze(1).contiguous()
        )
        q = torch.cat([q_pe.reshape(-1, self.n_heads, self.rope_dim), q_nope], -1)
        k = torch.cat([k_pe.reshape(-1, self.rope_dim), k_nope], -1)
        q = self._rotate(q)
        k = self._rotate(k)

        q_fp8, q_scale = quantize_tensor(q, torch.float8_e4m3fn, axis=-1)
        weights = self.weights_proj(hidden_states)[0]
        weights = (
            weights.float() * q_scale.view(-1, self.n_heads) * self.weights_scale
        ).to(weights.dtype)

        rd = metadata.request_distribution
        ids, scores = self.topk_op(
            q_fp8.view(torch.uint8),
            weights,
            kv_cache,
            VllmTPUSparseAttnIndexer.pack_k(k),
            metadata.seq_lens,
            metadata.block_tables,
            metadata.query_start_loc,
            torch.stack([rd[0], rd[0], rd[2]]),
        )
        rows, selected = merge_window_topk(
            ids, scores, positions, self.topk, self.window
        )
        return rows
