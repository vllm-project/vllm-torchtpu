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
"""DeepSeek-V4.1 sparse-attention indexer for TPU."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, ClassVar, cast

import torch
import torch.nn as nn
from torch import Tensor
from transformers import DeepseekV2Config, DeepseekV3Config
from vllm.config import CacheConfig, VllmConfig
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.models.deepseek_v41 import attention as upstream
from vllm.v1.kv_cache_interface import KVCacheLayerConfig, MLAAttentionSpec

from vllm_torchtpu.models.deepseek_v41.ops import indexer_op

from .cache import ROW_BYTES, DsV41CacheMixin, PagedCacheRows, write_cache
from .metadata import (
    AttentionBackend,
    active_cache,
    block_table,
    compressed_write_plan,
    get_kv_rope_op,
    layer_meta,
    rotate_rope,
)

INDEX_HEAD_DIM: int = 128
_KEYS_PER_WORD_ROW: int = 2
_DEFAULT_QUANT_BLOCK_SIZE: int = 128
_DEFAULT_TOPK_TOKENS: int = 2048


# pyrefly: ignore[inconsistent-inheritance]
class IndexerCache(DsV41CacheMixin, upstream.DeepseekV4IndexerCache):
    def __init__(
        self,
        head_dim: int,
        dtype: torch.dtype,
        prefix: str,
        cache_config: CacheConfig,
        compress_ratio: int = 1,
    ) -> None:
        if head_dim != INDEX_HEAD_DIM or dtype != torch.bfloat16:
            raise ValueError(
                f"IndexerCache requires head_dim={INDEX_HEAD_DIM} and "
                f"dtype=torch.bfloat16, got head_dim={head_dim}, dtype={dtype}"
            )
        upstream.DeepseekV4IndexerCache.__init__(
            self,
            head_dim=head_dim,
            dtype=dtype,
            prefix=prefix,
            cache_config=cache_config,
            compress_ratio=compress_ratio,
        )

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        cfg = super().get_kv_cache_config(vllm_config)
        spec = cast(MLAAttentionSpec, cfg.spec)
        return replace(
            cfg,
            spec=replace(
                spec,
                alignment=ROW_BYTES,
                block_stride_alignment=None,
                page_size_padded=None,
            ),
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return AttentionBackend


class TpuSparseAttnIndexer(nn.Module):
    def __init__(
        self,
        k_cache: IndexerCache,
        quant_block_size: int = _DEFAULT_QUANT_BLOCK_SIZE,
        scale_fmt: str | None = "ue8m0",
        topk_tokens: int = _DEFAULT_TOPK_TOKENS,
        head_dim: int = INDEX_HEAD_DIM,
        max_model_len: int = 0,
        max_total_seq_len: int = 0,
        topk_indices_buffer: Tensor | None = None,
        prefix: str = "",
        *,
        skip_k_cache_insert: bool = True,
        use_fp4_cache: bool = False,
        compress_ratio: int = 1,
        candidate_blocks: Tensor | None = None,
        candidate_block_size: int = 0,
        candidate_write: bool = False,
    ) -> None:
        super().__init__()
        self.k_cache = k_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_model_len = max_model_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.prefix = prefix
        self.skip_k_cache_insert = skip_k_cache_insert
        self.use_fp4_cache = use_fp4_cache
        self.compress_ratio = compress_ratio
        self.candidate_blocks = candidate_blocks
        self.candidate_block_size = candidate_block_size
        self.candidate_write = candidate_write

    def forward(
        self,
        hidden_states: Tensor,
        q_quant: Tensor | tuple[Tensor, Tensor | None],
        positions: Tensor,
        weights: Tensor,
    ) -> Tensor:
        """Select ``int32[T, topk_tokens]`` keys from paged pool and update buffers."""
        del hidden_states, positions
        query = q_quant[0] if isinstance(q_quant, tuple) else q_quant
        num_tokens = query.shape[0]
        k_cache = active_cache(self.k_cache)
        meta = layer_meta(self.k_cache.prefix)
        if meta is None or not k_cache.numel():
            topk = query.new_full((num_tokens, self.topk_tokens), -1, dtype=torch.int32)
        else:
            table = block_table(meta)
            candidate_blocks = self.candidate_blocks
            candidate_block_size = self.candidate_block_size
            if not isinstance(k_cache, PagedCacheRows):
                raise TypeError(
                    "Indexer cache must be bound to PagedCacheRows, "
                    f"got {type(k_cache).__name__}."
                )
            records_per_page = k_cache.shape[1]
            page_rows = max(1, (records_per_page * k_cache.record_bytes) // ROW_BYTES)
            k_pool = k_cache.raw
            phys_block_tables = k_cache.pages(table)
            if phys_block_tables is None:
                raise ValueError(
                    "Indexer PagedCacheRows requires page-aligned block layout "
                    f"(records_per_page={records_per_page}, "
                    f"page_record_stride={k_cache.page_record_stride}, "
                    f"record_offset={k_cache.record_offset})"
                )

            seq_lens = cast(Tensor, meta.seq_lens).int()
            cu_q_lens = cast(Tensor, meta.query_start_loc).int()
            if (
                candidate_blocks is not None
                and self.candidate_write
                and candidate_block_size > 0
            ):
                # Candidate source (e.g., L20): score all valid keys once and
                # emit both token top-K and block-max candidate block IDs.
                topk, published = indexer_op.dsv41_paged_indexer_topk_with_candidates(
                    query,
                    weights,
                    k_pool,
                    phys_block_tables,
                    seq_lens,
                    cu_q_lens,
                    self.topk_tokens,
                    candidate_block_size,
                    candidate_blocks.shape[1],
                    self.compress_ratio,
                    page_rows,
                )
                candidate_blocks[:num_tokens].copy_(published)
            else:
                candidate_indices: Tensor | None = None
                max_keys = _KEYS_PER_WORD_ROW * table.shape[1] * page_rows
                if (
                    candidate_blocks is not None
                    and candidate_block_size > 0
                    and max_keys > candidate_blocks.shape[1] * candidate_block_size
                ):
                    # Candidate consumers (e.g., L24/28/32/36): expand the source
                    # layer's candidate block IDs into key indices for top-K.
                    block_ids = candidate_blocks[:num_tokens].unsqueeze(-1)
                    offsets = torch.arange(
                        candidate_block_size,
                        dtype=torch.int32,
                        device=block_ids.device,
                    )
                    expanded = torch.where(
                        block_ids >= 0,
                        block_ids * candidate_block_size + offsets,
                        -1,
                    )
                    candidate_indices = expanded.view(num_tokens, -1)

                topk = indexer_op.dsv41_paged_indexer_topk(
                    query,
                    weights,
                    k_pool,
                    phys_block_tables,
                    seq_lens,
                    cu_q_lens,
                    self.topk_tokens,
                    candidate_indices,
                    self.compress_ratio,
                    page_rows,
                )

        if self.topk_indices_buffer is not None:
            self.topk_indices_buffer[:num_tokens].copy_(topk)
        return topk


class DeepseekV41Indexer(upstream.DeepseekV4Indexer):
    attn_cls: ClassVar[type[Any]] = TpuSparseAttnIndexer
    # pyrefly: ignore[bad-override-mutable-attribute]
    indexer_op: TpuSparseAttnIndexer

    @property
    def kv_rope_op(self) -> Callable[[Tensor, Tensor], Tensor]:
        return get_kv_rope_op()

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: DeepseekV2Config | DeepseekV3Config | Any,
        hidden_size: int,
        q_lora_rank: int,
        quant_config: QuantizationConfig | None,
        cache_config: CacheConfig | None,
        topk_indices_buffer: Tensor | None,
        compress_ratio: int,
        prefix: str,
        *,
        owns_k: bool,
        k_cache: IndexerCache,
        main_head_dim: int,
        candidate_block_buffer: Tensor | None = None,
        candidate_block_size: int = 0,
        candidate_write: bool = False,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            config=config,
            hidden_size=hidden_size,
            q_lora_rank=q_lora_rank,
            quant_config=quant_config,
            cache_config=cache_config,
            topk_indices_buffer=topk_indices_buffer,
            compress_ratio=compress_ratio,
            prefix=prefix,
            owns_k=owns_k,
            k_cache=k_cache,
            main_head_dim=main_head_dim,
            candidate_block_buffer=candidate_block_buffer,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
        )
        self.window_size: int = vllm_config.model_config.hf_config.sliding_window

    def produce_k(
        self,
        latent: Tensor | None,
        positions: Tensor,
        rotary_emb: nn.Module,
    ) -> None:
        if latent is None or not self.owns_k:
            return
        k_cache = active_cache(self.k_cache)
        meta = layer_meta(self.k_cache.prefix)
        if meta is None or not k_cache.numel():
            return
        k_pre, _ = self.wk(latent)
        rope_positions, slots, keep = compressed_write_plan(
            k_cache,
            meta,
            positions,
            compress_ratio=self.compress_ratio,
            window_size=self.window_size,
        )
        k_rotated = rotate_rope(
            self.k_norm(k_pre),
            rope_positions,
            rotary_emb,
            self.kv_rope_op,
        )
        write_cache(k_cache, slots, k_rotated, keep)

    def forward_q(
        self,
        qr: Any,
        qr_scale: Tensor | None,
        indexer_weights: Tensor,
        positions: Tensor,
        rotary_emb: nn.Module,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        query_heads = self._wq_b_proj(qr, qr_scale).view(-1, self.n_head, self.head_dim)
        q_rotated = rotate_rope(query_heads, positions, rotary_emb, self.kv_rope_op)
        # word_scores.py unpacks packed int32 BF16 keys into [even_64 | odd_64]
        # lanes to avoid cross-lane shuffles; permute q to match so q.k holds.
        q_split = torch.cat((q_rotated[..., 0::2], q_rotated[..., 1::2]), dim=-1)
        scale = self.softmax_scale * (self.n_head**-0.5)
        scaled_weights = (indexer_weights.float() * scale).unsqueeze(-1)
        return q_split, None, scaled_weights

    def forward(
        self,
        qr: Any,
        latent: Tensor | None,
        indexer_weights: Tensor,
        positions: Tensor,
        rotary_emb: nn.Module,
        qr_scale: Tensor | None = None,
        *,
        cache_latent: Tensor | None = None,
        cache_positions: Tensor | None = None,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        self.produce_k(
            latent if cache_latent is None else cache_latent,
            positions if cache_positions is None else cache_positions,
            rotary_emb,
        )
        return self.forward_q(qr, qr_scale, indexer_weights, positions, rotary_emb)


__all__ = [
    "INDEX_HEAD_DIM",
    "DeepseekV41Indexer",
    "IndexerCache",
    "TpuSparseAttnIndexer",
]
