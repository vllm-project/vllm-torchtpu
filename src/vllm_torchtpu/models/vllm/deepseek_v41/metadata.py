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
"""Shared attention-metadata, cache-slot, RoPE, and replay helpers for DeepSeek-V4.1."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from vllm import forward_context
from vllm.config import VllmConfig
from vllm.v1.attention.backend import (
    AttentionBackend as VllmAttentionBackend,
)
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import KVCacheLayout, KVCacheSpec

from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41.rope_op import (
    get_kv_rope_op,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

from .cache import DsV41CacheMixin, PagedCacheRows

_DEFAULT_PAGE_SIZE: int = 16
_SUPPORTED_HEAD_SIZES: tuple[int, ...] = (128, 512, 1024)


class AttentionBackend(VllmAttentionBackend):
    """Shared TPU attention backend for DeepSeek-V4.1 cache and attention layers."""

    uses_rpa_smem_page_table: bool = False

    @staticmethod
    def get_name() -> str:
        return "DEEPSEEK_V41_TPU"

    @staticmethod
    def get_impl_cls() -> type[Any]:
        raise NotImplementedError(
            "DeepSeek-V4.1 TPU layers execute directly without AttentionImpl."
        )

    @staticmethod
    def get_builder_cls() -> type[Any]:
        raise NotImplementedError(
            "DeepSeek-V4.1 TPU uses TPUModelRunner's shared metadata builder."
        )

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return list(_SUPPORTED_HEAD_SIZES)

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        del kv_cache_spec
        return [MultipleOf(1)]

    @classmethod
    def get_page_size(cls, vllm_config: VllmConfig) -> int:
        block_size = vllm_config.cache_config.block_size
        return block_size if block_size is not None else _DEFAULT_PAGE_SIZE

    @classmethod
    def get_min_page_size(cls, vllm_config: VllmConfig) -> int:
        del vllm_config
        return 1

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.BLHNC,)


def gather_cos_sin(positions: Tensor, rotary_emb: nn.Module) -> Tensor:
    """Gather per-token ``[T, rotary_dim]`` fp32 cos/sin rows with OOB clamping."""
    cos_sin_cache = cast(Tensor, rotary_emb.cos_sin_cache)
    max_pos = cos_sin_cache.shape[0] - 1
    # Avoid negative or out-of-range padding positions indexing cos_sin_cache OOB.
    clamped_positions = positions.clamp(0, max_pos).int()
    # Cast to float32: Pallas rope_op expects fp32 cos/sin rows, whereas
    # InGraphCosSinCache (#3352) returns bfloat16 when rotary_emb uses bf16.
    return cos_sin_cache.index_select(0, clamped_positions).float().contiguous()


def rotate_rope(
    inputs: Tensor,
    positions: Tensor,
    rotary_emb: nn.Module,
    kv_rope_op: Callable[[Tensor, Tensor], Tensor],
) -> Tensor:
    cos_sin = gather_cos_sin(positions, rotary_emb)
    return kv_rope_op(inputs.contiguous(), cos_sin)


def active_cache(layer: DsV41CacheMixin | nn.Module) -> PagedCacheRows | Tensor:
    if isinstance(layer, DsV41CacheMixin) and layer.paged_cache_rows is not None:
        return layer.paged_cache_rows
    return cast(Tensor, layer.kv_cache)


def layer_meta(prefix: str) -> AttentionMetadata | None:
    attn_metadata = forward_context.get_forward_context().attn_metadata
    if isinstance(attn_metadata, dict):
        return cast(AttentionMetadata | None, attn_metadata.get(prefix))
    return cast(AttentionMetadata | None, attn_metadata)


def block_table(meta: AttentionMetadata) -> Tensor:
    num_seqs = cast(Tensor, meta.seq_lens).shape[0]
    return cast(Tensor, meta.block_tables).reshape(num_seqs, -1)


def query_token_requests(query_start_loc: Tensor, positions: Tensor) -> Tensor:
    rows = torch.arange(positions.shape[0], dtype=torch.int32, device=positions.device)
    query_ends = query_start_loc[1:].to(positions.device)
    return (rows.unsqueeze(1) >= query_ends.unsqueeze(0)).sum(dim=-1, dtype=torch.int32)


def token_requests(meta: AttentionMetadata, positions: Tensor) -> Tensor:
    return query_token_requests(cast(Tensor, meta.query_start_loc), positions)


def cache_slots(
    cache: PagedCacheRows | Tensor,
    meta: AttentionMetadata,
    positions: Tensor,
    *,
    compress_ratio: int = 1,
    ring: bool = False,
) -> Tensor:
    """Resolve ``int32[T]`` paged cache slots, masking padded, OOB, and null blocks."""
    if cast(Tensor, meta.seq_lens).numel() == 0:
        return torch.full_like(positions, -1, dtype=torch.int32)
    table = block_table(meta)
    num_cols = table.shape[1]
    if num_cols == 0:
        return torch.full_like(positions, -1, dtype=torch.int32)
    records_per_page = cache.shape[1]
    req_indices = token_requests(meta, positions).clamp(0, table.shape[0] - 1)
    logical_positions = positions.int() // compress_ratio
    if ring:
        block_cols = torch.zeros_like(logical_positions)
        out_of_table = positions < 0
    else:
        raw_cols = logical_positions // records_per_page
        block_cols = raw_cols.clamp(0, num_cols - 1)
        # Avoid clamping OOB positions onto the last allocated page block.
        out_of_table = (positions < 0) | (raw_cols >= num_cols)
    flat_indices = (req_indices * num_cols + block_cols).long()
    blocks = table.reshape(-1).index_select(0, flat_indices).int()
    slots = blocks * records_per_page + logical_positions % records_per_page
    min_block = 1 if isinstance(cache, PagedCacheRows) and cache.null_block else 0
    token_rows = torch.arange(
        positions.shape[0], dtype=torch.int32, device=positions.device
    )
    query_limit = cast(Tensor, meta.query_start_loc)[-1].to(positions.device)
    invalid = (token_rows >= query_limit) | (blocks < min_block) | out_of_table
    return slots.masked_fill(invalid, -1)


def _context_starts(key: str, num_seqs: int, device: torch.device) -> Tensor | None:
    raw = forward_context.get_forward_context().additional_kwargs.get(key)
    if not (isinstance(raw, Tensor) and raw.numel() > 0):
        return None
    vals = raw.to(device=device, dtype=torch.int32)
    if vals.shape[0] >= num_seqs:
        return vals[:num_seqs]
    # Right-pad with 0 (no replay skip) rather than clamping onto the last entry,
    # which would duplicate a non-zero replay start onto trailing sequences.
    return F.pad(vals, (0, num_seqs - vals.shape[0]), value=0)


def replay_starts(
    num_seqs: int,
    device: torch.device,
    *,
    ced_decoder: bool = False,
) -> Tensor | None:
    # Prefix-hit SWA replay start: prefix-hit token count minus SWA window.
    window_starts = _context_starts("deepseek_v41_window_starts", num_seqs, device)
    if ced_decoder:
        # CED decoder start: max of (prompt length minus SWA window) and above.
        decoder_starts = _context_starts("deepseek_v41_replay_starts", num_seqs, device)
        # Decoder SWA (e.g., L20..L39): DeepSeek-V4.1 model forward sets both
        # keys with `decoder_starts` >= `window_starts` from CED tail
        # narrowing; `torch.maximum` enforces the stricter bound if both exist.
        if window_starts is not None and decoder_starts is not None:
            return torch.maximum(window_starts, decoder_starts)
        # Fallback when only one key is populated in ForwardContext.
        return decoder_starts if decoder_starts is not None else window_starts
    # Encoder SWA (e.g., L0..L19), non-CED, and `non_replay_write_mask`:
    # ignore decoder tail narrowing so full-prompt encoder SWA and
    # compressed-KV/index-K writes only honor `deepseek_v41_window_starts`.
    return window_starts


def non_replay_write_mask(
    meta: AttentionMetadata,
    positions: Tensor,
    window_size: int,
) -> Tensor:
    """Return ``bool[T]`` mask outside replay span ``[start, start + window_size)``."""
    num_seqs = max(cast(Tensor, meta.seq_lens).shape[0], 1)
    starts = replay_starts(num_seqs, positions.device, ced_decoder=False)
    if starts is None:
        return torch.ones_like(positions, dtype=torch.bool)
    req_indices = token_requests(meta, positions).clamp_max(starts.shape[0] - 1)
    seq_starts = starts[req_indices]
    in_replay_window = (
        (seq_starts > 0)
        & (positions >= seq_starts)
        & (positions < seq_starts + window_size)
    )
    return ~in_replay_window


def compressed_write_plan(
    cache: PagedCacheRows | Tensor,
    meta: AttentionMetadata,
    positions: Tensor,
    *,
    compress_ratio: int,
    window_size: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(rope_positions, slots, keep)`` for compressed KV/index writes."""
    # Avoid positions // ratio: compressed group j owns RoPE position j * ratio.
    rope_positions = (positions // compress_ratio) * compress_ratio
    slots = cache_slots(cache, meta, positions, compress_ratio=compress_ratio)
    keep = ((positions + 1) % compress_ratio == 0) & non_replay_write_mask(
        meta, positions, window_size
    )
    return rope_positions, slots, keep


__all__ = [
    "AttentionBackend",
    "active_cache",
    "block_table",
    "cache_slots",
    "compressed_write_plan",
    "gather_cos_sin",
    "get_kv_rope_op",
    "layer_meta",
    "non_replay_write_mask",
    "query_token_requests",
    "replay_starts",
    "rotate_rope",
    "token_requests",
]
