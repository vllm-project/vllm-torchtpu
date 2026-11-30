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
"""Temporary Draft-PR stub for DeepSeek-V4.1 metadata helpers (PR-10/12a/12b).

Drop this commit on rebase once the full ``deepseek_v41`` cache, metadata, and
attention modules land on ``main`` (``git rebase --onto origin/main <commit1>``).
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
from torch import Tensor

from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

from .cache import DsV41CacheMixin, PagedCacheRows


def active_cache(layer: DsV41CacheMixin | nn.Module) -> PagedCacheRows | Tensor:
    """Return the bound paged cache view when present, else the dense tensor."""
    if isinstance(layer, DsV41CacheMixin) and layer.paged_cache_rows is not None:
        return layer.paged_cache_rows
    return cast(Tensor, layer.kv_cache)


def _query_token_requests(query_start_loc: Tensor, positions: Tensor) -> Tensor:
    rows = torch.arange(positions.shape[0], dtype=torch.int32, device=positions.device)
    query_ends = query_start_loc[1:].to(positions.device)
    return (rows.unsqueeze(1) >= query_ends.unsqueeze(0)).sum(dim=-1, dtype=torch.int32)


def token_requests(meta: AttentionMetadata, positions: Tensor) -> Tensor:
    """Map each scheduled token row to its request index in ``meta``."""
    return _query_token_requests(cast(Tensor, meta.query_start_loc), positions)


def cache_slots(
    cache: PagedCacheRows | Tensor,
    meta: AttentionMetadata,
    positions: Tensor,
    *,
    compress_ratio: int = 1,
    ring: bool = False,
) -> Tensor:
    """Resolve ``int32[T]`` physical slots, masking padded, OOB, and null blocks."""
    seq_lens = cast(Tensor, meta.seq_lens)
    if seq_lens.numel() == 0:
        return torch.full_like(positions, -1, dtype=torch.int32)
    table = cast(Tensor, meta.block_tables).reshape(seq_lens.shape[0], -1)
    num_cols = table.shape[1]
    if num_cols == 0:
        return torch.full_like(positions, -1, dtype=torch.int32)
    rows_per_page = cache.shape[1]
    req_indices = token_requests(meta, positions).clamp(0, table.shape[0] - 1)
    logical_positions = positions.int() // compress_ratio
    if ring:
        block_cols = torch.zeros_like(logical_positions)
        out_of_table = positions < 0
    else:
        raw_cols = logical_positions // rows_per_page
        block_cols = raw_cols.clamp(0, num_cols - 1)
        out_of_table = (positions < 0) | (raw_cols >= num_cols)
    flat_indices = (req_indices * num_cols + block_cols).long()
    blocks = table.reshape(-1).index_select(0, flat_indices).int()
    slots = blocks * rows_per_page + logical_positions % rows_per_page
    min_block = 1 if isinstance(cache, PagedCacheRows) and cache.null_block else 0
    token_rows = torch.arange(
        positions.shape[0], dtype=torch.int32, device=positions.device
    )
    query_limit = cast(Tensor, meta.query_start_loc)[-1].to(positions.device)
    invalid = (token_rows >= query_limit) | (blocks < min_block) | out_of_table
    return slots.masked_fill(invalid, -1)


__all__ = [
    "active_cache",
    "cache_slots",
    "token_requests",
]
