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
"""Temporary Draft-PR stub for DeepSeek-V4.1 cache helpers (PR-10/12a/12b).

Drop this commit on rebase once the full ``deepseek_v41`` cache, metadata, and
attention modules land on ``main`` (``git rebase --onto origin/main <commit1>``).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


class PagedCacheRows:
    """Temporary base class matching the real ``PagedCacheRows`` contract."""

    shape: tuple[int, ...]
    null_block: bool

    def __init__(self, shape: tuple[int, ...], *, null_block: bool = False) -> None:
        self.shape = shape
        self.null_block = null_block

    def numel(self) -> int:
        return math.prod(self.shape)

    def write(
        self,
        slots: Tensor,
        values: Tensor,
        *,
        records: Tensor | None = None,
        valid: Tensor | None = None,
        after_read: bool = False,
    ) -> None:
        del slots, values, records, valid, after_read
        raise NotImplementedError(
            "Temporary Draft-PR PagedCacheRows stub; rebase onto full "
            "DeepSeek-V4.1 cache before serving."
        )


class DsV41CacheMixin(nn.Module):
    """Temporary cache-binding mixin matching the real ``DsV41CacheMixin``."""

    null_block: bool = False
    _bound_cache: Any = None
    _tpu_paged_cache_rows: PagedCacheRows | None = None

    @property
    def paged_cache_rows(self) -> PagedCacheRows | None:
        return self._tpu_paged_cache_rows

    @property
    def kv_cache(self) -> Any:
        if torch.compiler.is_compiling() and self._tpu_paged_cache_rows is not None:
            return self._tpu_paged_cache_rows
        return self._bound_cache

    @kv_cache.setter
    def kv_cache(self, cache: Any) -> None:
        if cache is not self._bound_cache:
            self._bound_cache = cache
            self._tpu_paged_cache_rows = None
            self.null_block = False


def write_cache(
    cache: PagedCacheRows | Tensor,
    slots: Tensor,
    values: Tensor,
    valid: Tensor,
    after_read: bool = False,
    *,
    records: Tensor | None = None,
) -> None:
    """Scatter masked KV rows into a paged cache view or dense cache tensor."""
    num_rows = values.shape[0]
    valid_mask = valid[:num_rows]
    if isinstance(cache, PagedCacheRows):
        masked_records = (
            None if records is None else records[:num_rows].masked_fill(~valid_mask, -1)
        )
        cache.write(
            slots[:num_rows],
            values,
            records=masked_records,
            valid=valid_mask,
            after_read=after_read,
        )
        return
    valid_slots = slots[:num_rows].masked_fill(~valid_mask, -1)[valid_mask].long()
    if cache.ndim == values.ndim:
        cache[(valid_slots,)] = values[valid_mask]
    else:
        rows_per_page = cache.shape[1]
        cache[valid_slots // rows_per_page, valid_slots % rows_per_page] = values[
            valid_mask
        ]


__all__ = [
    "DsV41CacheMixin",
    "PagedCacheRows",
    "write_cache",
]
