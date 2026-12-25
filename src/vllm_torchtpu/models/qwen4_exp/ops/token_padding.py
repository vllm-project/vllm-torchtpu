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
"""Pure stateless PyTorch ops for the padding rows of a token bucket."""

from __future__ import annotations

import torch


def zero_padded_rows(
    x: torch.Tensor,
    num_valid_tokens: torch.Tensor,
    *,
    shard_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zeroes the rows of ``x`` that fall past the step's real tokens.

    Row ``i`` is zeroed when ``i + shard_index * x.shape[0]`` is at or past
    ``num_valid_tokens``. ``shard_index`` is None when ``x`` holds every row.
    """
    row = torch.arange(x.shape[0], dtype=torch.int32, device=x.device)
    if shard_index is not None:
        row = row + shard_index * x.shape[0]
    keep = (row < num_valid_tokens).view(-1, *([1] * (x.ndim - 1)))
    return torch.where(keep, x, torch.zeros_like(x))
