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
"""Token-to-request lookups into short per-request tables.

XLA:TPU lowers a gather from a table of a few dozen entries, and a
``bucketize`` against one, to a chain of selects that takes every table entry
as a separate scalar operand, so the fusion's cost grows with the request
count, mostly in scalar-operand staging. Comparing against the whole table at once is a
single vector fusion. Both forms are exact for integer tables. The one-hot
form is the shared feature `onehot_table_lookup`, read at trace time.
"""

import torch

from vllm_torchtpu import model_features


def take(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``table[index]`` for a short 1-D integer ``table``.

    Negative indices wrap once and the result is clamped into range, as the
    lowered gather does.
    """
    if not model_features.current().onehot_table_lookup:
        return table[index]
    size = table.shape[0]
    index = torch.where(index < 0, index + size, index).clamp(0, size - 1)
    entries = torch.arange(size, device=index.device, dtype=index.dtype)
    hit = index.unsqueeze(-1) == entries
    return torch.where(hit, table, torch.zeros_like(table)).sum(-1, dtype=table.dtype)


def bucketize_right(
    values: torch.Tensor, boundaries: torch.Tensor, out_int32: bool = False
) -> torch.Tensor:
    """``torch.bucketize(values, boundaries, right=True, out_int32=out_int32)``.

    ``boundaries`` sorted.
    """
    if not model_features.current().onehot_table_lookup:
        return torch.bucketize(values, boundaries, right=True, out_int32=out_int32)
    dtype = torch.int32 if out_int32 else torch.int64
    return (boundaries <= values.unsqueeze(-1)).sum(-1, dtype=dtype)
