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
"""Per-request host arrays addressed by batch position.

Model Runner V2 keeps each request in one fixed row of its state arrays and
picks a new request order every step. An index mapping gives the row of each
batch position: ``rows[batch_pos] == request row``.

The TPU step code indexes per-request arrays by batch position. ``RowView``
lets it keep doing that on fixed-row storage: ``view[i]`` reads or writes
``base[rows[i]]``. ``BatchRows`` holds the mapping of the current step and is
shared by every view of that step, so rebinding or swapping two positions
updates all of them at once.
"""

from typing import Any

import numpy as np
import torch


class BatchRows:
    """The request row of each batch position in the current step."""

    def __init__(self) -> None:
        self.rows = np.empty(0, dtype=np.intp)
        # The same mapping as Python ints: the step code reads and writes one
        # request at a time in several loops, and indexing a list with an int
        # is much cheaper than indexing an array.
        self.row_list: list[int] = []

    def bind(self, rows: np.ndarray) -> None:
        # Copied: `swap` writes in place, and the caller keeps its array.
        self.rows = np.array(rows, dtype=np.intp)
        self.row_list = self.rows.tolist()

    def swap(self, i: int, j: int) -> None:
        self.rows[[i, j]] = self.rows[[j, i]]
        row_list = self.row_list
        row_list[i], row_list[j] = row_list[j], row_list[i]

    def __len__(self) -> int:
        return len(self.row_list)


class RowView:
    """A per-request host array, indexed by batch position.

    The first index is a batch position (int, slice or int array) and is
    mapped to request rows; later indices pass through unchanged. An int first
    index gives a writable view of ``base``; a slice or array first index
    gives a copy, as NumPy advanced indexing does. Assignment always writes
    through to ``base``.
    """

    def __init__(self, base: np.ndarray, batch_rows: BatchRows) -> None:
        self._base = base
        self._batch_rows = batch_rows
        self._row_shape = base.shape[1:]

    def _key(self, key: Any) -> Any:
        batch_rows = self._batch_rows
        if type(key) is tuple:
            first = key[0]
            if type(first) is int:
                return (batch_rows.row_list[first], *key[1:])
            return (batch_rows.rows[first], *key[1:])
        return batch_rows.rows[key]

    def __getitem__(self, key: Any) -> Any:
        # One request at a time is the common access; keep it to one call.
        if type(key) is int:
            return self._base[self._batch_rows.row_list[key]]
        return self._base[self._key(key)]

    def __setitem__(self, key: Any, value: Any) -> None:
        if type(key) is int:
            self._base[self._batch_rows.row_list[key]] = value
        else:
            self._base[self._key(key)] = value

    def __len__(self) -> int:
        return len(self._batch_rows)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        values = self._base[self._batch_rows.rows]
        return values if dtype is None else values.astype(dtype, copy=False)

    @property
    def shape(self) -> tuple[int, ...]:
        return (len(self._batch_rows.row_list), *self._row_shape)


class TensorRowView(RowView):
    """A ``RowView`` whose reads return ``torch.Tensor`` copies.

    For consumers that slice a per-request table and hand the result to torch
    (for example, block tables copied into an H2D staging buffer).
    """

    def __getitem__(self, key: Any) -> torch.Tensor:
        return torch.from_numpy(np.asarray(self._base[self._key(key)]))

    @property
    def dtype(self) -> torch.dtype:
        return torch.from_numpy(self._base[:0]).dtype
