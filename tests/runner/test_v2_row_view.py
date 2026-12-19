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
"""Batch-position views over fixed-row request arrays: reads and writes go
to the request row of each batch position."""

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner.v2.row_view import BatchRows, RowView, TensorRowView


@pytest.fixture
def batch_rows() -> BatchRows:
    rows = BatchRows()
    # Batch position 0 is the request in row 3, position 1 in row 0, ...
    rows.bind(np.array([3, 0, 2]))
    return rows


class TestRowView:
    def test_reads_map_batch_positions_to_rows(self, batch_rows):
        base = np.array([10, 11, 12, 13])
        view = RowView(base, batch_rows)

        assert view[0] == 13
        assert view[-1] == 12
        assert view[np.int64(1)] == 10
        assert view[1:3].tolist() == [10, 12]
        assert view[np.array([2, 0])].tolist() == [12, 13]
        assert np.asarray(view).tolist() == [13, 10, 12]
        assert len(view) == 3
        assert view.shape == (3,)

    def test_writes_go_through_to_the_request_rows(self, batch_rows):
        base = np.array([10, 11, 12, 13])
        view = RowView(base, batch_rows)

        view[0] = 99
        view[1:3] = [70, 71]
        view[2] -= 1

        # Row 1 is not in the batch and stays untouched.
        assert base.tolist() == [70, 11, 70, 99]

    def test_two_dimensional_access_passes_later_indices_through(self, batch_rows):
        base = np.arange(12).reshape(4, 3)
        view = RowView(base, batch_rows)

        assert view[0, 1] == base[3, 1]
        assert view[np.intp(0), 1] == base[3, 1]
        assert view[1, 1:].tolist() == base[0, 1:].tolist()
        assert view[:2, :2].tolist() == base[[3, 0], :2].tolist()
        assert view.shape == (3, 3)

        view[2, 1:3] = [50, 51]
        assert base[2].tolist() == [6, 50, 51]

    def test_int_first_index_gives_a_writable_view_of_the_row(self, batch_rows):
        base = np.zeros((4, 3), dtype=np.int32)
        RowView(base, batch_rows)[0, :2][:] = 7
        assert base[3].tolist() == [7, 7, 0]

    def test_views_follow_rebind_and_swap(self, batch_rows):
        base = np.array([10, 11, 12, 13])
        view = RowView(base, batch_rows)

        batch_rows.swap(0, 2)
        assert np.asarray(view).tolist() == [12, 10, 13]

        batch_rows.bind(np.array([1]))
        assert np.asarray(view).tolist() == [11]
        assert len(view) == 1

    def test_bind_copies_the_mapping(self, batch_rows):
        mapping = np.array([1, 2])
        batch_rows.bind(mapping)
        batch_rows.swap(0, 1)
        assert mapping.tolist() == [1, 2]

    def test_tensor_row_view_reads_torch_tensors(self, batch_rows):
        base = np.arange(12, dtype=np.int32).reshape(4, 3)
        view = TensorRowView(base, batch_rows)

        rows = view[0:2, :2]

        assert isinstance(rows, torch.Tensor)
        assert rows.tolist() == [[9, 10], [0, 1]]
        assert view.dtype == torch.int32
