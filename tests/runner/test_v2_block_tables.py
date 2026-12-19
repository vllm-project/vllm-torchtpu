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
"""Host-side block tables of the Model Runner V2 TPU runner: fixed rows per
request, kernel block ids, and reads in the batch order of the step."""

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner.v2.block_tables import TPUBlockTable, TPUBlockTables
from vllm_torchtpu.runner.v2.row_view import BatchRows


@pytest.fixture
def batch_rows() -> BatchRows:
    rows = BatchRows()
    # Batch position 0 is the request in row 3, position 1 in row 0, ...
    rows.bind(np.array([3, 0, 2]))
    return rows


class TestTPUBlockTable:
    def _table(self, batch_rows, kernel_block_size=16, max_blocks=4):
        return TPUBlockTable(
            kv_cache_block_size=16,
            kernel_block_size=kernel_block_size,
            max_num_reqs=4,
            max_num_kv_blocks_per_req=max_blocks,
            batch_rows=batch_rows,
        )

    def test_append_extends_a_row(self, batch_rows):
        table = self._table(batch_rows)
        table.append(3, [5, 6], overwrite=True)
        table.append(3, [7], overwrite=False)

        assert table.num_blocks_per_row[3] == 3
        # Row 3 is batch position 0.
        assert table.get_cpu_tensor()[0:1, :4].tolist() == [[5, 6, 7, 0]]

    def test_overwrite_starts_the_row_again_and_clears_old_ids(self, batch_rows):
        table = self._table(batch_rows)
        table.append(0, [5, 6, 7], overwrite=True)
        table.append(0, [9], overwrite=True)

        assert table.num_blocks_per_row[0] == 1
        assert table.get_cpu_tensor()[1:2, :4].tolist() == [[9, 0, 0, 0]]

    def test_overwrite_with_no_blocks_empties_the_row(self, batch_rows):
        table = self._table(batch_rows)
        table.append(0, [5, 6], overwrite=True)
        table.append(0, [], overwrite=True)

        assert table.num_blocks_per_row[0] == 0
        assert table.get_cpu_tensor()[1:2, :4].tolist() == [[0, 0, 0, 0]]

    def test_manager_blocks_split_into_kernel_blocks(self, batch_rows):
        table = self._table(batch_rows, kernel_block_size=4, max_blocks=2)

        assert table.blocks_per_kv_block == 4
        assert table.block_size == 4
        assert table.kv_cache_block_size == 16
        assert table.max_num_blocks_per_req == 8

        table.append(2, [3, 1], overwrite=True)

        # Manager block b -> kernel blocks 4b .. 4b + 3.
        assert table.get_cpu_tensor()[2:3, :8].tolist() == [
            [12, 13, 14, 15, 4, 5, 6, 7]
        ]

    def test_append_past_the_row_capacity_raises(self, batch_rows):
        table = self._table(batch_rows, max_blocks=2)
        table.append(0, [1, 2], overwrite=True)
        with pytest.raises(RuntimeError, match="exceeds the row capacity"):
            table.append(0, [3], overwrite=False)

    def test_kernel_block_size_must_divide_the_manager_block_size(self, batch_rows):
        with pytest.raises(ValueError, match="must divide"):
            self._table(batch_rows, kernel_block_size=5)

    def test_batch_view_follows_the_batch_order(self, batch_rows):
        table = self._table(batch_rows)
        for row in range(4):
            table.append(row, [row + 1], overwrite=True)

        assert table.get_cpu_tensor()[0:3, :1].tolist() == [[4], [1], [3]]
        batch_rows.swap(0, 1)
        assert table.get_cpu_tensor()[0:3, :1].tolist() == [[1], [4], [3]]
        assert table.get_cpu_tensor().dtype == torch.int32


class TestTPUBlockTables:
    def test_append_block_ids_writes_every_group(self, batch_rows):
        tables = TPUBlockTables(
            kv_cache_block_sizes=[16, 32],
            kernel_block_sizes=[16, 16],
            max_num_reqs=4,
            max_num_kv_blocks_per_req=[4, 2],
            batch_rows=batch_rows,
        )

        tables.append_block_ids(3, ([1, 2], [5]), overwrite=True)
        tables.append_block_ids(3, ([3], []), overwrite=False)
        tables.apply_staged_writes()

        assert len(tables) == 2
        assert tables[0].get_cpu_tensor()[0:1, :4].tolist() == [[1, 2, 3, 0]]
        # Group 1 splits each 32-token block into two 16-token kernel blocks.
        assert tables[1].get_cpu_tensor()[0:1, :4].tolist() == [[10, 11, 0, 0]]

    def test_mismatched_group_arguments_raise(self, batch_rows):
        with pytest.raises(ValueError, match="one of each"):
            TPUBlockTables([16], [16, 16], 4, [4], batch_rows)

    def test_no_groups_is_falsy(self, batch_rows):
        assert not TPUBlockTables([], [], 4, [], batch_rows)
