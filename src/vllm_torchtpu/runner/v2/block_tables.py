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
"""Host-side block tables for the Model Runner V2 TPU runner.

``TPUBlockTables`` has the two methods V2's request bookkeeping calls on its
``BlockTables``: ``append_block_ids`` and ``apply_staged_writes``. Like V2, it
keeps one fixed row per request; unlike V2, the rows are host memory, because
the TPU runner stages block tables to the device itself.

Each group stores kernel block ids, as ``KernelBlockTable`` does for the V1
runner (``kernel_block_ids``).
"""

from collections.abc import Sequence

import numpy as np

from vllm_torchtpu.runner.kernel_block_table import kernel_block_ids
from vllm_torchtpu.runner.v2.row_view import BatchRows, TensorRowView


class TPUBlockTable:
    """The block ids of one KV cache group, one fixed row per request.

    ``block_size`` and ``max_num_blocks_per_req`` are in kernel blocks;
    ``kv_cache_block_size`` is the manager block size.
    """

    def __init__(
        self,
        kv_cache_block_size: int,
        kernel_block_size: int,
        max_num_reqs: int,
        max_num_kv_blocks_per_req: int,
        batch_rows: BatchRows,
    ) -> None:
        split, remainder = divmod(kv_cache_block_size, kernel_block_size)
        if remainder:
            raise ValueError(
                f"kernel_block_size {kernel_block_size} must divide the "
                f"manager block size {kv_cache_block_size}"
            )
        self.block_size = kernel_block_size
        self.kv_cache_block_size = kv_cache_block_size
        self.blocks_per_kv_block = split
        self.max_num_blocks_per_req = max_num_kv_blocks_per_req * split
        self.num_blocks_per_row = np.zeros(max_num_reqs, dtype=np.int32)
        self._table = np.zeros(
            (max_num_reqs, self.max_num_blocks_per_req), dtype=np.int32
        )
        self._batch_view = TensorRowView(self._table, batch_rows)

    def append(self, req_index: int, block_ids: Sequence[int], overwrite: bool) -> None:
        """Append manager ``block_ids`` to row ``req_index``.

        ``overwrite`` starts the row again from its first block, for a new
        request that takes over the row.
        """
        num_blocks = int(self.num_blocks_per_row[req_index])
        if overwrite:
            # Clear the previous owner's ids, as V1 cleared the row of a
            # request that left the batch.
            self._table[req_index, :num_blocks] = 0
            num_blocks = 0
        if not block_ids:
            self.num_blocks_per_row[req_index] = num_blocks
            return
        split = self.blocks_per_kv_block
        kernel_ids = block_ids if split == 1 else kernel_block_ids(block_ids, split)
        end = num_blocks + len(kernel_ids)
        if end > self.max_num_blocks_per_req:
            raise RuntimeError(
                f"Block table write for request row {req_index} exceeds the "
                f"row capacity ({end} > {self.max_num_blocks_per_req})"
            )
        self._table[req_index, num_blocks:end] = kernel_ids
        self.num_blocks_per_row[req_index] = end

    def get_cpu_tensor(self) -> TensorRowView:
        """The block table rows of the current batch, in batch order."""
        return self._batch_view


class TPUBlockTables:
    """One ``TPUBlockTable`` per KV cache group."""

    def __init__(
        self,
        kv_cache_block_sizes: Sequence[int],
        kernel_block_sizes: Sequence[int],
        max_num_reqs: int,
        max_num_kv_blocks_per_req: Sequence[int],
        batch_rows: BatchRows,
    ) -> None:
        if not (
            len(kv_cache_block_sizes)
            == len(kernel_block_sizes)
            == len(max_num_kv_blocks_per_req)
        ):
            raise ValueError(
                f"Got {len(kv_cache_block_sizes)} block sizes, "
                f"{len(kernel_block_sizes)} kernel block sizes and "
                f"{len(max_num_kv_blocks_per_req)} row widths; one of each "
                "is needed per KV cache group."
            )
        self.block_tables = [
            TPUBlockTable(
                kv_cache_block_size,
                kernel_block_size,
                max_num_reqs,
                max_num_kv_blocks,
                batch_rows,
            )
            for kv_cache_block_size, kernel_block_size, max_num_kv_blocks in zip(
                kv_cache_block_sizes, kernel_block_sizes, max_num_kv_blocks_per_req
            )
        ]

    def append_block_ids(
        self,
        req_index: int,
        new_block_ids: tuple[list[int], ...],
        overwrite: bool,
    ) -> None:
        for block_table, block_ids in zip(self.block_tables, new_block_ids):
            block_table.append(req_index, block_ids, overwrite)

    def apply_staged_writes(self) -> None:
        return None

    def __getitem__(self, group_id: int) -> TPUBlockTable:
        return self.block_tables[group_id]

    def __len__(self) -> int:
        return len(self.block_tables)
