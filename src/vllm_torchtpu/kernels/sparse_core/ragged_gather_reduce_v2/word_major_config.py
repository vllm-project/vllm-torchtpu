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
"""Tiling of the word-major SparseCore gather-reduce (``word_major_kernel``)."""

import dataclasses

import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import config

# Output word rows per tile group: two rows of the (4, 128) tiles of the
# output's uint32 view. A tile group's column chunk leaves in one copy.
TILE_GROUP_WORDS = 8

# Output copies in flight from the tile-group stage.
NUM_STAGE_SLOTS = 3

# Cap on the columns per chunk. Each output word row pays a fixed cost per
# column chunk, so the chunk is as wide as VMEM allows: two 16-row gather
# buffers, the stage slots and the zero tile, at 1536 columns, leave room for
# a row list window of several thousand entries.
MAX_COL_CHUNK_SIZE = 1536

# Word rows a sub-chunk's word-row descriptors can address (17 bits).
MAX_WORDS = 1 << 17


class TileGroupCost:
    """Relative SparseCore cost of an output tile group, for splitting them evenly.

    The kernel is bound by its DMA traffic: every tile group, empty or not,
    writes its 8 output word rows, and every valid row gathers one input word
    row of the same width.
    """

    ROW: int = 1
    GROUP: int = TILE_GROUP_WORDS


def is_supported(cfg: config.Config) -> bool:
    """Whether the word-major kernel serves this call: a bfloat16 top-8 combine
    on a 16-lane SparseCore (tpu7x), the shape it was built and measured for.

    An output word row (a packed pair of tokens) then has 16 source slots, one
    SIMD vector: the row list is padded a slot vector at a time to keep a word
    row's rows in one 16-row sub-chunk. Narrower word rows have fewer rows each
    and do not amortize the fixed cost each word row pays per column chunk.
    """
    return (
        cfg.in_dtype == jnp.bfloat16
        and cfg.reduce_group_size == 8
        and cfg.sc_info.num_lanes == 16
        and cfg.num_words < MAX_WORDS
    )


@dataclasses.dataclass(frozen=True)
class WordMajorConfig(config.Config):
    """``config.Config`` with the word-major kernel's padding and buffers.

    With ``column_packed`` the source holds bfloat16 column pairs per 32-bit
    word (gmm_v2.pack_column_pairs) instead of the row pairs of x's own layout, so
    each gathered word carries two of the row's own values, not one.
    """

    column_packed: bool = False

    @property
    def max_col_chunk_size(self) -> int:
        return MAX_COL_CHUNK_SIZE

    @property
    def gather_cols(self) -> int:
        """Source words a row gathers per column chunk."""
        return self.col_chunk_size // 2 if self.column_packed else self.col_chunk_size

    @property
    def padded_input_size(self) -> int:
        return config.align_to(
            self.input_size, TILE_GROUP_WORDS * self.out_word_group_size
        )

    @property
    def num_tile_groups(self) -> int:
        return self.num_words // TILE_GROUP_WORDS

    @property
    def row_list_capacity(self) -> int:
        """Most row list entries (valid rows and padding) one partition holds.

        Runs of tile groups of near-equal cost (``TileGroupCost``) bound a
        partition's rows by the even share, the tile groups' share of the cost
        and one tile group's rows. Padding keeps each slot vector's rows in one
        sub-chunk, at most doubling them, plus one sub-chunk at the end.
        """
        group_share = pl.cdiv(
            self.num_tile_groups * TileGroupCost.GROUP,
            self.num_row_partitions * TileGroupCost.ROW,
        )
        group_rows = TILE_GROUP_WORDS * self.out_word_group_size
        rows = self.row_partition_size + group_share + group_rows
        return 2 * rows + self.sc_info.num_lanes

    @property
    def compact_in_chunk(self) -> int:
        """Slots the compaction stages per copy: whole groups of 16 vectors."""
        num_simd_lanes = self.sc_info.num_lanes
        return 4 * num_simd_lanes * num_simd_lanes

    @property
    def compact_out_chunk(self) -> int:
        """Row list entries the compaction writes to HBM per copy."""
        return 8 * self.tpu_info.num_lanes

    @property
    def index_padding(self) -> int:
        """Entries past the index and weight arrays' ends that the compaction's
        last staged chunk may read."""
        return self.compact_in_chunk

    @property
    def window_size(self) -> int:
        """Row list entries resident in VMEM at a time (a sub-chunk multiple)."""
        num_simd_lanes = self.sc_info.num_lanes
        words_per_subcore = int(self.sc_info.vmem_capacity_bytes // 4 * 0.9)
        # Resident scratch in 32-bit words: the row gather double-buffer, the
        # tile-group stage slots and zero tile, the generic shape's sums, and
        # the compaction's double-buffered index and weight chunks.
        fixed = (
            2 * num_simd_lanes * self.gather_cols
            + (NUM_STAGE_SLOTS + 1) * TILE_GROUP_WORDS * self.col_chunk_size
            + 2 * self.col_chunk_size
            + 4 * self.compact_in_chunk
        )
        # Three entry arrays (slot, source row, weight), each with a vector
        # of slack for the compaction's padding stores.
        window = (words_per_subcore - fixed) // 3 - num_simd_lanes
        window = window // self.compact_out_chunk * self.compact_out_chunk
        # A compaction round stages one input chunk's rows and their padding
        # behind a partial output chunk.
        min_window = config.align_to(
            self.compact_out_chunk + 2 * (self.compact_in_chunk + num_simd_lanes),
            self.compact_out_chunk,
        )
        assert window >= min_window, f"{window=} too small"
        capacity = config.align_to(self.row_list_capacity, self.compact_out_chunk)
        return max(min_window, min(window, capacity))

    @property
    def num_windows(self) -> int:
        return pl.cdiv(self.row_list_capacity, self.window_size)

    @property
    def row_list_region_size(self) -> int:
        """Per-subcore HBM region of each row list array: whole windows, and
        the compaction's last copy past them."""
        return self.num_windows * self.window_size + self.compact_out_chunk
