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
import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


# ceil up to the nearest multiple of b.
def _align_to(a, b):
    return pl.cdiv(a, b) * b


class _CostModelConstants:
    # Limit on the number of outer loop pipeline iterations. Too many iterations
    # cause high cumulative pipeline overhead (e.g., from frequent pipeline
    # startup/teardown bubbles). We try to find partitioning that does not exceed
    # this limit on iterations.
    MAX_ITERATIONS: int = 40

    # Upper cap on the column chunk size processed per inner pipeline step.
    # While larger chunk sizes help utilize bandwidth better, excessively large
    # chunk sizes cause large pipeline bubbles. We cap it here to balance
    # efficiency and bubble sizes.
    MAX_COL_CHUNK_SIZE: int = 1024


@dataclasses.dataclass(frozen=True)
class Config:
    input_size: int
    hidden_size: int
    source_rows: int
    reduce_group_size: int
    in_dtype: Any
    core_axis_name: str
    subcore_axis_name: str
    tpu_info: pltpu.TpuInfo
    direct_bf16: bool = False

    def __post_init__(self):
        # Only supports either bf16 or fp32 for now.
        assert self.in_dtype in (jnp.bfloat16, jnp.float32)

    @property
    def sc_info(self):
        sc_info = self.tpu_info.sparse_core
        assert sc_info is not None
        return sc_info

    @property
    def num_tot_cores(self) -> int:
        return self.sc_info.num_cores * self.sc_info.num_subcores

    def get_num_row_subchunks(self, num_row_partitions: int) -> int:
        base_block_size = self.sc_info.num_lanes * num_row_partitions
        input_size_block = pl.cdiv(self.input_size, base_block_size)
        return max(1, min(4, input_size_block))

    def get_row_chunk_size(self, num_row_partitions: int) -> int:
        return self.sc_info.num_lanes * self.get_num_row_subchunks(num_row_partitions)

    @property
    def num_row_subchunks(self) -> int:
        return self.get_num_row_subchunks(self.num_row_partitions)

    @property
    def output_size(self) -> int:
        return self.input_size // self.reduce_group_size

    @property
    def in_dtype_bytes(self) -> int:
        return jax.dtypes.itemsize_bits(self.in_dtype) // 8

    @property
    def padded_input_size(self) -> int:
        align_val = self.num_row_partitions * self.reduce_group_size
        if self.direct_bf16:
            # 16 BF16 rows (one T(8, 128)(2, 1) tile) per partition for disjoint writes.
            align_val *= 16
        return _align_to(self.input_size, align_val)

    @property
    def padded_out_rows(self) -> int:
        return self.padded_input_size // self.reduce_group_size

    def direct_bf16_unsupported_reason(self) -> str | None:
        """Returns why ``direct_bf16`` cannot run for this config, or ``None``."""
        if self.in_dtype != jnp.bfloat16:
            return f"requires bfloat16 input, got {self.in_dtype}"
        if self.output_size <= 0:
            return f"requires positive output_size, got {self.output_size}"
        return None

    @property
    def should_fallback(self) -> bool:
        # For a small {input + output} both likely fit in TensorCore VMEM, where a
        # plain TC gather-reduce beats routing through SparseCore and HBM.
        if get_sparse_core_info(self.tpu_info) is None:
            return True
        vmem_capacity_threshold = self.tpu_info.vmem_capacity_bytes * 0.6
        source_size = self.source_rows * self.hidden_size * self.in_dtype_bytes
        # TODO: Improve fallback calculation logic.
        if source_size * 2 < vmem_capacity_threshold:
            return True
        if not self.has_legal_split:
            logger.warning_once(
                "ragged_gather_reduce_v2: hidden_size=%d splits into at most "
                "num_column_partitions=%d, which leaves more row partitions of "
                "the num_tot_cores=%d SparseCore subcores than the num_lanes=%d "
                "SIMD lanes; falling back to the TensorCore gather-reduce.",
                self.hidden_size,
                self.num_column_partitions,
                self.num_tot_cores,
                self.sc_info.num_lanes,
            )
            return True
        return False

    @property
    def has_legal_split(self) -> bool:
        """Whether the column split leaves at most one row partition per SIMD lane.

        Hidden 2816 = 128 x 22 splits into only 2 columns, too few for the 32
        subcores and 8 lanes of a v6e SparseCore.
        """
        return (
            self.num_tot_cores // self.num_column_partitions <= self.sc_info.num_lanes
        )

    @property
    def row_partition_size(self) -> int:
        return self.padded_input_size // self.num_row_partitions

    @property
    def row_partition_size_padded(self) -> int:
        # Pad each partition to a whole number of windows (fixed per-window DMA size).
        return _align_to(self.row_partition_size, self.window_size)

    @property
    def max_blocks_per_partition(self) -> int:
        return pl.cdiv(self.row_partition_size, self.row_chunk_size)

    @property
    def max_window(self) -> int:
        """Largest window of row-blocks whose resident sort permutation fits SPMEM.

        Streaming a fixed window instead of the whole partition makes SPMEM use
        independent of input_size; the clamp keeps small inputs single-window.
        """
        # Per-subcore tile_spmem budget in 32-bit words, kept 10% under to leave
        # headroom for TC-tiling padding.
        words_per_subcore = self.sc_info.vmem_capacity_bytes // 4
        num_simd_lanes = self.sc_info.num_lanes
        # Input-size-independent resident scratch (32-bit words): prev-row carry
        # (col_size), out_vmem + column gather double-buffer (3*lanes*col_chunk),
        # the num_rows + next-window-first-row vectors (2*lanes), and 6 row
        # index/dma buffers + the row gather pipeline double-buffers (10*row_chunk).
        fixed = (
            self.col_size
            + 3 * num_simd_lanes * self.col_chunk_size
            + 2 * num_simd_lanes
            + 10 * self.row_chunk_size
        )
        if self.direct_bf16:
            # +carry row, +is_odd_vmem, +dma_valid_vmem, -dma_src_row_vmem.
            fixed += self.col_size + self.row_chunk_size
        window = (int(words_per_subcore * 0.9) - fixed) // self.row_chunk_size
        return max(1, min(window, max(1, self.max_blocks_per_partition)))

    @property
    def window_size(self) -> int:
        """Number of rows whose sort permutation is resident per window."""
        return self.max_window * self.row_chunk_size

    @property
    def row_chunk_size(self) -> int:
        """Number of rows handled per row-pipeline block."""
        return self.get_row_chunk_size(self.num_row_partitions)

    @property
    def num_col_chunks(self) -> int:
        return self.col_size // self.col_chunk_size

    @property
    def row_shift(self) -> int:
        """log2 of how many source rows pack into one uint32 gather element.

        The SparseCore indirect DMA requires 32-bit elements: bfloat16 packs two
        source rows per uint32 (shift 1), float32 is 1:1 (shift 0).
        """
        input_packing = 32 // jax.dtypes.itemsize_bits(self.in_dtype)
        return input_packing.bit_length() - 1

    @property
    def num_row_partitions(self) -> int:
        """Calculates the number of row partitions."""
        num_simd_lanes = self.sc_info.num_lanes
        num_row_partitions = self.num_tot_cores // self.num_column_partitions
        assert self.has_legal_split, (
            f"{num_row_partitions=} must be <= {num_simd_lanes=}"
        )
        return num_row_partitions

    @property
    def num_column_partitions(self) -> int:
        """Calculates the number of row partitions."""
        # DMA constraint requires column partition to be multiple of lane size.
        # Prefer to use a large number of column partitions, as long as each
        # partition's size is not too small for DMA pipeline efficiency and each
        # partition's size can divide the hidden size.
        # Each column partition will do DMA pipelining on col_size.
        num_lanes = self.tpu_info.num_lanes
        num_simd_lanes = self.sc_info.num_lanes
        preferred_num_stages = 4
        num_column_partitions = 1
        while (
            self.num_tot_cores % (num_column_partitions * 2) == 0
            and self.hidden_size % (num_lanes * num_column_partitions * 2) == 0
            and self.hidden_size // (num_column_partitions * 2 * num_lanes)
            >= preferred_num_stages
        ):
            next_candidate = num_column_partitions * 2
            next_row_partitions = self.num_tot_cores // next_candidate

            # Calculate exactly how many pipeline invocations (outer loop).
            row_chunk_size = self.get_row_chunk_size(next_row_partitions)
            num_iterations = self.input_size // (row_chunk_size * next_row_partitions)

            # Too many row partitions for the SIMD lanes: split the columns
            # further before weighing the iteration count.
            if self.num_tot_cores // num_column_partitions > num_simd_lanes:
                num_column_partitions = next_candidate
                continue

            # Too many iterations cause high cumulative pipeline overhead. Set
            # the limit based on empirical data.
            if num_iterations > _CostModelConstants.MAX_ITERATIONS:
                break

            num_column_partitions = next_candidate
        # A hidden size too narrow for the preferred pipeline depth per column
        # partition (e.g. a 768-wide latent MoE) stops the loop above while
        # every SparseCore subcore is still its own row partition, more than
        # there are SIMD lanes. Give up pipeline depth for a legal
        # partitioning: keep halving each column partition's width (doubling
        # the partition count) while the partitions stay lane-aligned.
        while (
            self.num_tot_cores // num_column_partitions > num_simd_lanes
            and self.num_tot_cores % (num_column_partitions * 2) == 0
            and self.hidden_size % (num_lanes * num_column_partitions * 2) == 0
        ):
            num_column_partitions *= 2
        return num_column_partitions

    @property
    def aligned_hidden_size(self) -> int:
        """Calculates the aligned hidden size."""
        num_lanes = self.tpu_info.num_lanes
        return _align_to(self.hidden_size, num_lanes * self.num_column_partitions)

    @property
    def col_size(self) -> int:
        """Calculates the column size."""
        return self.aligned_hidden_size // self.num_column_partitions

    @property
    def col_chunk_size(self) -> int:
        """Picks the column chunk size the inner pipeline gathers at a time.

        The chunk is the largest divisor of ``col_size`` whose gather double-buffer
        still fits comfortably in SparseCore VMEM.
        """
        target_bytes = int(self.sc_info.vmem_capacity_bytes * 0.95)

        # uint32 gather buffer, double-buffered by emit_pipeline.
        num_simd_lanes = self.sc_info.num_lanes
        num_lanes = self.tpu_info.num_lanes
        bytes_per_col = num_simd_lanes * 4 * 2
        max_safe_col = (target_bytes // bytes_per_col // num_lanes) * num_lanes

        # Larger chunk sizes cause larger pipeline bubbles, so cap it.
        max_safe_col = min(max_safe_col, _CostModelConstants.MAX_COL_CHUNK_SIZE)

        start_col = (min(self.col_size, max_safe_col) // num_lanes) * num_lanes
        for chunk in range(start_col, num_lanes - 1, -num_lanes):
            if self.col_size % chunk == 0:
                return chunk
        return num_lanes
