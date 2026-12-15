# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""TPU v7 tiles and pipeline depths for the packed FP8 indexer."""

import math
from dataclasses import astuple, dataclass

import jax
from jax.experimental.pallas import tpu as pltpu

from .cache import PAGE_RECORDS, PAGE_ROWS


@dataclass(frozen=True)
class PagedMQAConfig:
    """Paged MQA tiles and pipeline depths."""

    query_tile: int = 8
    key_tile: int = 16384
    issue_depth: int = 4
    key_buffers: int = 4

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in astuple(self)):
            raise ValueError(
                "Paged MQA tiles and issue_depth must be positive integers"
            )
        if self.key_buffers < 2:
            raise ValueError("Paged MQA needs at least two K buffers to overlap DMA")


# TPU v7, H32/D128, transposed packed FP8 pages.
PACKED_FP8_MQA_CONFIG = PagedMQAConfig(6, 65536, 10, 4)
PACKED_FP8_PREPARED_MQA_CONFIG = PagedMQAConfig(2, 32768, 12, 6)
# Query pairs per gathered-scorer iteration; they share one MXU issue window.
PACKED_FP8_PREPARED_PAIRS = 2

# v7 H32/D128: fully static prefixes avoid dynamic per-fragment addresses.
# A 4K step bounds inactive computation while retaining a long scheduling window.
PACKED_FP8_PREPARED_PREFIX_TOKENS = 4096

# Round the work for each request within a dense K tile to this many keys.
PACKED_FP8_DENSE_SHORT_KEY_TILE = 16384

# Bound short-output padding to one tile; 4K is the smallest measured choice.
PACKED_FP8_DENSE_MIN_KEY_TILE = 4096


def paged_mqa_key_tile(width: int, page_size: int, cap: int) -> int:
    """Balance tiles at the device MXU-column granularity."""
    info = pltpu.get_tpu_info()
    # TPU v7 dense_logits_v2 packs 4-fragment K groups (_GROUP = 4); align tiles
    # to 4 * mxu_column_size (1024) for non-1024-aligned widths such as 98,832.
    granularity = (
        4 * info.mxu_column_size if info.generation == 7 else info.mxu_column_size
    )
    alignment = math.lcm(page_size, granularity)
    # Tiny storage pages use padded owner rows; keep the same K-buffer budget.
    page_rows = (PAGE_ROWS * page_size + PAGE_RECORDS - 1) // PAGE_RECORDS
    cap = cap * PAGE_ROWS * page_size // (PAGE_RECORDS * page_rows)
    cap = max(alignment, cap // alignment * alignment)
    tiles = max(1, (width + cap - 1) // cap)
    tile = (width + tiles * alignment - 1) // (tiles * alignment) * alignment
    return max(min(cap, PACKED_FP8_DENSE_MIN_KEY_TILE), tile)


def paged_mqa_query_tile(query_size: int, heads: int) -> int:
    """Bound queries by the MXU footprint and head-reduction sublanes."""
    info = pltpu.get_tpu_info()
    return min(query_size, info.num_sublanes, max(1, info.mxu_column_size // heads))


def indexer_query_rows(tokens: int, query_tile: int) -> int:
    """Derive query chunks from query tiles and the SparseCore wave size."""
    if jax.default_backend() != "tpu":
        return tokens
    sc = pltpu.get_tpu_info().sparse_core
    if sc is None:
        return tokens
    sc_width = sc.num_cores * sc.num_subcores
    wave = math.lcm(query_tile, sc_width)
    chunk = math.gcd(tokens, wave)
    if chunk % query_tile == 0:
        # Split a single multi-wave batch (e.g. 48 or 96) in half so TC and SC
        # overlap without splitting query tiles or underfilling a single core.
        if chunk == tokens and chunk > sc_width and chunk % (2 * query_tile) == 0:
            return chunk // 2
        return chunk
    # SC-wave-aligned batches not divisible by query_tile (e.g. 64, 128, 256)
    # still overlap TC and SC on whole waves with bounded unroll count.
    if tokens % sc_width == 0 and tokens >= 2 * sc_width:
        waves = tokens // sc_width
        for tiles in (4, 2):
            if waves % tiles == 0 and (tiles == 2 or tokens // tiles >= 2 * sc_width):
                return tokens // tiles
        return sc_width
    return tokens


def topk_reconstruction_threshold(k: int) -> int:
    """Bound the live candidate excess proportionally to the output width."""
    return min(8192, 4 * k)


# Rolling SparseCore gather: three buffers overlap reads and writes for 8-token blocks.
PAGED_MQA_GATHER_CONFIG = {(8, 1): (96, 3), (8, 2): (64, 3)}

# (candidate block, physical page, banks): pages per tile and pipeline buffers.
PAGED_MQA_FRAGMENT_GATHER_CONFIG = {(8, 128, 2): (64, 4)}
