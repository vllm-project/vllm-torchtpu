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

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/prefill_tiles.py
#   at 473dda4acce94f0d133b73352ede6c9f9819a7f2.
#   Owned by models/qwen4_exp from this copy on.
"""QSA prefill tile choices."""

from typing import Literal, overload

import jax
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.logger import init_logger

from .. import envs

logger = init_logger(__name__)

# Query block -> scoped VMEM MiB. Q256/KV256 compiles to 61.13 MiB on v7;
# Q128 is retained for environments where the full graph cannot spare 62 MiB.
PAIRED_PAGE_VMEM_MIB = {128: 61, 256: 62}

# (chip, tokens, query heads, KV heads, head dim, compression ratio,
#  physical cache page shape, query dtype, cache dtype) -> (query block, KV tile).
# T8192, contexts 0/8192, uniform/recent selections: Q256/KV256 reduced isolated
# latency 22-37% relative to Q256/KV128 with FP32 attention accumulation.
# The unified serving pool uses 1664-token pages (13 mask segments), and a
# TP1 pipeline stage's 3200-token pages (25 segments); dedicated attention
# caches use 128. All require segment-wise addressing.
SPARSE_PREFILL_TILES = {
    (
        pltpu.ChipVersion.TPU_7X,
        8192,
        24,
        2,
        256,
        4,
        (page_size, 1, 4, 256),
        "bfloat16",
        "float8_e4m3fn",
    ): (256, 256)
    for page_size in (128, 1664)
}
# A TP1 pipeline stage's 3200-token pages: Q256/KV512 instead of Q256/KV256.
# A longer KV tile amortizes the per-tile FP32 accumulator rescale and KV decode
# over more keys (as the TP-shard tiles below found); one paired QSA call is
# still ~35 ms of the odd/even stage gap at 256k.
SPARSE_PREFILL_TILES.update(
    {
        (
            pltpu.ChipVersion.TPU_7X,
            8192,
            24,
            2,
            256,
            4,
            (3200, 1, 4, 256),
            "bfloat16",
            "float8_e4m3fn",
        ): (256, 512)
    }
)

# Tensor-parallel ranks hold one KV head and 24 / TP query heads (TP8 Q3,
# TP4 Q6, TP2 Q12), which missed the table above and fell back to Q256/KV128.
# (chip, query heads, KV heads, head dim, compression ratio, cache row shape,
#  query dtype, cache dtype) -> (query block, KV tile, query subtile), for any
# token count and any 128-aligned page size (the KV tile DMA splits at
# 128-token mask segments; TP8 serving uses 512-token pages). Longer KV
# tiles and query blocks amortize the per-tile FP32 accumulator rescale, KV
# decode and loop overhead over more keys and rows. v7 isolated latency,
# T8192 at a 94k-token prefix, uniform top-512 selections, Q256/KV128 ->
# tuned (ms): Q3 32.3 -> 9.0, Q6 43.7 -> 12.7, Q12 69.2 -> 23.6 (KV1024
# exceeds VMEM at Q12). Q1024 was about 8% faster still at T8192, but a short
# prefill pays for a whole query block over its full context, so the query
# block stays at 512.
SHARD_PREFILL_TILES = {
    (
        pltpu.ChipVersion.TPU_7X,
        query_heads,
        1,
        256,
        4,
        (1, 4, 256),
        "bfloat16",
        "float8_e4m3fn",
    ): tiles
    for query_heads, tiles in (
        (3, (512, 1024, 256)),
        (6, (512, 1024, 128)),
        (12, (512, 512, 128)),
    )
}


@overload
def get_sparse_prefill_tiles(
    query: jax.Array,
    cache: jax.Array,
    *,
    kv_heads: int,
    ratio: int,
    with_query_tile: Literal[False] = ...,
) -> tuple[int, int]: ...


@overload
def get_sparse_prefill_tiles(
    query: jax.Array,
    cache: jax.Array,
    *,
    kv_heads: int,
    ratio: int,
    with_query_tile: Literal[True],
) -> tuple[int, int, int | None]: ...


@overload
def get_sparse_prefill_tiles(
    query: jax.Array,
    cache: jax.Array,
    *,
    kv_heads: int,
    ratio: int,
    with_query_tile: bool,
) -> tuple[int | None, ...]: ...


def get_sparse_prefill_tiles(
    query: jax.Array,
    cache: jax.Array,
    *,
    kv_heads: int,
    ratio: int,
    with_query_tile: bool = False,
) -> tuple[int | None, ...]:
    """Select measured tiles, otherwise use one 32-group selection word.

    ``with_query_tile`` appends the query subtile, or None for the kernel's
    default.
    """
    tiles = _get_sparse_prefill_tiles(query, cache, kv_heads=kv_heads, ratio=ratio)
    if len(tiles) == 2:
        tiles = (*tiles, None)
    # VLLM_TPU_QSA_PREFILL_QUERY_TILE: a query subtile for paired-page entries
    # that leave it to the kernel. Query rows are independent, so the output is
    # bitwise unchanged; only how many rows share one decoded KV tile changes.
    subtile = envs.VLLM_TPU_QSA_PREFILL_QUERY_TILE
    if (
        subtile
        and tiles[2] is None
        and tiles[1] in (256, 512, 1024, 2048)
        and not cache.shape[1] % 128
        and subtile % 8 == 0
        and subtile < tiles[0]
        and tiles[0] % subtile == 0
    ):
        tiles = (tiles[0], tiles[1], subtile)
    return tiles if with_query_tile else tiles[:2]


def _get_sparse_prefill_tiles(query, cache, *, kv_heads, ratio):
    tokens, query_heads, head_dim = query.shape
    key = (
        pltpu.get_tpu_info().chip_version,
        tokens,
        query_heads,
        kv_heads,
        head_dim,
        ratio,
        cache.shape[1:],
        str(query.dtype),
        str(cache.dtype),
    )
    shard = SHARD_PREFILL_TILES.get((*key[:1], *key[2:6], cache.shape[2:], *key[7:]))
    if (
        key not in SPARSE_PREFILL_TILES
        and shard is not None
        and not (cache.shape[1] % 128)
    ):
        query_block, kv_tile, query_tile = shard
        # Small steps: do not pad a few hundred tokens to a long query block.
        while query_block > 256 and query_block >= 2 * tokens:
            query_block //= 2
        return query_block, kv_tile, min(query_tile, query_block)
    # The table was measured at T8192, but a pipeline stage's dynamic chunks run
    # any multiple of the chunk granule (1024 tokens); a deep-context chunk cut
    # to 7168 tokens missed it and ran the unpaired Q256/KV128 kernel. The
    # paired-page tiles need only query blocks that divide the step, so reuse
    # the T8192 entry for any step that is a multiple of its query block.
    def _maybe_page_align_qb(tiles: tuple[int, int]) -> tuple[int, int]:
        if (
            envs.VLLM_TPU_QSA_PREFILL_PAGE_ALIGN_QB
            and tiles[0] == 256
            and cache.shape[1] % 256 != 0
            and cache.shape[1] % 128 == 0
            and tokens >= 1024
            and tokens % 128 == 0
        ):
            return 128, tiles[1]
        return tiles

    if key not in SPARSE_PREFILL_TILES:
        full = (key[0], 8192, key[2], key[3], key[4], key[5], key[6], key[7], key[8])
        tiles = SPARSE_PREFILL_TILES.get(full)
        if tiles is not None:
            tiles = _maybe_page_align_qb(tiles)
        if tiles is not None and tokens % tiles[0] == 0:
            return tiles
        # VLLM_TPU_QSA_PREFILL_Q128_FALLBACK (gated): a TP1 stage's 3200-token
        # bucket is not a multiple of the 256-row query block, so it fell back
        # to the unpaired Q256/KV128 kernel. Half the query block keeps the
        # paired KV tile; its output equals the Q256/KV512 computation bit for
        # bit (query rows are independent), so 3200-token steps match the
        # 4096/6400/8192 buckets. Not bitwise against the 3200-token KV128
        # output (the online softmax regroups at 512 keys).
        if (
            envs.VLLM_TPU_QSA_PREFILL_Q128_FALLBACK
            and tiles is not None
            and cache.shape[1] == 3200
            and tiles[0] == 256
            and tokens % 128 == 0
            and tokens >= 1024
        ):
            return 128, tiles[1]
    if key not in SPARSE_PREFILL_TILES:
        logger.warning_once("QSA uses default prefill tiles for key: %s", key)
        # Keep query/state windows within the measured Q24/D256 footprint
        # when fewer TP shards give this rank more attention heads.
        rows = max(8, 256 * 24 * 256 // (query_heads * cache.shape[-1]))
        query_block = min(256, 1 << (rows.bit_length() - 1))
        return query_block, ratio * 32
    return _maybe_page_align_qb(SPARSE_PREFILL_TILES[key])
