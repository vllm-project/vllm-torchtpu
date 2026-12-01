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
"""Schedule scoring and top-k for fixed-size FP8 indexer query tiles."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import config


def pipeline_score_topk(
    num_tiles: int,
    tile_rows: int,
    score: Callable[[Any, int | None], Any],
    select: Callable[[jax.Array, Any, int | None], Any],
    output: Any,
    *,
    bounded: bool,
    serial: bool = False,
    tile_order: jax.Array | None = None,
    scheduling_group_slot: int | None = None,
) -> Any:
    """Score and select each fixed tile, optionally limiting score lifetimes.

    Small decode batches can expose independent tiles to XLA. Bounded batches
    pair next-tile scoring with current selection and use a loop for long runs.
    An optional permutation changes execution order while preserving output rows.
    """
    if num_tiles < 1:
        raise ValueError("The score/top-k pipeline requires at least one tile")

    def physical(tile):
        return tile if tile_order is None else tile_order[tile]

    def prepare(tile):
        return physical(tile) * tile_rows

    def select_tile(tile, scores, group):
        return select(physical(tile), scores, group)

    def write(tile, selected, output):
        start = prepare(tile)
        return jax.tree.map(
            lambda dst, src: lax.dynamic_update_slice_in_dim(dst, src, start, axis=0),
            output,
            selected,
        )

    if not bounded:
        for tile in range(num_tiles):
            index = jnp.int32(tile)
            if serial:
                # Bound score lifetime and keep SparseCore calls unrolled.
                index, output = lax.optimization_barrier((index, output))
            scores = score(prepare(index), None)
            output = write(index, select_tile(index, scores, None), output)
        return output
    if num_tiles > 16:
        return _pipeline_loop(num_tiles, prepare, score, select_tile, write, output)

    if num_tiles > 1:
        group_base = (
            config.slot_scheduling_group_ids(scheduling_group_slot, num_tiles - 1)
            if scheduling_group_slot is not None
            else config.reserve_scheduling_group_ids(num_tiles - 1)
        )
    else:
        group_base = 0
    # Gate current scores and next preparation on the previous selection
    # so unrolling does not extend every score buffer's lifetime.
    # Each pair shares a program-unique scheduling group for TPU overlap.
    with jax.named_scope("DSV41ScoreTopKBoundedPipeline"):
        current = score(prepare(jnp.int32(0)), None)
        previous = None
        for tile in range(num_tiles - 1):
            prepared = prepare(jnp.int32(tile + 1))
            if previous is not None:
                previous, current, prepared = lax.optimization_barrier(
                    (previous, current, prepared)
                )
                output = write(jnp.int32(tile - 1), previous, output)
            group = group_base + tile
            following = score(prepared, group)
            previous = select_tile(jnp.int32(tile), current, group)
            current = following
        if previous is not None:
            previous, current = lax.optimization_barrier((previous, current))
            output = write(jnp.int32(num_tiles - 2), previous, output)
        last = jnp.int32(num_tiles - 1)
        return write(last, select_tile(last, current, None), output)


def _pipeline_loop(num_tiles, prepare, score, select, write, output):
    """Alternate score buffers in a two-tile loop body."""
    first = score(prepare(jnp.int32(0)), None)

    def pair_tiles(tile, prepared, current):
        return score(prepared, None), select(tile, current, None)

    def body(pair, state):
        tile = 2 * pair
        current, result = state
        following, selected = pair_tiles(tile, prepare(tile + 1), current)
        prepared, selected = lax.optimization_barrier((prepare(tile + 2), selected))
        replacement = score(prepared, None)
        following_selected = select(tile + 1, following, None)
        result = write(tile, selected, result)
        result = write(tile + 1, following_selected, result)
        return replacement, result

    pairs = (num_tiles - 1) // 2
    with jax.named_scope("DSV41ScoreTopKPipeline"):
        last, result = lax.fori_loop(0, pairs, body, (first, output))
        if 2 * pairs < num_tiles - 1:
            tile = jnp.int32(2 * pairs)
            last, selected = pair_tiles(tile, prepare(tile + 1), last)
            result = write(tile, selected, result)
        tile = jnp.int32(num_tiles - 1)
        return write(tile, select(tile, last, None), result)
