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
"""PRE_ATTENTION_GROUP_MIRROR_SHAPES' mixture of the group rows from snapshot
tiles (_relaxed_residual_mixture_tile) against the held rows' mixture it
replaces: at the B2x8/B4x4 verifies the eight group rows (two blocks a tile)
against two rows a pass, packed sums, cached snapshot RMS; at the B8x4 verify
the 16 group rows in two eight-row regions against each pair's four held rows'
snapshot tiles, both scored ahead. Interpret mode."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

pytestmark = pytest.mark.cpu_test

ROWS, HELD, HIDDEN, EPSILON = 8, 2, 1152, 1e-6


@pytest.mark.parametrize("active", [0, 1, 5, 8])
def test_group_tile_mixture_matches_held_row_mixture(active):
    rng = np.random.default_rng(active)
    blocks = (rng.standard_normal((ROWS, 8, HIDDEN)) * 4).astype(jnp.bfloat16)
    prefix = rng.standard_normal((ROWS, HIDDEN)).astype(jnp.bfloat16)
    folded = rng.standard_normal((1, HIDDEN)).astype(np.float32)
    # Block i of the eight rows in tile i // 2 from sublane 8 (i % 2) (group_tile).
    tiles = np.asarray(blocks).transpose(1, 0, 2).reshape(ROWS // 2, 16, HIDDEN)

    def kernel(
        blocks_ref, tiles_ref, prefix_ref, folded_ref, held_out, tile_out, sums, rms_ref
    ):
        for row in range(ROWS):
            rms_ref[row] = jnp.broadcast_to(
                dm._reciprocal_rms(blocks_ref[row].astype(jnp.float32), EPSILON),
                (8, 128),
            )
        for first in range(0, ROWS, HELD):
            held_out[pl.ds(first, HELD)] = dm._relaxed_residual_mixture_rows(
                lambda row, first=first: blocks_ref[first + row],
                prefix_ref.at[pl.ds(first, HELD)],
                folded_ref,
                active,
                sums,
                epsilon=EPSILON,
                packed_sums=True,
                block_rms=lambda row, first=first: rms_ref[first + row][:, :1],
            )
        never_false = pl.program_id(0) >= 0
        dm._relaxed_residual_mixture_tile(
            lambda index: tiles_ref[index // 2, pl.ds((index % 2) * ROWS, ROWS)],
            prefix_ref,
            folded_ref,
            active,
            lambda value: tile_out.__setitem__(Ellipsis, value),
            never_false,
            epsilon=EPSILON,
        )

    shape = jax.ShapeDtypeStruct((ROWS, HIDDEN), jnp.bfloat16)
    held, tile = (
        np.asarray(out).view(np.uint16)
        for out in pl.pallas_call(
            kernel,
            grid=(1,),
            out_shape=(shape, shape),
            scratch_shapes=[
                pltpu.VMEM(dm._residual_mixture_sums_shape(HIDDEN, True), jnp.float32),
                pltpu.VMEM((ROWS, 8, 128), jnp.float32),
            ],
            interpret=True,
        )(blocks, tiles, prefix, folded)
    )
    np.testing.assert_array_equal(tile, held)


GROUP_ROWS, PAIR_ROWS = 16, 4


def _scored(block_tile, folded_ref, active, scores_ref):
    """store_block_scores' packing of eight rows' block scores, block i in lane i."""
    lane = jax.lax.broadcasted_iota(jnp.int32, scores_ref.shape, 1)
    scores = dm._snapshot_block_scores(block_tile, folded_ref, active, EPSILON)
    scores_ref[...] = functools.reduce(
        lambda packed, block: jnp.where(lane == block, scores[block], packed),
        range(8),
        jnp.full(lane.shape, -jnp.inf, jnp.float32),
    )


@pytest.mark.parametrize("active", [1, 5, 8])
def test_group_regions_match_held_tiles_at_b8x4(active):
    """B8x4: the 16 group rows in two eight-row regions of one-block tiles,
    scored ahead, against each pair's four held rows in its own snapshot tiles
    (two blocks a tile, eight sublanes a block), scored ahead."""
    rng = np.random.default_rng(active)
    blocks = (rng.standard_normal((GROUP_ROWS, 8, HIDDEN)) * 4).astype(jnp.bfloat16)
    prefix = rng.standard_normal((GROUP_ROWS, HIDDEN)).astype(jnp.bfloat16)
    folded = rng.standard_normal((1, HIDDEN)).astype(np.float32)
    # Block i of the 16 rows in tile i (group_tile).
    group_tiles = np.asarray(blocks).transpose(1, 0, 2)
    held_tiles = np.zeros((GROUP_ROWS // PAIR_ROWS, 4, 16, HIDDEN), jnp.bfloat16)
    for pair in range(GROUP_ROWS // PAIR_ROWS):
        for index in range(8):
            sublane = (index % 2) * 8
            held_tiles[pair, index // 2, sublane : sublane + PAIR_ROWS] = group_tiles[
                index, pair * PAIR_ROWS : (pair + 1) * PAIR_ROWS
            ]

    def kernel(
        group_ref, held_ref, prefix_ref, folded_ref, held_out, group_out, scores_ref
    ):
        never_false = pl.program_id(0) >= 0
        for pair in range(GROUP_ROWS // PAIR_ROWS):
            rows = pl.ds(pair * PAIR_ROWS, PAIR_ROWS)

            def held_block(index, pair=pair):
                return held_ref[pair, index // 2, pl.ds((index % 2) * 8, 8)]

            _scored(held_block, folded_ref, active, scores_ref.at[0])
            dm._relaxed_residual_mixture_tile(
                held_block,
                prefix_ref.at[rows],
                folded_ref,
                active,
                lambda value, rows=rows: held_out.__setitem__(rows, value),
                never_false,
                epsilon=EPSILON,
                block_scores=scores_ref.at[0],
            )
        for start in range(0, GROUP_ROWS, 8):

            def group_block(index, start=start):
                return group_ref[index, pl.ds(start, 8)]

            _scored(group_block, folded_ref, active, scores_ref.at[start // 8])
            dm._relaxed_residual_mixture_tile(
                group_block,
                prefix_ref.at[pl.ds(start, 8)],
                folded_ref,
                active,
                lambda value, start=start: group_out.__setitem__(
                    pl.ds(start, 8), value
                ),
                never_false,
                epsilon=EPSILON,
                block_scores=scores_ref.at[start // 8],
            )

    shape = jax.ShapeDtypeStruct((GROUP_ROWS, HIDDEN), jnp.bfloat16)
    held, group = (
        np.asarray(out).view(np.uint16)
        for out in pl.pallas_call(
            kernel,
            grid=(1,),
            out_shape=(shape, shape),
            scratch_shapes=[pltpu.VMEM((2, 8, 128), jnp.float32)],
            interpret=True,
        )(group_tiles, held_tiles, prefix, folded)
    )
    np.testing.assert_array_equal(group, held)
