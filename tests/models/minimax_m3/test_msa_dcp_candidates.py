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
"""`msa_dcp.local_candidates` against a NumPy top-k in `msa_select`'s order
(forced blocks first, then score, ties to the lower block), in Pallas
interpret mode: both score layouts, scan steps of 128 columns, narrower
sublane steps and one whole-width step, prefill-sized row blocks that pick
their width, decode-sized ones, live rows, and scores past every row's
context left as garbage (NaN / inf)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_select

BLOCK_SIZE = 128
TOPK = 16


def _reference(scores, pos, *, init_blocks, local_blocks, rank, dcp):
    """``[T, P]`` scores -> (picked scores, picked blocks) ``[T, topk]``."""
    num_cols = scores.shape[1]
    blocks = np.arange(num_cols)[None] * dcp + rank
    nv = (pos.astype(np.int64) // BLOCK_SIZE + 1)[:, None]
    visible = blocks < nv
    s = np.where(visible, scores, -np.inf)
    s = np.where(
        visible & (blocks >= nv - local_blocks), msa_select._FORCED_LOCAL_SCORE, s
    )
    s = np.where(visible & (blocks < init_blocks), msa_select._FORCED_INIT_SCORE, s)
    order = np.argsort(-s, axis=1, kind="stable")[:, :TOPK]
    picked = np.take_along_axis(s, order, axis=1).astype(np.float32)
    return picked, np.where(picked > -np.inf, order * dcp + rank, -1).astype(np.int32)


def _inputs(num_tokens, num_cols, *, dcp, seed):
    rng = np.random.default_rng(seed)
    # A coarse grid: many exact ties.
    scores = (np.round(rng.standard_normal((num_tokens, num_cols)) * 4) / 4).astype(
        np.float32
    )
    # Contexts spread over the columns; a few rows see fewer blocks than topk.
    top = num_cols * dcp * BLOCK_SIZE
    pos = np.sort(rng.integers(0, top, num_tokens)).astype(np.int32)
    pos[:3] = [0, BLOCK_SIZE, 5 * BLOCK_SIZE]
    visible_cols = -(-(pos // BLOCK_SIZE + 1) // dcp)
    garbage = np.arange(num_cols)[None] >= visible_cols[:, None] + 1
    scores = np.where(garbage & (np.arange(num_cols) % 3 == 0)[None], np.nan, scores)
    scores = np.where(garbage & (np.arange(num_cols) % 3 == 1)[None], np.inf, scores)
    return scores, pos


@pytest.mark.parametrize(
    "num_tokens,num_cols,pretransposed",
    [
        (1536, 384, True),  # prefill tile class: 128-column steps, picked widths
        (1536, 200, True),  # 8-column steps
        (1536, 36, True),  # one whole-width step
        (1536, 384, False),  # token-major, transposed in VMEM
        (1536, 200, False),  # token-major, one whole-width step
        (512, 256, False),  # decode-sized: full width
        (40, 256, False),  # row-major block
        (8, 4096, False),  # row-major decode step at the served width
        (8, 512, False),  # one vreg of rows, fewer columns per lane than topk
        (5, 256, False),
    ],
)
@pytest.mark.parametrize("rank", [0, 1])
def test_local_candidates_matches_reference(num_tokens, num_cols, pretransposed, rank):
    dcp = 2
    scores, pos = _inputs(num_tokens, num_cols, dcp=dcp, seed=num_cols + rank)
    kw = dict(init_blocks=1, local_blocks=1, rank=rank, dcp=dcp)
    want = _reference(scores, pos, **kw)
    s = scores.T if pretransposed else scores[:, None, :]
    got = msa_dcp.local_candidates(
        jnp.asarray(s),
        jnp.asarray(pos),
        block_size=BLOCK_SIZE,
        topk=TOPK,
        interpret=True,
        **kw,
    )
    for g, w in zip(got, want):
        np.testing.assert_array_equal(np.asarray(g), w)


@pytest.mark.parametrize("num_tokens", [8, 24, 13])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("runs", [False, True])
def test_gathered_candidates_match_gather_then_pick(num_tokens, rank, runs):
    """The kernel's own row gather from the score tiles equals the gathered
    rows' `local_candidates`, packed; the other tile rows hold garbage. Rows
    are scattered, or tile-aligned runs of 8 (decode requests) in shuffled
    tiles, the last one partial."""
    dcp, num_cols, tile_rows = 2, 512, 64
    scores, pos = _inputs(num_tokens, num_cols, dcp=dcp, seed=num_tokens + rank)
    rng = np.random.default_rng(rank)
    rows = rng.permutation(tile_rows)[:num_tokens].astype(np.int32)
    if runs:
        tiles_at = rng.permutation(tile_rows // 8) * 8
        rows = tiles_at[np.arange(num_tokens) // 8] + np.arange(num_tokens) % 8
        rows = rows.astype(np.int32)
    tiles = np.full((tile_rows, num_cols), np.nan, np.float32)
    tiles[rows] = scores
    kw = dict(init_blocks=1, local_blocks=1, rank=rank, dcp=dcp)
    want = msa_dcp.pack_candidates(
        *msa_dcp.local_candidates(
            jnp.asarray(scores[:, None, :]),
            jnp.asarray(pos),
            block_size=BLOCK_SIZE,
            topk=TOPK,
            interpret=True,
            **kw,
        )
    )
    tiles = jnp.asarray(tiles)
    assert msa_dcp.gathered_candidates_fit(tiles, num_tokens)
    got = msa_dcp.gathered_candidates(
        tiles,
        jnp.asarray(rows),
        jnp.asarray(pos),
        block_size=BLOCK_SIZE,
        topk=TOPK,
        interpret=True,
        **kw,
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_gathered_candidates_fit_bounds():
    """Steps with a transposed pick block, or tiles too large to keep in
    VMEM (many requests' tiles), keep the gather + `local_candidates`."""
    tiles = jnp.zeros((128, 4096), jnp.float32)
    assert msa_dcp.gathered_candidates_fit(tiles, 120)
    assert not msa_dcp.gathered_candidates_fit(tiles, 121)
    assert not msa_dcp.gathered_candidates_fit(jnp.zeros((4608, 4096)), 64)


def test_live_rows_pick_only_live_blocks():
    """With `live_rows` the picks of rows ``[0, live_rows)`` match; the
    grid stops at their last block."""
    scores, pos = _inputs(2048, 384, dcp=2, seed=7)
    kw = dict(init_blocks=0, local_blocks=1, rank=0, dcp=2)
    live = 700
    got = msa_dcp.local_candidates(
        jnp.asarray(scores.T),
        jnp.asarray(pos),
        block_size=BLOCK_SIZE,
        topk=TOPK,
        live_rows=jnp.int32(live),
        interpret=True,
        **kw,
    )
    for g, w in zip(got, _reference(scores[:live], pos[:live], **kw)):
        np.testing.assert_array_equal(np.asarray(g)[:live], w)


def test_reference_catches_a_wrong_tie_break():
    """Control: the comparison sees a pick that breaks ties to the higher
    block."""
    scores = np.zeros((1, 64), np.float32)
    pos = np.array([64 * 2 * BLOCK_SIZE - 1], np.int32)
    _, blocks = _reference(scores, pos, init_blocks=0, local_blocks=0, rank=0, dcp=2)
    got = msa_dcp.local_candidates(
        jnp.asarray(scores[:, None, :]),
        jnp.asarray(pos),
        block_size=BLOCK_SIZE,
        topk=TOPK,
        init_blocks=0,
        local_blocks=0,
        rank=0,
        dcp=2,
        interpret=True,
    )[1]
    np.testing.assert_array_equal(np.asarray(got), blocks)
    assert not np.array_equal(blocks[:, ::-1], np.asarray(got))
