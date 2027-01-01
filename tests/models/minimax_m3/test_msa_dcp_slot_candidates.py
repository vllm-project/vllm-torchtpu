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
"""`msa_dcp.decode_candidates_packed` (TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS)
against `pack_candidates(*local_candidates(...))` bit for bit and against a
NumPy top-k, in Pallas interpret mode: decode row counts (partial last
blocks, several blocks), ranks, slot-list depths down to 1 (many passes),
coarse scores (many ties), rows that see fewer blocks than topk or none,
garbage (NaN / inf) past every row's context, and picks crowded into one
column slot."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_select

BLOCK_SIZE = 128
TOPK = 16


def _reference(scores, pos, *, init_blocks, local_blocks, rank, dcp):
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
    ids = np.where(picked > -np.inf, order * dcp + rank, -1)
    return np.concatenate([picked, ids.astype(np.float32)], axis=1)


def _inputs(num_rows, num_cols, *, dcp, seed, crowd=False):
    rng = np.random.default_rng(seed)
    # A coarse grid (many exact ties) without -0.0: the old kernel returns
    # max() of equal +0 / -0 scores, whose sign the slot lists do not track
    # (block-max index scores never are -0: the MXU sums from +0).
    scores = (np.round(rng.standard_normal((num_rows, num_cols)) * 4) / 4).astype(
        np.float32
    ) + np.float32(0)
    if crowd:
        # Every row's best scores sit in one column slot (column mod 32).
        slot = rng.integers(0, 32, (num_rows, 1))
        scores = np.where(np.arange(num_cols)[None] % 32 == slot, scores + 10, scores)
    top = num_cols * dcp * BLOCK_SIZE
    # Decode contexts: mostly short, some long, a few past the columns.
    pos = rng.integers(0, top // 4, num_rows)
    pos[::7] = rng.integers(top // 2, top + 4 * BLOCK_SIZE, len(pos[::7]))
    pos[:4] = [0, BLOCK_SIZE, 5 * BLOCK_SIZE, 17 * BLOCK_SIZE]
    pos[4] = -1  # sees no block
    pos = pos.astype(np.int32)
    visible_cols = -(-(pos // BLOCK_SIZE + 1) // dcp)
    garbage = np.arange(num_cols)[None] >= visible_cols[:, None] + 1
    scores = np.where(garbage & (np.arange(num_cols) % 3 == 0)[None], np.nan, scores)
    scores = np.where(garbage & (np.arange(num_cols) % 3 == 1)[None], np.inf, scores)
    return scores, pos


def _both(scores, pos, depth, pair=2, stream=False, **kw):
    s = jnp.asarray(scores[:, None, :])
    p = jnp.asarray(pos)
    got = msa_dcp.decode_candidates_packed(
        s,
        p,
        block_size=BLOCK_SIZE,
        topk=TOPK,
        depth=depth,
        pair=pair,
        interpret=True,
        stream=stream,
        **kw,
    )
    base = msa_dcp.pack_candidates(
        *msa_dcp.local_candidates(
            s, p, block_size=BLOCK_SIZE, topk=TOPK, interpret=True, **kw
        )
    )
    return np.asarray(got), np.asarray(base)


@pytest.mark.parametrize(
    "num_rows,num_cols,depth,crowd",
    [
        (96, 256, 4, False),  # c48 T48 (G=2): one partial block
        (192, 256, 4, False),  # c48 T96: one full + one partial block
        (256, 384, 4, False),  # c48/c64 T128: two full blocks
        (136, 128, 4, True),  # crowded slot: further passes
        (64, 256, 1, False),  # depth 1: a pass per pick
        (200, 256, 2, True),
    ],
)
@pytest.mark.parametrize("rank,dcp", [(0, 4), (3, 4), (1, 2)])
def test_slot_candidates_bitwise(num_rows, num_cols, depth, crowd, rank, dcp):
    scores, pos = _inputs(
        num_rows, num_cols, dcp=dcp, seed=num_rows + num_cols + rank, crowd=crowd
    )
    kw = dict(init_blocks=1, local_blocks=2, rank=rank, dcp=dcp)
    got, base = _both(scores, pos, depth, **kw)
    want = _reference(scores, pos, **kw)
    np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("pair", [1, 2])
def test_slot_candidates_block_pairs(pair):
    """Blocks picking alone or in pairs, with an odd block count."""
    scores, pos = _inputs(300, 256, dcp=4, seed=11, crowd=True)
    kw = dict(init_blocks=1, local_blocks=2, rank=1, dcp=4)
    got, base = _both(scores, pos, 3, pair=pair, **kw)
    np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))


def test_slot_candidates_all_equal_scores():
    """All-equal scores: picks are the lowest blocks; one slot list per
    column mod 32 runs out after `depth` picks of its slot."""
    scores = np.zeros((40, 256), np.float32)
    pos = np.full((40,), 256 * 4 * BLOCK_SIZE - 1, np.int32)
    pos[1::2] = 9 * 4 * BLOCK_SIZE
    kw = dict(init_blocks=0, local_blocks=0, rank=2, dcp=4)
    for depth in (1, 3):
        got, base = _both(scores, pos, depth, **kw)
        np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))


def test_reference_catches_a_wrong_order():
    """Control: the bitwise comparison sees the picks of a row reversed."""
    scores, pos = _inputs(96, 256, dcp=4, seed=3)
    kw = dict(init_blocks=1, local_blocks=2, rank=0, dcp=4)
    got, base = _both(scores, pos, 4, **kw)
    assert not np.array_equal(got[:, TOPK - 1 :: -1], base[:, :TOPK])


@pytest.mark.parametrize(
    "num_rows,num_cols,crowd",
    [
        (96, 256, False),  # one partial block
        (256, 384, False),  # two full blocks
        (136, 128, True),  # best scores crowded into one column slot
        (300, 256, True),  # three blocks, the last partial
    ],
)
@pytest.mark.parametrize("rank,dcp", [(0, 4), (3, 4), (5, 8)])
def test_stream_candidates_bitwise(num_rows, num_cols, crowd, rank, dcp):
    """`_stream_candidates_kernel`: the slot kernel's picks bit for bit."""
    scores, pos = _inputs(
        num_rows, num_cols, dcp=dcp, seed=num_rows + num_cols + rank, crowd=crowd
    )
    kw = dict(init_blocks=1, local_blocks=2, rank=rank, dcp=dcp)
    got, base = _both(scores, pos, 6, stream=True, **kw)
    np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))
    np.testing.assert_array_equal(got, _reference(scores, pos, **kw))


def test_stream_candidates_live_rows():
    """Live row blocks of a padded decode tile (the served `_tile_candidates`
    call): the picked blocks' rows equal the slot kernel's."""
    scores, pos = _inputs(512, 1024, dcp=8, seed=21)
    s, p = jnp.asarray(scores[:, None, :]), jnp.asarray(pos)
    kw = dict(block_size=BLOCK_SIZE, topk=TOPK, init_blocks=0, local_blocks=1,
              rank=3, dcp=8, depth=6, live_rows=jnp.int32(300), static_rows=256,
              step_rows=512, interpret=True)  # fmt: skip
    got = msa_dcp.decode_candidates_packed(s, p, stream=True, **kw)
    base = msa_dcp.decode_candidates_packed(s, p, stream=False, **kw)
    rows = 384  # the 3 blocks holding rows [0, 300)
    np.testing.assert_array_equal(
        np.asarray(got)[:rows].view(np.uint32), np.asarray(base)[:rows].view(np.uint32)
    )


def test_stream_candidates_all_equal_scores():
    """All-equal scores: the lowest blocks, ties merged across the streams."""
    scores = np.zeros((40, 256), np.float32)
    pos = np.full((40,), 256 * 4 * BLOCK_SIZE - 1, np.int32)
    pos[1::2] = 9 * 4 * BLOCK_SIZE
    kw = dict(init_blocks=0, local_blocks=0, rank=2, dcp=4)
    got, base = _both(scores, pos, 3, stream=True, **kw)
    np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))


@pytest.mark.parametrize("group", [1, 2, 3])
def test_stream_candidates_groups(group, monkeypatch):
    """Row blocks picking alone or together, the last group short of blocks."""
    import jax

    scores, pos = _inputs(300, 256, dcp=4, seed=13, crowd=True)
    kw = dict(init_blocks=1, local_blocks=2, rank=1, dcp=4)
    monkeypatch.setattr(msa_dcp, "_STREAM_GROUP", group)
    monkeypatch.setattr(msa_dcp, "_STREAM_GROUP_MIN_BLOCKS", 1)
    jax.clear_caches()
    try:
        got, base = _both(scores, pos, 6, stream=True, **kw)
    finally:
        jax.clear_caches()
    np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))


@pytest.mark.parametrize("topk", [8, 32])
def test_stream_candidates_other_topk(topk):
    """A `topk` below a chunk's columns per stream (sorted, then cut) and
    above it (inserted one at a time): the gathered path's picks bit for
    bit, over three chunks."""
    scores, pos = _inputs(200, 384, dcp=4, seed=31 + topk, crowd=True)
    s, p = jnp.asarray(scores[:, None, :]), jnp.asarray(pos)
    kw = dict(block_size=BLOCK_SIZE, topk=topk, init_blocks=1, local_blocks=2,
              rank=1, dcp=4, interpret=True)  # fmt: skip
    got = msa_dcp.decode_candidates_packed(s, p, depth=6, stream=True, **kw)
    base = msa_dcp.pack_candidates(*msa_dcp.local_candidates(s, p, **kw))
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint32), np.asarray(base).view(np.uint32)
    )


@pytest.mark.parametrize("max_cols", [40, 64, 150, 192])
def test_stream_candidates_half_chunk_tail(max_cols):
    """Row blocks whose rows see at most `max_cols` columns: the last chunk
    is sorted by its first half alone (an odd count of half chunks)."""
    scores, pos = _inputs(256, 256, dcp=4, seed=max_cols)
    rng = np.random.default_rng(max_cols)
    # Every row sees between one column and `max_cols` (rank 1 of 4).
    cols = rng.integers(1, max_cols + 1, pos.shape[0])
    pos = ((cols - 1) * 4 + 1) * BLOCK_SIZE + rng.integers(0, BLOCK_SIZE, cols.shape)
    pos[: max_cols // 8] = ((max_cols - 1) * 4 + 1) * BLOCK_SIZE
    pos = pos.astype(np.int32)
    # Finite scores where these rows see, garbage past them (as `_inputs`).
    scores = np.where(np.isfinite(scores), scores, np.float32(0.25))
    visible = (pos // BLOCK_SIZE + 1 - 1 + 3) // 4  # rank 1 of 4
    garbage = np.arange(256)[None] >= visible[:, None]
    scores = np.where(garbage & (np.arange(256) % 3 == 0)[None], np.nan, scores)
    kw = dict(init_blocks=1, local_blocks=2, rank=1, dcp=4)
    got, base = _both(scores, pos, 6, stream=True, **kw)
    np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))
    np.testing.assert_array_equal(got, _reference(scores, pos, **kw))
