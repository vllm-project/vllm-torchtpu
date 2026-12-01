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


def _both(scores, pos, depth, pair=2, **kw):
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


def test_slot_candidates_live_rows():
    """With `live_rows` the live rows match; the others pick (-inf, -1)."""
    scores, pos = _inputs(400, 256, dcp=4, seed=5)
    kw = dict(init_blocks=1, local_blocks=2, rank=2, dcp=4)
    live = 150
    got = np.asarray(
        msa_dcp.decode_candidates_packed(
            jnp.asarray(scores[:, None, :]),
            jnp.asarray(pos),
            block_size=BLOCK_SIZE,
            topk=TOPK,
            depth=6,
            live_rows=jnp.int32(live),
            interpret=True,
            **kw,
        )
    )
    np.testing.assert_array_equal(got[:live], _reference(scores[:live], pos[:live], **kw))
    assert np.all(got[live:, :TOPK] == -np.inf) and np.all(got[live:, TOPK:] == -1)


# ---- TPU_MINIMAX_M3_DCP_CANDIDATES_TILES: picks in the block-scores tiles.


def _write_and_candidates(monkeypatch, slots, tiles, dcp, ctx, ties, pad, rank, seed):
    import test_msa_index_split as split

    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", str(slots))
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_TILES", "1" if tiles else "0")
    rng = np.random.default_rng(seed)
    g = dcp // 2
    T, num_pages, (sl, tb, cu, dist) = split._step(rng, dcp, ctx)
    T += pad  # padding tokens after the last request
    iq = jnp.asarray(rng.standard_normal((T, g, split.D)), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((T, g, split.D)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((T, split.D)), jnp.bfloat16)
    kv, idx, sc = split._caches(rng, num_pages, g, ties)
    out = msa_dcp.msa_write_and_candidates_dcp(
        k, k, iq, ik, kv, idx, sl, tb, cu, dist, rank=rank, scale_cache=sc,
        topk=TOPK, init_blocks=1, local_blocks=1, dcp=dcp, interpret=True,
    )  # fmt: skip
    return np.asarray(out[-1])


@pytest.mark.parametrize(
    "dcp,ctx,ties,pad,rank",
    [
        (2, [3000, 9000, 700, 5000], False, 0, 0),  # one KV head per rank
        (2, [6000, 2500], True, 8, 1),  # equal pages (ties), padding tokens
        (4, [9000, 4100, 12000], False, 8, 0),  # two KV heads, padding tokens
        (4, [300, 20000], True, 0, 3),  # a context of fewer than topk blocks
    ],
)
def test_tile_candidates_bitwise(monkeypatch, dcp, ctx, ties, pad, rank):
    seed = dcp * 10 + len(ctx) + rank
    args = (dcp, ctx, ties, pad, rank, seed)
    base = _write_and_candidates(monkeypatch, 0, False, *args)
    got = _write_and_candidates(monkeypatch, 6, True, *args)
    np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))
    assert np.isfinite(got[:, :TOPK]).any()
