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
their width (streamed in under live rows), decode-sized ones, live rows,
and scores past every row's context left as garbage (NaN / inf)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp, msa_select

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


@pytest.mark.parametrize("block_rows", [256, 512, 1024, 2048])
@pytest.mark.parametrize("live", [700, 2048])
def test_live_rows_pick_only_live_blocks(live, block_rows):
    """With `live_rows` the picks of rows ``[0, live_rows)`` match; the
    grid stops at their last block. Each row block streams in only its
    width's columns (whole chunks and 32-column steps), alternating two
    buffers, with garbage past the width left in HBM. Wider row blocks
    fold fewer slots per column step, with the same picks."""
    scores, pos = _inputs(2048, 384, dcp=2, seed=7)
    kw = dict(init_blocks=0, local_blocks=1, rank=0, dcp=2)
    got = msa_dcp.local_candidates(
        jnp.asarray(scores.T),
        jnp.asarray(pos),
        block_size=BLOCK_SIZE,
        topk=TOPK,
        block_rows=block_rows,
        live_rows=jnp.int32(live),
        column_steps=True,
        interpret=True,
        **kw,
    )
    for g, w in zip(got, _reference(scores[:live], pos[:live], **kw)):
        np.testing.assert_array_equal(np.asarray(g)[:live], w)


@pytest.mark.parametrize("init_blocks,local_blocks", [(0, 1), (2, 0), (0, 3)])
@pytest.mark.parametrize("rank,dcp", [(0, 2), (7, 8)])
@pytest.mark.parametrize("live", [1024, 2500])
def test_dense_rows_pick_like_the_reference(init_blocks, local_blocks, rank, dcp, live):
    """Streamed 1024-row blocks pick in one insertion pass per row
    (`_candidates_kernel_dense`): the same picks, ties included."""
    scores, pos = _inputs(3072, 384, dcp=dcp, seed=rank + 10 * live + init_blocks)
    kw = dict(init_blocks=init_blocks, local_blocks=local_blocks, rank=rank, dcp=dcp)
    got = msa_dcp.local_candidates(
        jnp.asarray(scores.T),
        jnp.asarray(pos),
        block_size=BLOCK_SIZE,
        topk=TOPK,
        block_rows=msa_dcp._DENSE_ROWS,
        live_rows=jnp.int32(live),
        interpret=True,
        **kw,
    )
    for g, w in zip(got, _reference(scores[:live], pos[:live], **kw)):
        np.testing.assert_array_equal(np.asarray(g)[:live], w)


@pytest.mark.parametrize("rank,dcp", [(0, 1), (3, 4)])
def test_dense_cols_pick_from_narrower_slots(rank, dcp):
    """`dense_cols`: the dense picks' column slots hold fewer columns than
    the scores (`_class_candidates_v2`' large class); rows whose widths fit
    them pick as the reference, the garbage past them never read."""
    num_tokens, num_cols, dense_cols = 2048, 384, 128
    scores, pos = _inputs(num_tokens, num_cols, dcp=dcp, seed=rank + 3)
    # Every row sees at most `dense_cols` of this rank's columns.
    top = (dense_cols - 1) * dcp * BLOCK_SIZE
    pos = np.minimum(pos, top).astype(np.int32)
    visible_cols = -(-(pos // BLOCK_SIZE + 1) // dcp)
    assert visible_cols.max() <= dense_cols
    scores[:, dense_cols:] = np.nan
    kw = dict(init_blocks=1, local_blocks=1, rank=rank, dcp=dcp)
    got = msa_dcp.local_candidates(
        jnp.asarray(scores.T),
        jnp.asarray(pos),
        block_size=BLOCK_SIZE,
        topk=TOPK,
        block_rows=msa_dcp._DENSE_ROWS,
        live_rows=jnp.int32(num_tokens),
        column_steps=True,
        dense=True,
        dense_cols=dense_cols,
        interpret=True,
        **kw,
    )
    for g, w in zip(got, _reference(scores, pos, **kw)):
        np.testing.assert_array_equal(np.asarray(g), w)


def test_dense_cols_need_the_dense_picks():
    scores, pos = _inputs(2048, 384, dcp=1, seed=0)
    with pytest.raises(ValueError, match="dense_cols"):
        msa_dcp.local_candidates(
            jnp.asarray(scores.T),
            jnp.asarray(pos),
            block_size=BLOCK_SIZE,
            topk=TOPK,
            init_blocks=0,
            local_blocks=1,
            rank=0,
            dcp=1,
            live_rows=jnp.int32(2048),
            column_steps=True,
            dense_cols=128,
            interpret=True,
        )


def test_widest_row_counts_live_rows_only():
    pos = jnp.asarray([0, 127, 128, 5000, 900_000], jnp.int32)
    assert int(msa_dcp._widest_row(pos, jnp.int32(4), BLOCK_SIZE, 1)) == 40
    assert int(msa_dcp._widest_row(pos, jnp.int32(4), BLOCK_SIZE, 4)) == 10
    assert int(msa_dcp._widest_row(pos, jnp.int32(2), BLOCK_SIZE, 1)) == 1


@pytest.mark.parametrize("init_blocks,local_blocks", [(0, 1), (1, 1), (0, 0)])
@pytest.mark.parametrize("prefix", [0, 300_000])
def test_dense_rows_skip_masks_of_columns_every_row_sees(
    init_blocks, local_blocks, prefix
):
    """A prefill chunk (4 head rows per token) at a long context: the column
    groups every row of a block sees, none of them forced, insert unmasked;
    the picks match."""
    dcp, rank, num_cols, num_tokens = 8, 5, 384, 4096
    rng = np.random.default_rng(prefix)
    scores = (np.round(rng.standard_normal((num_tokens, num_cols)) * 4) / 4).astype(
        np.float32
    )
    pos = (prefix + np.arange(num_tokens) // 4).astype(np.int32)
    visible_cols = -(-(pos // BLOCK_SIZE + 1) // dcp)
    scores = np.where(
        np.arange(num_cols)[None] >= visible_cols[:, None] + 1, np.nan, scores
    )
    kw = dict(init_blocks=init_blocks, local_blocks=local_blocks, rank=rank, dcp=dcp)
    got = msa_dcp.local_candidates(
        jnp.asarray(scores.T),
        jnp.asarray(pos),
        block_size=BLOCK_SIZE,
        topk=TOPK,
        block_rows=msa_dcp._DENSE_ROWS,
        live_rows=jnp.int32(num_tokens),
        interpret=True,
        **kw,
    )
    for g, w in zip(got, _reference(scores, pos, **kw)):
        np.testing.assert_array_equal(np.asarray(g), w)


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


def test_pick_rows_take_whole_large_tiles():
    t = 8192
    assert msa_dcp._pick_rows(1024, True, 1024, t) == {"block_rows": 1024}
    assert msa_dcp._pick_rows(512, True, 1024, t) == {"block_rows": 512}
    assert msa_dcp._pick_rows(256, True, 1024, t) == {}  # the default already
    # kv4_indexer_large_block_q 2048: whole tiles, else 1024-row blocks.
    assert msa_dcp._pick_rows(2048, True, 1024, t) == {"block_rows": 2048}
    assert msa_dcp._pick_rows(2048, True, 2048, t) == {"block_rows": 1024}
    assert msa_dcp._pick_rows(2048, True, 4096, t) == {}
    assert msa_dcp._pick_rows(4096, True, 256, t) == {"block_rows": 1024}
    assert msa_dcp._pick_rows(160, True, 1024, t) == {}  # not whole default blocks
    assert msa_dcp._pick_rows(768, True, 1024, t) == {}  # fold slots would not divide
    assert msa_dcp._pick_rows(1024, False, 1024, t) == {}  # token-major scores
    assert msa_dcp._pick_rows(1024, True, 4096, t) == {}  # buffers past the VMEM budget
    # Only steps past the measured bucket boundary take whole tiles.
    assert msa_dcp._pick_rows(1024, True, 1024, 6144) == {}
    assert msa_dcp._pick_rows(1024, True, 1024, 4096) == {}


def test_pick_rows_dense_takes_dense_tiles():
    """`_pick_rows_dense` (the dense-key pick): only steps past the measured
    bucket boundary take whole tiles, except the dense pick's 1024-row tiles."""
    assert msa_dcp._pick_rows_dense(512, True, 1024, 6144) == {}
    assert msa_dcp._pick_rows_dense(1024, True, 1024, 6144) == {"block_rows": 1024}
    assert msa_dcp._pick_rows_dense(1024, True, 1024, 1024) == {"block_rows": 1024}
    assert msa_dcp._pick_rows_dense(1024, True, 1000, 1024) == {}  # no streamed pick


def _truncated(scores, key_bits):
    """Scores with their f32 pattern's low `key_bits` truncated toward zero."""
    u = scores.astype(np.float32).view(np.int32)
    return (u & np.int32(~((1 << key_bits) - 1))).view(np.float32)


def _row_scaled_bf16(rng, num_tokens, num_cols):
    """bf16 maxima on a coarse grid (exact ties, both signs, zeros) times a
    positive f32 factor per row: the fp8 indexer tiles' scores."""
    z = np.round(rng.standard_normal((num_tokens, num_cols)) * 8) / 8
    z = z * 2.0 ** rng.integers(-3, 4, (num_tokens, num_cols))
    bf16 = np.asarray(jnp.asarray(z, jnp.bfloat16).astype(jnp.float32))
    row = rng.uniform(0.01, 3.0, (num_tokens, 1)).astype(np.float32)
    return (bf16 * row).astype(np.float32)


@pytest.mark.parametrize("init_blocks,local_blocks", [(0, 1), (2, 0)])
@pytest.mark.parametrize("rank,dcp", [(0, 2), (7, 8)])
@pytest.mark.parametrize("num_cols", [384, 1024])
def test_dense_keys_pick_like_the_reference(
    init_blocks, local_blocks, rank, dcp, num_cols
):
    """Scores of 8 significant bits up to a row factor pick on keys: the same
    blocks, and the scores truncated by the key's block bits."""
    rng = np.random.default_rng(num_cols + rank + init_blocks)
    num_tokens, live = 3072, 2500
    scores = _row_scaled_bf16(rng, num_tokens, num_cols)
    top = num_cols * dcp * BLOCK_SIZE
    pos = np.sort(rng.integers(0, top, num_tokens)).astype(np.int32)
    pos[:3] = [0, BLOCK_SIZE, 5 * BLOCK_SIZE]
    visible_cols = -(-(pos // BLOCK_SIZE + 1) // dcp)
    garbage = np.arange(num_cols)[None] >= visible_cols[:, None] + 1
    scores = np.where(garbage & (np.arange(num_cols) % 2 == 0)[None], np.nan, scores)
    scores = np.where(garbage & (np.arange(num_cols) % 2 == 1)[None], np.inf, scores)
    kw = dict(init_blocks=init_blocks, local_blocks=local_blocks, rank=rank, dcp=dcp)
    key_bits = msa_dcp.candidate_key_bits(8, num_cols * dcp)
    assert key_bits == (num_cols * dcp - 1).bit_length()
    got = msa_dcp.local_candidates(
        jnp.asarray(scores.T),
        jnp.asarray(pos),
        block_size=BLOCK_SIZE,
        topk=TOPK,
        block_rows=msa_dcp._DENSE_ROWS,
        live_rows=jnp.int32(live),
        score_bits=8,
        column_steps=True,
        dense=True,
        interpret=True,
        **kw,
    )
    want_s, want_b = _reference(scores[:live], pos[:live], **kw)
    np.testing.assert_array_equal(np.asarray(got[1])[:live], want_b)
    np.testing.assert_array_equal(
        np.asarray(got[0])[:live], _truncated(want_s, key_bits)
    )


def test_dense_keys_need_coarse_scores():
    """Control: full-precision scores closer than the key's truncation tie on
    keys, so the key pick differs; `candidate_key_bits` refuses widths past
    the margin."""
    num_cols, dcp = 384, 2
    scores = np.full((2048, num_cols), 1.0, np.float32)
    scores[:, 7] = np.nextafter(np.float32(1.0), np.float32(2.0))
    pos = np.full(2048, num_cols * dcp * BLOCK_SIZE - 1, np.int32)
    kw = dict(init_blocks=0, local_blocks=0, rank=0, dcp=dcp)
    common = dict(
        block_size=BLOCK_SIZE,
        topk=TOPK,
        block_rows=msa_dcp._DENSE_ROWS,
        live_rows=jnp.int32(2048),
        column_steps=True,
        dense=True,
        interpret=True,
        **kw,
    )
    f32 = msa_dcp.local_candidates(jnp.asarray(scores.T), jnp.asarray(pos), **common)
    keys = msa_dcp.local_candidates(
        jnp.asarray(scores.T), jnp.asarray(pos), score_bits=8, **common
    )
    assert np.asarray(f32[1])[0, 0] == 7 * dcp
    assert np.asarray(keys[1])[0, 0] == 0
    assert msa_dcp.candidate_key_bits(8, 2**14) == 14
    assert msa_dcp.candidate_key_bits(8, 2**14 + 1) == 0
    assert msa_dcp.candidate_key_bits(None, 384) == 0


@pytest.mark.parametrize("n", [2, 4, 8, 16])
def test_sorting_network_sorts_every_zero_one_input(n):
    """0-1 principle: a comparator network that sorts every 0/1 input sorts
    every input."""
    net = msa_dcp._sorting_network(n)
    for bits in range(2**n):
        v = [(bits >> i) & 1 for i in range(n)]
        for i, j in net:
            v[i], v[j] = max(v[i], v[j]), min(v[i], v[j])
        assert v == sorted(v, reverse=True), (n, bits)


@pytest.mark.parametrize("n", [1, 2, 8, 16])
def test_merge_top_keys_keeps_the_greatest(n):
    """`_merge_top_keys` == the top 16 of the union, sorted, with repeated
    values (the empty keys) on both sides."""
    rng = np.random.default_rng(n)
    old = np.sort(rng.integers(0, 40, (TOPK, 8, 128)), axis=0)[::-1].astype(np.float32)
    old[-3:] = -1.0
    new = rng.integers(-1, 40, (n, 8, 128)).astype(np.float32)
    got = msa_dcp._merge_top_keys(
        tuple(jnp.asarray(old)), [jnp.asarray(x) for x in new]
    )
    want = np.sort(np.concatenate([old, new]), axis=0)[::-1][:TOPK]
    np.testing.assert_array_equal(np.stack([np.asarray(g) for g in got]), want)
