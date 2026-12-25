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
"""`msa_dcp.prefill_slot_candidates` (TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS)
against `local_candidates` on the same transposed ``[P, T]`` class scores
(`_candidates_kernel_t`) bit for bit and against a NumPy top-k, in Pallas
interpret mode: prefill row counts (whole and partial row blocks, the
token buckets' folded rows), widths of 32/64/128-column steps, ranks,
slot-list depths down to 1 (many passes), coarse scores (many ties), picks
crowded into one column slot, all-equal scores, rows that see fewer blocks
than topk or none, garbage (NaN / inf) past every row's context, `live_rows`
and the routing in `candidates_dcp`."""

from unittest import mock

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_select

BLOCK_SIZE = 128
TOPK = 16


def _reference(scores, pos, *, init_blocks, local_blocks, rank, dcp):
    """NumPy picks of token-major ``scores [T, P]``: ``[T, 2 * topk]``."""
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


def _inputs(num_rows, num_cols, *, dcp, seed, crowd=False, prefill=True):
    """Token-major scores ``[T, P]`` and positions."""
    rng = np.random.default_rng(seed)
    # A coarse grid (many exact ties) without -0.0 (block-max index scores
    # never are -0: the MXU sums from +0; the old kernel's max of +0 / -0
    # keeps either sign).
    scores = (np.round(rng.standard_normal((num_rows, num_cols)) * 4) / 4).astype(
        np.float32
    ) + np.float32(0)
    if crowd:
        slot = rng.integers(0, 32, (num_rows, 1))
        scores = np.where(np.arange(num_cols)[None] % 32 == slot, scores + 10, scores)
    top = num_cols * dcp * BLOCK_SIZE
    if prefill:
        # Prefill chunks: runs of consecutive positions of a few requests.
        starts = rng.integers(0, top // 2, max(1, num_rows // 64))
        pos = np.concatenate(
            [s + np.arange(64) for s in starts] + [np.zeros(num_rows, np.int64)]
        )[:num_rows]
    else:
        pos = rng.integers(0, top, num_rows)
    pos[::11] = rng.integers(top // 2, top + 4 * BLOCK_SIZE, len(pos[::11]))
    pos[:4] = [0, BLOCK_SIZE, 5 * BLOCK_SIZE, 17 * BLOCK_SIZE]
    pos[4] = -1  # sees no block
    pos = pos.astype(np.int32)
    visible_cols = -(-(pos // BLOCK_SIZE + 1) // dcp)
    garbage = np.arange(num_cols)[None] >= visible_cols[:, None] + 1
    scores = np.where(garbage & (np.arange(num_cols) % 3 == 0)[None], np.nan, scores)
    scores = np.where(garbage & (np.arange(num_cols) % 3 == 1)[None], np.inf, scores)
    return scores, pos


def _both(scores, pos, depth, pair=2, live_rows=None, **kw):
    """(slot kernel, `local_candidates`) packed picks of transposed scores."""
    s = jnp.asarray(np.ascontiguousarray(scores.T))
    p = jnp.asarray(pos)
    lr = None if live_rows is None else jnp.int32(live_rows)
    got = msa_dcp.pack_candidates(
        *msa_dcp.prefill_slot_candidates(
            s,
            p,
            block_size=BLOCK_SIZE,
            topk=TOPK,
            depth=depth,
            pair=pair,
            live_rows=lr,
            interpret=True,
            **kw,
        )
    )
    base = msa_dcp.pack_candidates(
        *msa_dcp.local_candidates(
            s,
            p,
            block_size=BLOCK_SIZE,
            topk=TOPK,
            live_rows=lr,
            interpret=True,
            **kw,
        )
    )
    return np.asarray(got), np.asarray(base)


def _check(scores, pos, depth, pair=2, live_rows=None, **kw):
    got, base = _both(scores, pos, depth, pair=pair, live_rows=live_rows, **kw)
    rows = len(pos) if live_rows is None else live_rows
    np.testing.assert_array_equal(
        got[:rows].view(np.uint32), base[:rows].view(np.uint32)
    )
    np.testing.assert_array_equal(got[:rows], _reference(scores, pos, **kw)[:rows])


@pytest.mark.parametrize(
    "num_rows,num_cols,depth,crowd",
    [
        (128, 256, 6, False),  # one row block
        (256, 384, 6, False),  # one pair of blocks
        (300, 256, 6, True),  # partial last block, crowded slots
        (512, 96, 4, False),  # 32-column steps (96 = 3 slot groups)
        (384, 192, 3, False),  # 64-column steps
        (200, 128, 1, True),  # depth 1: a pass per pick
        (256, 256, 2, True),
    ],
)
@pytest.mark.parametrize("rank,dcp", [(0, 4), (3, 4), (1, 2)])
def test_prefill_slot_candidates_bitwise(num_rows, num_cols, depth, crowd, rank, dcp):
    scores, pos = _inputs(
        num_rows, num_cols, dcp=dcp, seed=num_rows + num_cols + rank, crowd=crowd
    )
    _check(scores, pos, depth, init_blocks=1, local_blocks=2, rank=rank, dcp=dcp)


@pytest.mark.parametrize("tokens", [1024, 2048, 4096, 6144, 8192])
def test_prefill_slot_candidates_token_buckets(tokens):
    """The prefill token buckets' folded rows (G = 2 index heads), served
    depth 6 and forced blocks; narrow columns keep interpret mode quick."""
    scores, pos = _inputs(2 * tokens, 128, dcp=4, seed=tokens)
    _check(scores, pos, 6, init_blocks=1, local_blocks=2, rank=2, dcp=4)


@pytest.mark.parametrize("pair", [1, 2])
@pytest.mark.parametrize("live_rows", [1, 130, 384])
def test_prefill_slot_candidates_live_rows(pair, live_rows):
    """Only the live row blocks pick; their rows match bit for bit."""
    scores, pos = _inputs(640, 256, dcp=4, seed=live_rows + pair, crowd=True)
    _check(
        scores,
        pos,
        5,
        pair=pair,
        live_rows=live_rows,
        init_blocks=1,
        local_blocks=2,
        rank=1,
        dcp=4,
    )


def test_prefill_slot_candidates_all_equal_scores():
    """All-equal scores: picks are the lowest blocks; every slot list runs
    out after `depth` picks of its slot."""
    scores = np.zeros((256, 256), np.float32)
    pos = np.full((256,), 256 * 4 * BLOCK_SIZE - 1, np.int32)
    pos[1::2] = 9 * 4 * BLOCK_SIZE
    kw = dict(init_blocks=0, local_blocks=0, rank=2, dcp=4)
    for depth in (1, 3, 6):
        _check(scores, pos, depth, **kw)


def test_prefill_slot_candidates_short_rows():
    """Rows that see fewer blocks than topk (or none): (-inf, -1) tails."""
    scores, pos = _inputs(256, 128, dcp=4, seed=5)
    pos[:128] = np.arange(128) % 9 * BLOCK_SIZE - 1  # -1 .. 7 blocks
    _check(scores, pos, 6, init_blocks=1, local_blocks=2, rank=0, dcp=4)


def test_reference_catches_a_wrong_order():
    """Control: the bitwise comparison sees a row's picks reversed."""
    scores, pos = _inputs(256, 256, dcp=4, seed=3)
    got, base = _both(scores, pos, 6, init_blocks=1, local_blocks=2, rank=0, dcp=4)
    assert not np.array_equal(got[:, TOPK - 1 :: -1], base[:, :TOPK])


def test_unsupported_widths_fall_back():
    """Widths off the 32-column slot grid and token-major scores keep
    `local_candidates`."""
    assert not msa_dcp.prefill_slot_candidates_supported(100, TOPK, 6)
    assert not msa_dcp.prefill_slot_candidates_supported(128, TOPK, 0)
    scores, pos = _inputs(128, 100, dcp=4, seed=9)
    kw = dict(
        block_size=BLOCK_SIZE,
        topk=TOPK,
        init_blocks=1,
        local_blocks=2,
        rank=0,
        dcp=4,
        interpret=True,
    )
    with mock.patch.object(msa_dcp, "prefill_slot_candidates") as slot:
        msa_dcp._prefill_candidates(
            jnp.asarray(np.ascontiguousarray(scores.T)), jnp.asarray(pos), depth=6, **kw
        )
        msa_dcp._prefill_candidates(
            jnp.asarray(scores[:, None, :]), jnp.asarray(pos), depth=6, **kw
        )
    slot.assert_not_called()


def test_candidates_dcp_routes_prefill_classes(monkeypatch):
    """With the flag a prefill step's classes pick through
    `_prefill_candidates` at the flag's depth; off, through
    `local_candidates`."""
    seen = {}

    def fake_class_candidates(*args, **kwargs):
        seen["candidates"] = args[8]
        return jnp.zeros((4, 64), jnp.float32)

    monkeypatch.setattr(msa_dcp, "_class_candidates", fake_class_candidates)
    monkeypatch.setattr(msa_dcp.msa_indexer, "is_prefill_step", lambda *a: True)
    args = (
        jnp.zeros((4, 2, 128), jnp.bfloat16),
        jnp.zeros((8, 128, 128), jnp.bfloat16),
        jnp.array([4], jnp.int32),
        jnp.zeros((1, 8), jnp.int32),
        jnp.array([0, 4], jnp.int32),
        jnp.array([0, 0, 1], jnp.int32),
    )
    kw = dict(block_size=BLOCK_SIZE, topk=TOPK, init_blocks=1, local_blocks=2)
    monkeypatch.setattr(
        msa_dcp.envs, "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS_MIN_CTX", 65536
    )
    for depth, want in (
        (6, msa_dcp._prefill_candidates),
        (0, msa_dcp.local_candidates),
    ):
        monkeypatch.setattr(
            msa_dcp.envs, "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS", depth
        )
        msa_dcp.candidates_dcp(*args, rank=0, dcp=4, **kw)
        assert seen["candidates"].func is want
        if depth:
            assert seen["candidates"].keywords["depth"] == depth
            assert seen["candidates"].keywords["min_ctx"] == 65536
            assert seen["candidates"].keywords["select"] == ""
    monkeypatch.setattr(msa_dcp.envs, "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS", 6)
    monkeypatch.setattr(msa_dcp.envs, "TPU_MINIMAX_M3_PREFILL_SLOT_SELECT", "rows")
    msa_dcp.candidates_dcp(*args, rank=0, dcp=4, **kw)
    assert seen["candidates"].keywords["select"] == "rows"


def _gated(scores, pos, min_ctx, live_rows=None, mark=False):
    """`_prefill_candidates` with the ctx gate; ``mark`` offsets the slot
    kernel's scores by +1 so the output shows which branch ran."""
    kw = dict(
        block_size=BLOCK_SIZE,
        topk=TOPK,
        init_blocks=1,
        local_blocks=2,
        rank=1,
        dcp=4,
        interpret=True,
    )
    real = msa_dcp.prefill_slot_candidates

    def marked(*a, **k):
        sc, bl = real(*a, **k)
        return sc + 1.0, bl

    lr = None if live_rows is None else jnp.int32(live_rows)
    with mock.patch.object(
        msa_dcp, "prefill_slot_candidates", marked if mark else real
    ):
        out = msa_dcp._prefill_candidates(
            jnp.asarray(np.ascontiguousarray(scores.T)),
            jnp.asarray(pos),
            depth=6,
            min_ctx=min_ctx,
            live_rows=lr,
            **kw,
        )
    return np.asarray(msa_dcp.pack_candidates(*out))


@pytest.mark.parametrize("live_rows", [None, 130])
def test_ctx_gate_picks_the_branch_by_the_longest_live_row(live_rows):
    """Below `min_ctx` the served kernel runs, at or above it the slot
    lists; padded rows past `live_rows` do not open the gate."""
    scores, pos = _inputs(256, 128, dcp=4, seed=11)
    pos = np.minimum(pos, 4000).astype(np.int32)
    rows = 256 if live_rows is None else live_rows
    _, base = _both(
        scores, pos, 6, live_rows=live_rows, init_blocks=1, local_blocks=2,
        rank=1, dcp=4,
    )  # fmt: skip
    top = int(pos[:rows].max())
    below = _gated(scores, pos, top + 1, live_rows, mark=True)
    np.testing.assert_array_equal(
        below[:rows].view(np.uint32), base[:rows].view(np.uint32)
    )
    at = _gated(scores, pos, top, live_rows, mark=True)
    finite = np.isfinite(base[:rows, :TOPK])
    np.testing.assert_array_equal(
        at[:rows, :TOPK][finite], base[:rows, :TOPK][finite] + 1
    )
    if live_rows is not None:
        far = pos.copy()
        far[live_rows:] = 10**6  # padded rows only
        pad = _gated(scores, far, top + 1, live_rows, mark=True)
        np.testing.assert_array_equal(
            pad[:rows].view(np.uint32), base[:rows].view(np.uint32)
        )


@pytest.mark.parametrize("min_ctx", [0, 1, 1 << 30])
def test_ctx_gate_is_bitwise_either_way(min_ctx):
    """Unmarked: every gate setting returns the served candidates."""
    scores, pos = _inputs(300, 256, dcp=4, seed=12, crowd=True)
    _, base = _both(scores, pos, 6, init_blocks=1, local_blocks=2, rank=1, dcp=4)
    got = _gated(scores, pos, min_ctx)
    np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))


def test_path_proof_log_once_per_traced_shape(monkeypatch):
    """Served runs prove the path from the log: one
    ``[prefill-slot-cand] on`` line per traced shape, none on a cache hit."""
    calls = []

    class _Log:
        def warning_once(self, msg, *args):
            calls.append(msg % args)

    monkeypatch.setattr(msa_dcp, "init_logger", lambda name: _Log())
    kw = dict(
        block_size=BLOCK_SIZE,
        topk=TOPK,
        init_blocks=1,
        local_blocks=2,
        rank=0,
        dcp=4,
        depth=6,
        interpret=True,
    )
    for rows in (136, 136, 152):  # 160 columns: a width no other test traces
        scores, pos = _inputs(rows, 160, dcp=4, seed=rows)
        msa_dcp.prefill_slot_candidates(
            jnp.asarray(np.ascontiguousarray(scores.T)), jnp.asarray(pos), **kw
        )
    assert calls == [
        "[prefill-slot-cand] on: depth=6 cols=160 rows=136 dcp=4 select=slots",
        "[prefill-slot-cand] on: depth=6 cols=160 rows=152 dcp=4 select=slots",
    ]


# ---- select="rows" (TPU_MINIMAX_M3_PREFILL_SLOT_SELECT): `_prefill_rows_kernel`


def _rows_and_slots(scores, pos, depth, live_rows=None, **kw):
    """(rows kernel, slot kernel) packed picks of transposed scores."""
    s = jnp.asarray(np.ascontiguousarray(scores.T))
    p = jnp.asarray(pos)
    lr = None if live_rows is None else jnp.int32(live_rows)
    common = dict(
        block_size=BLOCK_SIZE, topk=TOPK, depth=depth, live_rows=lr,
        interpret=True, **kw,
    )  # fmt: skip
    return tuple(
        np.asarray(
            msa_dcp.pack_candidates(
                *msa_dcp.prefill_slot_candidates(s, p, select=select, **common)
            )
        )
        for select in ("rows", "")
    )


def _runs_out(scores, pos, depth, *, init_blocks, local_blocks, rank, dcp):
    """Rows whose top-k holds `depth` scores of one column slot (a slot
    list runs out: the rows kernel rescans them)."""
    ref = _reference(
        scores, pos, init_blocks=init_blocks, local_blocks=local_blocks,
        rank=rank, dcp=dcp,
    )  # fmt: skip
    cols = (ref[:, TOPK:] - rank) // dcp
    real = ref[:, TOPK:] >= 0
    slot = np.where(real, cols % 32, -1).astype(np.int64)
    counts = np.stack([(slot == q).sum(1) for q in range(32)], 1)
    return (counts >= depth).any(1)


@pytest.mark.parametrize(
    "num_rows,num_cols,depth,crowd,rank,dcp,live_rows",
    [
        (1024, 128, 6, False, 0, 2, None),  # one grid step, one chunk
        (2048, 256, 2, True, 3, 4, None),  # many rescans, three passes
        (1152, 128, 1, True, 0, 4, None),  # a partial grid step, a pass per pick
        (3072, 512, 6, True, 2, 4, 2200),  # live rows, a 512-column chunk
    ],
)
def test_prefill_rows_candidates_bitwise(
    num_rows, num_cols, depth, crowd, rank, dcp, live_rows
):
    kw = dict(init_blocks=1, local_blocks=2, rank=rank, dcp=dcp)
    scores, pos = _inputs(
        num_rows, num_cols, dcp=dcp, seed=num_rows + depth, crowd=crowd
    )
    got, slots = _rows_and_slots(scores, pos, depth, live_rows=live_rows, **kw)
    rows = num_rows if live_rows is None else live_rows
    np.testing.assert_array_equal(
        got[:rows].view(np.uint32), slots[:rows].view(np.uint32)
    )
    np.testing.assert_array_equal(got[:rows], _reference(scores, pos, **kw)[:rows])
    if crowd:  # the inexact-prefix rescans ran
        assert _runs_out(scores, pos, depth, **kw)[:rows].any()


def test_prefill_rows_candidates_catch_a_tie_order_fault():
    """Control: the inputs put exact ties in rows' picks, so picks with ties
    to the higher column (a merge comparator fault) differ from the
    kernel's, which equal the reference's (ties to the lower column)."""
    kw = dict(init_blocks=1, local_blocks=2, rank=1, dcp=2)
    scores, pos = _inputs(1024, 128, dcp=2, seed=21)
    got, _ = _rows_and_slots(scores, pos, 6, **kw)
    ref = _reference(scores, pos, **kw)
    np.testing.assert_array_equal(got, ref)
    # The same top-k scores with ties broken towards the higher column.
    blocks = np.arange(scores.shape[1]) * 2 + 1
    nv = (pos.astype(np.int64) // BLOCK_SIZE + 1)[:, None]
    visible = blocks[None] < nv
    s = np.where(visible, scores, -np.inf)
    s = np.where(visible & (blocks >= nv - 2), msa_select._FORCED_LOCAL_SCORE, s)
    s = np.where(visible & (blocks < 1), msa_select._FORCED_INIT_SCORE, s)
    cols = np.broadcast_to(np.arange(s.shape[1]), s.shape)
    order = np.lexsort((-cols, -s), axis=1)[:, :TOPK]
    picked = np.take_along_axis(s, order, axis=1)
    high = np.where(picked > -np.inf, order * 2 + 1, -1)
    np.testing.assert_array_equal(picked.astype(np.float32), ref[:, :TOPK])
    assert not np.array_equal(high, ref[:, TOPK:])


def test_prefill_rows_unsupported_widths_keep_the_slot_kernel():
    """Widths off the 128-column DMA grid and row counts off the 128-row
    tiles pick by the slot kernel under select="rows"."""
    assert msa_dcp.prefill_rows_supported(4096, 43008, TOPK, 6)
    assert not msa_dcp.prefill_rows_supported(96, 1024, TOPK, 6)
    assert not msa_dcp.prefill_rows_supported(128, 1000, TOPK, 6)
    scores, pos = _inputs(300, 96, dcp=4, seed=4)
    got, slots = _rows_and_slots(
        scores, pos, 6, init_blocks=1, local_blocks=2, rank=0, dcp=4
    )
    np.testing.assert_array_equal(got.view(np.uint32), slots.view(np.uint32))
