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
"""`prepare_physical_window_rows` (the window cache on the uncapped non-DCP
SparseCore path): every live slot's decoded row is its physical row, every
window run (`window_run_descriptors`) maps to its slots' rows, and the sparse
MLA call attends bit-identically with the window cache and window direct on.

Runs on TPU, or on CPU in the Pallas TPU interpreter (with the CPU stand-in
for the SparseCore gather, which decodes the window list).
"""

import os
import sys
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import sparse_mla_cpu_interpret as cpu_interpret  # noqa: E402
from test_physical_rows import _finite_words, _reference  # noqa: E402

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla  # noqa: E402
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather  # noqa: E402


def _recent_inputs(
    rng,
    num_tokens,
    topk,
    max_num_seqs,
    pages_per_seq,
    prefix,
    total_pages,
    page_size,
    used_tokens,
    recent_frac,
    pad_frac,
):
    """Requests of `prefix` cached tokens plus their new tokens; each token
    picks `recent_frac` of its top-k among its newest positions and the rest
    over its whole context, in column (position) order, -1 padding last;
    garbage rows for the bucket's padding tokens."""
    page_indices = rng.permutation(total_pages)[: max_num_seqs * pages_per_seq]
    cuts = np.sort(rng.choice(np.arange(1, used_tokens), max_num_seqs - 1))
    cu_q_lens = np.concatenate([[0], cuts, [used_tokens]]).astype(np.int32)
    topk_indices = rng.integers(-3, 1 << 24, (num_tokens, topk))
    for s in range(max_num_seqs):
        for i, t in enumerate(range(cu_q_lens[s], cu_q_lens[s + 1])):
            ctx = prefix + i + 1
            recent = int(topk * recent_frac)
            near = ctx - 1 - rng.integers(0, min(ctx, 3 * topk), recent)
            far = rng.integers(0, ctx, topk - recent)
            picks = np.sort(np.concatenate([near, far]))
            picks[rng.random(topk) < pad_frac] = -1
            topk_indices[t] = np.concatenate([picks[picks >= 0], picks[picks < 0]])
    return (
        topk_indices.astype(np.int32),
        page_indices.astype(np.int32),
        cu_q_lens,
    )


def _window_rows(
    topk, pages, cu, used, chunk, page_size, total_pages, far_pages=0, split=False
):
    with cpu_interpret.cpu_interpret_context():
        rows, pieces = sparse_mla.prepare_physical_window_rows(
            jnp.asarray(topk),
            jnp.sum(jnp.asarray(topk) != -1, axis=-1),
            jnp.asarray(pages),
            jnp.asarray(cu),
            jnp.int32(used),
            chunk_tokens=chunk,
            page_size=page_size,
            total_num_pages=total_pages,
            window_far_pages=far_pages,
            window_split=split,
        )
        return [np.asarray(r) for r in rows], [np.asarray(p) for p in pieces]


def _decode(rows, pieces, num_rows, batch_slots=0):
    return np.concatenate(
        [
            np.asarray(
                cpu_interpret._decode_window_list(
                    jnp.asarray(r.reshape(-1)), jnp.asarray(p), num_rows, batch_slots
                )
            )
            for r, p in zip(rows, pieces, strict=True)
        ]
    )


CASES = {
    # served-like: 2 requests at a ~10K prefix, 256-token chunks, top-k 2048
    "served": (512, 2048, 2, 64, 10240, 4096, 256, 512, 0.5, 0.0, 256),
    # several requests per chunk, -1 padding, garbage padding tokens
    "mixed": (192, 512, 5, 128, 6000, 3000, 64, 150, 0.6, 0.05, 64),
    # a ragged last chunk, short contexts (window clipped at page 0)
    "ragged": (88, 256, 3, 64, 100, 400, 64, 88, 0.3, 0.1, 32),
}


@pytest.mark.parametrize("case", list(CASES))
def test_window_rows_decode_to_the_physical_rows(case):
    (num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad, chunk) = (
        CASES[case]
    )
    rng = np.random.default_rng(3)
    topk_idx, pages, cu = _recent_inputs(
        rng, num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad
    )
    rows, pieces = _window_rows(topk_idx, pages, cu, used, chunk, page, total)
    want = _reference(topk_idx, pages, cu, page, total).reshape(-1)
    flat = np.concatenate([r.reshape(-1) for r in rows])
    got = _decode(rows, pieces, total * page)
    live = topk_idx.reshape(-1) != -1
    np.testing.assert_array_equal(got[live], want[live])
    # Streams that read HBM keep every row, dead slots included.
    first = flat.reshape(-1, native_sc_gather.NUM_LANES)[:, :1]
    hbm = np.broadcast_to(
        (first >= 0) & (first < native_sc_gather.WINDOW_SPMEM),
        (first.shape[0], native_sc_gather.NUM_LANES),
    ).reshape(-1)
    np.testing.assert_array_equal(flat[hbm], want[hbm])
    in_window = first >= native_sc_gather.WINDOW_SPMEM
    assert 0 < in_window.mean() < 1, in_window.mean()


def test_window_rows_catch_a_shifted_window():
    """Positive control: the window's pieces moved by one row must show up."""
    (num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad, chunk) = (
        CASES["served"]
    )
    rng = np.random.default_rng(3)
    topk_idx, pages, cu = _recent_inputs(
        rng, num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad
    )
    rows, pieces = _window_rows(topk_idx, pages, cu, used, chunk, page, total)
    want = _reference(topk_idx, pages, cu, page, total).reshape(-1)
    got = _decode(rows, [p + 1 for p in pieces], total * page)
    live = topk_idx.reshape(-1) != -1
    assert (got[live] != want[live]).sum() > 0


def _hot_older_picks(rng, topk_idx, page_size, hot_pages, share):
    """Moves `share` of each token's picks below the window onto the same
    `hot_pages` older logical pages, as served picks concentrate."""
    out = topk_idx.copy()
    live = out >= 0
    newest = np.where(live, out, -1).max(1)
    below = int(newest[newest >= 0].min()) + 1 - native_sc_gather.WINDOW_ROWS
    hot = rng.choice(below // page_size, hot_pages, replace=False)
    for t in range(out.shape[0]):
        moved = live[t] & (out[t] < below) & (rng.random(out.shape[1]) < share)
        out[t, moved] = rng.choice(hot, moved.sum()) * page_size + (
            out[t, moved] % page_size
        )
        picks = np.unique(out[t][live[t]])
        out[t] = np.concatenate([picks, np.full(out.shape[1] - picks.size, -1)])
    return out


def _window_share(rows):
    first = np.concatenate([r.reshape(-1) for r in rows]).reshape(
        -1, native_sc_gather.NUM_LANES
    )[:, 0]
    return (first >= native_sc_gather.WINDOW_SPMEM).mean()


# picks beyond the window concentrate on a few older pages: 2 (served-like)
# or 5 requests at a ~20K prefix, 16 of the window's 128 64-row pages far
FAR_CASES = {
    "served": (512, 2048, 2, 512, 24000, 1100, 64, 512, 0.5, 0.0, 256, 16),
    "mixed": (192, 512, 5, 512, 20000, 3000, 64, 150, 0.6, 0.05, 64, 16),
}


def _far_inputs(case, seed=11):
    (num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad, chunk) = (
        FAR_CASES[case][:-1]
    )
    rng = np.random.default_rng(seed)
    topk_idx, pages, cu = _recent_inputs(
        rng, num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad
    )
    topk_idx[:used] = _hot_older_picks(rng, topk_idx[:used], page, 8, 0.95)
    return topk_idx, pages, cu


@pytest.mark.parametrize("case", list(FAR_CASES))
def test_far_window_pages_decode_to_the_physical_rows(case):
    """With far window pages every live slot still decodes to its physical
    row, and more streams read the window than with the newest band alone."""
    (num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad, chunk) = (
        FAR_CASES[case][:-1]
    )
    far = FAR_CASES[case][-1]
    topk_idx, pages, cu = _far_inputs(case)
    want = _reference(topk_idx, pages, cu, page, total).reshape(-1)
    live = topk_idx.reshape(-1) != -1
    rows, pieces = _window_rows(topk_idx, pages, cu, used, chunk, page, total, far)
    np.testing.assert_array_equal(_decode(rows, pieces, total * page)[live], want[live])
    if seqs <= 2:  # the window holds one request's pages per chunk
        newest, _ = _window_rows(topk_idx, pages, cu, used, chunk, page, total)
        assert _window_share(rows) > _window_share(newest) + 0.05, (
            _window_share(rows),
            _window_share(newest),
        )


def test_far_window_pages_catch_a_shifted_far_piece():
    """Positive control: the far pages' pieces moved by one row must show up."""
    (num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad, chunk) = (
        FAR_CASES["served"][:-1]
    )
    far = FAR_CASES["served"][-1]
    topk_idx, pages, cu = _far_inputs("served")
    rows, pieces = _window_rows(topk_idx, pages, cu, used, chunk, page, total, far)
    band_pieces = (
        native_sc_gather.WINDOW_ROWS - far * page
    ) // native_sc_gather.WINDOW_PIECE_ROWS
    lane = np.arange(pieces[0].shape[-1])
    shifted = [np.where(lane >= band_pieces, p + 1, p) for p in pieces]
    want = _reference(topk_idx, pages, cu, page, total).reshape(-1)
    live = topk_idx.reshape(-1) != -1
    assert (_decode(rows, shifted, total * page)[live] != want[live]).sum() > 0


def test_far_window_pages_runs_stay_in_the_band():
    """Window direct's runs come from the newest band only: with far pages on,
    every run's window rows lie below the band's end and map to its rows."""
    (num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad, chunk) = (
        FAR_CASES["served"][:-1]
    )
    far = FAR_CASES["served"][-1]
    topk_idx, pages, cu = _far_inputs("served")
    rng = np.random.default_rng(13)
    for t in range(used):  # dense newest quarter: one run per token
        ctx = int(topk_idx[t].max()) + 1
        n = topk // 4
        older = np.sort(rng.choice(ctx - n, topk - n, replace=False))
        topk_idx[t] = np.concatenate([older, np.arange(ctx - n, ctx)])
    with cpu_interpret.cpu_interpret_context():
        _, pieces, runs = sparse_mla.prepare_physical_window_rows(
            jnp.asarray(topk_idx),
            jnp.sum(jnp.asarray(topk_idx) != -1, axis=-1),
            jnp.asarray(pages),
            jnp.asarray(cu),
            jnp.int32(used),
            chunk_tokens=chunk,
            page_size=page,
            total_num_pages=total,
            window_runs=True,
            window_far_pages=far,
        )
    runs = np.asarray(runs)
    start = (runs & ((1 << sparse_mla.WINDOW_RUN_SHIFT) - 1)) * (
        sparse_mla.WINDOW_RUN_UNIT
    )
    row = runs >> sparse_mla.WINDOW_RUN_SHIFT
    band = native_sc_gather.WINDOW_ROWS - far * page
    want = _reference(topk_idx, pages, cu, page, total)
    piece_rows = native_sc_gather.WINDOW_PIECE_ROWS
    assert (start < topk).any()
    for t in np.nonzero(start < topk)[0]:
        window_row = row[t] + np.arange(topk - start[t])
        assert window_row[-1] < band
        meta = np.asarray(pieces[t // chunk])
        rows = meta[window_row // piece_rows] + window_row % piece_rows
        np.testing.assert_array_equal(rows, want[t, start[t] :])


@pytest.mark.parametrize("far", [0, 8])
@pytest.mark.parametrize("case", list(FAR_CASES))
def test_split_windows_decode_to_the_physical_rows(case, far):
    """With one window per SparseCore (`window_split`) every live slot decodes
    to its physical row through its batch's core's meta row, and more streams
    read a window than with the one shared window."""
    (num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad, chunk) = (
        FAR_CASES[case][:-1]
    )
    topk_idx, pages, cu = _far_inputs(case)
    want = _reference(topk_idx, pages, cu, page, total).reshape(-1)
    live = topk_idx.reshape(-1) != -1
    rows, pieces = _window_rows(
        topk_idx, pages, cu, used, chunk, page, total, far, True
    )
    assert all(p.shape == (native_sc_gather.WINDOW_SPLIT_LANES,) for p in pieces)
    got = _decode(rows, pieces, total * page, batch_slots=topk // 2)
    np.testing.assert_array_equal(got[live], want[live])
    if seqs <= 2:  # the windows hold one request's pages per chunk
        shared, _ = _window_rows(topk_idx, pages, cu, used, chunk, page, total, far)
        # Far pages already hold this case's 8 hot pages: less left to gain.
        margin = 0.0 if far else 0.05
        assert _window_share(rows) > _window_share(shared) + margin, (
            _window_share(rows),
            _window_share(shared),
        )


@pytest.mark.parametrize("fault", ["shift_older", "swap_cores"])
def test_split_windows_catch_a_wrong_window(fault):
    """Positive controls: the older half's window moved by one row, or the
    halves decoded against each other's core, must show up."""
    (num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad, chunk) = (
        FAR_CASES["served"][:-1]
    )
    topk_idx, pages, cu = _far_inputs("served")
    rows, pieces = _window_rows(topk_idx, pages, cu, used, chunk, page, total, 0, True)
    if fault == "shift_older":
        lane = np.arange(native_sc_gather.WINDOW_SPLIT_LANES)
        pieces = [np.where(lane >= 128, p + 1, p) for p in pieces]
    else:
        pieces = [np.roll(p, 128) for p in pieces]
    want = _reference(topk_idx, pages, cu, page, total).reshape(-1)
    live = topk_idx.reshape(-1) != -1
    got = _decode(rows, pieces, total * page, batch_slots=topk // 2)
    assert (got[live] != want[live]).sum() > 0


def test_split_window_runs_stay_in_the_newer_half():
    """Window direct's runs come from the newer half's window: with split
    windows every run starts at or past the middle slot and maps to its rows
    through the first meta row."""
    (num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad, chunk) = (
        FAR_CASES["served"][:-1]
    )
    topk_idx, pages, cu = _far_inputs("served")
    rng = np.random.default_rng(13)
    for t in range(used):  # dense newest 5/8: runs reach into the older half
        ctx = int(topk_idx[t].max()) + 1
        n = topk * 5 // 8
        older = np.sort(rng.choice(ctx - n, topk - n, replace=False))
        topk_idx[t] = np.concatenate([older, np.arange(ctx - n, ctx)])
    with cpu_interpret.cpu_interpret_context():
        _, pieces, runs = sparse_mla.prepare_physical_window_rows(
            jnp.asarray(topk_idx),
            jnp.sum(jnp.asarray(topk_idx) != -1, axis=-1),
            jnp.asarray(pages),
            jnp.asarray(cu),
            jnp.int32(used),
            chunk_tokens=chunk,
            page_size=page,
            total_num_pages=total,
            window_runs=True,
            window_split=True,
        )
    runs = np.asarray(runs)
    start = (runs & ((1 << sparse_mla.WINDOW_RUN_SHIFT) - 1)) * (
        sparse_mla.WINDOW_RUN_UNIT
    )
    row = runs >> sparse_mla.WINDOW_RUN_SHIFT
    want = _reference(topk_idx, pages, cu, page, total)
    piece_rows = native_sc_gather.WINDOW_PIECE_ROWS
    assert (start == topk // 2).any()
    assert (start >= topk // 2).all()
    for t in np.nonzero(start < topk)[0]:
        window_row = row[t] + np.arange(topk - start[t])
        meta = np.asarray(pieces[t // chunk])[:128]
        rows = meta[window_row // piece_rows] + window_row % piece_rows
        np.testing.assert_array_equal(rows, want[t, start[t] :])


@pytest.mark.parametrize("case", ["served", "mixed"])
def test_window_runs_map_to_their_slots_rows(case):
    """Each token's run `[r, topk)` holds consecutive positions whose rows are
    the window copy's rows `[w, w + topk - r)`; runs exist where tokens pick
    their newest positions."""
    (num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad, chunk) = (
        CASES[case]
    )
    rng = np.random.default_rng(5)
    topk_idx, pages, cu = _recent_inputs(
        rng, num_tokens, topk, seqs, pps, prefix, total, page, used, recent, pad
    )
    # Dense recency: the newest `recent` share of each row is every newest position.
    for t in range(used):
        ctx = int(topk_idx[t].max()) + 1
        n = int(topk * recent)
        if (topk_idx[t] != -1).all() and ctx > topk:
            topk_idx[t, -n:] = np.arange(ctx - n, ctx)
            topk_idx[t] = np.sort(topk_idx[t])
    with cpu_interpret.cpu_interpret_context():
        marked, pieces, runs = sparse_mla.prepare_physical_window_rows(
            jnp.asarray(topk_idx),
            jnp.sum(jnp.asarray(topk_idx) != -1, axis=-1),
            jnp.asarray(pages),
            jnp.asarray(cu),
            jnp.int32(used),
            chunk_tokens=chunk,
            page_size=page,
            total_num_pages=total,
            window_runs=True,
        )
    runs = np.asarray(runs)
    # The run slots' rows are the window rows with WINDOW_NOPE_SKIP, the rest
    # unchanged.
    plain, _ = _window_rows(topk_idx, pages, cu, used, chunk, page, total)
    run_slot = (
        np.arange(topk)[None, :]
        >= (
            (runs & ((1 << sparse_mla.WINDOW_RUN_SHIFT) - 1))
            * sparse_mla.WINDOW_RUN_UNIT
        )[:, None]
    )
    plain = np.concatenate([r.reshape(-1, topk) for r in plain])
    np.testing.assert_array_equal(
        np.concatenate([np.asarray(r).reshape(-1, topk) for r in marked]),
        np.where(run_slot, plain | native_sc_gather.WINDOW_NOPE_SKIP, plain),
    )
    if pad == 0:
        assert run_slot.any() and not run_slot.all()
    want = _reference(topk_idx, pages, cu, page, total)
    unit = sparse_mla.WINDOW_RUN_UNIT
    start = (runs & ((1 << sparse_mla.WINDOW_RUN_SHIFT) - 1)) * unit
    row = runs >> sparse_mla.WINDOW_RUN_SHIFT
    assert (start % unit == 0).all() and (start <= topk).all()
    assert (start[used:] == topk).all()
    piece_rows = native_sc_gather.WINDOW_PIECE_ROWS
    for t in np.nonzero(start < topk)[0]:
        r, n = start[t], topk - start[t]
        assert (topk_idx[t, r:] == topk_idx[t, r] + np.arange(n)).all()
        window_row = row[t] + np.arange(n)
        assert window_row[-1] < native_sc_gather.WINDOW_ROWS
        meta = np.asarray(pieces[t // chunk])
        rows = meta[window_row // piece_rows] + window_row % piece_rows
        np.testing.assert_array_equal(rows, want[t, r:])
    if pad == 0:  # a dead slot rules a token out
        assert (start < topk).mean() > 0.3, (start < topk).mean()


def test_window_run_descriptors_match_their_definition():
    """Each token's run start is the slot after its last slot that is not
    both one of the consecutive newest positions and inside its window, rounded
    up to the run unit; window starts that cut into, cover or miss the suffix,
    -1 slots, tokens outside any window and past the valid count."""
    num_tokens, topk, valid = 96, 256, 90
    unit, shift = sparse_mla.WINDOW_RUN_UNIT, sparse_mla.WINDOW_RUN_SHIFT
    rng = np.random.default_rng(7)
    topk_idx = np.zeros((num_tokens, topk), np.int32)
    lo = np.zeros(num_tokens, np.int32)
    for t in range(num_tokens):
        ctx = int(rng.integers(topk + 1, 20000))
        n = topk if t % 7 == 0 else int(rng.integers(0, topk + 1))
        older = rng.choice(ctx - n, topk - n, replace=False)
        topk_idx[t] = np.sort(np.concatenate([older, np.arange(ctx - n, ctx)]))
        lo[t] = (ctx - 1) - int(rng.integers(topk if t % 7 == 0 else 0, 3 * topk))
        if t % 11 == 3:
            topk_idx[t, : int(rng.integers(1, 8))] = -1
        if t % 13 == 5:
            lo[t] = native_sc_gather.WINDOW_SPMEM
    live = (topk_idx != -1).sum(-1)
    got = np.asarray(
        sparse_mla.window_run_descriptors(
            jnp.asarray(topk_idx), jnp.asarray(live), jnp.asarray(lo), jnp.int32(valid)
        )
    )
    slot = np.arange(topk)
    first = topk_idx[:, -1] - (topk - 1)
    ok = (topk_idx == first[:, None] + slot) & (topk_idx >= lo[:, None])
    start = np.where(ok, 0, slot + 1).max(1)
    start = -(-start // unit) * unit
    usable = (
        (live == topk)
        & (topk_idx[:, -1] - lo < native_sc_gather.WINDOW_ROWS)
        & (np.arange(num_tokens) < valid)
    )
    start = np.where(usable, start, topk)
    row = np.where(start < topk, first + start - lo, 0)
    np.testing.assert_array_equal(got, (row << shift) | (start // unit))
    cut = usable & (lo > first) & (start < topk) & (start > 0)
    assert cut.any() and (start == topk).any() and (start == 0).any()


def _far_pages_reference(picks, mine, first_page, far_pages, page_size, tie=1):
    """Per chunk, its sampled valid picks' pages by count, the lower page first
    among equal counts (the higher with `tie=-1`), padded with `_FAR_PAGE_NONE`."""
    out = np.full((picks.shape[0], far_pages), sparse_mla._FAR_PAGE_NONE, np.int32)
    for c in range(picks.shape[0]):
        p = picks[c][mine[c]].reshape(-1)
        p = p[p >= 0] // page_size
        pages, counts = np.unique(p[p < first_page[c]], return_counts=True)
        order = np.lexsort((tie * pages, -counts))[:far_pages]
        out[c, : len(order)] = pages[order]
    return out


@pytest.mark.parametrize("pages_per_seq,far_pages", [(4096, 20), (4096, 32), (40, 50)])
def test_far_pages_rank_the_most_sampled_pages(pages_per_seq, far_pages):
    """`_far_pages` takes each chunk's most sampled pages below its band, ties
    to the lower page, `_FAR_PAGE_NONE` past the pages sampled; a reference
    that breaks ties the other way differs (the data holds ties)."""
    page_size, chunks, tokens, slots = 256, 16, 16, 128
    rng = np.random.default_rng(3)
    hot = rng.integers(0, pages_per_seq, (chunks, 6))
    page = np.where(
        rng.random((chunks, tokens, slots)) < 0.5,
        np.take_along_axis(
            hot, rng.integers(0, 6, (chunks, tokens * slots)), 1
        ).reshape(chunks, tokens, slots),
        rng.integers(0, pages_per_seq, (chunks, tokens, slots)),
    )
    picks = (page * page_size + rng.integers(0, page_size, page.shape)).astype(np.int32)
    picks[rng.random(picks.shape) < 0.05] = -1
    mine = rng.random((chunks, tokens)) < 0.9
    mine[0] = False  # no sampled pick: every far page is none
    first_page = rng.integers(1, pages_per_seq + 1, chunks).astype(np.int32)
    # A second window ranked in the same top-k (as the split window's older
    # half is) with more pages and its own band.
    first_other = rng.integers(1, pages_per_seq + 1, chunks).astype(np.int32)
    counts = [
        sparse_mla._far_page_counts(
            jnp.asarray(picks),
            jnp.asarray(mine),
            jnp.asarray(f),
            page_size,
            pages_per_seq,
        )
        for f in (first_page, first_other)
    ]
    got, got_other = (
        np.asarray(x)
        for x in sparse_mla._far_pages(counts, [far_pages, far_pages + 12])
    )
    want = _far_pages_reference(picks, mine, first_page, far_pages, page_size)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(
        got_other,
        _far_pages_reference(picks, mine, first_other, far_pages + 12, page_size),
    )
    assert (want[0] == sparse_mla._FAR_PAGE_NONE).all()
    flipped = _far_pages_reference(picks, mine, first_page, far_pages, page_size, -1)
    assert not np.array_equal(got, flipped)


def _window_attention_inputs(
    num_tokens, used, heads, nope, rope, topk, page_size, pps, total, recent=0.5
):
    rng = np.random.default_rng(1)
    topk_idx, pages, cu = _recent_inputs(
        rng, num_tokens, topk, 3, pps, 5000, total, page_size, used, recent, 0.05
    )
    q = jnp.asarray(rng.standard_normal((num_tokens, heads, nope)) * 0.25, jnp.bfloat16)
    q_pe = jnp.asarray(
        rng.standard_normal((num_tokens, heads, rope)) * 0.25, jnp.bfloat16
    )
    cache_nope = jnp.asarray(_finite_words(rng, (total, page_size, 128)))
    cache_rope = jnp.asarray(_finite_words(rng, (total, page_size // 8, 128)))
    return topk_idx, pages, cu, q, q_pe, cache_nope, cache_rope


@pytest.mark.parametrize("far_pages,split", [(0, False), (100, False), (100, True)])
@pytest.mark.parametrize("num_tokens,used", [(256, 256), (256, 201)])
def test_sparse_attention_with_window_direct_is_bitwise(
    num_tokens, used, far_pages, split
):
    """`gather_window_direct` (run slots from the kernel's VMEM window copy;
    the gather skips their nope rows, poisoned by the CPU stand-in) attends
    exactly as the window cache gather alone, with or without far window
    pages and split windows; a window shifted by one row (positive control)
    does not."""
    heads, nope, rope, topk, page_size, pps, total = 16, 512, 64, 512, 64, 128, 400
    topk_idx, pages, cu, q, q_pe, cache_nope, cache_rope = _window_attention_inputs(
        num_tokens, used, heads, nope, rope, topk, page_size, pps, total
    )
    # Dense recency, so the newest quarter of each live row is one run.
    for t in range(used):
        if (topk_idx[t] != -1).all():
            ctx = int(topk_idx[t].max()) + 1
            topk_idx[t, -topk // 4 :] = np.arange(ctx - topk // 4, ctx)
            topk_idx[t] = np.sort(topk_idx[t])
    descriptors = sparse_mla.window_run_descriptors

    def run(direct, shift=0):
        jax.clear_caches()

        def shifted(*args, **kwargs):
            return descriptors(*args, **kwargs) + (shift << sparse_mla.WINDOW_RUN_SHIFT)

        with (
            mock.patch.object(sparse_mla, "window_run_descriptors", shifted),
            cpu_interpret.cpu_interpret_context(),
        ):
            out = sparse_mla.sparse_ragged_paged_attention(
                q,
                cache_nope,
                cache_rope,
                jnp.asarray(topk_idx),
                jnp.asarray(pages),
                jnp.asarray(cu),
                jnp.array([0, 3, 3], jnp.int32),
                sm_scale=(nope + rope) ** -0.5,
                k_scale=1.0,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=64,
                sparsecore_gather_ring_buffers=4,
                plain_body_levers=sparse_mla.PLAIN_BODY_DEFAULT,
                q_pe=q_pe,
                packed_rope=True,
                packed_gather=True,
                gather_window_cache=True,
                gather_window_direct=direct,
                gather_window_far_pages=far_pages,
                gather_window_split=split,
                # Batches of half a token's 512 slots (`gather_window_split`).
                **({"sparsecore_atoms_per_batch": 4} if split else {}),
            )
            return np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint16))

    rows = cu[-1]
    want = run(False)[:rows]
    np.testing.assert_array_equal(run(True)[:rows], want)
    assert (run(True, shift=1)[:rows] != want).any()


@pytest.mark.parametrize("far_pages,split", [(0, False), (100, False), (0, True)])
@pytest.mark.parametrize("num_tokens,used", [(256, 256), (256, 201)])
def test_sparse_attention_with_the_window_cache_is_bitwise(
    num_tokens, used, far_pages, split
):
    """The uncapped SparseCore call with `gather_window_cache` (and far window
    pages, or split windows) attends exactly as with the ring gather on the
    plain physical rows."""
    heads, nope, rope, topk, page_size, pps, total = 16, 512, 64, 512, 64, 128, 400
    rng = np.random.default_rng(1)
    topk_idx, pages, cu = _recent_inputs(
        rng, num_tokens, topk, 3, pps, 5000, total, page_size, used, 0.5, 0.05
    )
    distribution = jnp.array([0, 3, 3], jnp.int32)
    q = jnp.asarray(rng.standard_normal((num_tokens, heads, nope)) * 0.25, jnp.bfloat16)
    q_pe = jnp.asarray(
        rng.standard_normal((num_tokens, heads, rope)) * 0.25, jnp.bfloat16
    )
    cache_nope = jnp.asarray(_finite_words(rng, (total, page_size, 128)))
    cache_rope = jnp.asarray(_finite_words(rng, (total, page_size // 8, 128)))

    gather = cpu_interpret.dsa_gather_cpu_interpret
    windowed = []

    def recording_gather(*args, **kwargs):
        windowed.append(kwargs.get("window_pieces") is not None)
        return gather(*args, **kwargs)

    def run(window):
        jax.clear_caches()  # trace again, so the gather calls are recorded
        with (
            mock.patch.object(
                cpu_interpret, "dsa_gather_cpu_interpret", recording_gather
            ),
            cpu_interpret.cpu_interpret_context(),
        ):
            out = sparse_mla.sparse_ragged_paged_attention(
                q,
                cache_nope,
                cache_rope,
                jnp.asarray(topk_idx),
                jnp.asarray(pages),
                jnp.asarray(cu),
                distribution,
                sm_scale=(nope + rope) ** -0.5,
                k_scale=1.0,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=64,
                sparsecore_gather_ring_buffers=4,
                plain_body_levers=sparse_mla.PLAIN_BODY_DEFAULT,
                q_pe=q_pe,
                packed_rope=True,
                packed_gather=True,
                gather_window_cache=window,
                gather_window_far_pages=far_pages if window else 0,
                gather_window_split=split and window,
                # Batches of half a token's 512 slots (`gather_window_split`).
                **({"sparsecore_atoms_per_batch": 4} if split else {}),
            )
            return np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint16))

    want = run(False)
    assert windowed and not any(windowed)
    windowed.clear()
    got = run(True)
    assert windowed and all(windowed)
    rows = cu[-1]
    assert np.isfinite(
        np.asarray(jax.lax.bitcast_convert_type(want, jnp.bfloat16), np.float32)[:rows]
    ).all()
    np.testing.assert_array_equal(got[:rows], want[:rows])
