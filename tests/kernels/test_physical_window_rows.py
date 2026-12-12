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


def _on_cpu() -> bool:
    # Called inside tests: touching the backend at import would claim the TPU
    # during collection (conftest refuses that).
    return jax.devices()[0].platform != "tpu"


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


def _window_rows(topk, pages, cu, used, chunk, page_size, total_pages):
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
        )
        return [np.asarray(r) for r in rows], [np.asarray(p) for p in pieces]


def _decode(rows, pieces, num_rows):
    return np.concatenate(
        [
            np.asarray(
                cpu_interpret._decode_window_list(
                    jnp.asarray(r.reshape(-1)), jnp.asarray(p), num_rows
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


@pytest.mark.parametrize("num_tokens,used", [(256, 256), (256, 201)])
def test_sparse_attention_with_window_direct_is_bitwise(num_tokens, used):
    """`gather_window_direct` (run slots from the kernel's VMEM window copy;
    the gather skips their nope rows, poisoned by the CPU stand-in) attends
    exactly as the window cache gather alone; a window shifted by one row
    (positive control) does not."""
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

        def shifted(*args):
            return descriptors(*args) + (shift << sparse_mla.WINDOW_RUN_SHIFT)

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
            )
            return np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint16))

    rows = cu[-1]
    want = run(False)[:rows]
    np.testing.assert_array_equal(run(True)[:rows], want)
    if _on_cpu():
        # Only the CPU stand-in poisons the nope rows the gather skips, so only
        # there does a shifted window read a wrong row.
        assert (run(True, shift=1)[:rows] != want).any()


@pytest.mark.parametrize("num_tokens,used", [(256, 256), (256, 201)])
def test_sparse_attention_with_the_window_cache_is_bitwise(num_tokens, used):
    """The uncapped SparseCore call with `gather_window_cache` attends exactly
    as with the ring gather on the plain physical rows."""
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
            )
            return np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint16))

    want = run(False)
    # The recorded gather is the CPU stand-in, which a TPU never calls.
    assert not _on_cpu() or (windowed and not any(windowed))
    windowed.clear()
    got = run(True)
    assert not _on_cpu() or (windowed and all(windowed))
    rows = cu[-1]
    assert np.isfinite(
        np.asarray(jax.lax.bitcast_convert_type(want, jnp.bfloat16), np.float32)[:rows]
    ).all()
    np.testing.assert_array_equal(got[:rows], want[:rows])
