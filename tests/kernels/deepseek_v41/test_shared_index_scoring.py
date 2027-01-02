# SPDX-License-Identifier: Apache-2.0
"""Every rank's consumer gets the ids it would without a plan, in row order."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.kernels.deepseek_v41.index_selection import shared
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import PackedFP8Layout
from vllm_torchtpu.runner import dsv41_shared_scoring as scoring

MASKS = 1, 4, 2
LAYOUT = PackedFP8Layout(2 * shared.PAGES, 34, 1)


def _local_exchange(
    plan, name, _, gives, takes, rows, place, sources, keys=None
):  # Rows nobody sends stay -7.
    every = functools.partial(lax.all_gather, axis_name=plan.axis)
    rank, words = lax.axis_index(plan.axis), every(plan.words)
    outs = [jnp.full((rows, *x.shape[1:]), -7, x.dtype) for x in sources]
    landing = jnp.full((shared.LANDING.pages * shared.LANDING.page_stride, 1), -7)
    for lane, mask in enumerate(plan.masks):
        peer, taken = rank ^ mask, plan.words[takes + lane]
        for core in range(shared.GUESTS):
            leaves, _ = place(words[peer], lane, core)
            _, lands = place(plan.words, lane, core)
            for i, x in enumerate(sources):
                chunk = lax.dynamic_slice_in_dim(every(x)[peer], leaves, shared.CHUNK)
                put = lax.dynamic_update_slice_in_dim(outs[i], chunk, lands, 0)
                outs[i] = jnp.where(taken > core, put, outs[i])
        if keys is not None:
            ids, pool, layout = keys
            n = jnp.arange(shared.PAGES)
            pages = every(pool)[peer][
                every(ids)[peer] * layout.page_stride + layout.page_offset
            ]
            sent = (taken > 0) & (n < plan.words[shared.KEY_PAGES])
            put = landing.at[n * shared.LANDING.page_stride].set(pages)
            row = jnp.repeat(sent, shared.LANDING.page_stride)[:, None]
            landing = jnp.where(row, put, landing)
    return *outs, *([landing] if keys is not None else [])


def _ids(start, rows, source):
    """A stand-in for a selection: its query, its length and its last key's page."""
    (q, weights, lengths), (pool,), table, starts, layout = source
    row = start + jnp.arange(rows)
    request = jnp.searchsorted(starts[1:], row, side="right")
    page = table[request, jnp.maximum(lengths[row] - 1, 0) // layout.page_size]
    key = pool[page * layout.page_stride + layout.page_offset, 0]
    ids = jnp.stack([q[row], weights[row], lengths[row], key], 1)
    return jnp.where(lengths[row, None] > 0, ids, -1)


def test_ids_come_back_to_their_rows(monkeypatch):
    monkeypatch.setattr(shared, "_exchange", _local_exchange)
    light = [(30_000, 1000), (40_000, 1044)]
    batches = [
        [(60_000, 400), (700_000, 1644)],  # A donor to three helpers.
        *[light] * 2,
        [(390_000, 300), (100_000, 1100)],  # A donor whose first chunk moves.
        [],
        light,
        [(9_000, 1500), (60_000, 544)],  # Scores its last two chunks first.
        [(9_000, 2044)],
    ]
    words = scoring.plan([scoring.facts(b, True) for b in batches], MASKS)
    assert (words[:, shared.GIVE : shared.GIVE + 3] > 0).sum(1).tolist()[0] == 3
    assert words[3, shared.BACK] >= 0
    assert set(words[6, shared.ORDER :][:2]) == {6, 7}
    rng = np.random.default_rng(0)
    q, weights = rng.integers(0, 1 << 30, (2, 8, shared.ROWS), np.int32)
    pool = rng.integers(0, 1 << 30, (8, LAYOUT.pages * 34, 1), np.int32)
    table = np.stack([rng.permutation(LAYOUT.pages) for _ in range(8)]).astype(np.int32)
    table = table.reshape(8, 2, -1)[:, :, :4096]
    lengths, starts = np.zeros((8, shared.ROWS), np.int32), np.zeros((8, 3), np.int32)
    for rank, batch in enumerate(batches):
        ends = np.cumsum([n for _, n in batch] + [0] * (2 - len(batch)))
        starts[rank, 1:] = ends
        for (computed, n), end in zip(batch, ends):
            lengths[rank, end - n : end] = (np.arange(computed, computed + n) + 1) // 2

    def consume(start, selected, state, following):
        ids, taken = state
        ids = lax.dynamic_update_slice_in_dim(ids, selected, start, 0)
        return (ids, [*(taken or ()), selected]), following

    @functools.partial(jax.vmap, axis_name="d")
    def run(words, q, weights, lengths, pool, table, starts):
        own = (q, weights, lengths), (pool,), table, starts, LAYOUT
        empty = jnp.full((shared.ROWS, 4), -1, jnp.int32)
        ids, taken = shared.select_and_consume(
            shared.Plan(words, "d", MASKS),
            own,
            _ids,
            lambda *site: site[-1],
            consume,
            (empty, None),
        )
        return ids, jnp.concatenate(taken), _ids(0, shared.ROWS, own)

    ids, taken, expected = run(words, q, weights, lengths, pool, table, starts)
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_array_equal(taken, expected)
