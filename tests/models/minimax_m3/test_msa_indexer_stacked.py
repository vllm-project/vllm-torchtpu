# SPDX-License-Identifier: Apache-2.0
"""Stacked-layer index caches (`kernels.stacked`, layer=) for the MSA decode indexer: `msa_indexer.block_scores`
(c16 decode: v3 table runs, token-major, noclamp+defer+lanes), the whole-table v3 path (rows that are not whole
groups), the prefill tiles beside decode tiles, and the gridless `mkb.indexer_loop` (class_plan small(loop=True))
on a u8 ``[L, pages, 17, 4, D]`` stack (row = decoder layer) give the per-layer call's bits for a static and a
traced layer (L = 3, the middle layer); the wrong layer is caught (Pallas interpret mode)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_indexer

S, D, L, LAYER = 128, 128, 3, 1


@pytest.fixture(autouse=True)
def served_env(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "noclamp+defer+lanes")
    jax.clear_caches()


def _case(seed, ctx, max_num_seqs, pages_per_seq, rows=None):
    """(q, [L index caches], seq_lens, table, cu, num)."""
    rng = np.random.default_rng(seed)
    num = len(ctx)
    rows = rows or [8] * num
    pool = max_num_seqs * pages_per_seq + 8
    bt = rng.permutation(pool)[: max_num_seqs * pages_per_seq].astype(np.int32)
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[max_num_seqs - num:] = ctx
    cu = np.zeros(max_num_seqs + 1, np.int32)
    cu[max_num_seqs - num + 1:] = np.cumsum(rows)
    key = jax.random.PRNGKey(seed)
    caches = []
    for l in range(L):
        kl = jax.random.fold_in(key, 10 + l)
        nib = jax.random.randint(kl, (pool, S, D), 0, 16, jnp.int32).astype(jnp.uint8)
        scl = jax.random.uniform(jax.random.fold_in(kl, 1), (pool, D), jnp.float32, 0.01, 0.03)
        caches.append(msa_fp4.pack_rows(nib, scl))
    q = jax.random.normal(jax.random.fold_in(key, 2), (sum(rows), 1, D), jnp.float32).astype(jnp.bfloat16)
    return q, caches, jnp.asarray(seq_lens), jnp.asarray(bt), jnp.asarray(cu), jnp.asarray(max_num_seqs, jnp.int32)


_bs = functools.partial(msa_indexer.block_scores.__wrapped__, interpret=True, fp8_q=False,
                        **msa.block_score_options(1))
_per_layer = jax.jit(_bs)
_stacked_static = jax.jit(functools.partial(_bs, layer=LAYER))
_stacked_traced = jax.jit(lambda *a, layer: _bs(*a, layer=layer))


def _same(a, b):
    return np.array_equal(np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32))


@pytest.mark.parametrize(
    "pages_per_seq, ctx, rows",
    [
        (512, [128 * 300 + 5, 128 * 33 + 1, 128 * 512], None),  # c16 decode: table runs
        (471, [128 * 150, 128 * 471, 128 * 129 + 77], None),  # whole table (not whole groups)
        (512, [128 * 300 + 5, 128 * 97 + 3, 128 * 512], [8, 200, 8]),  # prefill tiles beside decode tiles
    ],
    ids=["runs", "table", "prefill"],
)
def test_block_scores_stacked_matches_per_layer(pages_per_seq, ctx, rows):
    q, caches, *meta = _case(5, ctx, 4, pages_per_seq, rows)
    stack = jnp.stack(caches)
    want = _per_layer(q, caches[LAYER], *meta)
    assert np.isfinite(np.asarray(want)).any()
    assert _same(_stacked_static(q, stack, *meta), want)
    assert _same(_stacked_traced(q, stack, *meta, layer=jnp.int32(LAYER)), want)
    # negative control: another layer's keys
    assert not _same(_stacked_traced(q, stack, *meta, layer=jnp.int32(0)), want)
    assert _same(_stacked_traced(q, stack, *meta, layer=jnp.int32(2)), _per_layer(q, caches[2], *meta))


@functools.partial(jax.jit, static_argnames=("loop", "static"))
def _small(q, cache, seq_lens, bt, cu, num, layer, *, loop, static=None):
    kw = {} if layer is None and static is None else {"layer": static if static is not None else layer}
    plan = msa_indexer.class_plan(q, cache, seq_lens, bt, cu, num, interpret=True, fp8_q=False,
                                  **msa.block_score_options(1), **kw)
    assert plan.token_major and plan.small_block_q == 8 and plan.max_large == 0
    cs = plan.small(loop=loop)
    return cs.scores[cs.col]


@pytest.mark.parametrize("loop", [True, False], ids=["loop", "grid"])
def test_class_scores_stacked_matches_per_layer(loop):
    """The small (decode) class directly (as the megakernel prologue / msa_dcp use it), gridded and gridless."""
    q, caches, *meta = _case(11, [128 * 300 + 5, 50, 0, 128 * 512], 4, 512, [3, 1, 4, 8])
    stack = jnp.stack(caches)
    want = np.asarray(_small(q, caches[LAYER], *meta, None, loop=loop))
    real = np.asarray(meta[0])  # compare the rows of live tokens over their pages
    cu = np.asarray(meta[2])
    rows = [(slice(cu[r], cu[r + 1]), -(-int(real[r]) // S)) for r in range(4) if cu[r + 1] > cu[r]]

    def same(got, w=want):
        got = np.asarray(got)
        return all(np.array_equal(got[t, :p], w[t, :p]) for t, p in rows)

    assert sum(want[t, :p].size for t, p in rows) > 0
    assert same(_small(q, stack, *meta, None, loop=loop, static=LAYER))
    assert same(_small(q, stack, *meta, jnp.int32(LAYER), loop=loop))
    assert not same(_small(q, stack, *meta, jnp.int32(0), loop=loop))
