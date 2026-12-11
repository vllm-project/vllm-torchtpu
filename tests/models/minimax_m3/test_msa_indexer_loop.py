# SPDX-License-Identifier: Apache-2.0
"""mkb.indexer_loop: the gridless decode indexer (served `_kernel_v3_table_runs` body in a fori_loop over the work
items, q rows from VMEM) gives the served gridded call's bits (Pallas interpret mode, c16 decode options
noclamp+defer+lanes, 8-row transposed tiles, 128-page groups, table runs)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_indexer

S, D = 128, 128  # tokens per page, head dim
PAGES_PER_SEQ = 512  # table runs need a multiple of 128
# Requests: 3 groups (301 pages), 1 page, empty (0 tokens, scored as 1 live page), 4 groups (512 pages, the
# table's end), 2 groups + 1 page (257 pages), 33 pages; one slot without rows.
CTX = [128 * 300 + 5, 50, 0, 128 * 512, 128 * 256 + 1, 128 * 33]
ROWS = {8: [1, 2, 1, 3, 1, 0], 16: [3, 1, 4, 5, 2, 1]}


def _case(seed, rows, ctx=CTX, with_keys=False):
    rng = np.random.default_rng(seed)
    num = len(ctx)
    pool = num * PAGES_PER_SEQ + 8
    bt = rng.permutation(pool)[: num * PAGES_PER_SEQ].astype(np.int32)
    seq_lens = np.asarray(ctx, np.int32)
    cu = np.zeros(num + 1, np.int32)
    cu[1:] = np.cumsum(rows)
    key = jax.random.PRNGKey(seed)
    nib = jax.random.randint(key, (pool, S, D), 0, 16, jnp.int32).astype(jnp.uint8)
    scl = jax.random.uniform(jax.random.fold_in(key, 1), (pool, D), jnp.float32, 0.01, 0.03)
    q = jax.random.normal(jax.random.fold_in(key, 2), (sum(rows), 1, D), jnp.float32)
    if with_keys:  # float64 reference keys [pool, S, D]: signed nibbles x per-token slot scales
        keys = np.where(np.asarray(nib) >= 8, np.asarray(nib, np.float64) - 16, np.asarray(nib, np.float64))
        return keys * np.asarray(scl, np.float64)[:, :, None]
    return [
        q.astype(jnp.bfloat16),
        msa_fp4.pack_rows(nib, scl),
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(num, jnp.int32),
    ]


@functools.partial(jax.jit, static_argnames="loop")
def _small(q, cache, seq_lens, bt, cu, num, *, loop):
    plan = msa_indexer.class_plan(
        q, cache, seq_lens, bt, cu, num, interpret=True, fp8_q=False, **msa.block_score_options(1)
    )
    assert plan.token_major and plan.small_block_q == 8 and plan.max_large == 0
    cs = plan.small(loop=loop)
    return cs.scores, cs.scores[cs.col], cs.num_tiles, cs.tile_seq


@pytest.fixture
def served_env(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "noclamp+defer+lanes")
    jax.clear_caches()


def _written(scores, num_tiles, tile_seq, seq_lens):
    """The blocks the kernel writes: each live tile's 8 rows x its request's 128-page groups."""
    out = []
    for t in range(int(num_tiles)):
        groups = max(-(-(-(-int(seq_lens[tile_seq[t]]) // S)) // 128), 1)
        out.append(scores[t * 8 : (t + 1) * 8, : groups * 128])
    return out


def _token_rows(rows, args):
    seq_lens, cu = np.asarray(args[2]), np.asarray(args[4])
    return [
        rows[cu[r] : cu[r + 1], : -(-int(seq_lens[r]) // S)] for r in range(len(seq_lens)) if cu[r + 1] > cu[r]
    ]


@pytest.mark.parametrize("T", [8, 16])
def test_loop_matches_served_bitwise(served_env, T):
    args = _case(11 + T, ROWS[T])
    want = [np.asarray(x) for x in _small(*args, loop=False)]
    got = [np.asarray(x) for x in _small(*args, loop=True)]
    seq_lens = np.asarray(args[2])
    assert got[2] == want[2] and (got[3] == want[3]).all()
    num_groups = sum(len(b) for b in _written(want[0], want[2], want[3], seq_lens))
    assert num_groups >= int(want[2])  # 8 rows per tile
    for g, w in zip(_written(got[0], got[2], got[3], seq_lens), _written(want[0], want[2], want[3], seq_lens)):
        np.testing.assert_array_equal(g, w)
    tok_w = _token_rows(want[1], args)
    assert sum(x.size for x in tok_w) > 0
    for g, w in zip(_token_rows(got[1], args), tok_w):
        assert np.isfinite(w).all()
        np.testing.assert_array_equal(g, w)


def test_loop_negative_control(served_env):
    """One changed index-cache byte changes the loop's scores: the top mantissa bit of the f32 slot scale (folded
    row 16, byte 2 of the token's word) of the max-scoring token of request 0's first page."""
    args = _case(19, ROWS[8])
    base = _token_rows(np.asarray(_small(*args, loop=True)[1]), args)
    page = int(np.asarray(args[3])[0])
    q0 = np.asarray(args[0], np.float64)[0, 0]
    tok = int(np.argmax(_case(19, ROWS[8], with_keys=True)[page] @ q0))
    cache = np.asarray(args[1]).copy()
    cache[page, 16, 2, tok] ^= 0x40
    args[1] = jnp.asarray(cache)
    got = _token_rows(np.asarray(_small(*args, loop=True)[1]), args)
    assert not np.array_equal(got[0][:, 0], base[0][:, 0])
    for g, b in zip(got[1:], base[1:]):
        np.testing.assert_array_equal(g, b)
