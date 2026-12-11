# SPDX-License-Identifier: Apache-2.0
"""MKB drafter stages (kernels/experimental/mkb/draft_stage.py) vs the served drafter kernels.
Pallas TPU interpret mode on CPU; bitwise."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.mkb import draft_stage as ds
from vllm_torchtpu.layers.adapter import cp_draft_attention as cpd

PAGE = 128
D = 128
LAYERS = 5
DCP = 2
HEAD_RANKS = 2
FP8 = jnp.float8_e4m3fn


def _caches(rng, num_pages):
    packing = 4 // jnp.dtype(FP8).itemsize
    words = -(-2 * (DCP // HEAD_RANKS) // packing)
    shape = (num_pages, PAGE, words, packing, D)
    # Random bytes, so a stray or missing write shows.
    return [jnp.asarray(rng.integers(0, 120, shape, dtype=np.uint8)).view(FP8) for _ in range(LAYERS)]


def _step(rng, q_lens, ctx):
    q_lens = np.asarray(q_lens, np.int32)
    total = np.asarray(ctx, np.int32) + q_lens
    logical = -(-int(total.max()) // (PAGE * DCP)) + 1
    num_pages = len(q_lens) * logical + 1
    tables = jnp.asarray(rng.permutation(num_pages - 1)[: len(q_lens) * logical], jnp.int32)
    cu = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32)
    return jnp.asarray(total), tables, cu, num_pages


def _bits(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


# T8 = 1 x 8, T16 = 2 x 8, T24 = 3 x 8, T32 = 4 x 8 decode rows; contexts cross page and DCP-block boundaries.
CASES = {
    8: ([8], [250]),
    16: ([8, 8], [120, 380]),
    24: ([8, 8, 8], [0, 252, 511]),
    32: ([8, 8, 8, 6], [127, 4000, 300, 1000]),
}


@pytest.mark.parametrize("num_tokens", sorted(CASES))
@pytest.mark.parametrize("rank", [0, 1])
def test_kv_write_stage_bitwise(num_tokens, rank):
    rng = np.random.default_rng(num_tokens * 10 + rank)
    q_lens, ctx = CASES[num_tokens]
    seq_lens, tables, cu, num_pages = _step(rng, q_lens, ctx)
    caches = _caches(rng, num_pages)
    keys = jnp.asarray(rng.standard_normal((LAYERS, num_tokens, 1, D)), jnp.bfloat16)
    values = jnp.asarray(rng.standard_normal((LAYERS, num_tokens, 1, D)), jnp.bfloat16)
    kw = dict(dcp=DCP, head_ranks=HEAD_RANKS, rank=jnp.int32(rank), k_scale=0.7, v_scale=0.3)

    want = [cpd.write_kv(c, k, v, seq_lens, tables, cu, interpret=True, **kw)
            for c, k, v in zip(caches, keys, values)]

    rows, pages, slots, max_runs = ds.kv_write_inputs(caches[0].shape, FP8, keys, values, seq_lens, tables, cu, **kw)
    views = [ds.word_rows_view(c) for c in caches]
    parts = ds.kv_write_parts(views[0], rows[0], pages, slots, max_runs=max_runs)
    got = ds.kv_write_standalone(parts, rows, views, alias=True, interpret=True)
    for g, w, c in zip(got, want, caches):
        g = g.reshape(c.shape)
        np.testing.assert_array_equal(_bits(g), _bits(w))
    # The step wrote something on this rank (else the comparison is vacuous).
    assert any((_bits(w) != _bits(c)).any() for w, c in zip(want, caches))


def test_kv_write_stage_negative_control():
    """Shifting the slots by one moves every write: the comparison must catch it."""
    rng = np.random.default_rng(7)
    q_lens, ctx = CASES[16]
    seq_lens, tables, cu, num_pages = _step(rng, q_lens, ctx)
    caches = _caches(rng, num_pages)
    keys = jnp.asarray(rng.standard_normal((LAYERS, 16, 1, D)), jnp.bfloat16)
    values = jnp.asarray(rng.standard_normal((LAYERS, 16, 1, D)), jnp.bfloat16)
    kw = dict(dcp=DCP, head_ranks=HEAD_RANKS, rank=jnp.int32(0), k_scale=0.7, v_scale=0.3)
    want = cpd.write_kv(caches[0], keys[0], values[0], seq_lens, tables, cu, interpret=True, **kw)
    rows, pages, slots, max_runs = ds.kv_write_inputs(caches[0].shape, FP8, keys, values, seq_lens, tables, cu, **kw)
    views = [ds.word_rows_view(c) for c in caches]
    parts = ds.kv_write_parts(views[0], rows[0], pages, (slots + 1) % PAGE, max_runs=max_runs)
    got = ds.kv_write_standalone(parts, rows, views, alias=True, interpret=True)
    assert (_bits(got[0].reshape(caches[0].shape)) != _bits(want)).any()


def test_write_runs_batched_parts_matches_call():
    """parts=True hands out the body the served call runs (same partial) and its run tables."""
    rng = np.random.default_rng(3)
    q_lens, ctx = CASES[16]
    seq_lens, tables, cu, num_pages = _step(rng, q_lens, ctx)
    caches = _caches(rng, num_pages)
    keys = jnp.asarray(rng.standard_normal((LAYERS, 16, 1, D)), jnp.bfloat16)
    kw = dict(dcp=DCP, head_ranks=HEAD_RANKS, rank=jnp.int32(1), k_scale=0.7, v_scale=0.3)
    rows, pages, slots, max_runs = ds.kv_write_inputs(caches[0].shape, FP8, keys, keys, seq_lens, tables, cu, **kw)
    view = ds.word_rows_view(caches[0])
    parts = cpd.write_runs_batched(view, rows[0], pages, slots, max_runs=max_runs, parts=True)
    assert parts["kern"].func is cpd.write_runs_body
    assert len(parts["scalars"]) == 5 and parts["scalars"][0].shape == (1,)
    served = cpd.write_runs_batched(view, rows[0], pages, slots, max_runs=max_runs, interpret=True)
    staged = ds.kv_write_standalone(parts, rows[:1], [view], alias=True, interpret=True)[0]
    np.testing.assert_array_equal(_bits(staged), _bits(served))
