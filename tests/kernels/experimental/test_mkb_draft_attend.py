# SPDX-License-Identifier: Apache-2.0
"""MKB drafter stage 2 (kernels/experimental/mkb/draft_attend_stage.py): the gridless draft attention vs the served
`cp_draft_attention.attend_pages` (grid over requests). Pallas TPU interpret mode on CPU; bitwise (out and lse),
at the served draft config: DCP 2, head_ranks 2, fp8 draft KV, 7-row blocks per request in the padded draft bucket,
sliding window 4096, TPU_DRAFT_ATTEND_OPT=pagemask+pf3 (3 page buffers)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.layers.adapter.test_cp_draft_attend_opt import _case, _nan_uncached_values
from vllm_torchtpu.kernels.experimental.mkb import draft_attend_stage as das
from vllm_torchtpu.layers.adapter import cp_draft_attention as cpd

DCP, HEADS, D, Q_BLOCK, WINDOW = 2, 16, 128, 7, 4096
SERVED_OPT = "pagemask+pf3"

# Cached lengths per request: none, inside a page, page-crossing, DCP-block edges, past the window (> 4096).
CASES = {
    1: [130],
    2: [0, 4500],
    3: [255, 4096 + 300, 1],
    4: [5000, 0, 129, 1024],
}


def _bucket(rows):
    return max(8, 1 << (rows - 1).bit_length())


def _inputs(ctx, rank, seed=0):
    _, bits, seq_lens, tables, cu_q, head_ranks = _case(DCP, WINDOW, ctx, seed=seed)
    num_tokens = _bucket(len(ctx) * Q_BLOCK)
    rng = np.random.default_rng(seed + 100)
    q = jnp.asarray(rng.standard_normal((num_tokens, HEADS, D)) * 0.5, jnp.bfloat16)
    cache = _nan_uncached_values(bits, ctx, tables, DCP, head_ranks, rank)
    q_lens, cache_lens, blocks, pages = cpd._window_pages(
        seq_lens, tables, cu_q, max_query_len=Q_BLOCK, sliding_window=WINDOW, page_size=cache.shape[1], dcp=DCP,
        head_ranks=head_ranks, rank=jnp.int32(rank))
    args = (q, cache, pages, blocks, cache_lens, q_lens, cu_q[:-1])
    kw = dict(max_query_len=Q_BLOCK, dcp=DCP, head_ranks=head_ranks, sliding_window=WINDOW, sm_scale=D ** -0.5,
              k_scale=0.75, v_scale=1.25)
    return args, kw


def _u32(x):
    return np.asarray(x.astype(jnp.float32)).view(np.uint32)


def _served_and_stage(args, kw, native_lse, opt):
    ref = cpd.attend_pages(*args, interpret=True, native_lse=native_lse, opt=opt, **kw)
    parts = das.attend_parts(*args, native_lse=native_lse, opt=opt, **kw)
    got = das.attend_standalone(parts, args[0], args[1], interpret=True, check_sems=True)
    return ref, got


@pytest.mark.parametrize("native_lse", [True, False])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("reqs", sorted(CASES))
def test_attend_stage_bitwise(monkeypatch, reqs, rank, native_lse):
    monkeypatch.setenv("TPU_DRAFT_ATTEND_OPT", SERVED_OPT)
    opt = cpd.attend_opt()
    assert opt == frozenset({"pagemask", "pf3"})
    ctx = CASES[reqs]
    args, kw = _inputs(ctx, rank)
    (ref_out, ref_lse), (out, lse, sems) = _served_and_stage(args, kw, native_lse, opt)
    live = reqs * Q_BLOCK
    assert lse.shape == ref_lse.shape
    assert not np.isnan(np.asarray(ref_out[:live], np.float32)).any()
    # Bitwise, signed zeros included; out rows past the requests are undefined in both.
    np.testing.assert_array_equal(_u32(out[:live]), _u32(ref_out[:live]))
    np.testing.assert_array_equal(_u32(lse), _u32(ref_lse))
    # Every DMA semaphore is back at 0 when the stage returns.
    np.testing.assert_array_equal(np.asarray(sems), 0)
    # Non-vacuous: a live request attends something on this rank, an empty one gives -inf lse.
    lse_r = np.asarray(ref_lse).reshape(reqs, -1)
    for r, c in enumerate(ctx):
        if c == 0:
            assert np.all(np.isneginf(lse_r[r]))
    assert np.isfinite(lse_r).any()


@pytest.mark.parametrize("opt", ["", "pagemask", "pagemask+pf4"])
def test_attend_stage_other_opts(opt):
    """The loop form is bitwise for the other prefetch depths (nbuf 2 / 4) too, R = 4 with an empty request."""
    opt = frozenset(o for o in opt.split("+") if o)
    args, kw = _inputs(CASES[4], 1, seed=3)
    (ref_out, ref_lse), (out, lse, sems) = _served_and_stage(args, kw, True, opt)
    live = 4 * Q_BLOCK
    np.testing.assert_array_equal(_u32(out[:live]), _u32(ref_out[:live]))
    np.testing.assert_array_equal(_u32(lse), _u32(ref_lse))
    np.testing.assert_array_equal(np.asarray(sems), 0)


def test_attend_stage_negative_control(monkeypatch):
    """A perturbed cache page or cached length must change the stage's outputs (the comparison can fail)."""
    monkeypatch.setenv("TPU_DRAFT_ATTEND_OPT", SERVED_OPT)
    opt = cpd.attend_opt()
    ctx = CASES[3]
    args, kw = _inputs(ctx, 0)
    q, cache, pages, blocks, cache_lens, q_lens, q_starts = args
    parts = das.attend_parts(*args, opt=opt, **kw)
    out, lse = das.attend_standalone(parts, q, cache, interpret=True)
    live = len(ctx) * Q_BLOCK

    # One read page of request 0 with every K/V byte flipped in its low bit.
    page = int(pages[0, 0])
    bits = jax.lax.bitcast_convert_type(cache, jnp.uint8)
    bad = bits.at[page].set(bits[page] ^ jnp.uint8(1))
    bad = jax.lax.bitcast_convert_type(bad, cache.dtype)
    out2, lse2 = das.attend_standalone(parts, q, bad, interpret=True)
    assert (_u32(out2[:live]) != _u32(out[:live])).any() or (_u32(lse2) != _u32(lse)).any()

    # Request 0's cached length 255 -> 127: drops position 127 (block 0, held by rank 0; block 1 = positions
    # 128-255 is rank 1's, so 255 -> 254 would not change rank 0's output).
    args3 = (q, cache, pages, blocks, cache_lens.at[0].add(-128), q_lens, q_starts)
    parts3 = das.attend_parts(*args3, opt=opt, **kw)
    out3, lse3 = das.attend_standalone(parts3, q, cache, interpret=True)
    assert (_u32(out3[:Q_BLOCK]) != _u32(out[:Q_BLOCK])).any()
    assert (_u32(lse3)[0] != _u32(lse)[0]).any()
