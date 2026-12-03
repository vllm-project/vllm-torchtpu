# SPDX-License-Identifier: Apache-2.0
"""Pooled QSA attending another layer's selection (VLLM_TPU_QSA_DRAFT_SHARED_SELECTION).

Given the selection a step made itself, the shared step must reproduce that
step exactly: same pool writes, output and selected tokens, for all tokens
and for the draft's rows. It skips only the indexer scoring.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_qwen4_exp_mtp_draft_rows as draft_rows

from vllm_torchtpu.kernels.qwen4_exp import pooled_qsa
from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import selected_tokens

CONTEXT, OPTIONS, STARTS, _inputs = (
    draft_rows.CONTEXT,
    draft_rows.OPTIONS,
    draft_rows.STARTS,
    draft_rows._inputs,
)
rowwise_attention = draft_rows.rowwise_attention

# 64 blocks per row: fewer than the ~415 completed groups of CONTEXT, so the
# rows take the selection rather than every visible block.
SHARED_OPTIONS = dict(OPTIONS, token_topk=256)


def _bytes(x):
    return np.asarray(x).view(np.uint8)


@pytest.mark.parametrize("fp8", [False, True])
def test_shared_step_reproduces_the_step_from_its_own_selection(rowwise_attention, fp8):
    head, pool, tail = _inputs(fp8, STARTS, CONTEXT)
    full = jax.jit(lambda *a: pooled_qsa.pooled_qsa_step(*a, **SHARED_OPTIONS))
    shared = jax.jit(lambda *a: pooled_qsa.pooled_qsa_shared_step(*a, **SHARED_OPTIONS))
    want_pool, want_out, want_selected = full(*head, pool, *tail)
    got_pool, got_out, got_selected = shared(*head, pool, *tail, want_selected)
    np.testing.assert_array_equal(_bytes(got_pool), _bytes(want_pool))
    np.testing.assert_array_equal(np.asarray(got_out), np.asarray(want_out))
    np.testing.assert_array_equal(np.asarray(got_selected), np.asarray(want_selected))


@pytest.mark.parametrize("fp8", [False, True])
def test_main_kv_only_step_skips_only_the_indexer_writes(rowwise_attention, fp8):
    """VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY: the same output and selected tokens as the
    shared step; of the bytes the shared step writes, it writes the main K/V ones
    (same values) and leaves the rings, tags and compressed keys as they were."""
    head, pool, tail = _inputs(fp8, STARTS, CONTEXT)
    full = jax.jit(lambda *a: pooled_qsa.pooled_qsa_step(*a, **SHARED_OPTIONS))
    _, _, selected = full(*head, pool, *tail)
    shared = jax.jit(lambda *a: pooled_qsa.pooled_qsa_shared_step(*a, **SHARED_OPTIONS))
    main_kv = jax.jit(
        lambda *a: pooled_qsa.pooled_qsa_shared_main_kv_step(*a, **SHARED_OPTIONS)
    )
    want_pool, want_out, want_selected = shared(*head, pool, *tail, selected)
    got_pool, got_out, got_selected = main_kv(*head, pool, *tail, selected)
    np.testing.assert_array_equal(np.asarray(got_out), np.asarray(want_out))
    np.testing.assert_array_equal(np.asarray(got_selected), np.asarray(want_selected))
    before, want, got = _bytes(pool), _bytes(want_pool), _bytes(got_pool)
    wrote_full, wrote_main = want != before, got != before
    assert wrote_main.any() and not (wrote_main & ~wrote_full).any()
    np.testing.assert_array_equal(got[wrote_main], want[wrote_main])
    assert (wrote_full & ~wrote_main).any()  # ring / tags / compressed keys
    # The rest of the shared step's writes, applied on top, give its pool.
    again, _, _ = shared(*head, got_pool, *tail, selected)
    np.testing.assert_array_equal(_bytes(again), want)


@pytest.mark.parametrize("rows", [[2, 6, -1], [1, 6, 6]])
def test_shared_rows_step_reproduces_the_rows_step(rowwise_attention, rows):
    head, pool, tail = _inputs(False, STARTS, CONTEXT)
    rows = jnp.asarray(rows, jnp.int32)
    plain = jax.jit(lambda *a: pooled_qsa.pooled_qsa_rows_step(*a, **SHARED_OPTIONS))
    shared = jax.jit(
        lambda *a: pooled_qsa.pooled_qsa_shared_rows_step(*a, **SHARED_OPTIONS)
    )
    want_pool, want_out, want_selected = plain(*head, pool, *tail, rows)
    got_pool, got_out, got_selected = shared(*head, pool, *tail, rows, want_selected)
    np.testing.assert_array_equal(_bytes(got_pool), _bytes(want_pool))
    np.testing.assert_array_equal(np.asarray(got_out), np.asarray(want_out))
    np.testing.assert_array_equal(np.asarray(got_selected), np.asarray(want_selected))


def test_shared_blocks_take_the_selection_or_every_visible_block():
    ratio, topk = 4, 16
    budget = topk // ratio
    lengths = jnp.asarray([10, 64, 64], jnp.int32)  # 2 groups fit; 16 do not
    blocks = jnp.asarray([[0, 1, -1, -1], [9, 3, 12, 5], [7, -1, 2, 0]], jnp.int32)
    shared = selected_tokens(blocks, lengths, topk, ratio)
    got = np.asarray(pooled_qsa.shared_blocks(shared, lengths, ratio, topk))
    np.testing.assert_array_equal(
        got[0], np.asarray(pooled_qsa.visible_blocks(lengths, ratio, budget))[0]
    )
    np.testing.assert_array_equal(got[1], [9, 3, 12, 5])
    np.testing.assert_array_equal(got[2], [7, 0, 2, 0])  # an uncovered slot: group 0


def _loop_inputs(fp8, context, live):
    """An MTP draft loop step: one token per request slot, the `live` requests first
    (query starts `min(arange, live)`), as the proposer builds it."""
    rng = np.random.default_rng(3)

    def rand(shape):
        return jnp.asarray(rng.normal(0, 0.3, shape), jnp.bfloat16)

    n = len(context)
    packing = 4 if fp8 else 2
    carrier = jnp.float8_e4m3fn if fp8 else jnp.bfloat16
    pool = jnp.zeros((2 * n + 2, 1664, 4 // packing, packing, 256), carrier)
    starts = jnp.asarray(np.minimum(np.arange(n + 1), live), jnp.int32)
    positions = jnp.asarray(np.where(np.arange(n) < live, context, 0), jnp.int32)
    angle = jnp.arange(4096)[:, None] * jnp.arange(32)[None, :] / 8192
    trig = jnp.pad(
        jnp.concatenate([jnp.cos(angle), jnp.sin(angle)], 1), ((0, 0), (0, 64))
    ).astype(jnp.bfloat16)
    pages = jnp.asarray(rng.permutation(2 * n).reshape(n, 2), jnp.int32)
    head = (
        rand((n, 24 * 256 * 2)),
        rand((n, 2 * 256)),
        rand((n, 2 * 256)),
        rand((n, 5 * 128)),
        rand((256,)),
        rand((256,)),
        rand((128,)),
        rand((128,)),
        positions,
        trig,
    )
    ring_ids = jnp.pad(jnp.arange(n, dtype=jnp.int32)[:, None], ((0, 0), (0, 31)))
    tail = (starts, jnp.asarray(context, jnp.int32), ring_ids.reshape(-1), pages, pages)
    return head, pool, tail


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("live", [1, 5, 8])
def test_loop_step_uniform_rows_match_the_token_metadata(rowwise_attention, fp8, live):
    """The loop step's uniform token metadata (one token per request, live requests
    first): the same pool bytes and the same live rows' output and selected tokens as
    the main-K/V-only step's general token metadata; padding rows attend nothing."""
    context = [1700, 3, 900, 2500, 40, 1663, 1664, 7][:8]
    context = [c if i < live else 0 for i, c in enumerate(context)]
    head, pool, tail = _loop_inputs(fp8, context, live)
    full = jax.jit(lambda *a: pooled_qsa.pooled_qsa_step(*a, **SHARED_OPTIONS))
    _, _, selected = full(*head, pool, *tail)
    general = jax.jit(
        lambda *a: pooled_qsa.pooled_qsa_shared_main_kv_step(*a, **SHARED_OPTIONS)
    )
    uniform = jax.jit(
        lambda *a: pooled_qsa.pooled_qsa_shared_loop_step(*a, **SHARED_OPTIONS)
    )
    want_pool, want_out, want_sel = general(*head, pool, *tail, selected)
    got_pool, got_out, got_sel = uniform(*head, pool, *tail, selected)
    np.testing.assert_array_equal(_bytes(got_pool), _bytes(want_pool))
    assert (_bytes(got_pool) != _bytes(pool)).any()
    for got, want in ((got_out, want_out), (got_sel, want_sel)):
        np.testing.assert_array_equal(np.asarray(got)[:live], np.asarray(want)[:live])
    assert not np.asarray(got_out, np.float32)[live:].any()
