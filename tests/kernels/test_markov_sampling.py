# SPDX-License-Identifier: Apache-2.0
"""Check fused selection across slot and tile boundaries, including IEEE ties."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels import markov_sampling
from vllm_torchtpu.kernels.markov_sampling import SLOT_ROWS, sample_slot, slot_rows


@pytest.mark.parametrize("rows", SLOT_ROWS)
@pytest.mark.parametrize("slot", [0, 4])
def test_slot_selection_preserves_ties_nans_and_last_vocabulary_entry(slot, rows):
    if jax.default_backend() != "tpu":
        pytest.skip("Compiled MXU kernel requires TPU")
    x = jnp.zeros((rows, 256), jnp.bfloat16)
    weight = jnp.zeros((129280, 256), jnp.bfloat16)
    base = jnp.full((5 * rows, 129280), -10, jnp.bfloat16)
    values = jnp.full((rows, 129280), -10, jnp.bfloat16)
    expected = np.arange(rows, dtype=np.int64) * (129280 // rows)
    expected[-1] = 129279
    values = values.at[jnp.arange(rows), jnp.asarray(expected)].set(10)
    values = values.at[0, :].set(-jnp.inf)
    expected[0] = 0
    values = values.at[1, 16383].set(jnp.nan).at[1, 16384].set(jnp.nan)
    expected[1] = 16383
    values = values.at[2, :].set(-1).at[2, 16383].set(-0.0).at[2, 16384].set(0.0)
    expected[2] = 16383
    base = base.at[slot * rows : (slot + 1) * rows].set(values)
    actual = jax.jit(functools.partial(sample_slot, slot=slot))(x, weight, base)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("rows", SLOT_ROWS)
def test_projection_changes_the_selected_token(rows):
    if jax.default_backend() != "tpu":
        pytest.skip("Compiled MXU kernel requires TPU")
    x = jnp.ones((rows, 256), jnp.bfloat16)
    weight = jnp.zeros((129280, 256), jnp.bfloat16).at[129279].set(1)
    base = jnp.zeros((5 * rows, 129280), jnp.bfloat16).at[:, 1].set(100)
    actual = jax.jit(functools.partial(sample_slot, slot=4))(x, weight, base)
    np.testing.assert_array_equal(actual, np.full(rows, 129279))


@pytest.mark.parametrize(
    "num_reqs,rows",
    [(1, 16), (8, 16), (16, 16), (17, 32), (48, 48), (64, 64), (65, None)],
)
def test_slot_rows_pads_requests_to_whole_bf16_tiles(num_reqs, rows):
    assert slot_rows(num_reqs) == rows


def test_unsupported_shape_is_rejected():
    with pytest.raises(AssertionError):
        sample_slot(
            jnp.zeros((1, 256)), jnp.zeros((128, 256)), jnp.zeros((5, 128)), slot=0
        )


def test_gumbel_samples_match_the_slot_by_slot_draws(monkeypatch):
    monkeypatch.setattr(
        pl, "pallas_call", functools.partial(pl.pallas_call, interpret=True)
    )
    vocab, m = 6400, 16
    monkeypatch.setattr(markov_sampling, "GUMBEL_VOCAB", vocab)
    keys = jax.random.split(jax.random.key(0), 5)
    base = (jax.random.normal(keys[0], (5 * m, vocab)) * 2).astype(jnp.bfloat16)
    bits = jax.random.bits(keys[1], (5 * m, vocab), jnp.uint32)
    embedding, weight = (
        (jax.random.normal(k, (vocab, 256)) * 0.3).astype(jnp.bfloat16)
        for k in keys[2:4]
    )
    anchors = jax.random.randint(keys[4], (m,), 0, vocab, jnp.int32)
    warm = jnp.arange(m) % 4 > 0  # the others are greedy
    temperatures = jnp.where(warm, 0.8, 0.0).astype(jnp.float32)
    scale = temperatures + 1e-9
    drafts, q, logq = jax.jit(markov_sampling.gumbel_samples)(
        base, bits, embedding, weight, anchors, temperatures, scale
    )

    u = jax.lax.bitcast_convert_type((bits >> 9) | np.uint32(0x3F800000), jnp.float32)
    noise = -jnp.log(-jnp.log(jnp.clip(u - 1.0, 1e-20, 1.0 - 1e-7)))
    token = anchors
    for slot in range(5):
        rows = slice(slot * m, (slot + 1) * m)
        bias = jnp.dot(
            embedding[token], weight.T, preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        want_q = base[rows].astype(jnp.float32) + bias.astype(jnp.float32)
        want_q = want_q.astype(jnp.bfloat16).astype(jnp.float32)
        token = jnp.argmax(want_q + noise[rows] * temperatures[:, None], axis=1)
        np.testing.assert_array_equal(q[rows].astype(jnp.float32), want_q)
        np.testing.assert_array_equal(drafts[rows], token)
        want_logq = jax.nn.log_softmax(want_q / scale[:, None])[jnp.arange(m), token]
        np.testing.assert_allclose(logq[rows][warm], want_logq[warm], atol=1e-5)
