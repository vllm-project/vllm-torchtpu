# SPDX-License-Identifier: Apache-2.0
"""Check fused selection across slot and tile boundaries, including IEEE ties."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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


@pytest.mark.parametrize("rows", [16, 64])
@pytest.mark.parametrize("slot", [0, 3])
def test_sampled_slot_at_zero_temperature_is_the_greedy_slot(slot, rows):
    if jax.default_backend() != "tpu":
        pytest.skip("Compiled MXU kernel requires TPU")
    keys = jax.random.split(jax.random.PRNGKey(rows + slot), 3)
    x = jax.random.normal(keys[0], (rows, 256)).astype(jnp.bfloat16)
    weight = (jax.random.normal(keys[1], (129280, 256)) * 0.05).astype(jnp.bfloat16)
    base = jax.random.normal(keys[2], (5 * rows, 129280)).astype(jnp.bfloat16)
    # Ties: the lowest column wins in both kernels.
    base = base.at[slot * rows + 1].set(0).at[slot * rows + 1, 16384:].set(-1)
    want = jax.jit(functools.partial(sample_slot, slot=slot))(x, weight, base)
    got = jax.jit(
        lambda x, w, b, t, s: sample_slot(x, w, b, slot=slot, temperature=t, seed=s)
    )(x, weight, base, jnp.zeros((rows, 1), jnp.float32), jnp.int32(12345))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_sampled_slot_follows_the_softmax_at_each_rows_temperature():
    """Five finite scores per row on both sides of the 16384-column tile
    edge and at the last token: each row's draws match softmax(score / T) at
    its own temperature, a row at T = 0 always takes its argmax, and draws
    change with the seed."""
    if jax.default_backend() != "tpu":
        pytest.skip("Compiled MXU kernel requires TPU")
    rows, slot, draws = 16, 2, 300
    columns = np.array([7, 16383, 16384, 70000, 129279])
    scores = np.array([1.0, 0.5, 0.0, -0.5, 0.25], np.float32)
    temperature = np.repeat(np.array([0.5, 1.0, 2.0, 0.0]), 4).astype(np.float32)
    values = jnp.full((rows, 129280), -jnp.inf, jnp.bfloat16)
    values = values.at[:, jnp.asarray(columns)].set(jnp.asarray(scores, jnp.bfloat16))
    base = jnp.zeros((5 * rows, 129280), jnp.bfloat16)
    base = base.at[slot * rows : (slot + 1) * rows].set(values)
    x = jnp.zeros((rows, 256), jnp.bfloat16)
    weight = jnp.zeros((129280, 256), jnp.bfloat16)
    fn = jax.jit(
        lambda s: sample_slot(
            x,
            weight,
            base,
            slot=slot,
            temperature=jnp.asarray(temperature)[:, None],
            seed=s,
        )
    )
    tokens = np.stack([np.asarray(fn(jnp.int32(seed))) for seed in range(draws)])
    assert set(np.unique(tokens)) <= set(columns.tolist())
    np.testing.assert_array_equal(tokens[:, 12:], columns[0])
    for group, t in enumerate((0.5, 1.0, 2.0)):
        got = tokens[:, 4 * group : 4 * group + 4].reshape(-1)
        observed = np.array([(got == c).sum() for c in columns])
        probs = np.exp(scores / t - (scores / t).max())
        expected = probs / probs.sum() * got.size
        chi2 = float(((observed - expected) ** 2 / expected).sum())
        # 4 degrees of freedom: chi2 < 23 fails a correct sampler ~1e-4 of runs.
        assert chi2 < 23, (t, chi2, observed, expected)
