# SPDX-License-Identifier: Apache-2.0
"""The streamed row statistics against the log-softmax they replace."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.softmax_stats import softmax_stats


@pytest.mark.parametrize(
    "rows, broken",
    [(24, None), (48, None), (24, -np.inf), (24, np.nan)],  # padded to 32; one block
)
def test_log_probability_matches_the_normalized_row(monkeypatch, rows, broken):
    """Also next to a row with masked (-inf) or broken (NaN) logits."""
    monkeypatch.setattr(
        pl, "pallas_call", functools.partial(pl.pallas_call, interpret=True)
    )
    rng = np.random.default_rng(rows)
    logits = jnp.asarray(rng.normal(size=(rows, 25856)) * 5, jnp.bfloat16)
    if broken is not None:
        logits = logits.at[0].set(broken)
    # Every fourth row is greedy: temperature 0 plus the sampler's 1e-9.
    warm = np.arange(rows) % 4 > 0
    checked = np.arange(rows) >= (broken is not None)
    temperatures = jnp.asarray(
        np.where(warm, rng.uniform(0.3, 1.5, rows), 1e-9), jnp.float32
    )
    tokens = np.where(
        np.arange(rows) % 2, np.argmax(logits, axis=1), rng.integers(0, 25856, rows)
    )
    top, total, z = jax.jit(softmax_stats)(logits, temperatures, jnp.asarray(tokens))
    raw = np.asarray(logits, np.float32)
    np.testing.assert_array_equal(top[checked], raw.max(axis=1)[checked])
    np.testing.assert_array_equal(z[checked], raw[np.arange(rows), tokens][checked])
    scaled = jnp.asarray(raw) / temperatures[:, None]
    want = scaled[np.arange(rows), tokens] - jax.nn.logsumexp(scaled, axis=1)
    got = z / temperatures - (top / temperatures + jnp.log(total))
    np.testing.assert_allclose(got[warm], want[warm], rtol=0, atol=2e-5)
    cold = ~warm & checked
    np.testing.assert_allclose(got[cold], want[cold], rtol=1e-6)
