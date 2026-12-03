# SPDX-License-Identifier: Apache-2.0
"""Small stable sorts as compares equal the XLA stable sort."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from vllm_torchtpu.kernels import rank_sort  # noqa: E402


@pytest.mark.parametrize("n", [1, 6, 16, 64])
@pytest.mark.parametrize("distinct", [3, 1000])
def test_rank_order_matches_the_stable_argsort(n, distinct):
    """Ties (few distinct keys) keep their input order, as a stable sort does;
    integer extremes sort like any other key."""
    rng = np.random.default_rng(n * distinct)
    keys = rng.integers(0, distinct, n).astype(np.int32)
    keys[rng.random(n) < 0.2] = np.iinfo(np.int32).max
    keys[rng.random(n) < 0.1] = np.iinfo(np.int32).min
    values = rng.integers(-(2**31), 2**31, (n, 3)).astype(np.int32)
    hit = rank_sort.rank_hits(rank_sort.stable_rank(jnp.asarray(keys)))
    order = np.argsort(keys, kind="stable")
    for x in (keys, values):
        got = rank_sort.take_ranked(hit, jnp.asarray(x))
        np.testing.assert_array_equal(np.asarray(got), x[order])


def test_take_ranked_refuses_floats():
    """A float select-sum would turn -0.0 into +0.0; only integers are read."""
    hit = rank_sort.rank_hits(rank_sort.stable_rank(jnp.zeros(4, jnp.int32)))
    with pytest.raises(TypeError):
        rank_sort.take_ranked(hit, jnp.zeros(4, jnp.float32))
