# SPDX-License-Identifier: Apache-2.0
"""draft_stage pieces vs the post_c16 XLA copies (CPU interpreter: composition only, bits are a TPU check)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS
from vllm_torchtpu.kernels.experimental.mkb.tools import post_c16 as P

BF16 = jnp.bfloat16


def _r(shape, seed, scale=1.0, dtype=BF16):
    return (jax.random.normal(jax.random.PRNGKey(seed), shape, jnp.float32) * scale).astype(dtype)


@pytest.mark.parametrize("trans", [False, True])
def test_dot_wk(trans):
    x = _r((8, 256), 0)
    w = _r((200, 256) if trans else (256, 384), 1, 0.05)
    got = DS.dot_wk(x, w, tn=128, trans=trans, interpret=True)
    ref = jnp.dot(x, w.T if trans else w, preferred_element_type=jnp.float32).astype(BF16)
    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref, np.float32), rtol=2e-2, atol=2e-2)


def test_norms():
    x, res = _r((8, 512), 2), _r((8, 512), 3)
    w = 1.0 + _r((512,), 4, 0.05, jnp.float32)
    np.testing.assert_array_equal(np.asarray(DS.gnorm(x, w, eps=P.EPS, interpret=True), np.float32),
                                  np.asarray(P.gemma_norm(x, w), np.float32))
    a, b = DS.add_norm(x, res, w, eps=P.EPS, interpret=True)
    ra, rb = P.add_norm(x, res, w)
    np.testing.assert_array_equal(np.asarray(a, np.float32), np.asarray(ra, np.float32))
    np.testing.assert_array_equal(np.asarray(b, np.float32), np.asarray(rb, np.float32))
    q = _r((8, 4, 128), 5)
    wq = 1.0 + _r((128,), 6, 0.05, jnp.float32)
    np.testing.assert_array_equal(np.asarray(DS.gnorm(q, wq, eps=P.EPS, interpret=True), np.float32),
                                  np.asarray(P.gemma_norm(q, wq), np.float32))


def test_rope():
    x = _r((8, 4, 128), 7)
    cs = _r((8, 64), 8)
    np.testing.assert_array_equal(np.asarray(DS.rope(x, cs, interpret=True), np.float32),
                                  np.asarray(P.rope(x, cs), np.float32))


def test_act():
    y = _r((8, 256), 9, 3.0)
    np.testing.assert_array_equal(np.asarray(DS.act(y, P.SWIGLU, interpret=True), np.float32),
                                  np.asarray(P.act(y), np.float32))
