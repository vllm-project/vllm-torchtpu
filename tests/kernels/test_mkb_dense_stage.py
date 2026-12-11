# SPDX-License-Identifier: Apache-2.0
"""MKB dense segment bodies vs the served math (CPU interpreter; the TPU bits are checked by the dense probe)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.mkb import dense_stage as D

LIM, ALPHA, BETA, EPS = 7.0, 1.702, 1.0, 1e-6


def _bits(a):
    return np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16))


def _weights(key, h, i):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    w1 = (jax.random.normal(k1, (h, 2 * i), jnp.float32) * 8).astype(jnp.float8_e4m3fn)
    w2 = (jax.random.normal(k2, (i, h), jnp.float32) * 8).astype(jnp.float8_e4m3fn)
    s1 = jnp.exp2(jax.random.randint(k3, (2 * i,), -9, -5).astype(jnp.float32)).astype(jnp.bfloat16)
    s2 = jnp.exp2(jax.random.randint(k4, (h,), -9, -5).astype(jnp.float32)).astype(jnp.bfloat16)
    return w1, s1, w2, s2


@pytest.mark.parametrize("rows", [16, 32])
def test_add_norm_same_bits(rows):
    h = 512
    k = jax.random.split(jax.random.key(rows), 3)
    xa = jax.random.normal(k[0], (rows, h), jnp.float32).astype(jnp.bfloat16)
    res = (jax.random.normal(k[1], (rows, h), jnp.float32) * 4).astype(jnp.bfloat16)
    w = 1.0 + jax.random.normal(k[2], (h,), jnp.float32) * 0.1
    got, gres = D.add_norm(xa, res, w, eps=EPS, interpret=True)
    ref, rres = D.ref_add_norm(xa, res, w, EPS)
    np.testing.assert_array_equal(_bits(gres), _bits(rres))
    np.testing.assert_array_equal(_bits(got), _bits(ref))


@pytest.mark.parametrize("rows", [16, 32])
def test_mlp_same_bits(rows):
    h, i = 512, 256
    w1, s1, w2, s2 = _weights(jax.random.key(7), h, i)
    x = (jax.random.normal(jax.random.key(rows), (rows, h), jnp.float32) * 2).astype(jnp.bfloat16)
    got = D.mlp(x, w1, s1, w2, s2, limit=LIM, alpha=ALPHA, beta=BETA, tn1=128, tn2=256, interpret=True)
    ref = D.ref_mlp(x, w1, s1, w2, s2, LIM, ALPHA, BETA)
    np.testing.assert_array_equal(_bits(got), _bits(ref))


def test_mlp_tile_width_same_bits():
    """Column tiling of the full-K dot does not change any output bit."""
    h, i = 512, 256
    w1, s1, w2, s2 = _weights(jax.random.key(3), h, i)
    x = jax.random.normal(jax.random.key(4), (16, h), jnp.float32).astype(jnp.bfloat16)
    a = D.mlp(x, w1, s1, w2, s2, limit=LIM, alpha=ALPHA, beta=BETA, tn1=128, tn2=128, interpret=True)
    b = D.mlp(x, w1, s1, w2, s2, limit=LIM, alpha=ALPHA, beta=BETA, tn1=512, tn2=512, interpret=True)
    np.testing.assert_array_equal(_bits(a), _bits(b))


def test_mlp_negctl_wrong_scale():
    """Negative control: a body that drops the low term differs from the served math."""
    h, i = 512, 256
    w1, s1, w2, s2 = _weights(jax.random.key(5), h, i)
    x = (jax.random.normal(jax.random.key(6), (16, h), jnp.float32) * 2).astype(jnp.bfloat16)
    ref = D.ref_mlp(x, w1, s1, w2, s2, LIM, ALPHA, BETA)
    real = D._SPLIT_LO
    try:
        D._SPLIT_LO = 1e30  # lo term ~0
        got = D.mlp(x, w1, s1, w2, s2, limit=LIM, alpha=ALPHA, beta=BETA, tn1=128, tn2=256, interpret=True)
    finally:
        D._SPLIT_LO = real
    assert not np.array_equal(_bits(got), _bits(ref))
