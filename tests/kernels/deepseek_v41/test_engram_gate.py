# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Pallas Engram gate is as close to an exact reference as the XLA path."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.engram_gate import engram_gate

H, D = 4, 5120
EPS, CLAMP = 1e-20, 1e-6


def _inputs(tokens: int, heads: int = H, dim: int = D, seed: int = 0):
    """Residual rows of uneven scale with a few large channels, matmul-like
    keys and values, an image span of masked tokens and an all-zero row."""
    rng = np.random.default_rng(seed)
    hidden = rng.standard_normal((tokens, heads, dim))
    hidden *= np.exp(rng.normal(0.0, 1.0, (tokens, 1, 1)))
    hidden[:, :, rng.choice(dim, 4, replace=False)] *= 30.0
    kv = rng.standard_normal((tokens, (heads + 1) * dim))
    kv *= np.exp(rng.normal(-1.0, 0.7, (tokens, 1)))
    kv[:, heads * dim :] *= 2.0
    q = 1.0 + 0.3 * rng.standard_normal((heads, dim))
    k = 1.0 + 0.3 * rng.standard_normal((heads, dim))
    mask = rng.random(tokens) > 0.15
    if tokens >= 8:
        mask[tokens // 3 : tokens // 3 + tokens // 8] = False
        hidden[-1] = 0.0
    bf16 = jnp.bfloat16
    return (
        jnp.asarray(hidden.reshape(tokens, heads * dim), bf16),
        jnp.asarray(kv, bf16),
        jnp.asarray(q, bf16),
        jnp.asarray(k, bf16),
        jnp.asarray(mask),
    )


def _xla(hidden, kv, q_weight, k_weight, mask):
    """``Engram.forward``'s gate (common/engram.py) as XLA computes it."""
    heads, dim = q_weight.shape
    tokens = hidden.shape[0]
    keys = kv[:, : heads * dim].reshape(tokens, heads, dim).astype(jnp.float32)
    values = kv[:, heads * dim :].astype(jnp.float32)
    h = hidden.reshape(tokens, heads, dim).astype(jnp.float32)
    dot = (h * q_weight * k_weight * keys).sum(-1)
    dot *= jax.lax.rsqrt(jnp.square(h).mean(-1) + EPS)
    dot *= jax.lax.rsqrt(jnp.square(keys).mean(-1) + EPS) * dim**-0.5
    magnitude = jnp.sqrt(jnp.maximum(jnp.abs(dot), CLAMP))
    gate = jax.nn.sigmoid(jnp.where(dot < 0, -magnitude, magnitude))
    if mask is not None:
        gate = gate * mask[:, None]
    out = h + gate[:, :, None] * values[:, None, :]
    return out.astype(hidden.dtype).reshape(tokens, heads * dim)


def _exact(hidden, kv, q_weight, k_weight, mask):
    """The same math in float64 on the BF16 inputs."""
    heads, dim = q_weight.shape
    tokens = hidden.shape[0]
    f64 = lambda a: np.asarray(a, np.float64)  # noqa: E731
    h = f64(hidden).reshape(tokens, heads, dim)
    keys = f64(kv)[:, : heads * dim].reshape(tokens, heads, dim)
    values = f64(kv)[:, heads * dim :]
    dot = (h * f64(q_weight) * f64(k_weight) * keys).sum(-1)
    dot /= np.sqrt((h * h).mean(-1) + EPS)
    dot /= np.sqrt((keys * keys).mean(-1) + EPS) * dim**0.5
    magnitude = np.sqrt(np.maximum(np.abs(dot), CLAMP))
    gate = 1 / (1 + np.exp(-np.where(dot < 0, -magnitude, magnitude)))
    if mask is not None:
        gate = gate * f64(mask)[:, None]
    out = h + gate[:, :, None] * values[:, None, :]
    return out.reshape(tokens, heads * dim)


def _check(tokens, heads, dim, masked, interpret):
    hidden, kv, q, k, mask = _inputs(tokens, heads, dim)
    mask = mask if masked else None
    got = engram_gate(hidden, kv, q, k, mask, eps=EPS, clamp=CLAMP, interpret=interpret)
    assert got.shape == hidden.shape and got.dtype == hidden.dtype
    exact = _exact(hidden, kv, q, k, mask)
    xla = np.asarray(jax.jit(_xla)(hidden, kv, q, k, mask), np.float64)
    got = np.asarray(got, np.float64)
    assert np.isfinite(got).all()
    got_err, xla_err = np.abs(got - exact), np.abs(xla - exact)
    assert got_err.mean() <= xla_err.mean() * 1.05 + 1e-7
    assert got_err.max() <= xla_err.max() * 1.05 + 1e-6
    if masked:
        # A masked token's gate is 0: its streams pass through unchanged.
        np.testing.assert_array_equal(
            got[~np.asarray(mask)], np.asarray(hidden, np.float64)[~np.asarray(mask)]
        )


@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("tokens", [1, 5, 16, 40, 48])
def test_engram_gate_interpret(tokens, masked):
    """Short and ragged token counts (one tile, a ragged last tile) in the
    CPU interpreter, at a narrow width."""
    if jax.default_backend() == "tpu":
        pytest.skip("the interpreter runs on CPU; TPU runs the served shapes")
    _check(tokens, 2, 256, masked, interpret=True)


@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("tokens", [1, 16, 32, 40, 144, 1024, 2048])
def test_engram_gate_tpu(tokens, masked):
    if jax.default_backend() != "tpu":
        pytest.skip("TPU Engram gate kernel")
    _check(tokens, H, D, masked, interpret=False)


def test_engram_gate_empty_tokens():
    hidden = jnp.zeros((0, 2 * 256), jnp.bfloat16)
    kv = jnp.zeros((0, 3 * 256), jnp.bfloat16)
    weight = jnp.ones((2, 256), jnp.bfloat16)
    out = engram_gate(hidden, kv, weight, weight, eps=EPS, clamp=CLAMP)
    assert out.shape == hidden.shape and out.dtype == hidden.dtype
