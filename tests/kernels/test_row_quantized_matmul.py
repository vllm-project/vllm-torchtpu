# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-channel FP8 matmul with a one-pass Pallas activation quantization:
dispatch envelope and bitwise parity with xla_quantized_matmul, and with the
unfused shared expert it now runs in at prefill sizes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.quantized_matmul import row_quantized as rq
from vllm_torchtpu.kernels.quantized_matmul import shared_expert as se
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul

HIDDEN, INTER, LIMIT = 5120, 2304, 10.0


def _abstract(tokens, k=HIDDEN, n=2 * INTER):
    return (
        jax.ShapeDtypeStruct((tokens, k), jnp.bfloat16),
        jax.ShapeDtypeStruct((k, n), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((n,), jnp.float32),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "tokens,expected",
    [
        (16, False),
        (160, False),
        (256, True),
        (300, False),
        (320, True),
        (1024, True),
        (2048, True),
    ],
)
@pytest.mark.parametrize("generation", [-1, 7])
def test_envelope(monkeypatch, tokens, expected, generation):
    monkeypatch.setattr(rq, "get_tpu_version", lambda: generation)
    assert rq.is_supported(*_abstract(tokens)) is (expected and generation == 7)
    assert not rq.is_supported(*_abstract(tokens, k=rq.MAX_WIDTH + 128))


@pytest.mark.cpu_test
def test_single_block_stays_within_compiled_size():
    assert rq.block_rows(320, 5120) == 320
    assert rq.block_rows(480, 2304) == 480
    assert rq.block_rows(448, 5120) is None
    assert rq.block_rows(512, 5120) == rq.BLOCK_ROWS


def _on_tpu7x():
    return jax.default_backend() == "tpu" and rq.get_tpu_version() == 7


def _rows(key, tokens, k, pattern):
    x = jax.random.normal(key, (tokens, k), jnp.float32)
    if pattern == "mixed":
        scale = jax.random.uniform(jax.random.fold_in(key, 1), (tokens, 1))
        x = (x * jnp.exp(scale * 8 - 4)).at[7].set(0)
    return x.astype(jnp.bfloat16)


def _weights(key, k, n):
    w = jnp.clip(jax.random.normal(key, (k, n)) * 64, -448, 448)
    s = jax.random.uniform(jax.random.fold_in(key, 1), (n,), minval=5e-4, maxval=1.5e-3)
    return w.astype(jnp.float8_e4m3fn), s


@pytest.mark.parametrize("pattern", ["random", "mixed"])
@pytest.mark.parametrize(
    "tokens,k,n",
    [(256, 5120, 4608), (1024, 2304, 5120), (288, 5120, 4608), (480, 2304, 5120)],
)
def test_matmul_is_bitwise_equal(tokens, k, n, pattern):
    if not _on_tpu7x():
        pytest.skip("needs a tpu7x TensorCore")
    keys = jax.random.split(jax.random.PRNGKey(tokens + k), 2)
    x = _rows(keys[0], tokens, k, pattern)
    w, s = _weights(keys[1], k, n)
    graph = str(jax.make_jaxpr(rq.row_quantized_matmul)(x, w, s))
    assert "fp8_quantize_rows" in graph
    got = jax.jit(rq.row_quantized_matmul)(x, w, s)
    want = jax.jit(xla_quantized_matmul)(x, w, s)
    assert np.any(np.asarray(want) != 0)
    np.testing.assert_array_equal(
        np.asarray(got.view(jnp.uint16)), np.asarray(want.view(jnp.uint16))
    )


@pytest.mark.parametrize("pattern", ["random", "mixed"])
@pytest.mark.parametrize("tokens", [320, 512, 1024])
def test_shared_expert_is_bitwise_equal(tokens, pattern):
    if not _on_tpu7x():
        pytest.skip("needs a tpu7x TensorCore")
    keys = jax.random.split(jax.random.PRNGKey(tokens), 3)
    x = _rows(keys[0], tokens, HIDDEN, pattern)
    w13, s13 = _weights(keys[1], HIDDEN, 2 * INTER)
    w2, s2 = _weights(keys[2], INTER, HIDDEN)

    def unfused(x, w13, s13, w2, s2):
        gate, up = jnp.split(xla_quantized_matmul(x, w13, s13), 2, axis=-1)
        h = se.silu_and_mul_with_clamp(gate, up, LIMIT)
        return xla_quantized_matmul(h, w2, s2)

    def served(x, w13, s13, w2, s2):
        return se.fp8_swiglu_mlp(x, w13, s13, w2, s2, limit=LIMIT)

    assert "fp8_quantize_rows" in str(jax.make_jaxpr(served)(x, w13, s13, w2, s2))
    got = jax.jit(served)(x, w13, s13, w2, s2)
    want = jax.jit(unfused)(x, w13, s13, w2, s2)
    assert np.any(np.asarray(want) != 0)
    np.testing.assert_array_equal(
        np.asarray(got.view(jnp.uint16)), np.asarray(want.view(jnp.uint16))
    )
