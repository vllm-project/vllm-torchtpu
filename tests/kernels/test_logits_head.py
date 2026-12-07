# SPDX-License-Identifier: Apache-2.0
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import logits_head as kernel


def test_supported_shapes():
    for rows in (8, 16, 80, 96, 240, 288):
        assert kernel.is_supported_shape(rows, (129280, 5120))
    for rows in (0, 72, 304):
        assert not kernel.is_supported_shape(rows, (129280, 5120))
    assert not kernel.is_supported_shape(240, (129280, 4096))


@pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="Pallas TPU kernel")
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("rows", [16, 240])
def test_logits_head_matches_xla_dot_within_one_bf16_ulp(seed, rows):
    keys = jax.random.split(jax.random.PRNGKey(seed))
    hidden = jax.random.normal(keys[0], (rows, 5120)).astype(jnp.bfloat16)
    weight = (jax.random.normal(keys[1], (129280, 5120)) * 0.02).astype(jnp.bfloat16)
    want = jax.jit(
        lambda h, w: jnp.dot(h, w.T, preferred_element_type=jnp.float32).astype(
            jnp.bfloat16
        )
    )(hidden, weight)
    got = jax.jit(kernel.logits_head)(hidden, weight)
    want, got = np.asarray(want, np.float32), np.asarray(got, np.float32)
    # Only the FP32 accumulation order differs: one BF16 rounding step, or an
    # FP32-noise-sized difference next to zero.
    bound = np.maximum(np.abs(want), np.abs(got)) * 2.0**-7 + 1e-4
    assert np.all(np.abs(got - want) <= bound)
    assert np.mean(got != want) < 1e-3
    np.testing.assert_array_equal(got.argmax(-1), want.argmax(-1))


@pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="Pallas TPU kernel")
@pytest.mark.parametrize("rows", [96, 160, 240])
def test_fp8_logits_head_is_the_dequantized_product(rows):
    keys = jax.random.split(jax.random.PRNGKey(rows))
    hidden = jax.random.normal(keys[0], (rows, 5120)).astype(jnp.bfloat16)
    weight = (jax.random.normal(keys[1], (129280, 5120)) * 0.02).astype(jnp.bfloat16)
    weight_q, weight_scale = kernel.quantize_rows(weight)
    weight_scale = weight_scale.reshape(1, -1)
    got = jax.jit(kernel.logits_head_fp8)(hidden, weight_q, weight_scale)
    rows_q, rows_scale = kernel.quantize_rows(hidden)
    want = jnp.dot(
        rows_q.astype(jnp.float32) * rows_scale,
        (weight_q.astype(jnp.float32) * weight_scale.reshape(-1, 1)).T,
        precision=jax.lax.Precision.HIGHEST,
    )
    # BF16 output rounding plus the FP8 MXU's accumulation (as the
    # vocabulary-parallel FP8 slices); a wrong scale or row is off by far more.
    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(want), rtol=2e-2, atol=0.08
    )
