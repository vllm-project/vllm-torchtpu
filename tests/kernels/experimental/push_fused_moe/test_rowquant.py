# SPDX-License-Identifier: Apache-2.0
"""The one-pass routed-row quantization against v2's XLA rowquant_fp8."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.push_fused_moe.rowquant import (
    rowquant_applies,
    rowquant_fp8_rows,
)
from vllm_torchtpu.kernels.fused_moe.v2.kernel import rowquant_fp8
from vllm_torchtpu.kernels.quantized_matmul.shared_expert import quantize_rows


def _xla(x):
    q, scale = rowquant_fp8(x)
    return q.reshape(x.shape[0], x.shape[1] // 128, 128), scale


def _assert_same(x, shared=False):
    if jax.default_backend() != "tpu":
        pytest.skip("Pallas TPU kernel")
    assert rowquant_applies(x)
    q, scale, *shared_q = jax.jit(lambda x: rowquant_fp8_rows(x, shared=shared))(x)
    if shared:
        # The shared expert's rows and scales: its own quantization's, bitwise.
        for got, ref in zip(shared_q, jax.jit(quantize_rows)(x), strict=True):
            assert got.shape == ref.shape and got.dtype == ref.dtype
            assert np.array_equal(
                np.asarray(got).view(np.uint8), np.asarray(ref).view(np.uint8)
            )
    # Served programs compile without excess precision: XLA rounds x * sinv
    # to bf16 before the FP8 convert, as the kernel does.
    served = {"xla_allow_excess_precision": False}
    q_ref, scale_ref = jax.jit(_xla, compiler_options=served)(x)
    assert q.shape == q_ref.shape and scale.shape == scale_ref.shape
    assert np.array_equal(
        np.asarray(scale).view(np.uint32), np.asarray(scale_ref).view(np.uint32)
    )
    assert np.array_equal(
        np.asarray(q).view(np.uint8), np.asarray(q_ref).view(np.uint8)
    )


def test_rowquant_every_bf16_row_max():
    """Every bf16 bit pattern as a row's first element (the row max for the
    finite ones, which also rides every rounding of x * sinv near FP8's top),
    the rest of the row random in [-|max|, |max|]: scales and rows bit for
    bit, unusable rows (zero, inf, NaN maxima) included."""
    pattern = np.arange(1 << 16, dtype=np.uint32)
    first = (pattern << 16).view(np.float32)
    rng = np.random.default_rng(0)
    rest = rng.uniform(-1.0, 1.0, (first.size, 255)).astype(np.float32)
    rest *= np.where(np.isfinite(first), np.abs(first), 1.0)[:, None]
    x = jnp.asarray(np.concatenate([first[:, None], rest], axis=1)).astype(jnp.bfloat16)
    _assert_same(x)
    _assert_same(x, shared=True)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("tokens", [256, 512, 1024])
def test_rowquant_served_shape(tokens, shared):
    """The served prefill buckets at hidden 5120: rows of widely spread
    scale, a zero row and rows holding inf or NaN."""
    keys = jax.random.split(jax.random.PRNGKey(tokens), 2)
    x = jax.random.normal(keys[0], (tokens, 5120)) * jnp.exp(
        jax.random.normal(keys[1], (tokens, 1)) * 6
    )
    x = x.at[1].set(0.0).at[2, 7].set(jnp.inf).at[3, 9].set(jnp.nan)
    _assert_same(x.astype(jnp.bfloat16), shared)


@pytest.mark.cpu_test
def test_rowquant_applies():
    bf16 = jnp.bfloat16
    assert rowquant_applies(jax.ShapeDtypeStruct((1024, 5120), bf16))
    assert not rowquant_applies(jax.ShapeDtypeStruct((128, 5120), bf16))
    assert not rowquant_applies(jax.ShapeDtypeStruct((1024, 5120), jnp.float32))
