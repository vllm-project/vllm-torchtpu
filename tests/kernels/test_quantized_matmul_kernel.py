# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for quantized matmul kernels.

This is a pytest port of
../tpu-inference/tests/kernels/quantized_matmul_kernel_test.py.
"""

import itertools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.quantized_matmul import (
    blockwise_kernel,
    kernel,
    tuned_block_sizes,
    util,
)

pytestmark = pytest.mark.tpu_test

jax.config.update("jax_numpy_dtype_promotion", "standard")

xla_quantized_matmul = util.xla_quantized_matmul
per_channel_kernel = kernel.quantized_matmul_kernel
blockwise_kernel = blockwise_kernel.quantized_matmul_kernel
quantize_tensor = util.quantize_tensor
TunedValue = tuned_block_sizes.TunedValue


def _require_tpu_v7() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {backend}.")

    device_kind = jax.devices()[0].device_kind
    match = re.match(r"^TPU[^\d]*(\d+)", device_kind)
    if match is None or int(match.group(1)) < 7:
        pytest.skip(f"Expected TPU v7+, got {device_kind}.")


def _assert_allclose(actual, expected, atol=0.5, rtol=0.5) -> None:
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), atol=atol, rtol=rtol
    )


def reference_block_quantized_matmul(
    x: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    block_size: int,
    x_q_dtype: jnp.dtype,
) -> jax.Array:
    """Pure JAX reference for blockwise quantized matmul."""
    n_batch, n_in = x.shape
    n_out, _ = w_q.shape

    if n_in % block_size != 0:
        raise ValueError(
            f"Input dimension {n_in} not divisible by block_size {block_size}"
        )

    x_reshaped = x.reshape(n_batch, -1, block_size)
    x_q, x_s = util.quantize_block(x_reshaped, axis=2, target_dtype=x_q_dtype)

    w_q_reshaped = w_q.reshape(n_out, -1, block_size)
    w_s_aligned = w_scale.transpose(1, 0, 2)

    dot_blocks = jnp.einsum(
        "bnk, onk -> bno", x_q.astype(jnp.float32), w_q_reshaped.astype(jnp.float32)
    )
    scaled_blocks = dot_blocks * x_s * w_s_aligned
    out = jnp.sum(scaled_blocks, axis=1)

    return out.astype(x.dtype)


def _test_quantized_matmul(
    dtype: jnp.dtype,
    q_dtype: jnp.dtype,
    bs: int,
    n_input_features: int,
    n_output_features: int,
    quantize_activation: bool,
    tuned_value=None,
    atol=0.5,
    rtol=0.5,
    block_size: int | None = None,
    x_q_dtype: jnp.dtype | None = None,
) -> None:
    _require_tpu_v7()

    prng_key = jax.random.key(1234)
    k0, k1 = jax.random.split(prng_key, 2)
    x = jax.random.uniform(k0, (bs, n_input_features), dtype=dtype, minval=0, maxval=1)
    w = jax.random.uniform(
        k1, (n_output_features, n_input_features), dtype=dtype, minval=-1, maxval=1
    )

    w_q, w_scale = quantize_tensor(w, q_dtype, block_size=block_size)
    if block_size is None:
        w_scale = jnp.squeeze(w_scale)
        assert w_scale.shape == (n_output_features,)
    else:
        assert w_scale.shape == (n_input_features // block_size, 1, n_output_features)

    if x_q_dtype is None:
        x_q_dtype = w_q.dtype if quantize_activation else dtype

    kernel_fn = per_channel_kernel if block_size is None else blockwise_kernel
    output = kernel_fn(
        x,
        w_q,
        w_scale,
        block_size=block_size,
        x_q_dtype=x_q_dtype,
        tuned_value=tuned_value,
    )

    if block_size is None:
        # `w_q` is N-major `[n_out, n_in]` for the kernel under test;
        # `xla_quantized_matmul` takes the canonical (k, n) layout.
        expected = xla_quantized_matmul(
            x, w_q.T, w_scale, quantize_activation=quantize_activation
        )
    else:
        expected = reference_block_quantized_matmul(
            x, w_q, w_scale, block_size, x_q_dtype
        )

    _assert_allclose(output, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    (
        "dtype",
        "q_dtype",
        "bs",
        "n_input_features",
        "n_output_features",
        "quantize_activation",
    ),
    itertools.product(
        [jnp.bfloat16, jnp.float32],
        [jnp.int8, jnp.float8_e4m3fn],
        [128, 256, 512],
        [128, 256, 512],
        [128, 256, 512],
        [True],
    ),
)
def test_quantized_matmul_various_input_shapes(
    dtype: jnp.dtype,
    q_dtype: jnp.dtype,
    bs: int,
    n_input_features: int,
    n_output_features: int,
    quantize_activation: bool,
) -> None:
    # bf16 / fp8_e4m3fn at (256, 512, 128) has one borderline element
    # (~0.55 abs diff); loosen atol just for this combo. Mirrors the same
    # carve-out in tpu-inference's quantized_matmul_kernel_test.
    noisy = (
        dtype == jnp.bfloat16
        and q_dtype == jnp.float8_e4m3fn
        and bs == 256
        and n_input_features == 512
        and n_output_features == 128
    )
    _test_quantized_matmul(
        dtype,
        q_dtype,
        bs,
        n_input_features,
        n_output_features,
        quantize_activation=quantize_activation,
        tuned_value=None,
        atol=0.7 if noisy else 0.5,
    )


@pytest.mark.parametrize(
    (
        "dtype",
        "q_dtype",
        "bs",
        "n_input_features",
        "n_output_features",
        "quantize_activation",
    ),
    itertools.product(
        [jnp.bfloat16, jnp.float32],
        [jnp.int8, jnp.float8_e4m3fn],
        [64, 192],
        [64, 192],
        [64, 192],
        [True],
    ),
)
def test_quantized_matmul_unaligned_input_shapes(
    dtype: jnp.dtype,
    q_dtype: jnp.dtype,
    bs: int,
    n_input_features: int,
    n_output_features: int,
    quantize_activation: bool,
) -> None:
    _test_quantized_matmul(
        dtype,
        q_dtype,
        bs,
        n_input_features,
        n_output_features,
        quantize_activation=quantize_activation,
        tuned_value=None,
    )


@pytest.mark.parametrize(
    (
        "dtype",
        "q_dtype",
        "bs",
        "n_input_features",
        "n_output_features",
        "quantize_activation",
    ),
    [
        (jnp.bfloat16, jnp.int8, 128, 1280, 8192, True),
        (jnp.bfloat16, jnp.int8, 128, 28672, 4096, True),
        (jnp.bfloat16, jnp.int8, 128, 4096, 14336, True),
        (jnp.bfloat16, jnp.int8, 128, 4096, 4096, True),
        (jnp.bfloat16, jnp.int8, 128, 6144, 4096, True),
        (jnp.bfloat16, jnp.int8, 128, 7168, 8192, True),
        (jnp.bfloat16, jnp.int8, 128, 8192, 1024, True),
        (jnp.bfloat16, jnp.int8, 128, 8192, 3584, True),
    ],
)
def test_quantized_matmul_use_tuned_block_sizes(
    dtype: jnp.dtype,
    q_dtype: jnp.dtype,
    bs: int,
    n_input_features: int,
    n_output_features: int,
    quantize_activation: bool,
) -> None:
    _test_quantized_matmul(
        dtype,
        q_dtype,
        bs,
        n_input_features,
        n_output_features,
        quantize_activation=quantize_activation,
        tuned_value=None,
    )


@pytest.mark.parametrize(
    ("dtype", "bs", "n_input_features", "n_output_features"),
    itertools.product(
        [jnp.bfloat16, jnp.float32],
        [512, 1024],
        [512, 1024],
        [512, 1024, 2048],
    ),
)
def test_quantized_matmul_blockwise_w8a8(
    dtype: jnp.dtype,
    bs: int,
    n_input_features: int,
    n_output_features: int,
) -> None:
    _test_quantized_matmul(
        dtype,
        jnp.float8_e4m3fn,
        bs,
        n_input_features,
        n_output_features,
        quantize_activation=True,
        tuned_value=TunedValue(512, 512, 512, 2),
        block_size=512,
        x_q_dtype=jnp.float8_e4m3fn,
    )


def test_quantized_matmul_blockwise_rejects_unaligned_input_features() -> None:
    _require_tpu_v7()

    x = jnp.ones((512, 768), dtype=jnp.bfloat16)
    w_q = jnp.ones((512, 768), dtype=jnp.float8_e4m3fn)
    w_scale = jnp.ones((2, 1, 512), dtype=jnp.float32)

    with pytest.raises(ValueError, match="must be divisible"):
        blockwise_kernel(
            x,
            w_q,
            w_scale,
            block_size=512,
            x_q_dtype=jnp.float8_e4m3fn,
            tuned_value=TunedValue(512, 512, 512, 2),
        )


def test_quantized_matmul_blockwise_rejects_mismatched_scale_blocks() -> None:
    _require_tpu_v7()

    x = jnp.ones((512, 1024), dtype=jnp.bfloat16)
    w_q = jnp.ones((512, 1024), dtype=jnp.float8_e4m3fn)
    w_scale = jnp.ones((1, 1, 512), dtype=jnp.float32)

    with pytest.raises(ValueError, match="w_scale block dim"):
        blockwise_kernel(
            x,
            w_q,
            w_scale,
            block_size=512,
            x_q_dtype=jnp.float8_e4m3fn,
            tuned_value=TunedValue(512, 512, 512, 2),
        )


@pytest.mark.parametrize(
    ("dtype", "bs", "n_input_features", "n_output_features"),
    [
        (jnp.bfloat16, 512, 512, 1024),
        (jnp.bfloat16, 512, 512, 512),
        (jnp.bfloat16, 512, 1024, 512),
        (jnp.bfloat16, 512, 1024, 1024),
        (jnp.bfloat16, 512, 1024, 2048),
        (jnp.float32, 512, 512, 1024),
        (jnp.float32, 512, 512, 512),
        (jnp.float32, 512, 1024, 512),
        (jnp.float32, 512, 1024, 1024),
        (jnp.float32, 512, 1024, 2048),
    ],
)
def test_quantized_matmul_blockwise_w4a8(
    dtype: jnp.dtype,
    bs: int,
    n_input_features: int,
    n_output_features: int,
) -> None:
    _test_quantized_matmul(
        dtype,
        jnp.float4_e2m1fn,
        bs,
        n_input_features,
        n_output_features,
        quantize_activation=True,
        tuned_value=TunedValue(512, 512, 512, 2),
        block_size=512,
        x_q_dtype=jnp.float8_e4m3fn,
    )


@pytest.mark.parametrize(
    ("dtype", "bs", "n_input_features", "n_output_features"),
    [
        (jnp.bfloat16, 512, 512, 1024),
        (jnp.bfloat16, 512, 512, 512),
        (jnp.bfloat16, 512, 1024, 512),
        (jnp.bfloat16, 512, 1024, 1024),
        (jnp.bfloat16, 512, 1024, 2048),
        (jnp.float32, 512, 512, 1024),
        (jnp.float32, 512, 512, 512),
        (jnp.float32, 512, 1024, 512),
        (jnp.float32, 512, 1024, 1024),
        (jnp.float32, 512, 1024, 2048),
    ],
)
def test_quantized_matmul_blockwise_int4_fp8(
    dtype: jnp.dtype,
    bs: int,
    n_input_features: int,
    n_output_features: int,
) -> None:
    _test_quantized_matmul(
        dtype,
        jnp.int4,
        bs,
        n_input_features,
        n_output_features,
        quantize_activation=True,
        tuned_value=TunedValue(512, 512, 512, 2),
        block_size=512,
        x_q_dtype=jnp.float8_e4m3fn,
    )


@pytest.mark.parametrize("tp", [1, 8])
def test_quantized_token_shards_match_fused_fp8_matmul(tp: int) -> None:
    """Rows quantized per token shard, then gathered, match xla_quantized_matmul."""
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((16, 48)) * 3.0, dtype=jnp.bfloat16)
    x = x.at[3].set(0)
    w = jnp.asarray(rng.standard_normal((48, 40)), dtype=jnp.float8_e4m3fn)
    w_scale = jnp.asarray(rng.uniform(0.01, 0.1, (40,)), dtype=jnp.float32)

    shards = [quantize_tensor(s, jnp.float8_e4m3fn) for s in jnp.split(x, tp)]
    x_q = jnp.concatenate([q for q, _ in shards])
    x_scale = jnp.concatenate([s for _, s in shards])
    assert x_scale.shape == (16, 1)

    out = util.xla_prequantized_matmul(x_q, x_scale, w, w_scale, out_dtype=jnp.bfloat16)
    fused = xla_quantized_matmul(x, w, w_scale)
    ref = (
        (x_q.astype(jnp.float32) * x_scale) @ (w.astype(jnp.float32) * w_scale)
    ).astype(jnp.bfloat16)
    assert out.dtype == fused.dtype == jnp.bfloat16
    np.testing.assert_array_equal(
        np.asarray(out, np.float32), np.asarray(fused, np.float32)
    )
    np.testing.assert_allclose(
        np.asarray(out, np.float32), np.asarray(ref, np.float32), rtol=2e-2, atol=2e-2
    )


def _bits(a) -> np.ndarray:
    a = np.asarray(a)
    return a.view(f"u{a.dtype.itemsize}")


def _q_max(q_dtype: jnp.dtype) -> float:
    floating = jnp.issubdtype(q_dtype, jnp.floating)
    return float((jnp.finfo if floating else jnp.iinfo)(q_dtype).max)


def _reciprocal_reference(
    x: jax.Array, w_q: jax.Array, w_scale: jax.Array, x_q_dtype: jnp.dtype
) -> jax.Array:
    """The kernel's `reciprocal_scale=True` arithmetic in plain JAX: per-row
    scale abs_max * (1 / max) with an all-zero row's scale set to 1, the row
    times the scale's reciprocal, clipped for a floating type, then the
    matmul, the weight scale and the row scale, in the kernel's order."""
    floating = jnp.issubdtype(x_q_dtype, jnp.floating)
    q_max = _q_max(x_q_dtype)
    scale = jnp.max(jnp.abs(x), axis=-1, keepdims=True) * (1.0 / q_max)
    scale = jnp.where(scale == 0, 1.0, scale)
    x_s = x * (jnp.float32(1.0) / scale)
    if floating:
        x_s = jnp.clip(x_s, -q_max, q_max)
    acc_dtype = jnp.int32 if jnp.issubdtype(w_q.dtype, jnp.integer) else jnp.float32
    acc = jax.lax.dot_general(
        x_s.astype(x_q_dtype),
        w_q,
        (((1,), (1,)), ((), ())),
        preferred_element_type=acc_dtype,
    )
    acc = acc * w_scale[None, :].astype(jnp.float32)
    acc = acc * scale.astype(jnp.float32)
    return acc.astype(x.dtype)


def _exact_rows(dtype, q_dtype, bs, n_in, n_out):
    """Inputs on which the reciprocal mode is exact: row i is integers in
    [-8, 8] times a power of two s_i, with its first entry at the quantized
    type's maximum times s_i, so the row's scale is s_i, its reciprocal
    1 / s_i and the quantized row the integers; the weights are integers in
    [-8, 8], so the f32 or int32 accumulation is exact in any order. Row 1 is
    all zero, the case only the reciprocal mode's guard keeps finite."""
    rng = np.random.default_rng(bs + n_in + n_out)
    k = rng.integers(-8, 9, size=(bs, n_in)).astype(np.float32)
    k[:, 0] = _q_max(q_dtype)
    x = k * np.exp2(rng.integers(-6, 3, size=(bs, 1))).astype(np.float32)
    x[1] = 0.0
    w_q = jnp.asarray(rng.integers(-8, 9, size=(n_out, n_in)), dtype=q_dtype)
    w_scale = jnp.asarray(rng.uniform(0.01, 0.1, size=(n_out,)), dtype=jnp.float32)
    return jnp.asarray(x, dtype=dtype), w_q, w_scale


# (bs, n_in, n_out, blocks): two batch blocks with the quantized rows cached
# across two output blocks, and two input blocks accumulated.
_RECIPROCAL_TILINGS = [
    pytest.param(256, 256, 512, TunedValue(128, 256, 256, 1), id="cached_x_q"),
    pytest.param(128, 512, 256, TunedValue(128, 256, 256, 1), id="accumulated"),
]


@pytest.mark.parametrize("bs,n_in,n_out,tuned_value", _RECIPROCAL_TILINGS)
@pytest.mark.parametrize("q_dtype", [jnp.int8, jnp.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_quantized_matmul_reciprocal_scale_on_exact_rows(
    dtype, q_dtype, bs, n_in, n_out, tuned_value
) -> None:
    """The Pallas kernel with `reciprocal_scale=True` against its arithmetic
    in plain JAX, on rows where every step is exact: bit for bit with f32
    activations. With bf16 activations both compute the row scale in bf16,
    where Mosaic's and XLA's rounding of abs_max * (1 / max) need not agree,
    so the output is compared within two bf16 steps. The all-zero row must
    come out as zeros (main's arithmetic gives it a zero scale)."""
    _require_tpu_v7()
    x, w_q, w_scale = _exact_rows(dtype, q_dtype, bs, n_in, n_out)
    output = per_channel_kernel(
        x,
        w_q,
        w_scale,
        x_q_dtype=q_dtype,
        tuned_value=tuned_value,
        reciprocal_scale=True,
    )
    expected = _reciprocal_reference(x, w_q, w_scale, q_dtype)
    assert output.shape == expected.shape and output.dtype == expected.dtype
    np.testing.assert_array_equal(np.asarray(output[1], np.float32), 0.0)
    if dtype == jnp.float32:
        np.testing.assert_array_equal(_bits(output), _bits(expected))
    else:
        np.testing.assert_allclose(
            np.asarray(output, np.float32),
            np.asarray(expected, np.float32),
            rtol=2**-7,
            atol=0,
        )


# The bf16 row scale abs_max * (1 / max) may round differently in Mosaic and
# in XLA (see the exact-rows test above), and a different scale requantizes
# the whole row. Measured in plain JAX on the inputs of the test below, moving
# every row's scale by one or two bf16 steps changes the reference by at most
# 0.68 (int8) and 2.27 (FP8) beyond rtol=2**-7 (outputs reach 65 in magnitude).
# These tolerances cover that; half of one row's output fails every case.
_RECIPROCAL_RTOL = 2**-7
_RECIPROCAL_ATOL = {jnp.int8: 0.75, jnp.float8_e4m3fn: 2.5}


@pytest.mark.parametrize(
    ("q_dtype", "bs", "n_input_features", "n_output_features"),
    itertools.product(
        [jnp.int8, jnp.float8_e4m3fn],
        [128, 256],
        [128, 512],
        [128, 512],
    ),
)
def test_quantized_matmul_reciprocal_scale_various_input_shapes(
    q_dtype: jnp.dtype,
    bs: int,
    n_input_features: int,
    n_output_features: int,
) -> None:
    """Random bf16 rows with an all-zero row, at the tuned block sizes: the
    kernel with `reciprocal_scale=True` against the same arithmetic in plain
    JAX, within one or two bf16 steps of the row scale (see above)."""
    _require_tpu_v7()
    rng = np.random.default_rng(bs * n_input_features + n_output_features)
    x = rng.standard_normal((bs, n_input_features)).astype(np.float32)
    x[1] = 0.0
    x = jnp.asarray(x, dtype=jnp.bfloat16)
    w = jnp.asarray(
        rng.uniform(-1, 1, (n_output_features, n_input_features)), dtype=jnp.bfloat16
    )
    w_q, w_scale = quantize_tensor(w, q_dtype)
    w_scale = jnp.squeeze(w_scale)
    output = per_channel_kernel(
        x, w_q, w_scale, x_q_dtype=q_dtype, reciprocal_scale=True
    )
    expected = _reciprocal_reference(x, w_q, w_scale, q_dtype)
    assert np.isfinite(np.asarray(output, np.float32)).all()
    np.testing.assert_allclose(
        np.asarray(output, np.float32),
        np.asarray(expected, np.float32),
        rtol=_RECIPROCAL_RTOL,
        atol=_RECIPROCAL_ATOL[q_dtype],
    )
