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
"""Tests for the decode weight-streaming matmul (``kernels/decode_matmul``).

The CPU tests run the kernel in TPU interpret mode against a float64
reference; the TPU test checks it against XLA's bf16 dot.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.decode_matmul import (
    DECODE_MATMUL_MAX_ROWS,
    decode_matmul,
    supports_decode_matmul,
)

# (rows, K, N): the GLM-5.3 KDA in-projection at its decode buckets, and a K
# with fewer 128-row chunks than copies in flight.
SHAPES = [(32, 4096, 3328), (16, 4096, 3328), (16, 512, 256)]


def _inputs(rows: int, k: int, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((rows, k)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((k, n)) / np.sqrt(k), jnp.bfloat16)
    return x, w


def _reference(x: jax.Array, w: jax.Array) -> np.ndarray:
    return np.asarray(x, np.float64) @ np.asarray(w, np.float64)


def _assert_close(got: jax.Array, want: np.ndarray) -> None:
    # bf16 output rounding: one ulp of the largest output.
    atol = float(np.abs(want).max()) * 2.0**-7
    np.testing.assert_allclose(np.asarray(got, np.float64), want, rtol=0, atol=atol)


@pytest.mark.parametrize(
    "rows, k, n, ok",
    [
        (32, 4096, 3328, True),
        (16, 4096, 3328, True),
        (DECODE_MATMUL_MAX_ROWS, 128, 128, True),
        (DECODE_MATMUL_MAX_ROWS + 16, 4096, 3328, False),
        (8, 4096, 3328, False),
        (32, 4096, 3208, False),
        (32, 4000, 3328, False),
        (32, 4096, 16384, True),
        (32, 4096, 16512, False),
        (64, 65536, 128, False),
    ],
)
def test_supports_decode_matmul(rows: int, k: int, n: int, ok: bool) -> None:
    assert supports_decode_matmul(rows, k, n, jnp.bfloat16) is ok


def test_supports_decode_matmul_requires_bf16() -> None:
    assert not supports_decode_matmul(32, 4096, 3328, jnp.float32)


def test_rejects_an_unsupported_shape() -> None:
    x, w = _inputs(32, 4096, 3328)
    with pytest.raises(ValueError, match="does not take"):
        decode_matmul(x, w[:, :3208])


def test_rejects_a_split_that_is_not_whole_chunks() -> None:
    x, w = _inputs(16, 512, 256)
    with pytest.raises(ValueError, match="does not take"):
        decode_matmul(x, w[100:], w[:100])


@pytest.mark.parametrize("rows, k, n", SHAPES)
def test_matches_the_reference_in_interpret_mode(rows: int, k: int, n: int) -> None:
    x, w = _inputs(rows, k, n)
    with pltpu.force_tpu_interpret_mode():
        got = decode_matmul(x, w)
    assert got.shape == (rows, n) and got.dtype == jnp.bfloat16
    _assert_close(got, _reference(x, w))


@pytest.mark.parametrize("head_rows", [128, 256, 384])
def test_a_split_weight_gives_the_same_bits_in_interpret_mode(head_rows: int) -> None:
    # The chunks accumulate in row order wherever they come from. A split whose
    # head is taken from other rows must change the output.
    x, w = _inputs(16, 512, 256)
    with pltpu.force_tpu_interpret_mode():
        want = np.asarray(decode_matmul(x, w))
        got = np.asarray(decode_matmul(x, w[head_rows:], w[:head_rows]))
        moved = np.asarray(
            decode_matmul(x, w[head_rows:], jnp.roll(w, 128, axis=0)[:head_rows])
        )
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
    assert not np.array_equal(moved.view(np.uint16), want.view(np.uint16))


@pytest.mark.tpu_test
@pytest.mark.parametrize("rows, k, n", SHAPES)
def test_matches_xla_on_tpu(rows: int, k: int, n: int) -> None:
    x, w = _inputs(rows, k, n, seed=1)
    want = jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    _assert_close(decode_matmul(x, w), np.asarray(want, np.float64))


@pytest.mark.tpu_test
@pytest.mark.parametrize("rows, k, n", SHAPES)
def test_a_split_weight_gives_the_same_bits_on_tpu(rows: int, k: int, n: int) -> None:
    x, w = _inputs(rows, k, n, seed=2)
    head_rows = k // 2
    want = np.asarray(decode_matmul(x, w))
    got = np.asarray(decode_matmul(x, w[head_rows:], w[:head_rows]))
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
