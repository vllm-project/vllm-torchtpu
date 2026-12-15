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
"""Ergo's Pallas MXFP8 kernel math and GMM tile choice, on the host.

`mxfp8._chunk` is the kernel body's math on one [rows, 128] chunk; plain jnp,
so it runs on CPU against the XLA reference the served program uses.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox.gmm_v2 import TileSizes, calculate_tiling
from vllm_torchtpu.models.ergo.kernels import mxfp8
from vllm_torchtpu.models.ergo.kernels import routed_experts as jax_experts


def _wide_range_rows(rows: int, seed: int) -> jax.Array:
    """BF16 [rows, 128]: block magnitudes over ~40 binades, one zero block,
    one block whose amax is exactly 448 * 2**k (a power-of-two boundary)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (rows, 128))
    x *= np.exp2(rng.integers(-20, 20, (rows, 4, 1))).repeat(32, 1).reshape(rows, 128)
    x[:, :32] = 0.0
    x[:, 32:64] = np.clip(x[:, 32:64], -1.0, 1.0)
    x[:, 32] = 448.0 * 2.0**-5
    return jnp.asarray(x, jnp.float32).astype(jnp.bfloat16)


def _bits(x: jax.Array) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_chunk_matches_xla_quant_dequant(seed):
    x = _wide_range_rows(256, seed)
    got = mxfp8._chunk(x, jnp.bfloat16)
    expected = jax_experts.mxfp8_quant_dequant(x)
    np.testing.assert_array_equal(_bits(got), _bits(expected))


@pytest.mark.parametrize("seed", [0, 1])
def test_relu2_chunk_matches_fp32_relu2_quant_dequant(seed):
    x = _wide_range_rows(256, seed)
    got = mxfp8._chunk(x, jnp.bfloat16, relu2=True)
    squared = jnp.square(jnp.maximum(x.astype(jnp.float32), 0.0))
    expected = jax_experts.mxfp8_quant_dequant(squared).astype(jnp.bfloat16)
    np.testing.assert_array_equal(_bits(got), _bits(expected))


def test_fits():
    assert mxfp8.fits(jnp.zeros((8192, 8192), jnp.bfloat16))
    assert mxfp8.fits(jnp.zeros((32, 8192), jnp.bfloat16))
    assert not mxfp8.fits(jnp.zeros((256, 8192), jnp.bfloat16))
    assert not mxfp8.fits(jnp.zeros((8192, 8192), jnp.float32))
    assert mxfp8.relu2_fits(jnp.zeros((65536, 4096), jnp.bfloat16))
    assert mxfp8.relu2_fits(jnp.zeros((256, 4096), jnp.bfloat16))
    assert not mxfp8.relu2_fits(jnp.zeros((65536, 8192), jnp.bfloat16))


@pytest.mark.parametrize("rows", [16, 32])
def test_decode_quant_matches_xla_quant_dequant(rows):
    x = jnp.concatenate([_wide_range_rows(rows, seed) for seed in range(64)], axis=1)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        got = mxfp8.mxfp8_quant_dequant(x)
    np.testing.assert_array_equal(_bits(got), _bits(jax_experts.mxfp8_quant_dequant(x)))


@pytest.mark.parametrize("num_rows", [0, 21, 64, 256])
def test_decode_relu2_rows_match_fp32_relu2_quant_dequant(num_rows):
    x = jnp.concatenate([_wide_range_rows(256, seed) for seed in range(8)], axis=1)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        got = mxfp8.relu2_quant_dequant_rows(x, jnp.int32(num_rows))
    squared = jnp.square(jnp.maximum(x.astype(jnp.float32), 0.0))
    expected = jax_experts.mxfp8_quant_dequant(squared).astype(jnp.bfloat16)
    np.testing.assert_array_equal(_bits(got)[:num_rows], _bits(expected)[:num_rows])
    # Blocks past the computed rows keep their contents.
    if num_rows <= 32:
        np.testing.assert_array_equal(_bits(got)[32:], _bits(x)[32:])


@pytest.mark.parametrize(
    ("num_rows", "size_k", "size_n", "large"),
    [
        (256, 8192, 4096, False),
        (16384, 8192, 4096, False),
        (65536, 8192, 4096, True),
        (65536, 4096, 8192, True),
        (65536, 7168, 4096, False),
    ],
)
def test_gmm_tiles(num_rows, size_k, size_n, large):
    tiles = jax_experts._gmm_tiles(num_rows, size_k, size_n)
    if large:
        assert tiles == TileSizes(256, size_k, 1024, 64)
    else:
        assert tiles is calculate_tiling
