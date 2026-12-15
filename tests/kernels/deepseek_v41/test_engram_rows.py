# SPDX-License-Identifier: Apache-2.0
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41 import engram_rows

COLS, DIM, BLOCK = 24, 256, 32


def _staging(tokens: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Packed words as `Engram.prepare_embeddings` stages them, and the bytes."""
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (tokens, COLS, DIM), dtype=np.uint8)
    raw.reshape(-1)[:256] = np.arange(256)  # every FP8 byte, NaN included
    scales = rng.integers(100, 150, (tokens, COLS, DIM // BLOCK), dtype=np.uint8)
    scales[rng.random(scales.shape) < 0.05] = 255  # outside the shard
    scales[rng.random(scales.shape) < 0.02] = 0
    scales.reshape(-1)[:8] = 127
    words = np.concatenate([raw.reshape(-1), scales.reshape(-1)]).view(np.int32)
    return words.reshape(tokens, -1), raw, scales


def _reference(raw: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """`engram.dequant_fp8_rows` in JAX: exact FP32 product, one BF16 rounding."""
    values = jnp.asarray(raw).view(jnp.float8_e4m3fn).astype(jnp.float32)
    power = jax.lax.bitcast_convert_type(
        jnp.asarray(scales, jnp.int32) << 23, jnp.float32
    )
    power = jnp.repeat(power, BLOCK, -1)
    invalid = jnp.repeat(jnp.asarray(scales) == 255, BLOCK, -1)
    out = jnp.where(invalid, 0.0, values * power).astype(jnp.bfloat16)
    return np.asarray(out).reshape(raw.shape[0], -1)


def _bits(x) -> np.ndarray:
    return np.asarray(x).view(np.uint16)


@pytest.mark.parametrize("tokens", [8, 16, 144, 1024])
def test_bitwise_equal_to_dequant_fp8_rows(tokens):
    words, raw, scales = _staging(tokens)
    got = engram_rows.staged_rows(
        jnp.asarray(words),
        cols=COLS,
        dim=DIM,
        block=BLOCK,
        interpret=jax.default_backend() != "tpu",
    )
    assert got.shape == (tokens, COLS * DIM) and got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(_bits(got), _bits(_reference(raw, scales)))


def test_byte_order_is_checked():
    # A test that cannot tell little- from big-endian words would pass a
    # kernel with a transposed order matrix.
    words, raw, scales = _staging(16, seed=1)
    swapped = raw.reshape(16, -1, 4)[..., ::-1].reshape(raw.shape)
    assert not np.array_equal(_reference(raw, scales), _reference(swapped, scales))


@pytest.mark.parametrize(
    "cols, dim, block, tokens, ok",
    [
        (24, 256, 32, 16, True),
        (24, 256, 32, 12, False),  # not a multiple of 8 tokens
        (24, 256, 64, 16, False),  # a 128-element group spans half a scale word
        (3, 128, 32, 16, False),  # elements not a multiple of 512
        (24, 256, 32, 0, False),
    ],
)
def test_supports(cols, dim, block, tokens, ok):
    assert engram_rows.supports(cols, dim, block, tokens) is ok
