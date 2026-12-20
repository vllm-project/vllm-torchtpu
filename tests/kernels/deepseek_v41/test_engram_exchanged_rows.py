# SPDX-License-Identifier: Apache-2.0
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41 import engram_exchanged_rows
from vllm_torchtpu.models.vllm.deepseek_v41.common.engram_hbm import dequant

RANKS, HEADS, DIM, BLOCK = 8, 3, 256, 32


def _exchanged(tokens: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Head-major exchanged bytes as the HBM lookup's all-to-all returns them."""
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (RANKS, HEADS, tokens, DIM), dtype=np.uint8)
    raw[0, 0, 0] = np.arange(256)  # every FP8 byte, NaN included
    scales = rng.integers(100, 150, (RANKS, HEADS, tokens, DIM // BLOCK), np.uint8)
    scales[rng.random(scales.shape) < 0.05] = 255  # outside the shard
    scales[rng.random(scales.shape) < 0.02] = 0
    scales[0, 0, 0] = 127
    scales[0, 0, 1] = 1  # the smallest normal power and the largest one
    scales[0, 0, 2] = 254
    return raw, scales


def _reference(raw: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """The XLA path: the exchange's token-major transpose, then `dequant`."""
    tokens = raw.shape[2]

    def token_major(x):
        return jnp.transpose(jnp.asarray(x), (2, 0, 1, 3)).reshape(
            tokens, RANKS * HEADS, -1
        )

    rows = dequant(token_major(raw), token_major(scales), BLOCK)
    return np.asarray(rows).reshape(tokens, -1)


def _bits(x) -> np.ndarray:
    return np.asarray(x).view(np.uint16)


@pytest.mark.parametrize("tokens", [128, 1024])
def test_bitwise_equal_to_the_xla_path(tokens):
    raw, scales = _exchanged(tokens)
    got = engram_exchanged_rows.exchanged_rows(
        jnp.asarray(raw),
        jnp.asarray(scales),
        block=BLOCK,
        interpret=jax.default_backend() != "tpu",
    )
    assert got.shape == (tokens, RANKS * HEADS * DIM) and got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(_bits(got), _bits(_reference(raw, scales)))


def test_head_and_block_order_are_checked():
    # A test blind to the order of heads, or of a row's scale blocks, would
    # pass a kernel that writes them in the wrong place.
    raw, scales = _exchanged(128, seed=1)
    want = _reference(raw, scales)
    assert not np.array_equal(want, _reference(raw[:, ::-1], scales[:, ::-1]))
    assert not np.array_equal(want, _reference(raw, scales[..., ::-1]))


@pytest.mark.parametrize(
    "dim, block, tokens, ok",
    [
        (256, 32, 1024, True),
        (256, 32, 128, True),
        (256, 32, 144, False),  # not a whole 128-token tile
        (192, 32, 1024, False),  # rows not lane aligned
        (256, 48, 1024, False),
        (256, 32, 0, False),
    ],
)
def test_supports(dim, block, tokens, ok):
    assert engram_exchanged_rows.supports(dim, block, tokens) is ok
