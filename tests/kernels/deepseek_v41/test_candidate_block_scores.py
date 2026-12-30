# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Candidate block maxima: bit-exact against NumPy at decode and tuned shapes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.index_selection.publication import (
    candidate_block_scores,
    visible_block_scores,
)

BLOCK = 8
# Empty, one key, either side of a block and of a 64K-score tile, and full rows.
EDGES = [0, 1, 7, 8, 9, 65535, 65536, 65537, 154446, 221640]


def _reference(scores, lengths):
    rows, width = scores.shape
    blocks = -(-width // BLOCK)
    visible = np.arange(width)[None, :] < lengths[:, None]
    masked = np.where(visible, scores, -np.inf)
    masked = np.pad(
        masked, ((0, 0), (0, blocks * BLOCK - width)), constant_values=-np.inf
    )
    reduced = masked.reshape(rows, blocks, BLOCK).max(-1)
    last = (lengths.astype(np.int64) - 1) // BLOCK
    reduced[np.arange(blocks)[None, :] == last[:, None]] = np.inf
    return reduced


@pytest.mark.parametrize(
    "rows,width,live",
    [
        (16, 1 << 20, 6),  # Decode bucket: one request's rows, the rest padding.
        (16, 1 << 20, 16),
        (64, 1 << 20, 30),
        (16, 1 << 20, 0),  # Every row padding.
        (96, 98816, 96),  # Tuned entry.
        (24, 98816, 24),  # Partial final score tile.
    ],
)
def test_candidate_block_scores_bitexact(rows, width, live):
    if jax.default_backend() != "tpu":
        pytest.skip("The block-maximum kernel requires TPU")
    rng = np.random.default_rng(rows + width + live)
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    # Zero ties as ReLU'd scores give; the sign of a maximum over mixed +-0
    # depends on reduction order, as in XLA's own max.
    scores[:, 1::5] = 0.0
    lengths = np.zeros(rows, np.int32)
    lengths[:live] = np.resize(
        [e for e in EDGES if e <= width] + list(rng.integers(0, width + 1, rows)), live
    )
    # The dense scorer writes -inf past each row's length; garbage must not leak.
    scores[np.arange(width)[None, :] >= lengths[:, None]] = np.nan
    result = candidate_block_scores(
        jnp.asarray(scores), jnp.asarray(lengths), block_size=BLOCK
    )
    expected = _reference(scores, lengths)
    np.testing.assert_array_equal(
        np.asarray(result).view(np.int32), expected.astype(np.float32).view(np.int32)
    )

    # Callers that read no block at or past a row's length may skip the fill.
    unfilled = candidate_block_scores(
        jnp.asarray(scores),
        jnp.asarray(lengths),
        block_size=BLOCK,
        fill_unscored=False,
    )
    visible = np.arange(expected.shape[1])[None, :] < -(-lengths[:, None] // BLOCK)
    np.testing.assert_array_equal(
        np.where(visible, np.asarray(unfilled).view(np.int32), 0),
        np.where(visible, expected.astype(np.float32).view(np.int32), 0),
    )


@pytest.mark.parametrize("width", [1 << 20, 98816])
def test_visible_block_scores_match_candidate_block_scores(width):
    """The publish-from-maxima path equals the reduction over visible scores."""
    rng = np.random.default_rng(width)
    rows = 8
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    # Lengths never exceed the score width.
    lengths = np.minimum([0, 1, 7, 9, 65537, 154446, width - 3, width], width)
    lengths = lengths.astype(np.int32)
    blocks = -(-width // BLOCK)
    padded = np.pad(scores, ((0, 0), (0, blocks * BLOCK - width)))
    maxima = padded.reshape(rows, blocks, BLOCK).max(-1)
    # Blocks at or past a row's length may hold anything.
    maxima[np.arange(blocks)[None, :] * BLOCK >= lengths[:, None]] = np.nan
    result = visible_block_scores(
        jnp.asarray(maxima), jnp.asarray(lengths), block_size=BLOCK
    )
    np.testing.assert_array_equal(
        np.asarray(result).view(np.int32),
        _reference(scores, lengths).astype(np.float32).view(np.int32),
    )
