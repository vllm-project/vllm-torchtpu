# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streaming top-k against an exact NumPy top-k."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.index_selection import streaming_topk


@pytest.mark.parametrize("unordered", [False, True])
def test_wide_rows_select_the_exact_top_k(unordered):
    if jax.default_backend() != "tpu":
        pytest.skip("Streaming top-k runs on SparseCore")
    rows, width, k = 16, 1048576, 512
    rng = np.random.default_rng(1)
    # Distinct scores, so the top-k set is unique; ragged and empty rows.
    scores = rng.permutation(rows * width).reshape(rows, width).astype(np.float32)
    lengths = rng.integers(k + 1, 400_000, rows).astype(np.int32)
    lengths[:3] = (0, 300, width)
    selected = np.asarray(
        streaming_topk.streaming_topk(
            jnp.asarray(scores),
            valid_lengths=jnp.asarray(lengths),
            k=k,
            exclude_neg_inf=True,
            unordered=unordered,
            reconstruct_threshold=4 * k,
        )
    )
    for row, length in enumerate(lengths):
        ids = selected[row][selected[row] >= 0]
        expected = np.argsort(-scores[row, :length], kind="stable")[: min(k, length)]
        if unordered:
            ids = np.sort(ids)
        np.testing.assert_array_equal(ids, np.sort(expected))


def test_prefill_tile_rows_and_in_kernel_visit_order():
    """A 256-row prefill tile: each subcore runs eight rows back to back, so
    every row after its first starts from the previous row's prefetch. Empty,
    one-block and many-block rows; the in-kernel visit order must give the
    operand's selections in the same order."""
    if jax.default_backend() != "tpu":
        pytest.skip("Streaming top-k runs on SparseCore")
    rows, width, k, block = 256, 262144, 512, 8192
    rng = np.random.default_rng(2)
    # Distinct within each row (exact in float32), so each top-k set is unique.
    scores = np.stack([rng.permutation(width) for _ in range(rows)]).astype(np.float32)
    lengths = rng.integers(k + 1, width, rows).astype(np.int32)
    lengths[::7] = 0
    lengths[1::7] = rng.integers(k + 1, block, len(lengths[1::7]))
    lengths[2::7] = rng.integers(1, k, len(lengths[2::7]))
    run = functools.partial(
        streaming_topk.streaming_topk,
        jnp.asarray(scores),
        valid_lengths=jnp.asarray(lengths),
        k=k,
        block_size=block,
        exclude_neg_inf=True,
        unordered=True,
        reconstruct_threshold=4 * k,
    )
    from_operand = np.asarray(run())
    np.testing.assert_array_equal(np.asarray(run(order_in_kernel=True)), from_operand)
    for row, length in enumerate(lengths):
        ids = np.sort(from_operand[row][from_operand[row] >= 0])
        expected = np.argsort(-scores[row, :length], kind="stable")[: min(k, length)]
        np.testing.assert_array_equal(ids, np.sort(expected))
