# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Candidate pair unions: segments, repeats, invalid IDs, page validity."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.candidates import (
    _canonical_candidate_blocks_ref,
)

CACHE_PAGES = 5000


def _expected(candidates, table, block, width, page_size):
    rows, _, per_query = candidates.shape
    blocks = -(-width // block)
    per_page, parts = max(1, page_size // block), max(1, block // page_size)
    ids = np.full((rows, 2 * per_query), -1)
    physical = np.full((rows, 2 * per_query * parts), -1)
    counts = np.zeros((rows, 3), np.int32)

    def page(r, column):
        p = table[r, column] if 0 <= column < table.shape[1] else -1
        return p if 0 <= p < CACHE_PAGES else -1

    def fragments(r, b):
        if parts == 1:
            p = page(r, b // per_page)
            return [p * per_page + b % per_page if p >= 0 else -1]
        return [page(r, b * parts + part) for part in range(parts)]

    for r in range(rows):
        listed = []
        for q in range(2):
            keep = set()
            for b in candidates[r, q]:
                if not 0 <= b < blocks:
                    continue
                frags = fragments(r, b)
                needed = [
                    b * block + p * min(block, page_size) < width for p in range(parts)
                ]
                if all(f >= 0 or not n for f, n in zip(frags, needed)):
                    keep.add(int(b))
            listed.append(keep)
        segments = [sorted(listed[0] - listed[1]), sorted(listed[0] & listed[1])]
        segments.append(sorted(listed[1] - listed[0]))
        union = [b for s in segments for b in s]
        counts[r] = [len(s) for s in segments]
        ids[r, : len(union)] = union
        for slot, b in enumerate(union):
            physical[r, slot * parts : (slot + 1) * parts] = fragments(r, b)
    return ids, physical, counts


@pytest.mark.parametrize(
    "rows,per_query,blocks,table_columns,page_size,block,repeats,idle",
    [
        (16, 2048, 131072, 4096, 256, 8, False, 0),  # Decode: 1M-token contexts.
        (16, 2048, 131072, 4096, 256, 8, True, 0),
        (4, 128, 2000, 70, 8, 16, True, 0),  # Blocks spanning two pages.
        (3, 64, 300, 40, 256, 8, False, 0),
        (20, 100, 5000, 70, 256, 8, True, 12),  # Idle trailing pairs, odd count.
    ],
)
def test_candidate_union(
    rows, per_query, blocks, table_columns, page_size, block, repeats, idle
):
    rng = np.random.default_rng(rows * per_query + block)
    candidates = np.stack(
        [
            np.stack(
                [rng.choice(blocks + 50, per_query, replace=repeats) for _ in range(2)]
            )
            for _ in range(rows)
        ]
    ).astype(np.int32)
    candidates[rng.random(candidates.shape) < 0.05] = -1
    shared = rng.random((rows, per_query)) < 0.6
    candidates[:, 1][shared] = candidates[:, 0][shared]
    candidates[rows - idle :] = -1
    table = rng.integers(0, CACHE_PAGES, (rows, table_columns)).astype(np.int32)
    table[rng.random(table.shape) < 0.02] = -1
    width = blocks * block
    result = _canonical_candidate_blocks_ref(
        jnp.asarray(candidates),
        jnp.asarray(table),
        block,
        width,
        CACHE_PAGES,
        page_size,
    )
    for got, want in zip(result, _expected(candidates, table, block, width, page_size)):
        np.testing.assert_array_equal(np.asarray(got), want)
