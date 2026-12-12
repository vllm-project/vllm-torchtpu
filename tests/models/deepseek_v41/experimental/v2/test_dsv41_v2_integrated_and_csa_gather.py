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

"""The attention layer's even query split across ranks and the SparseCore
top-k choice of `indexer_select._visible_top_k`."""

from __future__ import annotations

import jax.numpy as jnp

from vllm_torchtpu.models.deepseek_v41.experimental.v2 import (
    attention as v2_attn,
)
from vllm_torchtpu.models.deepseek_v41.experimental.v2 import indexer_select

# ==============================================================================
# v2/attention.py: _query_split
# ==============================================================================


class TestIntegratedEvenQuerySplit:
    """Verifies _query_split even part allocation across all token counts."""

    def test_query_split_formulas_and_properties(self):
        """_query_split(count, ranks) guarantees part is even and covers count."""
        test_counts = [1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 17, 31, 32, 64, 100]
        test_ranks = [1, 2, 4, 8]

        for ranks in test_ranks:
            for count in test_counts:
                part, padding = v2_attn._query_split(count, ranks)
                # 1. part is strictly even (TorchDynamo requirement)
                assert part % 2 == 0, (
                    f"part={part} not even for count={count}, ranks={ranks}"
                )
                # 2. padding is 2 * ranks
                assert padding == 2 * ranks
                # 3. total slots cover count
                assert ranks * part >= count
                # 4. total padding is bounded by 2 * ranks - 1
                assert 0 <= ranks * part - count < padding
                # 5. part formula matches manual ceil
                expected_part = ((count + 2 * ranks - 1) // (2 * ranks)) * 2
                assert part == expected_part


# ==============================================================================
# v2/indexer_select.py: _visible_top_k for decode batches
# ==============================================================================


class TestIntegratedAttentionKernelsDecode:
    """Decode batches of fewer than 16 rows take the SparseCore top-k."""

    def test_sparsecore_top_k_unpadded_decode_parts(self, monkeypatch):
        """`_visible_top_k` uses the SparseCore top-k for unordered short batches
        and the sort fallback otherwise."""
        scores_small = jnp.zeros((3, 2048), dtype=jnp.float32)
        lengths = jnp.array([100, 200, 300], dtype=jnp.int32)

        sc_called = []

        def mock_sc_top_k(scores, k, lengths_arg):
            sc_called.append((scores.shape, k, lengths_arg.shape))
            return jnp.zeros((scores.shape[0], k), dtype=jnp.int32)

        monkeypatch.setattr(indexer_select, "_sparsecore_top_k", mock_sc_top_k)

        # 1. Fewer than 16 rows, unordered: the SparseCore top-k
        out_sc = indexer_select._visible_top_k(
            scores_small, 64, bound=jnp.max(lengths), lengths=lengths, unordered=True
        )
        assert len(sc_called) == 1
        assert sc_called[0] == ((3, 2048), 64, (3,))
        assert out_sc.shape == (3, 64)

        # 2. Fallback path when unordered=False
        out_fallback = indexer_select._visible_top_k(
            scores_small, 64, bound=jnp.max(lengths), lengths=None, unordered=False
        )
        assert out_fallback.shape == (3, 64)
