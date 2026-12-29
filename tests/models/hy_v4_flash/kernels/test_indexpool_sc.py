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
"""The SparseCore IndexPool group selection against a NumPy sort."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.models.hy_v4_flash.kernels import indexpool_sc

WIDTH = 128
TOKENS = 80


def _sortable(scores):
    bits = scores.view(np.int32)
    return np.where(bits < 0, bits ^ np.int32(0x7FFFFFFF), bits).astype(np.int32)


def _reference(scores, upper, budget):
    """A row's bits: its best `budget` visible groups (ties to the lower
    group) and its own, or every visible group within the budget."""
    out = np.zeros(WIDTH, np.uint32)
    if upper > budget:
        order = np.lexsort((np.arange(upper), -scores[:upper].astype(np.float64)))
        keep = order[:budget].tolist()
    else:
        keep = list(range(upper))
    for g in keep + [upper]:
        out[g // 32] |= np.uint32(1) << np.uint32(g % 32)
    return out.view(np.int32)


def _rows(rng, groups, budget):
    scores = (rng.standard_normal((TOKENS, groups)) * 3).astype(np.float32)
    upper = rng.integers(budget + 1, groups, TOKENS).astype(np.int32)
    upper[:4] = [groups - 1, budget, 3, 0]  # the last group; within budget
    scores[4] = 1.0  # all ties
    scores[5, 100:400] = scores[5, 7]  # ties across the k-th score
    scores[6] = -np.abs(scores[6])
    upper[7] = budget + 1  # one over
    return scores, upper


@pytest.mark.tpu_test
@pytest.mark.parametrize(("first", "end"), [(0, 1), (0, 8), (3, 48), (5, 77)])
@pytest.mark.parametrize(("groups", "budget"), [(2560, 511), (512, 7)])
# None: two rows of keys where they fit; 1: one row's, as at long contexts.
@pytest.mark.parametrize("buffers", [None, 1])
def test_select_words_matches_a_sort(first, end, groups, budget, buffers):
    sc_info = get_sparse_core_info()  # not at collection: it claims the TPU
    if sc_info is None:
        pytest.skip("needs SparseCores")
    rng = np.random.default_rng(end)
    scores, upper = _rows(rng, groups, budget)
    # Rows are the tokens from `first` to `end` but every fifth.
    token = np.arange(TOKENS)
    is_row = (token >= first) & (token < end) & (token % 5 != 4)
    head = np.zeros(indexpool_sc.META_HEAD, np.int32)
    head[:2] = [first, end]
    meta = np.concatenate([head, np.where(is_row, upper, -1)]).astype(np.int32)
    # Whatever lies at or past a row's visible groups is ignored; the keys
    # may have more rows than the tokens.
    keys = np.where(
        np.arange(groups)[None] < upper[:, None], _sortable(scores), 12345
    ).astype(np.int32)
    keys = np.concatenate([keys, np.zeros((16, groups), np.int32)])
    fn = jax.jit(
        functools.partial(
            indexpool_sc.select_words,
            width=WIDTH,
            budget=budget,
            sc_info=sc_info,
            buffers=buffers,
        )
    )
    out = np.asarray(fn(jnp.asarray(keys.view(np.float32)[:, None]), jnp.asarray(meta)))
    assert out.shape == (TOKENS, 1, WIDTH)
    for t in np.flatnonzero(is_row):
        np.testing.assert_array_equal(
            out[t, 0], _reference(scores[t], upper[t], budget), err_msg=f"row {t}"
        )


def test_fits_counts_one_or_two_rows_of_keys():
    class Info:
        num_subcores = 16

    def fits(context, buffers):
        groups = context // 4 + 128
        gk = -(-groups // 512) * 512
        return indexpool_sc.fits(gk, context // 128, 1024, Info, buffers=buffers)

    assert fits(32_768, 2) and fits(65_536, 2)
    assert not fits(131_072, 2) and fits(131_072, 1)
    assert not fits(262_144, 1)
