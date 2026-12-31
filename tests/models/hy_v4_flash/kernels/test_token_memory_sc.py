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
"""Hy4-Flash DFly's token memory search on the SparseCores, against a host
search."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.models.hy_v4_flash.kernels import token_memory_sc

pytestmark = pytest.mark.tpu_test

MIN_N, MAX_N, LENGTH = 2, 8, 13


def _reference(row, anchor, tail=()):
    """(tokens, match, valid): the continuation after the latest earlier end
    (before `anchor`) of the longest suffix (MIN_N..MAX_N tokens) of the
    row's text up to `anchor` followed by `tail`."""
    text = list(row[: anchor + 1]) + list(tail)
    for n in range(MAX_N, MIN_N - 1, -1):
        if len(text) < n:
            continue
        key = text[-n:]
        for end in range(anchor - 1, n - 2, -1):
            if list(row[end - n + 1 : end + 1]) == key:
                valid = min(anchor - end, LENGTH)
                return list(row[end + 1 : end + 1 + valid]), n, valid
    return [], 0, 0


@pytest.mark.parametrize("tail", [0, 7])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("row_len", [token_memory_sc.CHUNK, 3 * token_memory_sc.CHUNK])
def test_lookup_matches_the_host_search(seed, row_len, tail):
    info = get_sparse_core_info()
    if info is None:
        pytest.skip("needs a SparseCore")
    rng = np.random.default_rng(seed)
    slots, rows = 40, 37  # more requests than workers: some take two
    history = np.full((slots + 1, row_len), -1, np.int32)
    anchors, slot_ids = [], rng.permutation(slots)[:rows]
    for i, slot in enumerate(slot_ids):
        # Short rows, rows across chunks and rows to the end; a small
        # vocabulary repeats n-grams of every length.
        n = [1, 5, 300, row_len // 2 + 7, row_len][i % 5]
        history[slot, :n] = rng.integers(0, 3 + i % 4, size=n)
        anchors.append(n - 1)
    # Tails continuing the text: random, or copied from after an earlier
    # position so that long suffixes recur.
    tails = rng.integers(0, 4, size=(rows, tail)).astype(np.int32)
    for i, slot in enumerate(slot_ids):
        if i % 2 and anchors[i] > 2 * tail:
            start = int(rng.integers(0, anchors[i] - tail))
            tails[i] = history[slot, start : start + tail]
    # Each query continues the text with its own number of tail tokens.
    used = rng.integers(0, tail + 1, size=rows).astype(np.int32)
    tokens, match, valid = token_memory_sc.token_memory_lookup(
        jnp.asarray(history),
        jnp.asarray(slot_ids, jnp.int32),
        jnp.asarray(anchors, jnp.int32),
        min_n=MIN_N,
        max_n=MAX_N,
        length=LENGTH,
        sc_info=info,
        tail=jnp.asarray(tails) if tail else None,
        tail_len=jnp.asarray(used) if tail else None,
    )
    tokens, match, valid = map(np.asarray, (tokens, match, valid))
    for i, slot in enumerate(slot_ids):
        want, n, count = _reference(history[slot], anchors[i], tails[i][: used[i]])
        assert (int(match[i]), int(valid[i])) == (n, count), i
        assert tokens[i, :count].tolist() == want, i


def test_lookup_refuses_rows_off_the_chunks():
    info = get_sparse_core_info()
    if info is None:
        pytest.skip("needs a SparseCore")
    with pytest.raises(ValueError, match="a multiple of"):
        token_memory_sc.token_memory_lookup(
            jnp.zeros((2, token_memory_sc.CHUNK + 16), jnp.int32),
            jnp.zeros(1, jnp.int32),
            jnp.zeros(1, jnp.int32),
            min_n=MIN_N,
            max_n=MAX_N,
            length=LENGTH,
            sc_info=info,
        )
