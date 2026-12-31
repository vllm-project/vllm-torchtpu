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
"""CPU tests: the dense-row plan, its all-keys split and the per-row KV
positions against plain NumPy references on random ragged batches."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.sparse import causal_dense

TOPK = 64


def _batch(rng, num_tokens, max_num_seqs, q_lens):
    """Rows of sequences with `q_lens` new tokens at random positions; each
    row selects every causal key, a random subset of them, or (rarely) drops
    key 0 of an otherwise full selection."""
    cu = np.zeros(max_num_seqs + 1, np.int32)
    cu[1 : len(q_lens) + 1] = np.cumsum(q_lens)
    cu[len(q_lens) + 1 :] = cu[len(q_lens)]
    starts = rng.integers(0, 3 * TOPK, len(q_lens))
    topk = np.full((num_tokens, TOPK), -1, np.int32)
    r = 0
    for start, n in zip(starts, q_lens):
        for p in range(start, start + n):
            keys = np.arange(p + 1)
            if p + 1 > TOPK or rng.random() < 0.1:
                keys = np.sort(rng.choice(p + 1, min(p + 1, TOPK), replace=False))
            topk[r, : len(keys)] = keys
            r += 1
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[: len(q_lens)] = starts + np.asarray(q_lens)
    return topk, cu, seq_lens


def _reference_plan(topk, kv_lens, cu, token_end, chunk, align, max_keys):
    """`plan_dense_rows`' contract, row by row."""
    num_tokens = topk.shape[0]
    max_num_seqs = cu.shape[0] - 1
    seq = np.searchsorted(cu[1:], np.arange(num_tokens), side="right")
    q_lens = np.diff(cu)
    row_max = topk.max(axis=1)
    if max_keys:
        qualifies = (row_max >= 0) & (row_max < max_keys)
    else:
        qualifies = (kv_lens > 0) & (row_max == kv_lens - 1)
    real = np.arange(num_tokens) < token_end
    qualifies &= q_lens[np.minimum(seq, max_num_seqs - 1)] >= (
        causal_dense.DENSE_MIN_SEQ_ROWS
    )
    sparse_end = []
    dense = np.zeros(num_tokens, bool)
    for c0 in range(0, num_tokens, chunk):
        c1 = min(c0 + chunk, num_tokens)
        bad = [r for r in range(c0, c1) if real[r] and not qualifies[r]]
        end = min(c0 + -(-(bad[-1] + 1 - c0) // align) * align, c1) if bad else c0
        sparse_end.append(end)
        dense[end:c1] = real[end:c1]
    first = np.zeros(max_num_seqs, np.int64)
    num = np.zeros(max_num_seqs, np.int64)
    bound = np.zeros(max_num_seqs, np.int64)
    consistent = True
    for s in range(max_num_seqs):
        rows = np.flatnonzero(dense & (seq == s))
        if not len(rows):
            continue
        consistent &= rows[-1] - rows[0] + 1 == len(rows)
        if max_keys:
            b = (row_max[rows] - rows).max() + 1
        else:
            off = kv_lens[rows] - rows
            consistent &= off.min() == off.max()
            b = off.min()
        first[s], num[s], bound[s] = rows[0], len(rows), b + rows[0]
    if not consistent:
        ends = [min(c0 + chunk, num_tokens) for c0 in range(0, num_tokens, chunk)]
        return np.array(ends), first * 0, num * 0, bound * 0
    return np.array(sparse_end), first, num, bound


CASES = [
    (1024, 32, [1] * 15 + [700]),
    (1024, 32, [1] * 3 + [300, 400]),
    (512, 16, [0, 129, 0, 200]),
    (520, 8, [10, 250]),
    (2048, 256, [1] * 31 + [1500]),
    (512, 16, [1, 1, 1]),
    (512, 16, [1, 100, 120, 200]),
]


@pytest.mark.parametrize("num_tokens,max_num_seqs,q_lens", CASES)
@pytest.mark.parametrize("max_keys", [0, 4 * TOPK])
@pytest.mark.parametrize("seed", [0, 1])
def test_plan_dense_rows_matches_reference(
    num_tokens, max_num_seqs, q_lens, max_keys, seed
):
    rng = np.random.default_rng(seed)
    topk, cu, _ = _batch(rng, num_tokens, max_num_seqs, q_lens)
    kv_lens = (topk != -1).sum(axis=1).astype(np.int32)
    token_end = int(cu[-1])
    got = causal_dense.plan_dense_rows(
        jnp.asarray(topk),
        jnp.asarray(kv_lens),
        jnp.asarray(cu),
        jnp.int32(token_end),
        chunk_size=256,
        row_align=8,
        max_keys=max_keys,
    )
    want = _reference_plan(topk, kv_lens, cu, token_end, 256, 8, max_keys)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(np.asarray(g), w)


@pytest.mark.parametrize("num_tokens,max_num_seqs,q_lens", CASES)
@pytest.mark.parametrize("seed", [0, 1])
def test_split_all_keys_rows(num_tokens, max_num_seqs, q_lens, seed):
    """The leading rows attend every key below the run's bound, the rest keep
    the masked plan, and together they are the run."""
    rng = np.random.default_rng(seed)
    topk, cu, _ = _batch(rng, num_tokens, max_num_seqs, q_lens)
    kv_lens = (topk != -1).sum(axis=1).astype(np.int32)
    plan = causal_dense.plan_dense_rows(
        jnp.asarray(topk),
        jnp.asarray(kv_lens),
        jnp.asarray(cu),
        jnp.int32(cu[-1]),
        chunk_size=256,
        row_align=8,
        max_keys=4 * TOPK,
    )
    _, first, num, bound = (np.asarray(x) for x in plan)
    n_all, rest_first, rest_num, rest_bound = (
        np.asarray(x)
        for x in causal_dense.split_all_keys_rows(
            jnp.asarray(topk), jnp.asarray(kv_lens), *plan[1:]
        )
    )
    np.testing.assert_array_equal(n_all + rest_num, num)
    np.testing.assert_array_equal(rest_first, first + n_all)
    np.testing.assert_array_equal(rest_bound, bound + n_all)
    for s in np.flatnonzero(num):
        for i in range(num[s]):
            r = first[s] + i
            keys = topk[r][topk[r] >= 0]
            leading = i < n_all[s]
            if leading:  # every key below the row's bound
                np.testing.assert_array_equal(np.sort(keys), np.arange(bound[s] + i))
        # The first row past the leading run does not select every key below
        # its bound.
        if n_all[s] < num[s]:
            r = first[s] + n_all[s]
            keys = np.sort(topk[r][topk[r] >= 0])
            assert not np.array_equal(keys, np.arange(bound[s] + n_all[s]))


@pytest.mark.parametrize("num_tokens,max_num_seqs,q_lens", CASES)
def test_row_positions_match_searchsorted(num_tokens, max_num_seqs, q_lens):
    rng = np.random.default_rng(2)
    _, cu, seq_lens = _batch(rng, num_tokens, max_num_seqs, q_lens)
    tok, seq_id, pos, valid = (
        np.asarray(x)
        for x in kv_cache_utils._row_positions(
            num_tokens, jnp.asarray(seq_lens), jnp.asarray(cu)
        )
    )
    want_seq = np.minimum(
        np.searchsorted(cu[1:], np.arange(num_tokens), side="right"), max_num_seqs - 1
    )
    q_len = cu[want_seq + 1] - cu[want_seq]
    np.testing.assert_array_equal(tok, np.arange(num_tokens))
    np.testing.assert_array_equal(seq_id, want_seq)
    np.testing.assert_array_equal(
        pos, seq_lens[want_seq] - q_len + np.arange(num_tokens) - cu[want_seq]
    )
    np.testing.assert_array_equal(valid, np.arange(num_tokens) < cu[-1])


@pytest.mark.parametrize("row", [0, 100, 512, 1000, 2048])
def test_run_tile_cut_keeps_tiles(row):
    """Cutting runs at `run_tile_cut` splits them on their own tile grid."""
    tq = 128
    first = jnp.asarray([0, 3, 509, 1000, 700, 9], jnp.int32)
    end = jnp.asarray([0, 900, 1600, 1001, 2000, 9], jnp.int32)
    cut = np.asarray(causal_dense.run_tile_cut(first, end, row, tq))
    first, end = np.asarray(first), np.asarray(end)
    assert ((cut >= first) & (cut <= end)).all()
    assert ((cut <= row) | (cut == first)).all()
    tile0 = first // 8 * 8
    on_grid = (cut - tile0) % tq == 0
    np.testing.assert_array_equal(on_grid | (cut == first) | (cut == end), True)
    # The cut is the last grid point at or below the row (within the run).
    want = np.clip(tile0 + np.maximum(row - tile0, 0) // tq * tq, first, end)
    np.testing.assert_array_equal(cut, want)
