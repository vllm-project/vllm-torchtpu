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
"""TPU_DCP_INDEXER_BITMASK_TC: the TensorCore DCP winner bitmasks equal the
SparseCore kernel's word for word (every word a consumer reads) and a numpy
reference of the selection rule, on score sets built to hit each branch."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import (
    KEY_NEG_INF,
    MONO_MASK,
    sparsecore_topk_dcp_bitmask,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.dcp_tc_bitmask import (
    tc_bitmask_fits,
    tc_topk_dcp_bitmask,
)

K = 2048


def _slot_words(b):
    return -(-b * K // 32 // 1024) * 1024


def _scores(kind, b, dcp, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((dcp, b, K)).astype(np.float32)
    if kind == "ties":  # a coarse grid: ties straddle the threshold
        s = np.round(s * 4) / 4
    elif kind == "short":
        # -inf tails: token 0 keeps 1..k candidates (200 a rank), token 1
        # exactly k (k / dcp a rank), token 2 more than k after a ragged cut,
        # and the last token none.
        s[:, 0, 200:] = -np.inf
        if b > 1:
            s[:, 1, K // dcp :] = -np.inf
        if b > 2:
            s[dcp // 2 :, 2, 1000:] = -np.inf
        if b > 3:
            s[:, -1, :] = -np.inf
    elif kind == "zeros":  # most scores exactly +0.0 or -0.0
        s = np.where(rng.random(s.shape) < 0.9, np.float32(0.0), s)
        s = np.where(rng.random(s.shape) < 0.5, -s, s)
    elif kind == "wide":  # keys of both signs across many binades
        s = s * np.exp(rng.uniform(-60, 60, s.shape)).astype(np.float32)
    elif kind == "nan":
        bits = s.view(np.int32)
        bits[rng.random(s.shape) < 0.01] = np.int32(0x7FC00001)
        bits[rng.random(s.shape) < 0.01] = np.int32(-4194303)
    return s.reshape(-1)


def _reference(scores, b, dcp, slot_words):
    x = scores.view(np.int32)
    key = (x ^ ((x >> 31) & np.int32(MONO_MASK))).reshape(dcp, b, K)
    out = np.zeros((dcp, slot_words), np.int64)
    for t in range(b):
        c = key[:, t, :].reshape(-1)
        sel = c > KEY_NEG_INF
        if sel.sum() > K:
            thresh = np.sort(c)[::-1][K - 1]
            sel = c > thresh
            sel[np.nonzero(c == thresh)[0][: K - sel.sum()]] = True
        for r, row in enumerate(sel.reshape(dcp, K)):
            bits = row.reshape(K // 512, 32, 16).astype(np.int64)
            words = (bits << np.arange(32)[None, :, None]).sum(1).reshape(-1)
            out[r, t * (K // 32) : (t + 1) * (K // 32)] = words
    return out.astype(np.uint32).view(np.int32)


def _bitmasks(fn, scores, b, dcp, slot_words):
    out = fn(jnp.asarray(scores), K, num_rows=b, dcp_size=dcp, slot_words=slot_words)
    return np.asarray(out).reshape(dcp, slot_words)


@pytest.mark.tpu_test
@pytest.mark.parametrize("dcp", [2, 4, 8])
@pytest.mark.parametrize("b", [1, 4, 12, 16])
@pytest.mark.parametrize("kind", ["normal", "ties", "short", "zeros", "wide", "nan"])
def test_tc_bitmask_matches_sparsecore_and_reference(b, kind, dcp):
    slot_words = _slot_words(b)
    scores = _scores(kind, b, dcp)
    tc = _bitmasks(tc_topk_dcp_bitmask, scores, b, dcp, slot_words)
    used = b * K // 32
    want = _reference(scores, b, dcp, slot_words)[:, :used]
    np.testing.assert_array_equal(tc[:, :used], want)
    assert not tc[:, used:].any()
    # Positive control: one flipped winner bit fails the comparison.
    bad = tc[:, :used].copy()
    bad[dcp - 1, used - 1] ^= 1
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(bad, want)
    if pltpu.get_tpu_info().sparse_core is not None:
        sc = _bitmasks(sparsecore_topk_dcp_bitmask, scores, b, dcp, slot_words)
        np.testing.assert_array_equal(tc[:, :used], sc[:, :used])


def test_short_scores_hit_each_candidate_count():
    """The `short` set holds a token with 1..k candidates, one with exactly k,
    one with more than k and an empty one (the `keep_all` and threshold
    branches), at every DCP size."""
    for dcp in (2, 4, 8):
        s = _scores("short", 16, dcp).reshape(dcp, 16, K)
        n = np.isfinite(s).sum(axis=(0, 2))
        assert 0 < n[0] < K and n[1] == K and n[2] > K and n[-1] == 0, (dcp, n[:3])


def test_tc_bitmask_takes_decode_buckets_only():
    assert tc_bitmask_fits(1, 8, K, _slot_words(1))
    assert tc_bitmask_fits(12, 8, K, _slot_words(12))
    assert tc_bitmask_fits(16, 2, K, _slot_words(16))
    assert not tc_bitmask_fits(17, 8, K, _slot_words(17))
    assert not tc_bitmask_fits(12, 6, K, _slot_words(12))
    assert not tc_bitmask_fits(12, 16, K, _slot_words(12))
