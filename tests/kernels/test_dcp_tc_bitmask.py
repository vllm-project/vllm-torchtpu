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

pytestmark = pytest.mark.tpu_test

DCP, K = 8, 2048


def _slot_words(b):
    return -(-b * K // 32 // 1024) * 1024


def _scores(kind, b, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((DCP, b, K)).astype(np.float32)
    if kind == "ties":  # a coarse grid: ties straddle the threshold
        s = np.round(s * 4) / 4
    elif kind == "short":  # -inf tails, a token with <= k candidates, an empty one
        s[:, 0, 300:] = -np.inf
        s[3:, 1 % b, 1000:] = -np.inf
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


def _reference(scores, b, slot_words):
    x = scores.view(np.int32)
    key = (x ^ ((x >> 31) & np.int32(MONO_MASK))).reshape(DCP, b, K)
    out = np.zeros((DCP, slot_words), np.int64)
    for t in range(b):
        c = key[:, t, :].reshape(-1)
        sel = c > KEY_NEG_INF
        if sel.sum() > K:
            thresh = np.sort(c)[::-1][K - 1]
            sel = c > thresh
            sel[np.nonzero(c == thresh)[0][: K - sel.sum()]] = True
        for r, row in enumerate(sel.reshape(DCP, K)):
            bits = row.reshape(K // 512, 32, 16).astype(np.int64)
            words = (bits << np.arange(32)[None, :, None]).sum(1).reshape(-1)
            out[r, t * (K // 32) : (t + 1) * (K // 32)] = words
    return out.astype(np.uint32).view(np.int32)


@pytest.mark.parametrize("b", [4, 12, 16])
@pytest.mark.parametrize("kind", ["normal", "ties", "short", "zeros", "wide", "nan"])
def test_tc_bitmask_matches_sparsecore_and_reference(b, kind):
    if pltpu.get_tpu_info().sparse_core is None:
        pytest.skip("needs SparseCore")
    slot_words = _slot_words(b)
    scores = _scores(kind, b)
    tc = np.asarray(
        tc_topk_dcp_bitmask(
            jnp.asarray(scores), K, num_rows=b, dcp_size=DCP, slot_words=slot_words
        )
    ).reshape(DCP, slot_words)
    sc = np.asarray(
        sparsecore_topk_dcp_bitmask(
            jnp.asarray(scores), K, num_rows=b, dcp_size=DCP, slot_words=slot_words
        )
    ).reshape(DCP, slot_words)
    used = b * K // 32
    np.testing.assert_array_equal(
        tc[:, :used], _reference(scores, b, slot_words)[:, :used]
    )
    np.testing.assert_array_equal(tc[:, :used], sc[:, :used])
    assert not tc[:, used:].any()


def test_tc_bitmask_takes_decode_buckets_only():
    assert tc_bitmask_fits(12, DCP, K, _slot_words(12))
    assert tc_bitmask_fits(16, DCP, K, _slot_words(16))
    assert not tc_bitmask_fits(17, DCP, K, _slot_words(17))
    assert not tc_bitmask_fits(12, 6, K, _slot_words(12))
    assert not tc_bitmask_fits(12, 16, K, _slot_words(12))
