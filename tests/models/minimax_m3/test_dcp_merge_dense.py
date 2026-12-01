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
"""`msa_dcp._merge_kernel_dense` (the fused DCP decode call's candidate
merge) returns exactly `merge_candidates`' and `_merge_kernel`'s selection,
in Pallas interpret mode."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

TOPK = 16


def _candidates(rng, dcp, rows, ties, missing):
    """[dcp, rows, 2 * topk]: rank r holds blocks = r mod dcp; scores with
    ties and -inf (missing) candidates, blocks -1 where missing."""
    scores = rng.standard_normal((dcp, rows, TOPK)).astype(np.float32)
    if ties:
        scores = np.round(scores * 2) / 2
    blocks = np.empty((dcp, rows, TOPK), np.int32)
    for r in range(dcp):
        for t in range(rows):
            blocks[r, t] = rng.choice(4096, TOPK, replace=False) * dcp + r
    miss = rng.random((dcp, rows, TOPK)) < missing
    scores[miss] = -np.inf
    blocks[miss] = -1
    return msa_dcp.pack_candidates(jnp.asarray(scores), jnp.asarray(blocks))


def _run(kernel, c):
    dcp, rows, width = c.shape
    return pl.pallas_call(
        functools.partial(kernel, topk=TOPK),
        out_shape=jax.ShapeDtypeStruct((rows, width // 2), jnp.int32),
        interpret=True,
    )(c)


@pytest.mark.parametrize("dcp", [2, 4])
@pytest.mark.parametrize("rows", [8, 24, 32, 128])
@pytest.mark.parametrize(
    "ties,missing", [(False, 0.0), (True, 0.0), (True, 0.3), (False, 1.0)]
)
def test_dense_merge_matches(dcp, rows, ties, missing):
    seed = dcp * 1000 + rows * 7 + int(ties) + int(missing * 10)
    c = _candidates(np.random.default_rng(seed), dcp, rows, ties, missing)
    got = np.asarray(_run(msa_dcp._merge_kernel_dense, c))
    np.testing.assert_array_equal(got, np.asarray(msa_dcp.merge_candidates(c, TOPK)))
    np.testing.assert_array_equal(got, np.asarray(_run(msa_dcp._merge_kernel, c)))


def test_dense_merge_two_head_groups():
    """Two heads' candidates side by side (``G = 2``): each group's slots."""
    rng = np.random.default_rng(5)
    a, b = (_candidates(rng, 2, 24, True, 0.3) for _ in range(2))
    c = jnp.concatenate([a, b], axis=2)
    got = np.asarray(_run(msa_dcp._merge_kernel_dense, c))
    want = np.concatenate(
        [np.asarray(msa_dcp.merge_candidates(x, TOPK)) for x in (a, b)], axis=1
    )
    np.testing.assert_array_equal(got, want)
