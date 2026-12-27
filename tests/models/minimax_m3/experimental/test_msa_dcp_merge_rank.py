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
"""`msa_dcp._merge_kernel_rank_t` (the fused DCP-2 decode call's candidate
merge) picks exactly `_merge_kernel_t`'s and `merge_candidates`' selection,
ties and missing candidates included (Pallas interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from test_dcp_merge_lane_select import _candidates

from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

TOPK = 16


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


def _run(kernel, c):
    rows = c.shape[1]

    def body(c_ref, o_ref):
        kernel(c_ref, o_ref, topk=TOPK)

    return np.asarray(
        pl.pallas_call(
            body,
            out_shape=jax.ShapeDtypeStruct((rows, TOPK), jnp.int32),
            interpret=True,
        )(c)
    )


@pytest.mark.parametrize("rows", [8, 32, 96])
@pytest.mark.parametrize(
    "ties,missing", [(False, 0.0), (True, 0.0), (True, 0.3), (False, 1.0)]
)
def test_rank_merge_matches_sequential(rows, ties, missing):
    rng = np.random.default_rng(rows + int(ties) * 3 + int(missing * 10))
    c = _candidates(rng, 2, rows, TOPK, ties, missing)
    want = _run(msa_dcp._merge_kernel_t, c)
    np.testing.assert_array_equal(_run(msa_dcp._merge_kernel_rank_t, c), want)
    np.testing.assert_array_equal(np.asarray(msa_dcp.merge_candidates(c, TOPK)), want)
