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
"""Transposed ``select_bias`` kernel vs the row kernel, compiled by Mosaic.

Both select on the same f32 ``scores + bias`` with the same tie rule, so ids
and weights must agree bit for bit at every prefill bucket.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels import router_topk as rt

pytestmark = pytest.mark.tpu_test

EXPERTS = 256
TOPK = 8


def _row_kernel(scores, bias):
    rows, n = scores.shape
    block = min(rt.MAX_BLOCK_ROWS, rows)
    return pl.pallas_call(
        functools.partial(rt._select_bias_kernel, topk=TOPK, n=n),
        grid=(pl.cdiv(rows, block),),
        in_specs=[
            pl.BlockSpec((block, n), lambda i: (i, 0)),
            pl.BlockSpec((1, n), lambda i: (0, 0)),
        ],
        out_specs=[pl.BlockSpec((block, TOPK), lambda i: (i, 0))] * 2,
        out_shape=[
            jax.ShapeDtypeStruct((rows, TOPK), jnp.float32),
            jax.ShapeDtypeStruct((rows, TOPK), jnp.int32),
        ],
    )(scores, bias.reshape(1, n))


@pytest.mark.parametrize("rows", [512, 1024, 2048, 2560, 3072, 3584, 4096])
def test_transposed_kernel_matches_row_kernel_bitwise(rows):
    rng = np.random.default_rng(rows)
    logits = rng.standard_normal((rows, EXPERTS), dtype=np.float32) * 1.5
    scores = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    scores[-37:] = 0.5  # padded rows: every score tied
    scores[1, 10:30] = 0.75  # a tie across the top-k boundary
    scores[4 : rows // 8] = np.round(scores[4 : rows // 8] * 64) / 64
    bias = (rng.standard_normal(EXPERTS, dtype=np.float32) * 0.05).astype(np.float32)
    s, b = jnp.asarray(scores), jnp.asarray(bias)
    assert rt._t_block(rows, EXPERTS) is not None
    got = jax.jit(lambda s, b: rt.select_bias(s, b, TOPK))(s, b)
    want = jax.jit(_row_kernel)(s, b)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(
            np.asarray(g).view(np.uint32), np.asarray(w).view(np.uint32)
        )
