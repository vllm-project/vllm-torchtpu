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
"""The decode residual mixture's packed sublane sums in interpret mode."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel

pytestmark = pytest.mark.cpu_test


def _sublane_tree(values):
    """The sublane sum's FP32 additions in order: rows k and k + 4,
    then 2 apart, then 1 apart."""
    pairs = [values[k] + values[k + 4] for k in range(4)]
    return (pairs[0] + pairs[2]) + (pairs[1] + pairs[3])


@pytest.mark.parametrize("hidden", [7168, 1152, 256])
def test_block_sublane_sums_match_the_sublane_tree(hidden):
    """Every block's sum is bitwise the tree's, on values whose sums
    depend on the order."""
    rng = np.random.default_rng(hidden)
    scale = np.exp(rng.uniform(-8, 8, (8, hidden)))
    values = (rng.standard_normal((8, hidden)) * scale).astype(np.float32)
    tiles = -(-hidden // 1024)

    def kernel(values_ref, out_ref):
        sums = decode_megakernel._block_sublane_sums(values_ref[...])
        for index, tile in enumerate(sums):
            out_ref[index] = tile

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((tiles, 8, 128), jnp.float32),
        interpret=True,
    )(values)
    got = np.asarray(out).reshape(-1)[:hidden]
    want = _sublane_tree(values)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
    # The order shows in these values.
    assert not np.array_equal(want, values.sum(axis=0, dtype=np.float32))


@pytest.mark.parametrize("rows", [3, 8])
def test_relaxed_mixture_rows_land_in_their_rows(rows):
    """The packed sums' strided stores and block reads put each row's
    mixture where the one-row mixture puts it."""
    hidden, active = 1152, 5
    rng = np.random.default_rng(rows)
    blocks = rng.standard_normal((rows, 8, hidden)).astype(np.float32)
    prefix = rng.standard_normal((rows, hidden)).astype(np.float32)
    folded = rng.standard_normal((1, hidden)).astype(np.float32)
    epsilon = 1e-6

    def kernel(blocks_ref, prefix_ref, folded_ref, out_ref, sums):
        out_ref[...] = decode_megakernel._relaxed_residual_mixture_rows(
            lambda row: blocks_ref[row],
            prefix_ref,
            folded_ref,
            active,
            sums,
            epsilon=epsilon,
        ).astype(jnp.float32)

    sums_rows = hidden // 128 * decode_megakernel.RESIDUAL_MIXTURE_ROWS
    got = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.float32),
        scratch_shapes=[pltpu.VMEM((sums_rows, 128), jnp.float32)],
        interpret=True,
    )(blocks, prefix, folded)
    want = np.concatenate(
        [
            np.asarray(
                decode_megakernel._residual_mixture_row(
                    jnp.asarray(blocks[row]),
                    jnp.asarray(prefix[row : row + 1]),
                    jnp.asarray(folded),
                    active,
                    epsilon=epsilon,
                    relaxed_reduction_order=True,
                ),
                dtype=np.float32,
            )
            for row in range(rows)
        ]
    )
    # One BF16 ulp: the reference sums the snapshots in another order.
    np.testing.assert_allclose(np.asarray(got), want, rtol=2**-7, atol=1e-6)
