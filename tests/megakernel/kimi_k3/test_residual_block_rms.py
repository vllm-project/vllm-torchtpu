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
"""The decode residual mixture with cached snapshot RMS, in interpret mode."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("packed_sums", [False, True])
def test_relaxed_mixture_rows_with_cached_block_rms(packed_sums):
    """Rows mixed with their snapshots' cached reciprocal RMS are bitwise the
    rows that reduce it again, in the one-pass and the per-row form."""
    rows, hidden, active, epsilon = 3, 1152, 5, 1e-5
    rng = np.random.default_rng(rows)
    blocks = (rng.standard_normal((rows, 8, hidden)) * 4).astype(jnp.bfloat16)
    prefix = rng.standard_normal((rows, hidden)).astype(jnp.bfloat16)
    folded = rng.standard_normal((1, hidden)).astype(np.float32)
    dm = decode_megakernel

    def kernel(blocks_ref, prefix_ref, folded_ref, *refs):
        one_pass, cached_one_pass, by_row, cached_by_row, sums, rms_ref = refs
        for row in range(rows):
            values = blocks_ref[row].astype(jnp.float32)
            rms_ref[row] = jnp.broadcast_to(
                dm._reciprocal_rms(values, epsilon), (8, 128)
            )
        for out, block_rms in (
            (one_pass, None),
            (cached_one_pass, lambda row: rms_ref[row][:, :1]),
        ):
            out[...] = dm._relaxed_residual_mixture_rows(
                lambda row: blocks_ref[row],
                prefix_ref,
                folded_ref,
                active,
                sums,
                epsilon=epsilon,
                packed_sums=packed_sums,
                block_rms=block_rms,
            )
        for out, cached in ((by_row, False), (cached_by_row, True)):
            for row in range(rows):
                out[pl.ds(row, 1)] = dm._residual_mixture_row(
                    blocks_ref[row],
                    prefix_ref[pl.ds(row, 1)],
                    folded_ref,
                    active,
                    epsilon=epsilon,
                    relaxed_reduction_order=True,
                    block_rms=rms_ref[row][:, :1] if cached else None,
                )

    shape = jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16)
    one_pass, cached_one_pass, by_row, cached_by_row = (
        np.asarray(out).view(np.uint16)
        for out in pl.pallas_call(
            kernel,
            out_shape=(shape,) * 4,
            scratch_shapes=[
                pltpu.VMEM(dm._residual_mixture_sums_shape(hidden, packed_sums), jnp.float32),
                pltpu.VMEM((rows, 8, 128), jnp.float32),
            ],
            interpret=True,
        )(blocks, prefix, folded)
    )
    np.testing.assert_array_equal(cached_one_pass, one_pass)
    np.testing.assert_array_equal(cached_by_row, by_row)


def test_cached_block_rms_needs_the_relaxed_order():
    values = jnp.zeros((8, 128), jnp.float32)
    with pytest.raises(ValueError, match="relaxed"):
        decode_megakernel._residual_mixture_row(
            values,
            values[:1],
            values[:1],
            1,
            epsilon=1e-5,
            block_rms=jnp.ones((8, 1), jnp.float32),
        )
