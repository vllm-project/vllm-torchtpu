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
"""The DCP merged rows kept in column blocks (mla_dcp.column_blocks_shape): every
chunk's rows stored by store_column_blocks and read a head slot at a time by
column_block_head_rows are the head slots of the chunk-major merged rows, for
traced chunks and group starts, at the B48x4 and B64x4 verifies' group rows."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test

SLOTS, CHUNK = 6, 4


@pytest.mark.parametrize("batch, group_rows", [(96, 32), (128, 128)])
def test_head_rows_from_column_blocks(batch, group_rows):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import mla_dcp

    rows, chunks = SLOTS * CHUNK, batch // CHUNK
    merged = (
        np.random.RandomState(batch)
        .randn(chunks, rows, mla_dcp.LATENT)
        .astype(np.float32)
    )

    def kernel(merged_ref, out, blocks):
        @pl.loop(0, chunks)
        def store(c):
            mla_dcp.store_column_blocks(blocks, c, merged_ref[c])

        @pl.loop(0, batch // group_rows)
        def read(g):
            first = pl.multiple_of(g * group_rows, group_rows)
            for k in range(SLOTS):
                out[k, pl.ds(first, group_rows)] = mla_dcp.column_block_head_rows(
                    blocks, SLOTS, first, group_rows, k
                )

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((SLOTS, batch, mla_dcp.LATENT), jnp.float32),
        scratch_shapes=[
            pltpu.VMEM(mla_dcp.column_blocks_shape(batch, SLOTS), jnp.float32)
        ],
        interpret=pltpu.InterpretParams(uninitialized_memory="nan"),
    )(jnp.asarray(merged))
    # Packet row SLOTS j + k of chunk c is batch row CHUNK c + j's head slot k.
    expected = merged.reshape(batch, SLOTS, mla_dcp.LATENT).transpose(1, 0, 2)
    np.testing.assert_array_equal(np.asarray(out), expected)
