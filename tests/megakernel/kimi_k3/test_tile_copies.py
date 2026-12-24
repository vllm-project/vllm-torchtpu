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
"""A weight copied as front tile copies of some row runs
(decode_megakernel._tile_copies) plus plain copies of the other rows, on one
semaphore, lands the whole weight once the whole-weight descriptor's wait returns
(Pallas TPU interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

pytestmark = pytest.mark.cpu_test

ROWS = 96


# latent-up: the runs around a stash; kv-down: a wider source's leading columns, the
# rows above a ring
@pytest.mark.parametrize(
    "source_columns,columns,front",
    [(384, 384, ((0, 32), (64, 32))), (512, 384, ((48, 48),))],
)
def test_front_tile_copies_and_tail_rows_land_the_weight(
    source_columns, columns, front
):
    weight = jax.random.normal(
        jax.random.key(0), (2, ROWS, source_columns), jnp.float32
    ).astype(jnp.bfloat16)
    tail, row = [], 0
    for first, count in front:
        if first > row:
            tail.append((row, first - row))
        row = first + count
    if row < ROWS:
        tail.append((row, ROWS - row))

    def kernel(weight_hbm, out_ref, vmem, semaphore):
        source = weight_hbm.at[1]
        for first, count in front:
            rows = pl.ds(first, count)
            for copy in dm._tile_copies(source.at[rows], vmem.at[rows], semaphore):
                copy.start(priority=1)
        for first, count in tail:
            rows = pl.ds(first, count)
            pltpu.make_async_copy(
                source.at[rows, pl.ds(0, columns)], vmem.at[rows], semaphore
            ).start()
        pltpu.make_async_copy(source.at[:, pl.ds(0, columns)], vmem, semaphore).wait()
        out_ref[...] = vmem[...]

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((ROWS, columns), jnp.bfloat16),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        scratch_shapes=[
            pltpu.VMEM((ROWS, columns), jnp.bfloat16),
            pltpu.SemaphoreType.DMA,
        ],
        interpret=True,
    )
    np.testing.assert_array_equal(
        np.asarray(call(weight)).view(np.uint16),
        np.asarray(weight[1, :, :columns]).view(np.uint16),
    )
