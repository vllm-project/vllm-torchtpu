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
"""The pre-attention gather of pair halves in their own layout, interpreted."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("races", [False, True])
def test_pair_halves_in_place_on_8_interpreted_ranks(races):
    """Every rank's destination holds every chip's two halves at their rows."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    ranks, rows_per_owner, hidden = 8, 16, 256
    half = rows_per_owner // 2
    rows = (
        np.random.default_rng(0)
        .standard_normal((4 * rows_per_owner, hidden))
        .astype(jnp.bfloat16)
    )
    # Rank r (chip r // 2, core r % 2) holds rows (r // 2) * 16 + (r % 2) * 8 .. + 7.
    halves = rows.reshape(ranks, half, hidden)

    def kernel(value, destination, sends, recvs, pair_send, pair_receive, pair_ready):
        send_half, finish = dm._pair_halves_in_place(
            destination, sends, recvs, (pair_send.at[0], pair_receive.at[0]), pair_ready
        )
        lane = jax.lax.axis_index("tp") % 2
        for core in range(2):
            pl.when(lane == core)(lambda core=core: send_half(core, value[...]))
        finish(destination, "t0_dp_group_gather")

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(rows.shape, jnp.bfloat16),
        in_specs=[vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.REGULAR,
        ],
        interpret=pltpu.InterpretParams(
            dma_execution_mode="eager" if races else "on_wait",
            detect_races=races,
            uninitialized_memory="nan",
        ),
    )
    mesh = Mesh(np.array(jax.devices("cpu")[:ranks]), ("tp",))
    gathered = jax.shard_map(
        lambda value: call(value[0])[None],
        mesh=mesh,
        in_specs=P("tp"),
        out_specs=P("tp"),
        check_vma=False,
    )(jnp.asarray(halves))
    if races:
        assert not interpret_pallas_call.races.races_found
    for rank, got in enumerate(np.asarray(gathered)):
        np.testing.assert_array_equal(got, rows, err_msg=f"rank {rank}")
