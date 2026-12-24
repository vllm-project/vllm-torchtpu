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
"""The pre-attention gather of pair halves through HBM wires or straight into the
group rows (decode_megakernel._gather_pair_halves_hbm), interpreted."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "in_rows, chunked, tiled",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
@pytest.mark.parametrize("races", [False, True])
def test_pair_halves_hbm_on_8_interpreted_ranks(in_rows, chunked, tiled, races):
    """Every rank's destination holds every chip's two halves at their rows, also
    with each half sent a tile at a time (send_rows, then halves_sent)."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    if chunked and dm.PRE_ATTENTION_RELAY_CHUNKS == 1:
        pytest.skip("the halves cross in one chunk")
    ranks, rows_per_owner, hidden = 8, 32, 128 * dm.PRE_ATTENTION_RELAY_CHUNKS
    half = rows_per_owner // 2
    rows = (
        np.random.default_rng(0)
        .standard_normal((4 * rows_per_owner, hidden))
        .astype(jnp.bfloat16)
    )
    # Rank r (chip r // 2, core r % 2) holds its chip's rows; only its own half
    # (rows (r % 2) * 16 ..) is valid.
    owned = rows.reshape(4, rows_per_owner, hidden).repeat(2, axis=0)
    for rank in range(ranks):
        stale = slice(half, None) if rank % 2 == 0 else slice(0, half)
        owned[rank, stale] = np.nan

    def kernel(value, destination, wires, sends, recvs, chunk_receives):
        wires = None if in_rows else wires
        chunk_receives = chunk_receives if chunked else None
        if tiled:
            for first in range(0, half, dm.CORE_TILE_SEND_ROWS):
                dm._gather_pair_halves_hbm(
                    value,
                    destination,
                    sends,
                    recvs,
                    wires,
                    chunk_receives=chunk_receives,
                    send_rows=dm._core_tile_rows(
                        first, jnp.minimum(jax.lax.axis_index("tp"), 0)
                    ),
                )
        dm._gather_pair_halves_hbm(
            value,
            destination,
            sends,
            recvs,
            wires,
            chunk_receives=chunk_receives,
            halves_sent=tiled,
        )

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(rows.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct((4, rows_per_owner, hidden), jnp.bfloat16),
        ),
        in_specs=[vmem],
        out_specs=(vmem, pl.BlockSpec(memory_space=pl.ANY)),
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((3 * max(dm.PRE_ATTENTION_RELAY_CHUNKS - 1, 1),)),
        ],
        interpret=pltpu.InterpretParams(
            dma_execution_mode="eager" if races else "on_wait",
            detect_races=races,
            uninitialized_memory="nan",
        ),
    )
    mesh = Mesh(np.array(jax.devices("cpu")[:ranks]), ("tp",))
    gathered = jax.shard_map(
        lambda value: call(value[0])[0][None],
        mesh=mesh,
        in_specs=P("tp"),
        out_specs=P("tp"),
        check_vma=False,
    )(jnp.asarray(owned))
    if races:
        assert not interpret_pallas_call.races.races_found
    for rank, got in enumerate(np.asarray(gathered)):
        np.testing.assert_array_equal(got, rows, err_msg=f"rank {rank}")
