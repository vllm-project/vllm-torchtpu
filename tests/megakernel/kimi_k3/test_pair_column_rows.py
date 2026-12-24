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
"""The pre-attention gather of rows not on whole 16-row tiles (the B48x4 verify's
decode_megakernel._gather_local_pair_rows) with its column halves, sent a tile at a
time as the mixture does, and their pair swaps landing in their rows of the group
rows (PRE_ATTENTION_TILES_IN_ROWS_SHAPES), on 8 interpreted ranks."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test

# A rank pair's held rows (B48x4) and two 128-column halves.
ROWS, HIDDEN = 24, 256
# The tiles the mixture sends as it finishes them (send_tiles_when_mixed).
TILES = ((0, 16), (16, 8))
# The local peers whose sends and swaps land in a rank's group rows (rank ^ offset).
LOCAL_WRITERS = (1, 2, 4, 6)


@pytest.mark.parametrize("ordered", [True, False])
def test_pair_column_rows_on_8_interpreted_ranks(ordered):
    """Every rank gathers every pair's rows, and its read of the old group rows sees no
    peer's write; without the peers' order after that read their sends race it."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    rng = np.random.default_rng(0)
    rows = rng.standard_normal((4 * ROWS, HIDDEN)).astype(jnp.bfloat16)
    stale = rng.standard_normal((8, 4 * ROWS, HIDDEN)).astype(jnp.bfloat16)
    # Both ranks of chip r // 2 hold its pair's rows.
    held = rows.reshape(4, ROWS, HIDDEN).repeat(2, axis=0)

    def kernel(row, old, out, read, sends, recvs, pair_send, pair_receive, done):
        out[...] = old[...]
        read[...] = out[...]
        if ordered:
            # The MoE output transport orders the local peers' sends after this read.
            me = jax.lax.axis_index("tp")
            for offset in LOCAL_WRITERS:
                pl.semaphore_signal(
                    done,
                    1,
                    device_id=(me ^ offset,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(done, len(LOCAL_WRITERS))
        for start, size in TILES:
            for pieces, _ in dm._pair_column_row_copies(
                row, out, sends, recvs, rows=pl.ds(start, size)
            ):
                for copy in pieces:
                    copy.start()
        dm._gather_local_pair_rows(
            row,
            out,
            sends,
            recvs,
            packed=True,
            pair_semaphores=(pair_send.at[0], pair_receive.at[0]),
            swap_receives=pair_receive,
            rows_sent=True,
            in_rows=True,
        )

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(rows.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct(rows.shape, jnp.bfloat16),
        ),
        in_specs=[vmem, vmem],
        out_specs=(vmem, vmem),
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((4,)),
            pltpu.SemaphoreType.REGULAR,
        ],
        interpret=pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        ),
    )
    mesh = Mesh(np.array(jax.devices("cpu")[:8]), ("tp",))
    out, read = jax.shard_map(
        lambda row, old: tuple(value[None] for value in call(row[0], old[0])),
        mesh=mesh,
        in_specs=(P("tp"), P("tp")),
        out_specs=(P("tp"), P("tp")),
        check_vma=False,
    )(jnp.asarray(held), jnp.asarray(stale))
    jax.block_until_ready((out, read))
    races = interpret_pallas_call.races.races_found
    assert races == (not ordered), races
    if not ordered:
        return
    for rank in range(8):
        np.testing.assert_array_equal(
            np.asarray(read)[rank], stale[rank], err_msg=f"rank {rank}"
        )
        np.testing.assert_array_equal(
            np.asarray(out)[rank], rows, err_msg=f"rank {rank}"
        )
