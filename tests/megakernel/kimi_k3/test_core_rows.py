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
"""The pre-attention gather of rows a pair's cores hold by core (the B48x4 verify's
decode_megakernel._CoreRowCopies, PRE_ATTENTION_ROWS_BY_CORE_SHAPES): each core's own
rows sent whole and its column half of the shared tile, each as the mixture has it,
landing in their rows of the group rows, on 8 interpreted ranks."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test

# A rank pair's held rows (B48x4): core 0's own rows, the shared tile, core 1's own
# rows; two 128-column halves.
ROWS, OWN, HIDDEN = 24, 8, 256
# The local peers whose sends and relays land in a rank's group rows (rank ^ offset).
LOCAL_WRITERS = (1, 2, 4, 6)


@pytest.mark.parametrize("ordered", [True, False])
def test_core_rows_on_8_interpreted_ranks(ordered):
    """Every rank gathers every pair's rows from each core's own and shared rows only,
    and its read of the old group rows sees no peer's write; without the peers' order
    after that read their sends race it."""
    import functools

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
    # Core c of chip o holds only its own rows and the shared tile; the other core's
    # own rows are NaN.
    held = np.full((8, ROWS, HIDDEN), np.nan, jnp.bfloat16)
    for rank in range(8):
        mine = slice(0, OWN + 8) if rank % 2 == 0 else slice(OWN, ROWS)
        held[rank, mine] = rows[rank // 2 * ROWS : (rank // 2 + 1) * ROWS][mine]

    def kernel(row, old, out, read, semaphores, done):
        out[...] = old[...]
        read[...] = out[...]
        me = jax.lax.axis_index("tp")
        if ordered:
            # The MoE output transport orders the local peers' sends after this read.
            for offset in LOCAL_WRITERS:
                pl.semaphore_signal(
                    done,
                    1,
                    device_id=(me ^ offset,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(done, len(LOCAL_WRITERS))

        def gather(core):
            copies = dm._CoreRowCopies(row, out, semaphores, core, jnp.minimum(me, 0))
            # Each core's own tile first, then the shared one.
            copies.start_own()
            copies.start_shared()
            copies.finish()

        for core in range(2):
            pl.when(me % 2 == core)(functools.partial(gather, core))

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
            pltpu.SemaphoreType.DMA((dm._CoreRowCopies.SEMAPHORES,)),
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
