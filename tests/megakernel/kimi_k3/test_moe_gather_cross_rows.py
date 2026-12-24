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
"""The HBM-wire MoE-input gather with halves by core (the B64x4 verify's
decode_megakernel._gather_dp_moe_rows) through HBM wire 4 and with the other DP
group's halves straight in their rows of ``out`` (MOE_GATHER_CROSS_IN_ROWS_SHAPES),
with its swaps started before or after ``after_forwards`` (MOE_GATHER_EARLY_SWAPS)
and its forwarded slots swapped whole or a column chunk at a time
(MOE_GATHER_FORWARD_CHUNK_SWAPS_SHAPES), with each core's half sent whole or a tile at a
time (MOE_INPUT_CORE_TILES_AS_MIXED_SHAPES), with ``after_forwards`` run as soon as
the own block is whole or once the local pairs' blocks are too
(HELD_ROUTE_PICKS_AFTER_LOCAL_SWAPS_SHAPES), on 32 interpreted DP2 ranks."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test

# A rank pair's held rows (B64x4); two cross column chunks of 128 columns.
ROWS, HIDDEN = 32, 256
# The local peers whose sends, forwards and swaps land in a rank's out (rank ^ offset).
LOCAL_WRITERS = (1, 2, 4, 6)


def _gather(
    in_rows,
    signal_before_read,
    early_swap_steps=0,
    forward_chunk_swaps=False,
    tiled=False,
    late=False,
):
    """Every rank's (out, owned_out, the group rows it read, its own block of out as
    after_forwards saw it, then with ``late`` the local pairs' blocks) after it stores
    and reads its group rows (the attention's input, out's first 4 * ROWS rows) and
    gathers."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    forward_chunks = dm.MOE_GATHER_CROSS_CHUNKS if forward_chunk_swaps else 1
    rank = np.arange(32)
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((8 * ROWS, HIDDEN)).astype(jnp.bfloat16)
    group_input = rng.standard_normal((32, 4 * ROWS, HIDDEN)).astype(jnp.bfloat16)
    # Rank r holds the rows of (DP group r // 16, pair (r % 8) // 2); only its
    # core's half is current.
    first = ((rank % 8) // 2 * 2 + rank // 16) * ROWS
    held = np.stack([rows[start : start + ROWS] for start in first])
    half = ROWS // 2
    for r in range(32):
        held[r, half * (1 - r % 2) : half * (2 - r % 2)] = np.nan

    def kernel(
        row,
        group,
        out,
        owned,
        read,
        wires,
        own_seen,
        sends,
        recvs,
        pair_send,
        pair_receive,
        free,
        local_done,
    ):
        def signal():
            if in_rows:
                dm._signal_cross_rows_free(free)

        out[pl.ds(0, 4 * ROWS)] = group[...]
        if signal_before_read:
            signal()
        read[...] = out[pl.ds(0, 4 * ROWS)]
        if not signal_before_read:
            signal()
        # The attention output's reduction orders the local peers that write out
        # after this read.
        me = jax.lax.axis_index("tp")
        for offset in LOCAL_WRITERS:
            pl.semaphore_signal(
                local_done,
                1,
                device_id=(me ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(local_done, len(LOCAL_WRITERS))
        if tiled:
            own = row.at[pl.ds(pl.multiple_of(me % 2 * half, 16), half)]
            for start in range(0, half, dm.CORE_TILE_SEND_ROWS):
                dm._start_hbm_moe_gather_tile(
                    own,
                    dm._core_tile_rows(start, jnp.minimum(me, 0)),
                    out,
                    sends,
                    recvs,
                    2,
                    (pair_send.at[0], pair_receive.at[0]),
                    pair_receive,
                    forward_chunks,
                    free,
                    start == 0,
                )

        def see_blocks():
            for k in range(4 if late else 1):
                own_seen[pl.ds(k * ROWS, ROWS)] = dm._hbm_moe_gather_block(
                    out, ROWS, 2, 0, k
                )[...]

        dm._gather_dp_moe_rows(
            row[...],
            owned,
            out,
            None,
            sends,
            recvs,
            2,
            pair_semaphores=(pair_send.at[0], pair_receive.at[0]),
            hbm_wires=wires,
            swap_receives=pair_receive,
            halves_by_core=True,
            cross_rows_free=free if in_rows else None,
            after_forwards=see_blocks,
            early_swap_steps=early_swap_steps,
            forward_chunk_swaps=forward_chunk_swaps,
            halves_sent=tiled,
            rows_landed=(lambda blocks, last: None) if late else None,
            late_after_forwards=late,
        )

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(rows.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct((2 * ROWS, HIDDEN), jnp.bfloat16),
            jax.ShapeDtypeStruct((4 * ROWS, HIDDEN), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, ROWS, HIDDEN), jnp.bfloat16),
            jax.ShapeDtypeStruct((4 * ROWS, HIDDEN), jnp.bfloat16),
        ),
        in_specs=[vmem, vmem],
        out_specs=(vmem, vmem, vmem, pl.BlockSpec(memory_space=pl.ANY), vmem),
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA(
                (4 * 2 + 3 * forward_chunks + dm.MOE_GATHER_CROSS_CHUNKS,)
            ),
            pltpu.SemaphoreType.REGULAR,
            pltpu.SemaphoreType.REGULAR,
        ],
        interpret=pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        ),
    )
    mesh = Mesh(np.array(jax.devices()[:32]), ("tp",))
    out, owned, read, own_seen = jax.shard_map(
        lambda row, group: tuple(
            value[None] for i, value in enumerate(call(row[0], group[0])) if i != 3
        ),
        mesh=mesh,
        in_specs=(P("tp"), P("tp")),
        out_specs=(P("tp"), P("tp"), P("tp"), P("tp")),
        check_vma=False,
    )(jnp.asarray(held), jnp.asarray(group_input))
    races = interpret_pallas_call.races.races_found
    return (
        rows,
        group_input,
        *(np.asarray(value) for value in (out, owned, read, own_seen)),
        races,
    )


def _gathers_every_row(
    in_rows,
    signal_before_read,
    early_swap_steps=0,
    forward_chunk_swaps=False,
    tiled=False,
    late=False,
):
    """(32 CPU devices) every rank gathers the batch and its pair's rows of both groups,
    and its read of the group rows sees no peer's gather; with the signal before the
    read the other group's halves land while it reads. after_forwards sees the own
    block whole, and with ``late`` the local pairs' blocks too."""
    rows, group_input, out, owned, read, own_seen, races = _gather(
        in_rows, signal_before_read, early_swap_steps, forward_chunk_swaps, tiled, late
    )
    assert races == signal_before_read, races
    if signal_before_read:
        return
    for r in range(32):
        pair = (r % 8) // 2
        np.testing.assert_array_equal(read[r], group_input[r], err_msg=f"rank {r}")
        np.testing.assert_array_equal(out[r], rows, err_msg=f"rank {r}")
        for k in range(4 if late else 1):
            start = (2 * (pair ^ k) + r // 16) * ROWS
            np.testing.assert_array_equal(
                own_seen[r, k * ROWS : (k + 1) * ROWS],
                rows[start : start + ROWS],
                err_msg=f"rank {r}, block (0, {k})",
            )
        for group in range(2):
            start = (2 * pair + group) * ROWS
            np.testing.assert_array_equal(
                owned[r, group * ROWS : (group + 1) * ROWS],
                rows[start : start + ROWS],
                err_msg=f"rank {r}, group {group}",
            )


def _run_on_32_ranks(
    in_rows,
    signal_before_read=False,
    early_swap_steps=0,
    forward_chunk_swaps=False,
    tiled=False,
    late=False,
):
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=32",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3 import test_moe_gather_cross_rows as t; "
        f"t._gathers_every_row({in_rows!r}, {signal_before_read!r}, "
        f"{early_swap_steps!r}, {forward_chunk_swaps!r}, {tiled!r}, {late!r})"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]


@pytest.mark.parametrize("in_rows", [False, True])
def test_moe_gather_lands_every_row(in_rows):
    _run_on_32_ranks(in_rows)


@pytest.mark.parametrize("early_swap_steps", [1, 2])
def test_moe_gather_swaps_before_after_forwards(early_swap_steps):
    _run_on_32_ranks(True, early_swap_steps=early_swap_steps)


@pytest.mark.parametrize("early_swap_steps", [1, 2])
def test_moe_gather_swaps_forwarded_chunks(early_swap_steps):
    _run_on_32_ranks(True, early_swap_steps=early_swap_steps, forward_chunk_swaps=True)


def test_moe_gather_cross_rows_race_the_read_without_the_signal_after_it():
    _run_on_32_ranks(True, signal_before_read=True)


def test_moe_gather_halves_sent_a_tile_at_a_time():
    _run_on_32_ranks(True, early_swap_steps=1, forward_chunk_swaps=True, tiled=True)


def test_moe_gather_after_forwards_once_local_blocks_landed():
    _run_on_32_ranks(
        True, early_swap_steps=1, forward_chunk_swaps=True, tiled=True, late=True
    )
