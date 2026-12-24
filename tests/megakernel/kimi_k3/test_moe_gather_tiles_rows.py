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
"""The MoE-input gather of rows not on whole 16-row tiles (the B48x4 verify's
decode_megakernel._gather_dp_moe_rows) with every wire landing in its rows of
``out`` (MOE_GATHER_TILES_IN_ROWS_SHAPES), its column halves sent a tile at a
time as the mixture does, with or without an ``after_forwards`` hook and its pair
swaps started before it (MOE_GATHER_EARLY_SWAPS), with or without the other group's
tiles forwarded as each lands (MOE_GATHER_TILE_FORWARDS_SHAPES) and with each DP
group's rows read as soon as the gather says they are whole
(MOE_ENTRY_BY_GROUPS_SHAPES), on 32 interpreted DP2 ranks."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test

# A rank pair's held rows (B48x4) and two 128-column halves.
ROWS, HIDDEN = 24, 256
# The tiles the mixture sends as it finishes them (send_tiles_when_mixed).
TILES = ((0, 16), (16, 8))
# The local peers whose sends, forwards and swaps land in a rank's out (rank ^ offset).
LOCAL_WRITERS = (1, 2, 4, 6)


def _gather(
    signal_before_read, early_swap_steps=None, tile_forwards=False, group_rows=False
):
    """Every rank's (out, owned_out, the group rows it read, the rows
    ``group_rows_landed`` read) after it stores and reads its group rows (the
    attention's input, out's first 4 * ROWS rows), sends its rows' column half a tile
    at a time and gathers; with ``early_swap_steps``, through an ``after_forwards`` hook
    that many swap steps start before; with ``tile_forwards``, forwarding the other
    group's tiles as each lands; with ``group_rows``, copying each DP group's rows
    when ``group_rows_landed`` gives them."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    rank = np.arange(32)
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((8 * ROWS, HIDDEN)).astype(jnp.bfloat16)
    group_input = rng.standard_normal((32, 4 * ROWS, HIDDEN)).astype(jnp.bfloat16)
    # Rank r holds the rows of (DP group r // 16, pair (r % 8) // 2), both halves.
    first = ((rank % 8) // 2 * 2 + rank // 16) * ROWS
    held = np.stack([rows[start : start + ROWS] for start in first])

    def kernel(
        row,
        group,
        out,
        owned,
        read,
        landed,
        wires,
        sends,
        recvs,
        pair_send,
        pair_receive,
        free,
        local_done,
    ):
        out[pl.ds(0, 4 * ROWS)] = group[...]
        if signal_before_read:
            dm._signal_cross_rows_free(free)
        read[...] = out[pl.ds(0, 4 * ROWS)]
        if not signal_before_read:
            dm._signal_cross_rows_free(free)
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
        for start, size in TILES:
            group_copies, local_copies = dm._moe_column_row_copies(
                row,
                out,
                sends,
                recvs,
                rows=pl.ds(start, size),
                tile_receives=pair_receive if tile_forwards else None,
            )
            if start == 0:
                pl.semaphore_wait(free, 1)
            for copies in (*group_copies, *local_copies):
                for copy in copies:
                    copy.start()

        def group_rows_landed(starts, size, last):
            for start in starts:
                for row in range(0, size, 8):
                    piece = pl.ds(pl.multiple_of(start + row, 8), 8)
                    landed[piece] = out[piece]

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
            rows_sent=True,
            row_source=row,
            after_forwards=None if early_swap_steps is None else lambda: None,
            early_swap_steps=early_swap_steps or 0,
            swap_receives=pair_receive,
            tile_forwards=tile_forwards,
            group_rows_landed=group_rows_landed if group_rows else None,
        )

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(rows.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct((2 * ROWS, HIDDEN), jnp.bfloat16),
            jax.ShapeDtypeStruct((4 * ROWS, HIDDEN), jnp.bfloat16),
            jax.ShapeDtypeStruct(rows.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct((8, ROWS, HIDDEN), jnp.bfloat16),
        ),
        in_specs=[vmem, vmem],
        out_specs=(vmem, vmem, vmem, vmem, pl.BlockSpec(memory_space=pl.ANY)),
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((1,)),
            # The pair receive and moe_gather_swap_receives' slots (16 at B48x4).
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.REGULAR,
            pltpu.SemaphoreType.REGULAR,
        ],
        interpret=pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        ),
    )
    mesh = Mesh(np.array(jax.devices()[:32]), ("tp",))
    out, owned, read, landed = jax.shard_map(
        lambda row, group: tuple(value[None] for value in call(row[0], group[0])[:4]),
        mesh=mesh,
        in_specs=(P("tp"), P("tp")),
        out_specs=(P("tp"), P("tp"), P("tp"), P("tp")),
        check_vma=False,
    )(jnp.asarray(held), jnp.asarray(group_input))
    races = interpret_pallas_call.races.races_found
    return (
        rows,
        group_input,
        *(np.asarray(value) for value in (out, owned, read, landed)),
        races,
    )


def _gathers_every_row(
    signal_before_read, early_swap_steps=None, tile_forwards=False, group_rows=False
):
    """(32 CPU devices) every rank gathers the batch and its pair's rows of both groups,
    and its read of the group rows sees no peer's gather; with the signal before the
    read the other group's tiles land while it reads; ``group_rows_landed`` reads every
    row whole."""
    rows, group_input, out, owned, read, landed, races = _gather(
        signal_before_read, early_swap_steps, tile_forwards, group_rows
    )
    assert races == signal_before_read, races
    if signal_before_read:
        return
    for r in range(32):
        pair = (r % 8) // 2
        np.testing.assert_array_equal(read[r], group_input[r], err_msg=f"rank {r}")
        np.testing.assert_array_equal(out[r], rows, err_msg=f"rank {r}")
        if group_rows:
            np.testing.assert_array_equal(landed[r], rows, err_msg=f"rank {r}")
        for group in range(2):
            start = (2 * pair + group) * ROWS
            np.testing.assert_array_equal(
                owned[r, group * ROWS : (group + 1) * ROWS],
                rows[start : start + ROWS],
                err_msg=f"rank {r}, group {group}",
            )


def _run_on_32_ranks(
    signal_before_read=False,
    early_swap_steps=None,
    tile_forwards=False,
    group_rows=False,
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
        "from tests.megakernel.kimi_k3 import test_moe_gather_tiles_rows as t; "
        f"t._gathers_every_row({signal_before_read!r}, {early_swap_steps!r}, "
        f"{tile_forwards!r}, {group_rows!r})"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]


def test_moe_gather_lands_every_tile_in_rows():
    _run_on_32_ranks()


@pytest.mark.parametrize("early_swap_steps", [0, 1, 2])
def test_moe_gather_tiles_swap_before_after_forwards(early_swap_steps):
    _run_on_32_ranks(early_swap_steps=early_swap_steps)


def test_moe_gather_tiles_race_the_read_without_the_signal_after_it():
    _run_on_32_ranks(signal_before_read=True)


@pytest.mark.parametrize("early_swap_steps", [0, 1, 2])
def test_moe_gather_forwards_each_cross_tile_as_it_lands(early_swap_steps):
    _run_on_32_ranks(early_swap_steps=early_swap_steps, tile_forwards=True)


@pytest.mark.parametrize("early_swap_steps", [0, 2])
def test_moe_gather_tiles_give_each_group_whole_rows(early_swap_steps):
    _run_on_32_ranks(
        early_swap_steps=early_swap_steps, tile_forwards=True, group_rows=True
    )
