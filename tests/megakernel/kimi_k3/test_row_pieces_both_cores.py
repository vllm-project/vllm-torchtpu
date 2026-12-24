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
"""The rows-as-ready gathers of pair halves, each core sending only its own pieces,
on interpreted ranks, with the pair swap and sent to both cores of every pair
(DP_ROWS_BOTH_CORES_SHAPES), the MoE-input gather's other-group pieces also forwarded
by polls (DP_ROWS_POLLED_FORWARD_SHAPES): every rank's wire slots hold every pair's
rows, with no races. The MoE-input gather (_dp_moe_row_pieces) on 32 ranks, the
pre-attention gather (_local_pair_row_pieces) on one host's 8."""

import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

pytestmark = pytest.mark.cpu_test

# The B8x4 verify's four held rows a pair, in two-row pieces.
HELD, HIDDEN, PIECES = 4, 1024, 2


def _gather_on_32_ranks(both_cores, polled=None):
    """``polled`` ("landed" or "pending"): poll_forwards between the sends and finish,
    every poll reading the other group's piece as landed (forwarded by the poll, once it
    has landed) or as not landed yet (forwarded by finish); interpret mode cannot read a
    DMA semaphore."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    payload = HELD * HIDDEN // 128
    size = payload // PIECES

    def kernel(
        rows_ref, out_ref, wires, sends, recvs, pair_send, pair_receive, pair_ready
    ):
        # Interpret mode takes no bitcast views: the wires are a BF16 scratch of
        # their own, so the rows are checked in the wire slots, not unpacked.
        local = jax.ShapeDtypeStruct((8, payload, 128), jnp.float32)
        landed = jnp.int32(1 << 30 if polled == "landed" else 0)
        with (
            mock.patch.object(dm.pool_alias, "view", lambda ref, shape, dtype: wires),
            mock.patch.object(dm, "_store_wire_rows", lambda *args: None),
            mock.patch.object(dm.pl, "semaphore_read", lambda semaphore: landed),
        ):
            send_piece, finish, _, _, poll_forwards = dm._dp_moe_row_pieces(
                HELD,
                HIDDEN,
                local,
                sends,
                recvs,
                PIECES,
                pair_semaphores=(pair_send.at[0], pair_receive.at[0]),
                pair_ready=pair_ready,
                split_piece=PIECES // 2,
                both_cores=both_cores,
                polled_forwards=polled is not None,
            )
            lane = jax.lax.axis_index("tp") % 2
            for core in range(2):
                piece = rows_ref[2 * core : 2 * core + 2]
                pl.when(lane == core)(
                    lambda core=core, piece=piece: send_piece(core, piece)
                )
            if polled:
                poll_forwards()
                poll_forwards()
            finish(None, None, "t10_gather_wait")
        out_ref[...] = wires[8:]

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, payload, 128), jnp.bfloat16),
        in_specs=[vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((16, payload, 128), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((12,)),
            pltpu.SemaphoreType.DMA((12,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.REGULAR,
        ],
        compiler_params=pltpu.CompilerParams(collective_id=0),
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    mesh = Mesh(
        np.asarray(sorted(jax.devices("cpu"), key=lambda d: d.id)[:32]), ("tp",)
    )
    run = jax.jit(
        jax.shard_map(
            lambda rows: call(rows[0])[None],
            mesh=mesh,
            in_specs=P("tp"),
            out_specs=P("tp"),
            check_vma=False,
        )
    )
    # The held rows of (DP group, pair), on both hosts' and both lanes' ranks of it.
    pair_rows = jax.random.normal(
        jax.random.key(3), (2, 4, HELD, HIDDEN), jnp.float32
    ).astype(jnp.bfloat16)
    ranks = np.arange(32)
    pltpu.reset_tpu_interpret_mode_state()
    slots = np.asarray(
        jax.block_until_ready(run(pair_rows[ranks // 16, (ranks % 8) // 2]))
    )
    assert not interpret_pallas_call.races.races_found
    wires = np.asarray(pair_rows).reshape(2, 4, payload, 128)
    for rank in ranks:
        group, pair = rank // 16, (rank % 8) // 2
        for o in range(2):
            for k in range(4):
                np.testing.assert_array_equal(
                    slots[rank, 4 * o + k, : PIECES * size].view(np.uint16),
                    wires[group ^ o, pair ^ k].view(np.uint16),
                    err_msg=f"rank {rank} slot ({o}, {k})",
                )


class _Bf16Lanes:
    """``scratch.at[lane].bitcast(dtype)`` of a BF16 scratch as the lane itself:
    interpret mode takes no bitcast views."""

    def __init__(self, ref):
        self.at = self
        self.ref = ref

    def __getitem__(self, lane):
        view = self.ref.at[lane]
        return mock.Mock(bitcast=lambda dtype: view)


def _local_gather_on_8_ranks(both_cores):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    payload = HELD * HIDDEN // 128

    def kernel(
        rows_ref, out_ref, scratch, sends, recvs, pair_send, pair_receive, pair_ready
    ):
        with mock.patch.object(dm, "_store_wire_rows", lambda *args: None):
            send_piece, finish, _ = dm._local_pair_row_pieces(
                HELD,
                HIDDEN,
                _Bf16Lanes(scratch),
                sends,
                recvs,
                PIECES,
                pair_semaphores=(pair_send.at[0], pair_receive.at[0]),
                pair_ready=pair_ready,
                split_piece=PIECES // 2,
                both_cores=both_cores,
            )
            lane = jax.lax.axis_index("tp") % 2
            for core in range(2):
                piece = rows_ref[2 * core : 2 * core + 2]
                pl.when(lane == core)(
                    lambda core=core, piece=piece: send_piece(core, piece)
                )
            finish(None, "t0_dp_group_gather")
        out_ref[...] = scratch[...]

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((4, payload, 128), jnp.bfloat16),
        in_specs=[vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((4, payload, 128), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.REGULAR,
        ],
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    mesh = Mesh(np.asarray(sorted(jax.devices("cpu"), key=lambda d: d.id)[:8]), ("tp",))
    run = jax.jit(
        jax.shard_map(
            lambda rows: call(rows[0])[None],
            mesh=mesh,
            in_specs=P("tp"),
            out_specs=P("tp"),
            check_vma=False,
        )
    )
    pair_rows = jax.random.normal(
        jax.random.key(5), (4, HELD, HIDDEN), jnp.float32
    ).astype(jnp.bfloat16)
    ranks = np.arange(8)
    pltpu.reset_tpu_interpret_mode_state()
    slots = np.asarray(jax.block_until_ready(run(pair_rows[ranks // 2])))
    assert not interpret_pallas_call.races.races_found
    np.testing.assert_array_equal(
        slots.view(np.uint16),
        np.broadcast_to(
            np.asarray(pair_rows).reshape(1, 4, payload, 128), slots.shape
        ).view(np.uint16),
    )


@pytest.mark.parametrize(
    "gather, args",
    [
        ("_gather_on_32_ranks", "False"),
        ("_gather_on_32_ranks", "True"),
        ("_gather_on_32_ranks", "True, polled='landed'"),
        ("_gather_on_32_ranks", "True, polled='pending'"),
        ("_gather_on_32_ranks", "False, polled='landed'"),
        ("_gather_on_32_ranks", "False, polled='pending'"),
        ("_local_gather_on_8_ranks", "False"),
        ("_local_gather_on_8_ranks", "True"),
    ],
)
def test_pair_halves_gathers_on_interpreted_ranks(gather, args):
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
        "from tests.megakernel.kimi_k3 import test_row_pieces_both_cores as t; "
        f"t.{gather}({args})"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
