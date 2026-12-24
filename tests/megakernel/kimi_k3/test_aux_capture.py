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
"""The DSpark aux capture's direct copies (_aux_rows_copies) and group copies
(_aux_group_sends) against the rows the gather capture writes, on 32
interpreted DP2 ranks. The gather capture copies _gather_dp_moe_rows' ``out``
whole, which holds DP group d's pair p's held rows at rows (2 p + d) * held
(the gather's pool_alias wire views do not interpret). With ``group_rows`` the
copies land them in DP group order instead, at rows (4 d + p) * held."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test

HIDDEN = 1024
# (held rows of a rank pair, first of core 1's own rows): the B2x8/B4x4 verifies,
# whose two cores both keep every held row, and that form at 4 and 16 rows.
ALL_ROWS_FORMS = ((2, None), (4, None), (16, None))
# The B8x4, B16x4, B24x4 and B32x4 verifies (own-row attention output), whose cores keep
# only their own rows; B32x4 (AUX_DIRECT_CAPTURE_SHAPES) sends to the other DP
# group's rank 16 away, not MOE_ROWS_CROSS_PEER.
OWN_ROWS_FORMS = ((4, 2), (8, 4), (12, 8), (16, 8, 16))


def _group_order(rows, held):
    """``rows`` (the gather's order) in DP group order (from_dp_group_rows)."""
    return rows.reshape(4, 2, held, -1).swapaxes(0, 1).reshape(rows.shape)


def _aux_output(mesh, held_rows, own_split, cross_peer=None, group_rows=False):
    """Every rank's aux output after its direct copies of ``held_rows[rank]``."""
    import functools

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    held = held_rows.shape[1]
    cross_peer = dm.MOE_ROWS_CROSS_PEER if cross_peer is None else cross_peer

    def run(row, aux, semaphores, lane=None):
        if own_split is None:
            remote, own = dm._aux_rows_copies(
                row,
                aux,
                held // 2,
                semaphores,
                cross_peer=cross_peer,
                group_rows=group_rows,
            )
            own, receives = (own,), remote
        else:
            copies = functools.partial(
                dm._aux_own_rows_copies,
                row,
                aux,
                own_split,
                lane,
                semaphores,
                cross_peer=cross_peer,
                group_rows=group_rows,
            )
            (remote, own), receives = copies(), copies(arrivals=True)
        for copy in (*remote, *own):
            copy.start()
        for copy in remote:
            copy.wait_send()
        for copy in own:
            copy.wait()
        for copy in receives:
            copy.wait_recv()

    def kernel(row, aux, aux_semaphores):
        semaphores = tuple(aux_semaphores.at[index] for index in range(3))
        if own_split is None:
            run(row, aux, semaphores)
            return
        for core in range(2):
            pl.when(jax.lax.axis_index("tp") % 2 == core)(
                functools.partial(run, row, aux, semaphores, core)
            )

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8 * held, HIDDEN), jnp.bfloat16),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[pltpu.SemaphoreType.DMA((3,))],
        interpret=pltpu.InterpretParams(uninitialized_memory="nan", detect_races=True),
    )
    return jax.shard_map(
        lambda row: call(row[0])[None],
        mesh=mesh,
        in_specs=P("tp"),
        out_specs=P("tp"),
        check_vma=False,
    )(jnp.asarray(held_rows))


def _direct_copies_equal_the_gather(forms, group_rows=False):
    """(32 CPU devices) every rank's aux output is the batch in the gather's
    row order (with ``group_rows``, in DP group order)."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh

    mesh = Mesh(np.array(jax.devices()[:32]), ("tp",))
    rank = np.arange(32)
    for held, own_split, *cross_peer in forms:
        rng = np.random.default_rng(held)
        rows = rng.standard_normal((8 * held, HIDDEN)).astype(jnp.bfloat16)
        # Rank r holds the rows of (DP group r // 16, pair (r % 8) // 2).
        pair, group = (rank % 8) // 2, rank // 16
        first = (pair * 2 + group) * held
        held_rows = np.stack([rows[start : start + held] for start in first])
        if own_split is not None:
            # Only a core's own rows are current; the copies must not read
            # the others.
            own = np.arange(held)[None, :] < own_split
            held_rows[np.where((rank % 2 == 0)[:, None] != own)] = np.nan
        aux = _aux_output(
            mesh, held_rows, own_split, *cross_peer, group_rows=group_rows
        )
        expected = _group_order(rows, held) if group_rows else rows
        for r in range(32):
            np.testing.assert_array_equal(
                np.asarray(aux[r]), expected, err_msg=f"held {held}, rank {r}"
            )


# B48x4's held rows (AUX_GROUP_CAPTURE_SHAPES), and per local host the (aux
# slot, first column, columns) spans its ranks read, laid out as the DP2 draft's
# (dspark_dp2.aux_reads): whole slots, and one slot split between the hosts.
GROUP_HELD = 24
GROUP_READS = (
    ((0, 0, HIDDEN), (1, 0, HIDDEN // 2)),
    ((1, HIDDEN // 2, HIDDEN // 2), (2, 0, HIDDEN)),
)


def _group_aux_output(mesh, held_rows, group_rows=False):
    """Every rank's aux output [slots, batch, hidden] after the group copies of
    ``held_rows[rank]`` (_aux_group_snapshots, then _aux_group_sends)."""
    import functools

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    held = held_rows.shape[1]
    slots = 1 + max(slot for spans in GROUP_READS for slot, _, _ in spans)

    def run(row, aux, semaphores, host):
        send, receive, own = semaphores
        pieces = [
            dm._aux_group_pieces(row, aux.at[slot], spans, group_rows)
            for slot in range(slots)
            if (spans := [(lo, n) for s, lo, n in GROUP_READS[host] if s == slot])
        ]
        for slot_pieces in pieces:
            snapshots = dm._aux_group_snapshots(slot_pieces, own)
            for copy in snapshots:
                copy.start()
            for copy in snapshots:
                copy.wait()
            for copy in dm._aux_group_sends(slot_pieces, (send, receive)):
                copy.start()
        for slot_pieces in pieces:
            for copy in dm._aux_group_sends(slot_pieces, (send, receive)):
                copy.wait_send()
                copy.wait_recv()

    def kernel(row, aux, aux_semaphores):
        semaphores = tuple(aux_semaphores.at[index] for index in range(3))
        for host in range(2):
            pl.when(jax.lax.axis_index("tp") // 8 % 2 == host)(
                functools.partial(run, row, aux, semaphores, host)
            )

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((slots, 8 * held, HIDDEN), jnp.bfloat16),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[pltpu.SemaphoreType.DMA((3,))],
        interpret=pltpu.InterpretParams(uninitialized_memory="nan", detect_races=True),
    )
    return jax.shard_map(
        lambda row: call(row[0])[None],
        mesh=mesh,
        in_specs=P("tp"),
        out_specs=P("tp"),
        check_vma=False,
    )(jnp.asarray(held_rows))


def _group_copies_equal_the_gather_where_read(group_rows=False):
    """(32 CPU devices) every rank's aux output holds the gather's rows of its
    DP group in the spans its local host reads (with ``group_rows``, in DP group
    order)."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh

    mesh = Mesh(np.array(jax.devices()[:32]), ("tp",))
    rank = np.arange(32)
    held = GROUP_HELD
    rng = np.random.default_rng(held)
    rows = rng.standard_normal((8 * held, HIDDEN)).astype(jnp.bfloat16)
    first = ((rank % 8) // 2 * 2 + rank // 16) * held
    held_rows = np.stack([rows[start : start + held] for start in first])
    aux = np.asarray(_group_aux_output(mesh, held_rows, group_rows))
    expected = _group_order(rows, held) if group_rows else rows
    for r in range(32):
        group = np.concatenate(
            [
                np.arange(held)
                + ((4 * (r // 16) + pair) if group_rows else (2 * pair + r // 16))
                * held
                for pair in range(4)
            ]
        )
        for slot, lo, columns in GROUP_READS[r // 8 % 2]:
            np.testing.assert_array_equal(
                aux[r, slot][group, lo : lo + columns],
                expected[group, lo : lo + columns],
                err_msg=f"rank {r}, slot {slot}, columns {lo}+{columns}",
            )


def _run_on_32_ranks(forms, group_rows=False):
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=32",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    check = (
        f"_group_copies_equal_the_gather_where_read({group_rows})"
        if forms is None
        else f"_direct_copies_equal_the_gather({forms!r}, {group_rows})"
    )
    code = f"from tests.megakernel.kimi_k3 import test_aux_capture as t; t.{check}"
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]


def test_direct_copies_of_every_held_row_equal_the_gather():
    _run_on_32_ranks(ALL_ROWS_FORMS)


def test_direct_copies_of_each_cores_own_rows_equal_the_gather():
    _run_on_32_ranks(OWN_ROWS_FORMS)


def test_group_copies_equal_the_gather_where_the_draft_reads():
    _run_on_32_ranks(None)


def test_small_verify_direct_copies_land_in_group_rows():
    _run_on_32_ranks(ALL_ROWS_FORMS, group_rows=True)
    _run_on_32_ranks(OWN_ROWS_FORMS, group_rows=True)


def test_direct_copies_land_in_group_rows():
    """The B64x4 verify's direct copies (each core's 16 own rows), group_rows."""
    _run_on_32_ranks(((32, None),), group_rows=True)


def test_group_copies_land_in_group_rows():
    _run_on_32_ranks(None, group_rows=True)
