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
"""The routed tail from every host's partials (ROUTED_HOST_PARTIALS_SHAPES:
decode_megakernel._send_partial_to_owners, _sum_host_partials and the grouped
gathers) on 32 interpreted ranks: every core of a host gets the bits of the
in-host sums followed by the four-host sum, with no races. The sums run in
index order here (interpret mode cannot read the semaphores that order them)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

ROWS = 8  # FP32 rows of a token group's partial
# B2x8/B4x4: FP32 rows of a lane's two-token shard, the one group (off whole tiles).
LANE_ROWS = 28
TOKEN_ROWS = (
    14  # FP32 rows of one token's partial (one-token send groups, off whole tiles)
)


def _decode(words):
    """[..., rows, 128] FP32 words of two BF16 values as FP32 [2, ..., rows, 128]."""
    import jax
    import jax.numpy as jnp

    bits = jax.lax.bitcast_convert_type(words, jnp.uint32)
    return jnp.stack(
        [
            jax.lax.bitcast_convert_type(bits << 16, jnp.float32),
            jax.lax.bitcast_convert_type(bits & jnp.uint32(0xFFFF0000), jnp.float32),
        ]
    )


def _encode(values):
    """_decode's inverse after rounding the FP32 values to BF16."""
    import jax
    import jax.numpy as jnp

    halves = jax.lax.bitcast_convert_type(
        values.astype(jnp.bfloat16), jnp.uint16
    ).astype(jnp.uint32)
    return jax.lax.bitcast_convert_type(halves[0] | (halves[1] << 16), jnp.float32)


def _reduce(value, destination):
    """Sum [n, rows, 128] words' values over n into ``destination`` as BF16 words."""
    import jax.numpy as jnp

    destination[...] = _encode(jnp.sum(_decode(value), axis=1))


def _tail_on_32_ranks(
    groups, pair_split, group_receives=False, rows=ROWS, group_lanes=1, apart=False
):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    lane_payload = groups * rows
    host_rows = dm._host_partial_rows(lane_payload, groups)
    # Several groups off whole tiles (ROUTED_SEND_SMALL_GROUPS): each group on whole
    # tiles, here and in the send buffer.
    stride = host_rows // groups if groups > 1 else rows
    # apart (ROUTED_HOST_GATHER_APART_SHAPES): the group sums and the gather in the rows
    # after the four hosts' partials.
    sums_region = 4 if apart else 0
    gather_row = sums_region * host_rows

    def kernel(
        partial_ref,
        out_ref,
        send_buf,
        slots,
        host_sums,
        sends,
        recvs,
        receives,
        consumed,
        pair_send,
        pair_receive,
    ):
        rank = jax.lax.axis_index("tp")
        lane, host = rank % 8, rank // 8
        own_tokens = lane % 2 == rank // 16
        if stride == rows:
            send_buf[...] = partial_ref[...]
        for group in range(8 * groups if stride != rows else 0):
            send_buf[pl.ds(group * stride, rows)] = partial_ref[
                pl.ds(group * rows, rows)
            ]
        # group_lanes > 1 (moe's send_routed_group at two tokens a lane): each stream
        # group's lanes' shards, at their rows (interpret mode cannot copy from the
        # kernel's reshaped shard view).
        for group in range(8 // group_lanes):
            for k in range(group_lanes if group_lanes > 1 else 0):
                target = group * group_lanes + k
                dm._send_partial_to_owners(
                    send_buf.at[pl.ds(target * lane_payload, lane_payload)],
                    slots,
                    target,
                    0,
                    0,
                    lane_payload,
                    sends,
                    receives,
                )
        for group in range(8 * groups if group_lanes == 1 else 0):
            target = group // groups
            dm._send_partial_to_owners(
                send_buf.at[pl.ds(group * stride, rows)],
                slots,
                target,
                (group % groups) * stride,
                group % groups,
                lane_payload,
                sends,
                receives,
                groups=groups,
            )

        def receive(offset, group=None):
            # group_receives: the sibling's shard on one receive, each other chip's
            # groups on their own. The sibling's offset is the literal 1; the others
            # are traced when the group is (_sum_host_partials sends in arrival order).
            if group_receives and not (isinstance(offset, int) and offset == 1):
                return recvs.at[1 + (offset // 2 - 1) * groups + group]
            return recvs.at[offset - 1]

        def direct_copy(view, offset, group=None):
            return pltpu.make_async_remote_copy(
                view,
                view,
                sends.at[offset - 1],
                receive(offset, group),
                device_id=(rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )

        def direct_receive(view, offset, group=None):
            return pltpu.make_async_copy(view, view, receive(offset, group))

        def slot(source_lane):
            return slots.at[source_lane, gather_row : gather_row + lane_payload, :]

        if pair_split:
            send_group, finish = dm._pair_split_gather_by_groups(
                own_tokens,
                slot,
                groups,
                rows,
                direct_copy,
                direct_receive,
                (pair_send.at[0], pair_receive.at[0]),
                group_landed=(
                    (
                        lambda offset, group: (
                            pl.semaphore_read(receive(offset, group))
                            >= ROWS * 128 * 4 // 32
                        )
                    )
                    if group_receives
                    else None
                ),
            )
        else:
            send_group, finish = dm._direct_gather_by_groups(
                own_tokens,
                slot,
                groups,
                rows,
                direct_copy,
                direct_receive,
                **(
                    {
                        "group_slot": lambda g: slots.at[
                            lane, pl.ds(gather_row + g * stride, rows)
                        ]
                    }
                    if stride != rows
                    else {}
                ),
            )
        for offset in range(7, 0, -1):

            @pl.when((lane ^ offset) % 2 == rank // 16)
            def wait_in_host_sends(offset=offset):
                pltpu.make_async_remote_copy(
                    send_buf.at[pl.ds(0, lane_payload)],
                    slots.at[lane, :lane_payload],
                    sends.at[offset - 1],
                    recvs.at[offset - 1],
                    device_id=(rank ^ offset,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).wait_send()

        pl.when(own_tokens)(
            lambda: dm._sum_host_partials(
                slots,
                host_sums,
                send_buf.at[pl.ds(lane * groups * stride, groups * stride)],
                groups,
                rows,
                receives,
                None if apart else consumed,
                _reduce,
                send_group,
                sums_region=sums_region,
            )
        )
        finish()
        for o in (1, 2, 3):
            for _ in range(4):
                pltpu.make_async_remote_copy(
                    host_sums.at[host, :lane_payload],
                    host_sums.at[host, :lane_payload],
                    sends.at[6 + o],
                    recvs.at[6 + o],
                    device_id=(rank ^ (8 * o),),
                    device_id_type=pl.DeviceIdType.MESH,
                ).wait_send()
        if stride == rows:
            out_ref[...] = slots[:, gather_row : gather_row + lane_payload, :]
        for g in range(groups if stride != rows else 0):
            out_ref[:, pl.ds(g * rows, rows)] = slots[
                :, pl.ds(gather_row + g * stride, rows), :
            ]

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, lane_payload, 128), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((8 * groups * stride, 128), jnp.float32),
            pltpu.VMEM((8, (5 if apart else 4) * host_rows, 128), jnp.float32),
            pltpu.VMEM((4, host_rows, 128), jnp.float32),
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((4, dm.ROUTED_TAIL_MAX_GROUPS)),
            pltpu.SemaphoreType.REGULAR((dm.ROUTED_TAIL_MAX_GROUPS + 1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=0),
    )
    mesh = Mesh(
        np.asarray(sorted(jax.devices("cpu"), key=lambda d: d.id)[:32]), ("tp",)
    )
    tail = jax.jit(
        jax.shard_map(
            lambda x: call(x[0])[None],
            mesh=mesh,
            in_specs=P("tp"),
            out_specs=P("tp"),
            check_vma=False,
        )
    )

    keys = jax.random.split(jax.random.key(groups), 2)
    values = jax.random.normal(keys[0], (2, 32, 8 * lane_payload, 128), jnp.float32)
    # Exponents up to 24 apart: the FP32 sums round before their BF16 rounding.
    values = values * jnp.exp2(
        jax.random.randint(keys[1], values.shape, 0, 24).astype(jnp.float32)
    )
    partials = _encode(values)  # [rank, lane shard rows, 128]

    # The sum tree: each host's eight partials of a lane's shard summed by that host's
    # lane, then the four hosts' sums.
    shards = partials.reshape(
        4, 8, 8, lane_payload, 128
    )  # [host, source lane, target lane, rows, 128]
    want = []
    for lane in range(8):
        host_sums = jnp.stack(
            [
                _encode(jnp.sum(_decode(shards[host, :, lane]), axis=1))
                for host in range(4)
            ]
        )
        want.append(_encode(jnp.sum(_decode(host_sums), axis=1)))
    want = np.asarray(jnp.stack(want))  # [target lane, rows, 128]

    pltpu.reset_tpu_interpret_mode_state()
    got = np.asarray(jax.block_until_ready(tail(partials)))
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    assert not interpret_pallas_call.races.races_found, (
        groups,
        pair_split,
        group_receives,
        apart,
    )
    for rank in range(32):
        group = rank // 16
        for lane in range(group, 8, 2):
            np.testing.assert_array_equal(
                got[rank, lane].view(np.uint32),
                want[lane].view(np.uint32),
                err_msg=f"{rank=} {lane=}",
            )


def _run_on_32_ranks():
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    # Interpret mode cannot read a DMA semaphore: every group-host reads as landed, so
    # the arrival order is index order and each sum waits for its partials.
    pl.semaphore_read = lambda semaphore: jnp.int32(1 << 30)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        _tail_on_32_ranks(1, False)  # B8x4
        _tail_on_32_ranks(2, True)  # B16x4
        _tail_on_32_ranks(2, True, group_receives=True)
        _tail_on_32_ranks(3, True, group_receives=True)  # an odd group count
        _tail_on_32_ranks(1, False, rows=LANE_ROWS, group_lanes=2)  # B2x8/B4x4
        _tail_on_32_ranks(1, False, apart=True)  # B8x4, gather apart
        _tail_on_32_ranks(
            2, False, rows=LANE_ROWS, apart=True
        )  # B8x4, two-token groups (off whole tiles), gather apart
        _tail_on_32_ranks(
            1, False, rows=LANE_ROWS, group_lanes=2, apart=True
        )  # B2x8/B4x4, gather apart
        _tail_on_32_ranks(
            4, False, rows=TOKEN_ROWS, apart=True
        )  # B8x4, one-token groups, gather apart
        _tail_on_32_ranks(
            2, False, rows=TOKEN_ROWS, apart=True
        )  # B2x8/B4x4, one-token groups, gather apart


def test_routed_host_partials_on_32_interpreted_ranks():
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
        "from tests.megakernel.kimi_k3.test_routed_host_partials import "
        "_run_on_32_ranks; _run_on_32_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
