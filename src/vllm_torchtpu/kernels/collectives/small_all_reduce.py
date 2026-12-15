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
"""Pallas all-reduce kernels for small bf16 ``[rows, hidden]`` blocks.

Supports two forms inside a ``jax.shard_map`` over a 1-D mesh axis:
  - ``ONESHOT``: every core pushes its full block to every peer and sums in
    float32 locally.
  - ``HIER_2STAGE``: four-step reduce-scatter and all-gather assuming adjacent
    mesh indices ``(2k, 2k + 1)`` share a physical chip (intra-chip RS of
    ``hidden / 2``, inter-chip RS of ``hidden / num_cores``, inter-chip AG,
    intra-chip AG).
"""

from enum import StrEnum

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
ONE_SHOT_MAX_BYTES = 32 * 1024
# Distinct from fused_moe (0), deepseek_v4 (3, 4), and route_plan (5).
COLLECTIVE_ID = 6


class AllReduceForm(StrEnum):
    """Algorithm selected by ``small_all_reduce``."""

    ONESHOT = "oneshot"
    HIER_2STAGE = "hier_2stage"


def select_form(rows: int, hidden: int, itemsize: int) -> AllReduceForm:
    """Return the all-reduce form for a ``rows x hidden`` block."""
    if rows * hidden * itemsize <= ONE_SHOT_MAX_BYTES:
        return AllReduceForm.ONESHOT
    return AllReduceForm.HIER_2STAGE


def _barrier(num_cores: int, axis: str) -> None:
    """All-to-all barrier across ``num_cores`` on ``axis``."""
    # One barrier per call suffices because each core exits only after receiving
    # every peer's data, which peers send only after passing this barrier.
    sem = pltpu.get_barrier_semaphore()
    for peer in range(num_cores):
        pl.semaphore_signal(
            sem,
            1,
            device_id={axis: jnp.int32(peer)},
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(sem, num_cores)


def _wait_bytes(ref_slice, sem) -> None:
    """Block until ``sem`` has counted the byte size of ``ref_slice``."""
    pltpu.make_async_copy(ref_slice, ref_slice, sem).wait()


def _push(src, dst, send_sem, recv_sem, peer, axis: str) -> None:
    """Start an async remote DMA from ``src`` to ``dst`` on ``peer``."""
    pltpu.make_async_remote_copy(
        src_ref=src,
        dst_ref=dst,
        send_sem=send_sem,
        recv_sem=recv_sem,
        device_id={axis: jnp.int32(peer)},
        device_id_type=pl.DeviceIdType.MESH,
    ).start()


def _sum_slots(slots, count: int) -> jax.Array:
    """Accumulate ``slots[0:count]`` in float32."""
    acc = slots[0].astype(jnp.float32)
    for idx in range(1, count):
        acc = acc + slots[idx].astype(jnp.float32)
    return acc


def _launch(
    kernel, x: jax.Array, rank: jax.Array, scratch, collective_id: int, name: str
):
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM), pl.BlockSpec()],
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            disable_bounds_checks=True,
        ),
        name=name,
    )(rank.astype(jnp.int32), x)


def _oneshot(
    x: jax.Array, rank: jax.Array, num_cores: int, axis: str, collective_id: int
) -> jax.Array:
    rows, hidden = x.shape

    def kernel(rank_ref, x_ref, out_ref, arrivals, send_sem, recv_sem):
        me = rank_ref[0]
        _barrier(num_cores, axis)
        for peer in range(num_cores):

            @pl.when(jnp.int32(peer) != me)
            def _(peer=peer):
                _push(x_ref, arrivals.at[me], send_sem, recv_sem, peer, axis)

        arrivals[pl.ds(me, 1)] = x_ref[...][None]
        _wait_bytes(arrivals.at[pl.ds(0, num_cores - 1)], recv_sem)
        out_ref[...] = _sum_slots(arrivals, num_cores).astype(out_ref.dtype)
        _wait_bytes(arrivals.at[pl.ds(0, num_cores - 1)], send_sem)

    scratch = [
        pltpu.VMEM((num_cores, rows, hidden), x.dtype),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
    ]
    return _launch(
        kernel, x, rank, scratch, collective_id, f"small_all_reduce_oneshot_r{rows}"
    )


def _hier_2stage(
    x: jax.Array, rank: jax.Array, num_cores: int, axis: str, collective_id: int
) -> jax.Array:
    num_chips = num_cores // 2
    num_peers = num_chips - 1
    rows, hidden = x.shape
    half = hidden // 2
    own = hidden // num_cores

    def kernel(
        rank_ref,
        x_ref,
        out_ref,
        s1_send,
        s1_recv,
        s1_sum,
        s2_mine,
        s2_slices,
        s3_gathered,
        s4_send,
        s4_recv,
        send1,
        recv1,
        send2,
        recv2,
        send3,
        recv3,
        send4,
        recv4,
    ):
        me = rank_ref[0]
        _barrier(num_cores, axis)

        subcore = me & jnp.int32(1)
        chip = me >> jnp.int32(1)
        partner = me ^ jnp.int32(1)

        # Stage 1: intra-chip reduce-scatter of (rows, half).
        @pl.when(subcore == 0)
        def _():
            s1_send[...] = x_ref[:, pl.ds(half, half)]

        @pl.when(subcore == 1)
        def _():
            s1_send[...] = x_ref[:, pl.ds(0, half)]

        _push(s1_send, s1_recv, send1, recv1, partner, axis)
        _wait_bytes(s1_recv, recv1)

        # Round the intra-chip sum to bf16 to halve inter-chip DMA volume.
        @pl.when(subcore == 0)
        def _():
            s1_sum[...] = (
                x_ref[:, pl.ds(0, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        @pl.when(subcore == 1)
        def _():
            s1_sum[...] = (
                x_ref[:, pl.ds(half, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        # Stage 2: inter-chip reduce-scatter of (rows, own).
        for chip_idx in range(num_chips):
            s2_mine[chip_idx] = s1_sum[:, pl.ds(chip_idx * own, own)]
        for chip_idx in range(num_chips):

            @pl.when(jnp.int32(chip_idx) != chip)
            def _(chip_idx=chip_idx):
                peer = (jnp.int32(chip_idx) << jnp.int32(1)) | subcore
                _push(
                    s2_mine.at[chip_idx], s2_slices.at[chip], send2, recv2, peer, axis
                )

        s2_slices[pl.ds(chip, 1)] = s2_mine[pl.ds(chip, 1)]
        _wait_bytes(s2_slices.at[pl.ds(0, num_peers)], recv2)
        s3_gathered[pl.ds(chip, 1)] = _sum_slots(s2_slices, num_chips).astype(
            x_ref.dtype
        )[None]

        # Stage 3: inter-chip all-gather of (rows, own).
        for chip_idx in range(num_chips):

            @pl.when(jnp.int32(chip_idx) != chip)
            def _(chip_idx=chip_idx):
                peer = (jnp.int32(chip_idx) << jnp.int32(1)) | subcore
                _push(
                    s3_gathered.at[chip],
                    s3_gathered.at[chip],
                    send3,
                    recv3,
                    peer,
                    axis,
                )

        _wait_bytes(s3_gathered.at[pl.ds(0, num_peers)], recv3)
        for chip_idx in range(num_chips):
            s4_send[:, pl.ds(chip_idx * own, own)] = s3_gathered[chip_idx]

        # Stage 4: intra-chip all-gather of (rows, half).
        _push(s4_send, s4_recv, send4, recv4, partner, axis)

        @pl.when(subcore == 0)
        def _():
            out_ref[:, pl.ds(0, half)] = s4_send[...]

        @pl.when(subcore == 1)
        def _():
            out_ref[:, pl.ds(half, half)] = s4_send[...]

        _wait_bytes(s4_recv, recv4)

        @pl.when(subcore == 0)
        def _():
            out_ref[:, pl.ds(half, half)] = s4_recv[...]

        @pl.when(subcore == 1)
        def _():
            out_ref[:, pl.ds(0, half)] = s4_recv[...]

        _wait_bytes(s1_send, send1)
        _wait_bytes(s2_slices.at[pl.ds(0, num_peers)], send2)
        _wait_bytes(s3_gathered.at[pl.ds(0, num_peers)], send3)
        _wait_bytes(s4_send, send4)

    scratch = [
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((num_chips, rows, own), x.dtype),
        pltpu.VMEM((num_chips, rows, own), x.dtype),
        pltpu.VMEM((num_chips, rows, own), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        *[pltpu.SemaphoreType.DMA] * 8,
    ]
    return _launch(
        kernel,
        x,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_hier_2stage_n{num_cores}_r{rows}",
    )


def small_all_reduce(
    x: jax.Array,
    rank: jax.Array,
    *,
    num_cores: int,
    axis: str,
    form: AllReduceForm | None = None,
    collective_id: int = COLLECTIVE_ID,
) -> jax.Array:
    """Sum ``x`` across ``num_cores`` devices of ``axis`` inside ``shard_map``.

    Args:
        x: Local ``bfloat16`` array of shape ``[rows, hidden]`` with positive
            dimensions and ``hidden`` divisible by ``num_cores * LANES``.
        rank: Integer array of shape ``[1]`` holding this core's index on
            ``axis``.
        num_cores: Number of cores on ``axis`` (``>= 2`` for ``ONESHOT``, even
            ``>= 4`` for ``HIER_2STAGE``).
        axis: Mesh axis name.
        form: Explicit algorithm, or ``None`` to choose via ``select_form``.
        collective_id: Barrier semaphore group ID.

    Returns:
        Reduced ``bfloat16`` array of shape ``[rows, hidden]``.

    Raises:
        ValueError: If input shape, dtype, ``num_cores``, or ``form`` is
            unsupported.
    """
    if x.ndim != 2 or x.shape[0] <= 0 or x.shape[1] <= 0:
        raise ValueError(f"Expected non-empty 2D x, got shape {x.shape}.")
    if x.dtype != jnp.bfloat16:
        raise ValueError(f"Expected bfloat16 x, got {x.dtype}.")
    if rank.shape != (1,) or not jnp.issubdtype(rank.dtype, jnp.integer):
        raise ValueError(
            f"Expected integer rank of shape (1,), got {rank.shape} {rank.dtype}."
        )
    if num_cores < 2:
        raise ValueError(f"Expected num_cores >= 2, got {num_cores}.")
    rows, hidden = x.shape
    if hidden % (num_cores * LANES) != 0:
        raise ValueError(
            f"hidden ({hidden}) must be divisible by num_cores * LANES "
            f"({num_cores * LANES})."
        )
    selected = (
        select_form(rows, hidden, jnp.dtype(x.dtype).itemsize) if form is None else form
    )
    match selected:
        case AllReduceForm.ONESHOT:
            return _oneshot(x, rank, num_cores, axis, collective_id)
        case AllReduceForm.HIER_2STAGE:
            if num_cores < 4 or num_cores % 2 != 0:
                raise ValueError(
                    f"hier_2stage requires even num_cores >= 4, got {num_cores}."
                )
            return _hier_2stage(x, rank, num_cores, axis, collective_id)
        case _:
            raise ValueError(f"Unsupported AllReduceForm: {selected!r}.")
