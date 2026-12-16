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
"""Latency-bound all-reduce of a small activation over chips of two cores.

A decode step's all-reduce moves a few hundred KiB at most, so its cost is the
number of dependent transfer rounds, not bytes. This kernel takes three short
rounds, each to direct peers, with device ``2c + b`` core ``b`` of chip ``c``:

    swap     each core sends its partner core (same chip) the half of the
             columns the partner owns, and adds the partner's copy of its own
             half: the chip's sum of that half;
    push     each core sends that chip sum straight to the cores owning the
             same half on every other chip, and adds the chip sums in chip
             order;
    return   each core sends the reduced half to its partner core.

The reduce-scatter/all-gather all-reduce of kernels/experimental/moe_tp_decode
needs the width to split into whole lane tiles per device, which 2304 over 8
devices does not.

Each half's chip sum is computed on one core and the chip sums are added in
chip order, so every core gets the same result. Each add is fp32; the chip
sums travel in the input dtype (an fp32 wire measured 1.1-2.4 us slower per
call at 16-32 rows of 2304 on tpu7x), so a result is rounded twice, as a ring
all-reduce in the input dtype rounds at every step.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# The barrier semaphore every call of this kernel shares (CompilerParams).
COLLECTIVE_ID = 0
_LANES = 128


def _kernel(
    x_hbm,
    o_ref,
    own,
    partner_half,
    chip_sums,
    local_sem,
    swap_sems,
    push_send_sems,
    push_recv_sems,
    return_sems,
    *,
    axis_name: str,
    num_chips: int,
):
    logical = pl.DeviceIdType.LOGICAL
    me = jax.lax.axis_index(axis_name)
    core = me % 2
    chip = me // 2
    partner = me + 1 - 2 * core

    def same_core_on(offset):
        return jax.lax.rem(chip + offset, num_chips) * 2 + core

    # A core writes into a peer's scratch only once the peer has entered the
    # call, which the peer signals on the barrier semaphore. The partner
    # signals with a weight the other chips' signals cannot reach together,
    # so the swap starts as soon as the partner is in, and the wait for the
    # other chips overlaps it. No peer can signal for its next call before
    # this core has sent it this call's data, so the counts never mix calls.
    others = [same_core_on(k) for k in range(1, num_chips)]
    partner_weight = len(others) + 1
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(
        barrier, partner_weight, device_id=partner, device_id_type=logical
    )
    for peer in others:
        pl.semaphore_signal(barrier, 1, device_id=peer, device_id_type=logical)
    pl.semaphore_wait(barrier, partner_weight)

    half = o_ref.shape[1] // 2
    own_cols = pl.ds(pl.multiple_of(core * half, _LANES), half)
    partner_cols = pl.ds(pl.multiple_of((1 - core) * half, _LANES), half)

    swap = pltpu.make_async_remote_copy(
        x_hbm.at[:, partner_cols],
        partner_half,
        swap_sems.at[0],
        swap_sems.at[1],
        device_id=partner,
        device_id_type=logical,
    )
    swap.start()
    local = pltpu.make_async_copy(x_hbm.at[:, own_cols], own, local_sem)
    local.start()
    local.wait()
    swap.wait_recv()
    chip_sums[chip] = (
        own[...].astype(jnp.float32) + partner_half[...].astype(jnp.float32)
    ).astype(chip_sums.dtype)

    if others:
        pl.semaphore_wait(barrier, len(others))
    # Offset k sends through semaphore slot k, so the receiver's slot k holds
    # the push of the chip k behind it.
    pushes = [
        pltpu.make_async_remote_copy(
            chip_sums.at[chip],
            chip_sums.at[chip],
            push_send_sems.at[k],
            push_recv_sems.at[k],
            device_id=others[k - 1],
            device_id_type=logical,
        )
        for k in range(1, num_chips)
    ]
    for push in pushes:
        push.start()
    for push in pushes:
        push.wait_recv()
    total = chip_sums[0].astype(jnp.float32)
    for c in range(1, num_chips):
        total = total + chip_sums[c].astype(jnp.float32)
    o_ref[:, own_cols] = total.astype(o_ref.dtype)

    back = pltpu.make_async_remote_copy(
        o_ref.at[:, own_cols],
        o_ref.at[:, own_cols],
        return_sems.at[0],
        return_sems.at[1],
        device_id=partner,
        device_id_type=logical,
    )
    back.start()
    back.wait_recv()
    swap.wait_send()
    for push in pushes:
        push.wait_send()
    back.wait_send()


def supports(num_devices: int, rows: int, hidden: int) -> bool:
    """Chips of two cores, and a width that halves into whole lane tiles."""
    del rows
    return num_devices >= 2 and num_devices % 2 == 0 and hidden % (2 * _LANES) == 0


def direct_all_reduce_local(
    x: jax.Array,
    *,
    axis_name: str,
    num_devices: int,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """`psum(x, axis_name)` for this device's `x` [rows, hidden]; call it
    inside a shard_map over `axis_name`, whose mesh index ``2c + b`` must be
    core ``b`` of chip ``c``."""
    rows, hidden = x.shape
    if not supports(num_devices, rows, hidden):
        raise ValueError(
            f"direct_all_reduce: {num_devices} devices, hidden {hidden} unsupported"
        )
    num_chips = num_devices // 2
    half = hidden // 2
    return pl.pallas_call(
        functools.partial(_kernel, axis_name=axis_name, num_chips=num_chips),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((rows, half), x.dtype),
            pltpu.VMEM((rows, half), x.dtype),
            pltpu.VMEM((num_chips, rows, half), x.dtype),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((num_chips,)),
            pltpu.SemaphoreType.DMA((num_chips,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            # The explicit barrier above replaces Mosaic's entry barrier.
            skip_device_barrier=True,
        ),
        name="inkling2_mini_direct_all_reduce",
        interpret=interpret,
    )(x)
