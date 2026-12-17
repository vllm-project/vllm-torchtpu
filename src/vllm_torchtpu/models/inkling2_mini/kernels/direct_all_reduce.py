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

A decode step's all-reduce moves a few hundred KiB, so its cost is the number
of dependent transfer rounds, not bytes. Device ``2c + b`` is core ``b`` of
chip ``c``; core ``b`` owns column half ``b``. Four rounds, each to direct
peers:

    swap     each core sends its partner core (same chip) the half the
             partner owns and adds the partner's copy of its own half: the
             chip's sum of that half;
    scatter  the half is cut into one piece per chip; each core sends piece
             ``q`` of its chip sum to the same core of chip ``q`` and adds the
             chip sums of its own piece in chip order;
    gather   each core sends its reduced piece to the same core of every
             other chip;
    return   each core sends its reduced half to its partner core.

Pieces are equal runs of whole lane tiles. When the tiles do not divide
evenly, neighbouring pieces overlap; both owners of an overlapped column add
the same values in the same order and write the same bits. Every element is
therefore summed in one fixed order and every device gets the same result.
Sums are fp32; data travels in the input dtype.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# The barrier semaphore every call of this kernel shares (CompilerParams). The
# handshake counts only this kernel's signals, so no other kernel that can run
# in the same program may use this id (the fused MoE kernels take 0, the
# DeepSeek-V4 ones 3 and 4, the MoE route plan 5).
COLLECTIVE_ID = 6
_LANES = 128


def pieces(tiles: int, parts: int) -> tuple[int, list[int]]:
    """Size and starts (in lane tiles) of ``parts`` equal pieces covering
    ``tiles``, overlapping where ``parts`` does not divide ``tiles``."""
    size = -(-tiles // parts)
    if parts == 1:
        return size, [0]
    return size, [q * (tiles - size) // (parts - 1) for q in range(parts)]


def _select(index: jax.Array, values: list[int]) -> jax.Array:
    out = jnp.int32(values[0])
    for k, value in enumerate(values[1:], 1):
        out = jnp.where(index == k, jnp.int32(value), out)
    return out


def _columns(start: jax.Array | int, size: int) -> pl.Slice:
    return pl.ds(pl.multiple_of(start, _LANES), size)


def _kernel(
    x_hbm,
    o_ref,
    own,
    partner_half,
    chip_sum,
    landed,
    reduced,
    local_sem,
    swap_sems,
    scatter_send,
    scatter_recv,
    gather_send,
    gather_recv,
    return_sems,
    *,
    axis_name: str,
    num_chips: int,
    piece_tiles: int,
    starts: list[int],
):
    me = jax.lax.axis_index(axis_name)
    core = me % 2
    chip = me // 2
    partner = me + 1 - 2 * core
    same_core = [jax.lax.rem(chip + k, num_chips) * 2 + core for k in range(num_chips)]
    half = o_ref.shape[1] // 2
    piece = piece_tiles * _LANES

    # A core writes into a peer's buffers only once the peer has entered the
    # call, which the peer signals on the barrier semaphore. The partner
    # signals with a weight the other chips' signals cannot reach together,
    # so the swap starts as soon as the partner is in and the wait for the
    # other chips overlaps it. No peer can signal for its next call before it
    # has this core's gathered piece or returned half of this call, so the
    # counts never mix calls.
    barrier = pltpu.get_barrier_semaphore()
    partner_weight = num_chips
    pl.semaphore_signal(barrier, partner_weight, device_id=(partner,))
    for peer in same_core[1:]:
        pl.semaphore_signal(barrier, 1, device_id=(peer,))
    pl.semaphore_wait(barrier, partner_weight)

    own_cols = _columns(core * half, half)
    swap = pltpu.make_async_remote_copy(
        x_hbm.at[:, _columns((1 - core) * half, half)],
        partner_half,
        swap_sems.at[0],
        swap_sems.at[1],
        device_id=(partner,),
    )
    swap.start()
    local = pltpu.make_async_copy(x_hbm.at[:, own_cols], own, local_sem)
    local.start()
    local.wait()
    swap.wait_recv()
    chip_sum[...] = (
        own[...].astype(jnp.float32) + partner_half[...].astype(jnp.float32)
    ).astype(chip_sum.dtype)
    pl.semaphore_wait(barrier, num_chips - 1)

    # Slot k of a core holds the piece of the chip k places behind it.
    scatters = []
    for k in range(1, num_chips):
        owner = jax.lax.rem(chip + k, num_chips)
        copy = pltpu.make_async_remote_copy(
            chip_sum.at[:, _columns(_select(owner, starts) * _LANES, piece)],
            landed.at[k],
            scatter_send.at[k],
            scatter_recv.at[k],
            device_id=(same_core[k],),
        )
        copy.start()
        scatters.append(copy)
    mine = _select(chip, starts) * _LANES
    landed[0] = chip_sum[:, _columns(mine, piece)]
    for copy in scatters:
        copy.wait_recv()
    total = landed[jax.lax.rem(chip, num_chips)].astype(jnp.float32)
    for c in range(1, num_chips):
        total += landed[jax.lax.rem(chip - c + num_chips, num_chips)].astype(
            jnp.float32
        )
    reduced[...] = total.astype(reduced.dtype)

    out_cols = _columns(core * half + mine, piece)
    gathers = []
    for k in range(1, num_chips):
        copy = pltpu.make_async_remote_copy(
            reduced,
            o_ref.at[:, out_cols],
            gather_send.at[k],
            gather_recv.at[k],
            device_id=(same_core[k],),
        )
        copy.start()
        gathers.append(copy)
    o_ref[:, out_cols] = reduced[...]
    for copy in gathers:
        copy.wait_recv()

    back = pltpu.make_async_remote_copy(
        o_ref.at[:, own_cols],
        o_ref.at[:, own_cols],
        return_sems.at[0],
        return_sems.at[1],
        device_id=(partner,),
    )
    back.start()
    back.wait_recv()
    swap.wait_send()
    for copy in scatters + gathers:
        copy.wait_send()
    back.wait_send()


def supports(num_devices: int, rows: int, hidden: int) -> bool:
    """At least two chips of two cores, and a half width of at least one lane
    tile per chip."""
    del rows
    return (
        num_devices >= 4
        and num_devices % 2 == 0
        and hidden % (2 * _LANES) == 0
        and hidden // (2 * _LANES) >= num_devices // 2
    )


def direct_all_reduce_local(
    x: jax.Array,
    *,
    axis_name: str,
    num_devices: int,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """`psum(x, axis_name)` for this device's `x` [rows, hidden]; call it
    inside a shard_map over `axis_name`. Any mesh order is correct; it is
    fastest when mesh index ``2c + b`` is core ``b`` of chip ``c``."""
    rows, hidden = x.shape
    if not supports(num_devices, rows, hidden):
        raise ValueError(
            f"direct_all_reduce: {num_devices} devices, hidden {hidden} unsupported"
        )
    num_chips = num_devices // 2
    half = hidden // 2
    piece_tiles, starts = pieces(half // _LANES, num_chips)
    piece = piece_tiles * _LANES
    return pl.pallas_call(
        functools.partial(
            _kernel,
            axis_name=axis_name,
            num_chips=num_chips,
            piece_tiles=piece_tiles,
            starts=starts,
        ),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((rows, half), x.dtype),
            pltpu.VMEM((rows, half), x.dtype),
            pltpu.VMEM((rows, half), x.dtype),
            pltpu.VMEM((num_chips, rows, piece), x.dtype),
            pltpu.VMEM((rows, piece), x.dtype),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((num_chips,)),
            pltpu.SemaphoreType.DMA((num_chips,)),
            pltpu.SemaphoreType.DMA((num_chips,)),
            pltpu.SemaphoreType.DMA((num_chips,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            # The explicit handshake above replaces Mosaic's entry barrier.
            skip_device_barrier=True,
        ),
        name="inkling2_direct_all_reduce",
        interpret=interpret,
    )(x)
