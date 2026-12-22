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
from typing import Any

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
    *refs,
    axis_name: str,
    num_chips: int,
    piece_tiles: int,
    starts: list[int],
    prologue: Any = None,
    epilogue: Any = None,
):
    num_x = 1 if prologue is None else prologue.num_inputs
    x_inputs, refs = refs[:num_x], refs[num_x:]
    num_inputs = 0 if epilogue is None else epilogue.num_inputs
    epilogue_inputs, refs = refs[:num_inputs], refs[num_inputs:]
    num_outputs = 0 if epilogue is None else len(epilogue.out_specs())
    o_ref, epilogue_outputs = refs[0], refs[1 : 1 + num_outputs]
    (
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
        *extra_scratch,
    ) = refs[1 + num_outputs :]
    # Without a prologue the input is x_inputs[0], in HBM; with one, the
    # prologue makes it, the partner's half into x_send.
    make, x_send = None, None
    if prologue is not None:
        num_scratch = len(prologue.scratch_shapes())
        x_send, prologue_scratch = extra_scratch[0], extra_scratch[1 : 1 + num_scratch]
        extra_scratch = extra_scratch[1 + num_scratch :]
        make = prologue.bind(x_inputs, prologue_scratch)
    epilogue_scratch = extra_scratch
    me = jax.lax.axis_index(axis_name)
    core = me % 2
    chip = me // 2
    partner = me + 1 - 2 * core
    same_core = [jax.lax.rem(chip + k, num_chips) * 2 + core for k in range(num_chips)]
    half = o_ref.shape[1] // 2
    piece = piece_tiles * _LANES
    mine = _select(chip, starts) * _LANES
    stage = None
    if epilogue is not None:
        stage = epilogue.bind(
            epilogue_inputs,
            epilogue_outputs,
            epilogue_scratch,
            core * half + mine,
            piece,
        )
        stage.start()
    if make is not None:
        make.start()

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
    partner_start = pl.multiple_of((1 - core) * half, _LANES)
    if make is not None:
        # The half the partner adds first, while the partner comes in; this
        # core's own half while the swap is in flight.
        make.wait()
        make.write(x_send, partner_start, half)
    pl.semaphore_wait(barrier, partner_weight)

    own_cols = _columns(core * half, half)
    swap = pltpu.make_async_remote_copy(
        x_send if x_send is not None else x_inputs[0].at[:, pl.ds(partner_start, half)],
        partner_half,
        swap_sems.at[0],
        swap_sems.at[1],
        device_id=(partner,),
    )
    swap.start()
    if make is not None:
        make.write(own, pl.multiple_of(core * half, _LANES), half)
    else:
        local = pltpu.make_async_copy(x_inputs[0].at[:, own_cols], own, local_sem)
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
    landed[0] = chip_sum[:, _columns(mine, piece)]
    if stage is not None:
        stage.before_reduce()
    for copy in scatters:
        copy.wait_recv()
    total = landed[jax.lax.rem(chip, num_chips)].astype(jnp.float32)
    for c in range(1, num_chips):
        total += landed[jax.lax.rem(chip - c + num_chips, num_chips)].astype(
            jnp.float32
        )
    total = total.astype(reduced.dtype)
    reduced[...] = total if stage is None else stage.transform(total)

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
    if stage is not None:
        stage.after_gather()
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
    if stage is not None:
        stage.finish()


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


def piece_columns(index: int, num_devices: int, hidden: int) -> tuple[int, int]:
    """For mesh index ``index``: the first column of the piece it reduces,
    and the end of the columns from there that no other piece starts in (the
    pieces' owned columns ``[start, end)`` partition the row)."""
    num_chips = num_devices // 2
    half = hidden // 2
    _, starts = pieces(half // _LANES, num_chips)
    core, chip = index % 2, index // 2
    ends = [*starts[1:], half // _LANES]
    base = core * half
    return base + starts[chip] * _LANES, base + ends[chip] * _LANES


def vmem_bytes(
    num_devices: int, rows: int, hidden: int, itemsize: int, prologue: Any = None
) -> int:
    """VMEM of a call's output and scratch, and of its ``prologue``'s."""
    num_chips = num_devices // 2
    half = hidden // 2
    piece = piece_width(num_devices, hidden)
    total = (
        rows * hidden + 3 * rows * half + (num_chips + 1) * rows * piece
    ) * itemsize
    if prologue is not None:
        total += rows * half * itemsize + prologue.vmem_bytes()
    return total


def piece_width(num_devices: int, hidden: int) -> int:
    """Columns of the piece each device reduces."""
    piece_tiles, _ = pieces(hidden // 2 // _LANES, num_devices // 2)
    return piece_tiles * _LANES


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
    (out,) = _call(
        x, None, (), axis_name=axis_name, num_devices=num_devices, interpret=interpret
    )
    return out


def direct_all_reduce_epilogue(
    x: jax.Array,
    epilogue: Any,
    *operands: jax.Array,
    axis_name: str,
    num_devices: int,
    interpret: bool | pltpu.InterpretParams = False,
) -> tuple[jax.Array, ...]:
    """`direct_all_reduce_local` that gathers ``epilogue``'s transform of the
    reduced piece instead of the piece (``kernels/piece_conv.py:PieceConv``):
    returns the gathered result and the epilogue's outputs. ``epilogue``
    binds ``operands`` and its outputs and scratch inside the call to an
    object whose ``start()`` runs first, ``before_reduce()`` while the
    scatter is in flight, ``transform(piece)`` on the reduced piece,
    ``after_gather()`` while the gather is in flight and ``finish()`` last."""
    return _call(
        x,
        epilogue,
        operands,
        axis_name=axis_name,
        num_devices=num_devices,
        interpret=interpret,
    )


def direct_all_reduce_prologue_epilogue(
    prologue: Any,
    prologue_operands: tuple[jax.Array, ...],
    epilogue: Any,
    *operands: jax.Array,
    axis_name: str,
    num_devices: int,
    interpret: bool | pltpu.InterpretParams = False,
) -> tuple[jax.Array, ...]:
    """`direct_all_reduce_epilogue` of an input ``prologue`` makes inside the
    call from ``prologue_operands`` (``prologue.operands(...)``), a
    ``[prologue.tokens, prologue.hidden]`` array of ``prologue.dtype``
    (``kernels/moe_ring_placement.py:OnehotCombinePrologue``). ``prologue``
    binds its operands and scratch to an object whose ``start()`` runs first
    (before the peers are signalled), ``wait()`` before the first input is
    read and ``write(dst, column, width)`` writes the input's columns
    ``[column, column + width)`` into the VMEM ref ``dst``: the partner's
    half before the swap, this device's own while the swap is in flight."""
    return _call(
        None,
        epilogue,
        operands,
        prologue=prologue,
        prologue_operands=prologue_operands,
        axis_name=axis_name,
        num_devices=num_devices,
        interpret=interpret,
    )


def _call(
    x: jax.Array | None,
    epilogue: Any,
    operands: tuple[jax.Array, ...],
    *,
    prologue: Any = None,
    prologue_operands: tuple[jax.Array, ...] = (),
    axis_name: str,
    num_devices: int,
    interpret: bool | pltpu.InterpretParams,
) -> tuple[jax.Array, ...]:
    if prologue is None:
        assert x is not None
        rows, hidden = x.shape
        dtype, inputs = x.dtype, (x,)
        in_specs = [pl.BlockSpec(memory_space=pl.ANY)]
    else:
        assert x is None and len(prologue_operands) == prologue.num_inputs
        rows, hidden = prologue.tokens, prologue.hidden
        dtype, inputs = jnp.dtype(prologue.dtype), prologue_operands
        in_specs = prologue.in_specs()
    if not supports(num_devices, rows, hidden):
        raise ValueError(
            f"direct_all_reduce: {num_devices} devices, hidden {hidden} unsupported"
        )
    num_chips = num_devices // 2
    half = hidden // 2
    piece_tiles, starts = pieces(half // _LANES, num_chips)
    piece = piece_tiles * _LANES
    out_specs = [pl.BlockSpec(memory_space=pltpu.VMEM)]
    out_shape = [jax.ShapeDtypeStruct((rows, hidden), dtype)]
    extra_scratch = []
    if prologue is not None:
        # The partner's half, made before the swap sends it.
        extra_scratch += [pltpu.VMEM((rows, half), dtype), *prologue.scratch_shapes()]
    if epilogue is not None:
        assert len(operands) == epilogue.num_inputs
        in_specs += epilogue.in_specs()
        out_specs += epilogue.out_specs()
        out_shape += epilogue.out_shapes(piece, dtype)
        extra_scratch += epilogue.scratch_shapes(rows, piece)
    cost = None
    if epilogue is None and prologue is None:
        # A plain all-reduce keeps its single-array signature.
        (out_shape,), (out_specs,) = out_shape, out_specs
    else:
        # What the call moves, so XLA's scheduler does not take it for free:
        # the input and output, the swap and return halves, and the scatter
        # and gather pieces of the other chips.
        itemsize = dtype.itemsize
        remote = 2 * rows * half + 2 * (num_chips - 1) * rows * piece
        flops = 0 if epilogue is None else epilogue.flops(rows, piece)
        accessed = 2 * rows * hidden * itemsize
        if prologue is not None:
            flops += prologue.flops()
            accessed += prologue.bytes_accessed() - rows * hidden * itemsize
        cost = pl.CostEstimate(
            flops=flops,
            transcendentals=0,
            bytes_accessed=accessed,
            remote_bytes_transferred=remote * itemsize,
        )
    result = pl.pallas_call(
        functools.partial(
            _kernel,
            axis_name=axis_name,
            num_chips=num_chips,
            piece_tiles=piece_tiles,
            starts=starts,
            prologue=prologue,
            epilogue=epilogue,
        ),
        out_shape=out_shape,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=[
            pltpu.VMEM((rows, half), dtype),
            pltpu.VMEM((rows, half), dtype),
            pltpu.VMEM((rows, half), dtype),
            pltpu.VMEM((num_chips, rows, piece), dtype),
            pltpu.VMEM((rows, piece), dtype),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((num_chips,)),
            pltpu.SemaphoreType.DMA((num_chips,)),
            pltpu.SemaphoreType.DMA((num_chips,)),
            pltpu.SemaphoreType.DMA((num_chips,)),
            pltpu.SemaphoreType.DMA((2,)),
            *extra_scratch,
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            # The explicit handshake above replaces Mosaic's entry barrier.
            skip_device_barrier=True,
        ),
        name="inkling2_direct_all_reduce",
        cost_estimate=cost,
        interpret=interpret,
    )(*inputs, *operands)
    return (result,) if epilogue is None and prologue is None else tuple(result)
