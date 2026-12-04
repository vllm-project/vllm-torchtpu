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
"""One-shot all-gather of small routing arrays via direct remote DMAs.

Each mesh member synchronizes on a barrier semaphore, starts a local copy into
its own output slot plus one direct remote DMA into every peer's corresponding
output slot, and waits for all outgoing and incoming transfers to complete.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Fused MoE uses 0, DeepSeek-V4 attention uses 3 and 4, route_plan uses 5.
_COLLECTIVE_ID = 6
# Dynamic slicing on dim 0 of out_hbm requires rank >= 2 on x so the tiled minor
# dimensions stay intact after indexing out_hbm.at[me].
_MIN_INPUT_NDIM = 2


class _AllGatherSemaphores[SemT](NamedTuple):
    """PyTree container for the three DMA semaphores used by ``dma_all_gather``."""

    send: SemT
    recv: SemT
    local: SemT


def _validate_inputs(x: jax.Array, *, axis: str, collective_id: int) -> None:
    """Validate array shape and collective metadata before issuing DMAs.

    Args:
        x: Local shard array to gather.
        axis: Mesh axis name to gather across.
        collective_id: Non-negative collective barrier identifier.

    Raises:
        ValueError: If any parameter violates the kernel's DMA bounds contract.
    """
    if not axis:
        msg = "dma_all_gather requires a non-empty mesh axis name"
        raise ValueError(msg)
    if collective_id < 0:
        msg = f"dma_all_gather requires collective_id >= 0, got {collective_id}"
        raise ValueError(msg)
    if x.ndim < _MIN_INPUT_NDIM or x.size == 0:
        msg = (
            "dma_all_gather requires a non-empty array with rank >= 2, "
            f"got shape {x.shape}"
        )
        raise ValueError(msg)


def _dma_all_gather_kernel(
    x_hbm: jax.Ref,
    out_hbm: jax.Ref,
    sems: _AllGatherSemaphores[jax.Ref],
    *,
    axis: str,
    num_members: int,
) -> None:
    """Execute one-shot remote DMA all-gather on each mesh member.

    Args:
        x_hbm: Input reference holding the local member's block.
        out_hbm: Output reference with leading axis ``num_members``.
        sems: Send, receive, and local DMA semaphores.
        axis: Mesh axis name along which members exchange blocks.
        num_members: Size of ``axis``.
    """
    me = lax.axis_index(axis)
    peers = [lax.rem(me + offset, num_members) for offset in range(1, num_members)]
    # Barrier before any peer writes into out_hbm. Each member exits only after
    # receiving every peer's block, so consecutive calls cannot cross signals.
    barrier = pltpu.get_barrier_semaphore()
    for peer in peers:
        peer_id: dict[str | tuple[str, ...], int | jax.Array] = {axis: peer}
        pl.semaphore_signal(
            barrier,
            1,
            device_id=peer_id,
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier, num_members - 1)

    local_copy = pltpu.make_async_copy(x_hbm, out_hbm.at[me], sems.local.at[0])
    local_copy.start()

    remote_copies = []
    for peer in peers:
        peer_id = {axis: peer}
        remote_copy = pltpu.make_async_remote_copy(
            x_hbm,
            out_hbm.at[me],
            sems.send.at[0],
            sems.recv.at[0],
            device_id=peer_id,
            device_id_type=pl.DeviceIdType.MESH,
        )
        remote_copy.start()
        remote_copies.append(remote_copy)

    for remote_copy in remote_copies:
        remote_copy.wait_send()
    # All blocks share identical byte size, so each wait retires one peer block.
    for remote_copy in remote_copies:
        remote_copy.wait_recv()
    local_copy.wait()


def dma_all_gather(
    x: jax.Array,
    *,
    axis: str,
    collective_id: int = _COLLECTIVE_ID,
    interpret: bool = False,
) -> jax.Array:
    """All-gather a small array along ``axis`` using one Pallas DMA kernel.

    Matches ``lax.all_gather(x, axis)`` with output shape
    ``(axis_size, *x.shape)`` in mesh-member order. Must be called inside
    ``shard_map`` (or another mapped context binding ``axis``).

    Args:
        x: Local member's array to gather (rank >= 2, non-empty).
        axis: Mesh axis name to gather over.
        collective_id: Barrier identifier for TPU collective synchronization.
        interpret: Whether to run in the Pallas TPU CPU interpreter.

    Returns:
        Gathered array of shape ``(axis_size, *x.shape)`` and dtype ``x.dtype``.
    """
    _validate_inputs(x, axis=axis, collective_id=collective_id)
    num_members = lax.axis_size(axis)
    if num_members == 1:
        return x[None]
    if x.size == 1:
        # Effective-scalar arrays (size 1) use scalar memory layout on TPU;
        # delegate to lax.all_gather rather than forcing an HBM DMA copy.
        return lax.all_gather(x, axis)

    out_dims = (num_members, *x.shape)
    if interpret:
        space: pl.MemorySpace | pltpu.MemorySpace = pl.ANY
        out_shape: jax.ShapeDtypeStruct | pl.MemoryRef = jax.ShapeDtypeStruct(
            out_dims, x.dtype
        )
        interpret_params: bool | pltpu.InterpretParams = pltpu.InterpretParams()
    else:
        # Keep small buffers in HBM so remote DMAs target HBM directly.
        x = pltpu.with_memory_space_constraint(x, pltpu.HBM)
        space = pltpu.HBM
        out_shape = pltpu.HBM(out_dims, x.dtype)
        interpret_params = False

    dma_sem = pltpu.SemaphoreType.DMA((1,))
    kernel = functools.partial(
        _dma_all_gather_kernel, axis=axis, num_members=num_members
    )
    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=[pl.BlockSpec(memory_space=space)],
        out_specs=pl.BlockSpec(memory_space=space),
        scratch_shapes=[
            _AllGatherSemaphores(send=dma_sem, recv=dma_sem, local=dma_sem)
        ],
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name="dma_all_gather",
        interpret=interpret_params,
    )(x)
