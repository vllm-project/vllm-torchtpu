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
"""Hand one pipeline stage's activations to the next over ICI.

The op is an XLA collective-permute. Each pipeline group (the devices holding
the same rows in every stage) is one closed cycle: every stage's block lands
on the stage after it, and the last stage's block lands on the first stage,
which ignores it. Every stage must call it at the same point in its launch
sequence; ``pp_wave`` arranges that.

The op's mesh is this device's pipeline group, unless the devices of some
pipeline group are one core of each chip of a box of several chips. libtpu
compiles a program whose devices fill a box of chips, other than one holding
the slice's first chip, for that box alone, and refuses such a subslice
unless it holds every core of its chips ("... is not a supported slice
topology"). Every device of the pipeline then runs one op over all of them,
with one cycle per pipeline group: a program over the whole slice is never
compiled as a subslice, each device still sends only its own block to its
own group's next stage, and every stage takes part in every launch either
way.
"""

import dataclasses
import inspect
import math
from collections.abc import Mapping, Sequence

import jax
import numpy as np
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, PartitionSpec
from torch_tpu._internal.pallas import jax_op

from vllm_torchtpu.distributed.mesh_utils import (
    _collect_rank_to_device_id,
    _get_current_global_rank,
    _get_tpu_global_device_id,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

AXIS = "pp"
_MESH: Mesh | None = None
_PLAN: "HandoffPlan | None" = None
_OPS: dict[tuple, object] = {}

# A device's chip coordinates and its core on that chip.
DeviceLocation = tuple[tuple[int, ...], int]


@dataclasses.dataclass(frozen=True)
class HandoffPlan:
    """The devices of the hand-off op and the cycles it permutes over."""

    # The mesh's devices, in device-id order: the runtime addresses
    # collective peers by device order.
    device_ids: tuple[int, ...]
    # Each pipeline group's mesh positions, in pipeline-rank order.
    cycles: tuple[tuple[int, ...], ...]
    # This device's group's positions, in pipeline-rank order.
    positions: tuple[int, ...]
    # The pipeline groups whose own devices libtpu would refuse; non-empty
    # when the op spans every pipeline group.
    refused_groups: tuple[tuple[int, ...], ...] = ()


def is_partial_chip_box(
    device_ids: Sequence[int], locations: Mapping[int, DeviceLocation]
) -> bool:
    """Whether the devices fill a box of several chips without holding every
    core of them, which libtpu compiles as a subslice and refuses.

    A box holding the slice's first chip compiles for the full slice; it is
    counted here all the same, so the outcome does not depend on where the
    pipeline was placed.
    """
    chips = {locations[d][0] for d in device_ids}
    if len(chips) < 2:
        return False
    volume = math.prod(
        max(chip[axis] for chip in chips) - min(chip[axis] for chip in chips) + 1
        for axis in range(len(next(iter(chips))))
    )
    if volume != len(chips):
        return False
    cores_per_chip = 1 + max(core for _, core in locations.values())
    return len(set(device_ids)) < len(chips) * cores_per_chip


def plan_handoff(
    own_group: Sequence[int],
    pp_groups: Sequence[Sequence[int]] | None,
    rank_to_device: Mapping[int, int],
    locations: Mapping[int, DeviceLocation] | None,
) -> HandoffPlan:
    """The hand-off op's devices and cycles for the pipeline group
    ``own_group`` (global ranks in pipeline-rank order).

    ``pp_groups`` lists every pipeline group of this pipeline, or is None when
    they are unknown; ``locations`` maps each device id to its chip and core,
    or is None when the runtime does not say. Without either, the op spans
    ``own_group`` alone.
    """
    groups = [tuple(own_group)]
    refused: tuple[tuple[int, ...], ...] = ()
    if pp_groups is not None and locations is not None:
        refused = tuple(
            tuple(group)
            for group in pp_groups
            if is_partial_chip_box([rank_to_device[r] for r in group], locations)
        )
        if refused:
            groups = [tuple(g) for g in pp_groups]
    device_ids = tuple(sorted(rank_to_device[r] for g in groups for r in g))
    if len(set(device_ids)) != len(device_ids):
        raise ValueError(f"pipeline groups {groups} share devices {device_ids}")
    pos = {d: i for i, d in enumerate(device_ids)}
    cycles = tuple(tuple(pos[rank_to_device[r]] for r in g) for g in groups)
    return HandoffPlan(
        device_ids=device_ids,
        cycles=cycles,
        positions=tuple(pos[rank_to_device[r]] for r in own_group),
        refused_groups=refused,
    )


def _device_locations() -> dict[int, DeviceLocation] | None:
    """Chip coordinates and core of every device, or None if the runtime's
    devices carry no coordinates."""
    devices = jax.devices()
    if not all(hasattr(d, "coords") for d in devices):
        return None
    return {
        int(d.id): (tuple(int(c) for c in d.coords), int(d.core_on_chip))
        for d in devices
    }


def _gather_pipeline_layout() -> tuple[dict[int, int], list[tuple[int, ...]] | None]:
    """Every rank's device and the pipeline groups, gathered over the world
    when the world is this one pipeline; otherwise this group's devices only.

    Collective: every worker calls it when it builds its hand-off.
    """
    import torch.distributed as dist
    from vllm.distributed.parallel_state import (
        get_pp_group,
        get_tp_group,
        get_world_group,
    )

    from vllm_torchtpu.distributed.pcp import get_pcp_world_size

    group = get_pp_group()
    world = get_world_group()
    rank = _get_current_global_rank()
    device = _get_tpu_global_device_id()
    pipeline_size = int(group.world_size) * get_pcp_world_size()
    pipeline_size *= int(get_tp_group().world_size)
    if int(world.world_size) != pipeline_size:
        # Several data-parallel engines share the world, and their launches
        # do not pair; keep to this group.
        return _collect_rank_to_device_id(group, rank, device), None
    gathered: list[tuple[int, int, tuple[int, ...]] | None] = [None] * pipeline_size
    dist.all_gather_object(
        gathered,
        (rank, device, tuple(int(r) for r in group.ranks)),
        group=world.cpu_group,
    )
    rank_to_device: dict[int, int] = {}
    pp_groups: dict[tuple[int, ...], None] = {}
    for item in gathered:
        if item is None:
            raise RuntimeError("the pipeline layout gather returned an empty entry")
        r, d, ranks = item
        rank_to_device[int(r)] = int(d)
        pp_groups[tuple(ranks)] = None
    return rank_to_device, list(pp_groups)


def get_or_create_pp_mesh() -> Mesh:
    """The hand-off op's JAX mesh, in device-id order (see the module
    docstring for which devices it holds)."""
    global _MESH, _PLAN
    if _MESH is not None:
        return _MESH
    from vllm.distributed.parallel_state import get_pp_group

    own_group = tuple(int(rank) for rank in get_pp_group().ranks)
    rank_to_device, pp_groups = _gather_pipeline_layout()
    plan = plan_handoff(own_group, pp_groups, rank_to_device, _device_locations())
    devices_by_id = {int(device.id): device for device in jax.devices()}
    _MESH = Mesh(
        np.asarray([devices_by_id[d] for d in plan.device_ids]), axis_names=(AXIS,)
    )
    _PLAN = plan
    if plan.refused_groups:
        logger.info(
            "PP hand-off over all %d devices of the pipeline, %d cycles: the "
            "devices %s of pipeline group %s are one core of each chip of a "
            "box of chips, which libtpu compiles as a subslice and refuses",
            len(plan.device_ids),
            len(plan.cycles),
            [rank_to_device[r] for r in plan.refused_groups[0]],
            list(plan.refused_groups[0]),
        )
    logger.info(
        "PP hand-off mesh (device order): %s",
        ", ".join(
            f"rank{r}->pos{plan.positions[i]}/dev{rank_to_device[r]}"
            for i, r in enumerate(own_group)
        ),
    )
    return _MESH


def pp_positions() -> tuple[int, ...]:
    """Mesh position of each pipeline rank of this device's group, in rank
    order."""
    get_or_create_pp_mesh()
    assert _PLAN is not None
    return _PLAN.positions


def pp_cycles() -> tuple[tuple[int, ...], ...]:
    """Mesh positions of each pipeline group the op permutes over."""
    get_or_create_pp_mesh()
    assert _PLAN is not None
    return _PLAN.cycles


def permute_pairs(cycles: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    """(source, target) mesh positions: each position sends to the next of
    its cycle, the last to the first."""
    return [(c[i], c[(i + 1) % len(c)]) for c in cycles for i in range(len(c))]


def pp_permute_op(mesh: Mesh, num_tensors: int = 1):
    """Torch op carrying ``num_tensors`` [tokens, width] tensors one stage
    around each cycle in a single collective-permute, routed by mesh position.

    ``num_tensors == 1`` is ``x_out = pp_permute(x)``
    ``num_tensors > 1`` for the model that must also pass side data between stages
    e.g. a DSA model's shared top-k indices, takes a wider op: one program, one
    permute per tensor, so a hand-off is still one launch and the launch
    numbers of ``pp_wave`` keep pairing across stages. The tensors may differ
    in width and dtype; they are separate operands, not a packed buffer.
    """
    if num_tensors < 1:
        raise ValueError(f"a hand-off carries at least one tensor; got {num_tensors}")
    cycles = pp_cycles()
    key = (
        ("permute", int(num_tensors))
        + tuple(int(d.id) for d in mesh.devices)
        + (cycles,)
    )
    op = _OPS.get(key)
    if op is not None:
        return op
    perm = permute_pairs(cycles)
    spec = PartitionSpec(AXIS)

    if num_tensors == 1:

        def shift(x: jax.Array) -> jax.Array:
            return shard_map(
                lambda xb: jax.lax.ppermute(xb, AXIS, perm),
                mesh=mesh,
                in_specs=(spec,),
                out_specs=spec,
                check_rep=False,
            )(x)

        name = "vllm_torchtpu::pp_permute"
    else:

        def shift(*xs: jax.Array) -> tuple:
            return shard_map(
                lambda *xb: tuple(jax.lax.ppermute(x, AXIS, perm) for x in xb),
                mesh=mesh,
                in_specs=(spec,) * num_tensors,
                out_specs=(spec,) * num_tensors,
                check_rep=False,
            )(*xs)

        # The op registry reads the signature to type the torch schema, and a
        # ``*args`` one carries no count; spell the operands out.
        shift.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
            [
                inspect.Parameter(
                    f"x{i}",
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    annotation=jax.Array,
                )
                for i in range(num_tensors)
            ],
            return_annotation=tuple[(jax.Array,) * num_tensors],
        )
        name = f"vllm_torchtpu::pp_permute{num_tensors}"

    op = jax_op(
        name,
        shift,
        mesh=mesh,
        input_partition_specs=(spec,) * num_tensors,
        # One spec per output: torch_tpu sizes this stage's block from it.
        output_partition_specs=(spec,) * num_tensors,
    )
    _OPS[key] = op
    return op
