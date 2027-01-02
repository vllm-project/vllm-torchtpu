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
"""An op-local JAX mesh over the expert-parallel group.

The runner's model mesh is deliberately single-device (`TPUModelRunner.
_create_mesh_for_parallelism`): the torch-native model path runs one JAX device
per worker process and crosses ranks through torch.distributed. That is not a
limit on what a *single op* can do. `distributed.pcp.get_or_create_pcp_mesh`
already builds a multi-device mesh for the PCP group and runs a `shard_map`
Pallas kernel with device-to-device remote DMAs over it, in the serving path
(`kernels/experimental/pcp_streaming_rpa`). This is the same construction for
the EP group, so an MoE op can fuse its dispatch/combine transport into the
kernel instead of paying a separate, fully exposed reduce-scatter.

The one runtime precondition is that every worker's `jax.devices()` exposes the
whole slice, not just its own chip. `build_ep_mesh` checks that and fails with
the ids it could and could not see, rather than letting a caller build a mesh
that silently addresses the wrong device.
"""

from collections.abc import Sequence
from typing import Any

import torch
from vllm.distributed import parallel_state

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.dcp import get_dcp_world_size
from vllm_torchtpu.distributed.mesh_utils import (
    _get_current_global_rank,
    get_cp_group_layout,
    get_pipeline_stage,
    get_stage_mesh,
)
from vllm_torchtpu.distributed.pcp import get_pcp_world_size
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The fused MoE kernel body calls `lax.axis_index` on its own module constant
# (`kernels.fused_moe.v2.AXIS`) rather than on a name from the mesh it is
# handed, so a mesh axis named anything else traces the whole kernel and then
# dies on an unbound axis name. Any consumer that cares asserts against that
# constant; this default is what makes it work.
EP_AXIS_NAME = "d"

_MESH_CACHE: dict[tuple[str, tuple[int, ...]], Any] = {}
_SINGLE_RANK_MESH_CACHE: dict[tuple[str, int, int, str], Any] = {}
_TOKEN_GROUP_CACHE: dict[tuple, tuple[tuple[int, ...], ...]] = {}
_SORTED_GATHER_CACHE: dict[tuple, tuple[Any, tuple[int, ...]]] = {}
# EP group ranks (or single-rank `(0,)`) -> TPU global device ids recorded for
# `ep_device_placement_key`.
_GATHERED_DEVICE_IDS: dict[tuple[int, ...], tuple[int, ...]] = {}
# TPU global device id -> physical 3D coords (populated when
# TPU_PALLAS_3D_REAL_COORDS=1).
_GATHERED_DEVICE_COORDS: dict[int, tuple[int, ...]] = {}
# Set once `ep_device_placement_key` has been read.
_PLACEMENT_KEY_READ = False


def get_gathered_device_coords() -> dict[int, tuple[int, ...]]:
    """Return cached ``device_id -> (x, y, z)`` map gathered by ``build_ep_mesh``."""
    return dict(_GATHERED_DEVICE_COORDS)


def lookup_global_device_coords(
    device_ids: Sequence[int],
) -> dict[int, tuple[int, int, int]]:
    """Look up 3D coords for ``device_ids`` from ``tpu_distributed``."""
    from torch_tpu._internal.distributed import tpu_distributed

    attrs = tpu_distributed.global_device_attributes()
    by_id: dict[int, tuple[int, int, int]] = {
        int(a.id): (int(a.coords[0]), int(a.coords[1]), int(a.coords[2]))
        for a in attrs
        if a.coords is not None and len(a.coords) == 3
    }
    missing = [int(d) for d in device_ids if int(d) not in by_id]
    if missing:
        raise RuntimeError(
            "TPU_PALLAS_3D_REAL_COORDS=1 missing 3D coords from "
            f"global_device_attributes() for device_ids={missing[:8]}"
        )
    return {int(d): by_id[int(d)] for d in device_ids}


def _ensure_gathered_device_coords(
    group: Any | None, device_ids: tuple[int, ...]
) -> None:
    """Populate ``_GATHERED_DEVICE_COORDS`` for ``device_ids`` when enabled."""
    if not envs.TPU_PALLAS_3D_REAL_COORDS:
        return
    if all(d in _GATHERED_DEVICE_COORDS for d in device_ids):
        return
    if group is None:
        _GATHERED_DEVICE_COORDS.update(lookup_global_device_coords(device_ids))
        logger.info(
            "Resolved TPU device coords | source=global_device_attributes | "
            "mesh_order_coords=%s",
            [_GATHERED_DEVICE_COORDS[d] for d in device_ids],
        )
        return

    import torch.distributed as dist
    from torch_tpu._internal.distributed import tpu_distributed

    local_id = int(tpu_distributed.global_device_id())
    raw_coords = tpu_distributed.local_device_coords()
    local_coords = (
        (int(raw_coords[0]), int(raw_coords[1]), int(raw_coords[2]))
        if raw_coords is not None and len(raw_coords) == 3
        else None
    )
    gathered: list[tuple[int, tuple[int, ...] | None] | None] = [None] * int(
        group.world_size
    )
    dist.all_gather_object(gathered, (local_id, local_coords), group=group.cpu_group)
    for item in gathered:
        if item is not None and item[1] is not None and len(item[1]) == 3:
            _GATHERED_DEVICE_COORDS[int(item[0])] = tuple(int(v) for v in item[1])
    if all(d in _GATHERED_DEVICE_COORDS for d in device_ids):
        logger.info(
            "Resolved TPU device coords | source=all_gather_object | "
            "mesh_order_coords=%s",
            [_GATHERED_DEVICE_COORDS[d] for d in device_ids],
        )
        return
    _GATHERED_DEVICE_COORDS.update(lookup_global_device_coords(device_ids))
    logger.info(
        "Resolved TPU device coords | source=global_device_attributes | "
        "mesh_order_coords=%s",
        [_GATHERED_DEVICE_COORDS[d] for d in device_ids],
    )


def _record_device_placement(
    ranks: tuple[int, ...], device_ids: tuple[int, ...]
) -> None:
    if _PLACEMENT_KEY_READ and _GATHERED_DEVICE_IDS.get(ranks) != device_ids:
        raise RuntimeError(
            "TPU device placement recorded after the compile cache key was taken, "
            "so the key does not cover it. Either a Pallas mesh is built after "
            "weight load, or the compile cache key is read before weight load. "
            f"ranks={ranks}, device_ids={device_ids}"
        )
    _GATHERED_DEVICE_IDS[ranks] = device_ids


def ep_token_replica_groups(
    *, is_sequence_parallel: bool = False
) -> tuple[tuple[int, ...], ...]:
    """Native token replica groups expressed in the EP mesh's coordinates.

    TP inputs are replicated unless MoE sequence parallelism partitions them.
    Gather the actual group memberships rather than deriving them from rank
    arithmetic: vLLM ranks and mesh positions may differ (see `_ep_mesh_order`).
    Called during weight loading, never inside the compiled forward.
    """
    group = get_ep_group()
    if group is None:
        raise RuntimeError("Token replica groups require an initialized EP group")
    rank = _get_current_global_rank()
    ranks = tuple(int(r) for r in group.ranks)
    replicas = (
        (rank,)
        if is_sequence_parallel
        else tuple(int(r) for r in parallel_state.get_tp_group().ranks)
    )
    device_ids = ep_device_ids()
    assert device_ids is not None
    key = (ranks, device_ids, replicas)
    cached = _TOKEN_GROUP_CACHE.get(key)
    if cached is not None:
        return cached

    gathered: list[Any] = [None] * len(ranks)
    torch.distributed.all_gather_object(
        gathered, (rank, replicas), group=group.cpu_group
    )
    if any(item is None for item in gathered):
        raise RuntimeError("EP token replica gather returned an empty entry")
    reported = {int(r): tuple(int(p) for p in members) for r, members in gathered}
    if set(reported) != set(ranks):
        raise RuntimeError("EP token replica gather does not cover the EP ranks")
    for r, members in reported.items():
        if (
            r not in members
            or len(set(members)) != len(members)
            or any(reported.get(peer) != members for peer in members)
        ):
            raise RuntimeError(f"Inconsistent token replica group: {r}: {members}")
    if len({len(members) for members in reported.values()}) != 1:
        raise RuntimeError("EP token replica groups must have equal sizes")
    mesh_index = {ranks[e]: i for i, e in enumerate(_ep_mesh_order(device_ids))}
    groups = tuple(
        sorted(
            {tuple(mesh_index[r] for r in members) for members in reported.values()},
            key=min,
        )
    )
    _TOKEN_GROUP_CACHE[key] = groups
    return groups


def get_ep_group() -> Any | None:
    """vLLM's expert-parallel group, or None when EP is off."""
    try:
        from vllm.distributed.parallel_state import get_ep_group as _get
    except ImportError:
        return None
    try:
        group = _get()
    except (AssertionError, AttributeError, RuntimeError):
        return None
    return group if group is not None and int(group.world_size) > 1 else None


def ep_device_ids() -> tuple[int, ...] | None:
    """Global TPU device ids of the EP group, in EP-rank order.

    This is the natural order -- mesh index i would be EP rank i -- but it is
    NOT the order `build_ep_mesh` uses; see `ep_rank_order` for why. Returns
    None when EP is off. The gather is `get_cp_group_layout`'s, cached there.
    Records the result for `ep_device_placement_key`.
    """
    group = get_ep_group()
    if group is None:
        return None
    layout = get_cp_group_layout(group)
    ranks, device_ids = layout.ranks, layout.device_ids
    _record_device_placement(ranks, device_ids)
    return device_ids


def ep_device_placement_key() -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Every (ranks, device ids) pair recorded by EP or single-rank mesh builders.

    Programs built over the EP or single-rank Pallas mesh have the TPU device
    placement compiled in as constants (the mesh's DeviceAssignment, and for
    multi-rank EP the expert relabelling and token replica groups). That
    placement can differ between two starts sharing a compile cache -- both on
    multi-host EP slices and between even/odd single-core TPU v7x workers
    (PJRT device id 0 vs 1, where replaying a device-0 executable on device 1
    fails at enqueue with `local device count is 0`). The compile cache
    therefore keys on this so each placement compiles once into its own cache
    directory (see docs/user_guide/compilation_cache.md).

    Reads only what was recorded, with no collective of its own, so every mesh
    user must call `ep_device_ids` or `build_single_rank_mesh` at weight load,
    before anything compiles. A new placement recorded after this has been read
    raises.
    """
    global _PLACEMENT_KEY_READ
    _PLACEMENT_KEY_READ = True
    return tuple(sorted(_GATHERED_DEVICE_IDS.items()))


def _ep_mesh_order(device_ids: tuple[int, ...]) -> tuple[int, ...]:
    """EP rank at each index of the mesh `build_ep_mesh` builds.

    `device_ids` is `ep_device_ids()`, in EP-rank order. This is the one place
    the mesh order is decided: `build_ep_mesh`, `ep_rank_order`,
    `ep_mesh_index` and `ep_token_replica_groups` all take it from here.

    Since google-pytorch/torch_tpu#3522 the mesh's device order is the kernel's
    DeviceAssignment, so any order addresses the right peers. Ascending device
    id is preferred because XLA's SparseCore-offloaded all-gathers inside the
    fused MoE are much slower over the rank-ordered one: on a tpu7x 2x2x2
    DSv4-Pro run the fp8 activation all-gather (identical HLO and bytes) went
    from 178 to 321 us and end-to-end throughput dropped 4.5%.

    With PCP or DCP on, the mesh stays in rank order. torch_tpu requires every
    Pallas kernel in one compiled module to share a single DeviceAssignment,
    and both CP meshes are rank-ordered: the PCP mesh
    (`pcp.get_or_create_pcp_mesh`) because the PCP kernels index token shards
    and state by PCP rank, the DCP mesh (`dcp.get_or_create_dcp_mesh`, used by
    the MLA attention op) because it is built by walking the group's ranks. An
    EP mesh in device-id order beside either fails to compile with "Disjoint or
    conflicting device assignments" -- for DCP whenever a DCP group is not a
    contiguous tile of the sorted EP mesh, e.g. TP4/DCP4 on tpu7x, whose DCP
    groups are devices [0, 1, 4, 5] and [6, 7, 2, 3].

    With MOE_FUSED_EP_SORTED_GATHER the mesh stays in rank order too, and the
    activation all-gather gets the device-id order on its own instead; see
    `ep_sorted_gather_group`.
    """
    if len(set(device_ids)) != len(device_ids):
        raise RuntimeError(
            f"Two EP ranks report the same TPU global device id: {device_ids}"
        )
    ep_ranks = range(len(device_ids))
    if (
        get_pcp_world_size() > 1
        or get_dcp_world_size() > 1
        or envs.MOE_FUSED_EP_SORTED_GATHER
    ):
        return tuple(ep_ranks)
    return tuple(sorted(ep_ranks, key=device_ids.__getitem__))


def ep_rank_order() -> tuple[int, ...] | None:
    """EP rank at each mesh index, or None when EP is off.

    With the mesh in ascending device-id order (PCP and DCP off; see
    `_ep_mesh_order`)
    mesh index i is not EP rank i on a host whose PCI enumeration differs from
    its device ids -- every tpu7x host, where local ranks 0..7 land on devices
    `[0, 1, 4, 5, 6, 7, 2, 3]` -- so the shard at mesh index i owns the experts
    of EP rank `ep_rank_order()[i]`. The caller has to say so -- see
    `fused_moe_ep._mesh_expert_order` -- because the kernel reads a token's
    expert id as `mesh_index * experts_per_shard + j`. With PCP or DCP on it is
    the identity.
    """
    device_ids = ep_device_ids()
    if device_ids is None:
        return None
    return _ep_mesh_order(device_ids)


def ep_mesh_index() -> int | None:
    """This rank's index into the mesh `build_ep_mesh` builds, or None."""
    group = get_ep_group()
    device_ids = ep_device_ids()
    if group is None or device_ids is None:
        return None
    ranks = tuple(int(r) for r in group.ranks)
    return _ep_mesh_order(device_ids).index(ranks.index(_get_current_global_rank()))


def ep_sorted_gather_group() -> tuple[Any, tuple[int, ...]] | None:
    """A process group over the EP ranks in ascending device-id order.

    Returns (group, positions), where positions[i] is the group rank of EP
    rank i, or None when EP is off. An all-gather over this group is the
    SparseCore gather the device-id ordered EP mesh got its N-dimensional
    algorithm from, while the Pallas kernels around it keep a rank-ordered
    DeviceAssignment: torch_tpu lets a torch collective's group order differ
    from the kernels' and rewrites its replica groups into the module's
    partitions, but requires every JAX op in a module to share one order.
    The gather's blocks come out in group order, which
    `fused_ep_moe_v2(gather_positions=...)` reads.

    `torch.distributed.new_group` is collective over the whole world, so this
    must be called by every rank in the same order, at weight load.
    """
    group = get_ep_group()
    device_ids = ep_device_ids()
    if group is None or device_ids is None:
        return None
    ranks = tuple(int(r) for r in group.ranks)
    key = (ranks, device_ids)
    cached = _SORTED_GATHER_CACHE.get(key)
    if cached is not None:
        return cached
    order = tuple(sorted(range(len(ranks)), key=device_ids.__getitem__))
    # sort_ranks=False, or new_group sorts the list back into global-rank
    # order and the gather comes out in rank order again.
    pg = torch.distributed.new_group([ranks[e] for e in order], sort_ranks=False)
    positions = tuple(order.index(e) for e in range(len(ranks)))
    logger.info(
        "Built EP sorted-gather group | device_ids=%s | ep_rank_order=%s",
        [device_ids[e] for e in order],
        order,
    )
    _SORTED_GATHER_CACHE[key] = (pg, positions)
    return pg, positions


def build_ep_mesh(axis_name: str = EP_AXIS_NAME) -> Any | None:
    """A one-axis JAX mesh over the EP group, or None when EP is off.

    The devices are Torchtpu's ``get_pallas_mesh`` ones, put in the order
    `_ep_mesh_order` picks: ascending device id, or rank order when PCP or DCP
    is on.
    `ep_rank_order` has the permutation this introduces and the consequence
    for the caller.

    Cached per (axis, device ids in mesh order): the ids come from a
    collective, so this must not be called for the first time inside a traced
    region.
    """
    unordered = ep_device_ids()
    if unordered is None:
        return None
    order = _ep_mesh_order(unordered)
    device_ids = tuple(unordered[e] for e in order)

    cache_key = (axis_name, device_ids)
    cached = _MESH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # No jax.devices() lookup: get_pallas_mesh builds abstract devices from the
    # process group, so this worker no longer needs JAX to expose every peer.
    import torch.distributed as dist

    world_size = int(dist.get_world_size())
    _, stages = get_pipeline_stage()
    if len(device_ids) * stages != world_size:
        raise NotImplementedError(
            f"The EP group spans {len(device_ids)} devices inside a "
            f"torch.distributed world of {world_size}. get_pallas_mesh builds "
            "a mesh over the whole world, so EP alongside another parallelism "
            "axis needs a mesh_shape factorisation that has not been worked "
            "out."
        )

    import numpy as np
    from jax.sharding import Mesh
    from torch.tpu.pallas import get_pallas_mesh

    if stages > 1:
        # The EP group is one pipeline stage.
        ranked = get_stage_mesh(
            (axis_name,), (len(device_ids),), get_ep_group(), unordered
        )
    else:
        ranked = get_pallas_mesh(axis_names=(axis_name,))
    by_id = {int(d.id): d for d in ranked.devices.flat}
    if sorted(by_id) != sorted(device_ids):
        # The ids become the DeviceAssignment, and ep_rank_order/ep_mesh_index
        # index into them assuming they are the ids gathered above.
        raise RuntimeError(
            "get_pallas_mesh device ids do not match the EP group's: "
            f"pallas={[int(d.id) for d in ranked.devices.flat]}, "
            f"ep_device_ids={unordered}"
        )
    mesh = Mesh(np.asarray([by_id[d] for d in device_ids]), axis_names=(axis_name,))
    _ensure_gathered_device_coords(get_ep_group(), device_ids)
    logger.info(
        "Built EP mesh | axis=%s | size=%d | device_ids=%s | ep_rank_order=%s",
        axis_name,
        len(device_ids),
        list(device_ids),
        order,
    )
    _MESH_CACHE[cache_key] = mesh
    return mesh


def ep_mesh_order_reason(device_ids: Sequence[int]) -> str | None:
    """Why a JAX op over a mesh that orders its devices as `device_ids` cannot
    join the compiled programs of the meshes `build_ep_mesh` has built, or
    None when every one of them orders its devices that way (or none is
    built): every JAX op of one compiled program runs on one device order.

    Also records the EP device placement, which the op's programs compile in,
    for the compile cache key (`ep_device_ids`; a no-op without EP). Call it
    once the model's EP meshes are built, outside a traced region.
    """
    ep_device_ids()
    expected = tuple(int(d) for d in device_ids)
    for _, order in _MESH_CACHE:
        if order != expected:
            return f"an EP mesh orders the devices {order}, not {expected}"
    return None


def build_single_rank_mesh(axis_name: str = EP_AXIS_NAME) -> Any | None:
    """A cached 1-device mesh over the local TPU at world_size 1, or None.

    `build_ep_mesh()` returns None when `world_size <= 1`. For single-rank TP=1
    kernels that run without cross-rank collectives, this builds a 1-device
    Pallas mesh over `axis_name`. Future single-rank (`TP=1`) Pallas kernels
    should build their 1-device mesh through this helper so odd-core TPU v7x
    device-id alignment and compile-cache placement keying stay consistent.

    `torch.tpu.pallas.get_pallas_mesh()` currently assigns device id 0 when
    `world_size == 1`, which mismatches odd TPU v7x TensorCores (visible chips
    1, 3, 5, 7) whose PJRT device id is 1. When they differ, re-wrap the single
    device with `tpu_distributed.global_device_id()` so multiple independent
    TP=1 engines can share a multi-core TPU v7x host, and cache the resulting
    mesh so callers (such as target and draft models) share op entries. If
    `tpu_distributed.global_device_id()` fails, the exception propagates rather
    than falling back to 0, so callers (such as `arm_fused_moe_decode()`) can
    catch it and decline to arm without polluting placement keys or mesh caches.
    """
    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
        or int(torch.distributed.get_world_size()) != 1
    ):
        return None
    try:
        tp_size = int(parallel_state.get_tensor_model_parallel_world_size())
    except (AssertionError, AttributeError, RuntimeError):
        return None
    if tp_size != 1:
        return None

    from torch_tpu._internal.distributed import tpu_distributed

    dev_id = int(tpu_distributed.global_device_id())

    import numpy as np
    from jax.sharding import Mesh
    from torch.tpu.pallas import get_pallas_mesh

    ranked = get_pallas_mesh(axis_names=(axis_name,))
    dev0 = ranked.devices.flat[0]
    dev0_id = int(dev0.id)
    # Record the local PJRT device id for `ep_device_placement_key` so even
    # (id 0) and odd (id 1) TPU v7x cores sharing `VLLM_CACHE_ROOT` do not
    # collide on an executable whose DeviceAssignment embeds the other core.
    _record_device_placement((0,), (dev_id,))
    cache_key = (axis_name, dev0_id, dev_id, str(dev0.device_kind))
    cached = _SINGLE_RANK_MESH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if dev0_id != dev_id:
        # TODO(google-pytorch/torch_tpu#7208): remove re-wrap once
        # torch_tpu's get_pallas_mesh() returns the local PJRT device id
        # for world_size == 1.
        from torch_tpu._internal.pallas.pallas import _PallasDevice

        logger.info(
            "Re-wrapping 1-rank Pallas mesh device id %d -> %d (%s)",
            dev0_id,
            dev_id,
            dev0.device_kind,
        )
        mesh = Mesh(
            np.array(
                [
                    _PallasDevice(
                        id=dev_id,
                        process_index=dev0.process_index,
                        device_kind=dev0.device_kind,
                    )
                ]
            ),
            axis_names=(axis_name,),
        )
    else:
        mesh = ranked
    _SINGLE_RANK_MESH_CACHE[cache_key] = mesh
    return mesh
