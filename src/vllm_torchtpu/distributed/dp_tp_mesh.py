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
"""Rank-ordered 2D ``('dp', 'tp')`` JAX mesh for multi-device SPMD ops.

2D SPMD ops over ``('dp', 'tp')`` need mesh coordinates to align with vLLM's
row-major ``dp_group`` and ``tp_group`` (``global_rank = dp_rank * tp_size +
tp_rank``). ``ep_mesh.build_ep_mesh`` builds a 1D EP mesh sorted by hardware
``d.id`` by default, so reshaping a 1D hardware-sorted mesh to
``(dp_size, tp_size)`` would not match vLLM's ``dp_group`` and ``tp_group``
coordinates on multi-host TPU slices.

Instead, ``build_dp_tp_mesh`` relies on
``torch.tpu.pallas.get_pallas_mesh(axis_names=('dp', 'tp'),
mesh_shape=(dp_size, tp_size))`` for PyTorch-rank-ordered device placement (as
``dcp.get_or_create_dcp_mesh`` does); this module only checks on every worker
that vLLM's ``dp_group`` and ``tp_group`` match that layout, with the same
rank-aligned grid check ``pcp.get_or_create_pcp_mesh`` uses
(``mesh_utils.validate_rank_aligned_grid``).
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from jax.sharding import Mesh
from vllm.distributed import parallel_state

from vllm_torchtpu.distributed.ep_mesh import ep_device_ids, get_ep_group
from vllm_torchtpu.distributed.mesh_utils import validate_rank_aligned_grid
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

DP_AXIS_NAME = "dp"
TP_AXIS_NAME = "tp"
DP_TP_MESH_AXES: tuple[str, str] = (DP_AXIS_NAME, TP_AXIS_NAME)

# Keyed on the groups, not just the shape: inside `torch.compile` the groups
# are not re-validated, so a shape-only key could hand back the mesh of
# different groups.
_MESH_2D_CACHE: dict[tuple[tuple[int, ...], tuple[int, ...]], Mesh] = {}


def build_dp_tp_mesh() -> Mesh:
    """Build (or return cached) rank-ordered 2D ``('dp', 'tp')`` JAX mesh.

    Must be pre-built outside ``torch.compile`` (e.g., during model/weight
    initialization) so ``jax.sharding.Mesh`` construction never enters a
    Dynamo-traced frame.

    The mesh's device order becomes the DeviceAssignment of every op over it,
    so the first build records the slice's device placement with
    ``ep_mesh.ep_device_ids`` (which the compile cache key reads). When the EP
    group spans the whole ``(dp, tp)`` world, the mesh must hold the EP
    group's devices in rank order.
    """
    if not parallel_state.model_parallel_is_initialized():
        raise RuntimeError("vLLM parallel_state is not initialized.")

    try:
        dp_group = parallel_state.get_dp_group()
        tp_group = parallel_state.get_tp_group()
    except AssertionError as exc:
        raise RuntimeError("vLLM DP/TP process groups are not initialized.") from exc

    dp_ranks = tuple(int(r) for r in dp_group.ranks)
    tp_ranks = tuple(int(r) for r in tp_group.ranks)
    dp_size = len(dp_ranks)
    tp_size = len(tp_ranks)
    cache_key = (dp_ranks, tp_ranks)

    if torch.compiler.is_compiling():
        cached = _MESH_2D_CACHE.get(cache_key)
        if cached is not None:
            return cached
        raise RuntimeError(
            "build_dp_tp_mesh must be called before torch.compile tracing "
            f"(no cached mesh found for dp_ranks={dp_ranks}, tp_ranks={tp_ranks})."
        )

    if not dist.is_initialized():
        raise RuntimeError("torch.distributed is not initialized.")
    dp_rank = int(dp_group.rank_in_group)
    tp_rank = int(tp_group.rank_in_group)
    validate_rank_aligned_grid("DP", dp_ranks, dp_rank, "TP", tp_ranks, tp_rank)
    cached = _MESH_2D_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Before anything compiles over this mesh: the compile cache key takes the
    # device placement from `ep_device_ids` (see `ep_device_placement_key`).
    ep_ids = ep_device_ids()

    from torch.tpu.pallas import get_pallas_mesh

    mesh = get_pallas_mesh(axis_names=DP_TP_MESH_AXES, mesh_shape=(dp_size, tp_size))
    flat_device_ids = tuple(int(d.id) for d in mesh.devices.flat)
    ep_group = get_ep_group()
    if (
        ep_ids is not None
        and ep_group is not None
        and tuple(int(r) for r in ep_group.ranks) == tuple(range(len(flat_device_ids)))
        and flat_device_ids != tuple(ep_ids)
    ):
        raise RuntimeError(
            "The (dp, tp) mesh does not hold the EP group's devices in rank "
            f"order: mesh={flat_device_ids}, ep={tuple(ep_ids)}."
        )
    logger.info(
        "Built (dp, tp) mesh | shape=(dp=%d, tp=%d) | rank=%d -> (dp=%d, tp=%d) "
        "| dev_id=%d | flat_device_ids=%s",
        dp_size,
        tp_size,
        int(dist.get_rank()),
        dp_rank,
        tp_rank,
        int(mesh.devices[dp_rank, tp_rank].id),
        list(flat_device_ids),
    )
    _MESH_2D_CACHE[cache_key] = mesh
    return mesh
