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
"""Op-local JAX mesh over the tensor-parallel group in ascending device-id order.

Mirrors `ep_mesh.build_ep_mesh` for dense models without an EP group. Returns
the ascending device-id `Mesh` and `tp_rank_order`, where `tp_rank_order[i]` is
the TP rank residing at mesh index `i`.
"""

from typing import Any

import torch.distributed as dist
from vllm.distributed import parallel_state

from vllm_torchtpu.distributed.ep_mesh import _record_device_placement
from vllm_torchtpu.distributed.mesh_utils import get_cp_group_layout
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

TP_AXIS_NAME = "tp"

_MESH_CACHE: dict[tuple[str, tuple[int, ...]], tuple[Any, tuple[int, ...]]] = {}


def build_tp_mesh(
    axis_name: str = TP_AXIS_NAME,
) -> tuple[Any, tuple[int, ...]] | None:
    """Returns `(mesh, tp_rank_order)`, or `None` if TP does not span the world.

    Runs a CPU-group collective on cache miss, so callers must invoke this
    outside tracing and before `ep_device_placement_key()` is read.
    """
    if not dist.is_available() or not dist.is_initialized():
        return None
    group = parallel_state.get_tp_group()
    ranks = tuple(int(r) for r in group.ranks)
    if len(ranks) != int(dist.get_world_size()):
        # get_pallas_mesh spans the entire world; TP alongside DP/PP would
        # require a multi-axis mesh_shape factorization.
        return None

    cache_key = (axis_name, ranks)
    cached = _MESH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    layout = get_cp_group_layout(group)
    unordered = layout.device_ids
    if len(set(unordered)) != len(unordered):
        raise RuntimeError(
            f"Multiple TP ranks report the same TPU global device id: {unordered}"
        )
    order = tuple(sorted(range(len(ranks)), key=unordered.__getitem__))
    device_ids = tuple(unordered[r] for r in order)

    import numpy as np
    from jax.sharding import Mesh
    from torch.tpu.pallas import get_pallas_mesh

    by_id = {
        int(d.id): d for d in get_pallas_mesh(axis_names=(axis_name,)).devices.flat
    }
    if sorted(by_id) != list(device_ids):
        raise RuntimeError(
            "get_pallas_mesh device ids do not match the TP group's: "
            f"pallas={sorted(by_id)}, tp_device_ids={list(device_ids)}"
        )
    _record_device_placement(ranks, unordered)
    mesh = Mesh(np.asarray([by_id[d] for d in device_ids]), axis_names=(axis_name,))
    logger.info(
        "Built TP mesh | axis=%s | device_ids=%s | tp_rank_order=%s",
        axis_name,
        list(device_ids),
        order,
    )
    _MESH_CACHE[cache_key] = (mesh, order)
    return mesh, order
