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
"""Two-stage z-line -> 2x2 xy-plane all-gather for TP=EP=16 (2x2x4, non-wrap).

On non-wrapped 2x2x4 meshes (z=4, wrap=false), XLA's ``ReplicaGroupsOn3DPlane``
rejects any dimension > 2 without wraparound, collapsing full 16-rank
all-gathers to a single 1D link (~177 GB/s). Splitting the gather into:

  Stage 1: 4 z-lines of 4 devices (1/16 -> 4/16, ordered by ascending z coord)
  Stage 2: 4 2x2 xy-planes (4/16 -> 16/16, all_gather_dimension=1)

lets Stage 2 satisfy ``ReplicaGroupsOn2DPlane`` (x=2, y=2 need no wraparound)
and emit 2DAllGather across both x and y links while returning exact
rank-ordered ``[16 * M_loc, K]`` without a transpose.
"""

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax.experimental import xla_metadata
from jax.sharding import PartitionSpec as P

logger = logging.getLogger(__name__)

SUPPORTED_AG2D_SIZES = (16,)
DEFAULT_MIN_LOCAL_TOKENS = 64
DEFAULT_MIN_GATHERED_BYTES = 16 * 1024 * 1024

_subgroup_ag_op: Any = None
_subgroup_ag_factor: int = 16
_subgroup_ag_min_local_tokens: int = DEFAULT_MIN_LOCAL_TOKENS
_subgroup_ag_min_gathered_bytes: int = DEFAULT_MIN_GATHERED_BYTES


@dataclass(frozen=True)
class AG2DPlan:
    z_groups: tuple[tuple[int, ...], ...]
    xy_groups: tuple[tuple[int, ...], ...]
    inv_z_order: tuple[int, ...] | None
    summary: str


def set_subgroup_ag_op(
    op: Any,
    *,
    factor: int = 16,
    min_local_tokens: int = DEFAULT_MIN_LOCAL_TOKENS,
    min_gathered_bytes: int = DEFAULT_MIN_GATHERED_BYTES,
) -> None:
    """Install the prebuilt 2-stage subgroup AG op after process groups init."""
    global _subgroup_ag_op, _subgroup_ag_factor
    global _subgroup_ag_min_local_tokens, _subgroup_ag_min_gathered_bytes
    _subgroup_ag_op = op
    _subgroup_ag_factor = factor
    _subgroup_ag_min_local_tokens = min_local_tokens
    _subgroup_ag_min_gathered_bytes = min_gathered_bytes


def maybe_subgroup_all_gather_dim0(
    x: torch.Tensor, group: Any = None
) -> torch.Tensor | None:
    """Run 2-stage 2D AG when armed and eligible; return ``None`` otherwise."""
    if _subgroup_ag_op is not None and x.ndim == 2:
        from vllm_torchtpu.compilation import shape_variants

        if (
            not torch.compiler.is_compiling()
            or shape_variants.can_branch_on_token_count()
        ):
            gathered_bytes = (
                x.shape[0] * x.shape[1] * x.element_size() * _subgroup_ag_factor
            )
            if (
                x.shape[0] >= _subgroup_ag_min_local_tokens
                and gathered_bytes >= _subgroup_ag_min_gathered_bytes
                and (group is None or int(group.world_size) == _subgroup_ag_factor)
            ):
                return _subgroup_ag_op(x)
    return None


def tp_all_gather_dim0(x: torch.Tensor, group: Any = None) -> torch.Tensor:
    """All-gather 2D ``x`` along dim 0 via 2-stage 2D AG when armed."""
    out = maybe_subgroup_all_gather_dim0(x, group)
    if out is not None:
        return out
    if group is not None:
        return group.all_gather(x, dim=0)
    from vllm.distributed import tensor_model_parallel_all_gather

    return tensor_model_parallel_all_gather(x, 0)


def make_ag2d_plan(
    coords: Sequence[tuple[int, ...] | None],
) -> tuple[AG2DPlan | None, str]:
    """Build a verified 16-device z-line -> 2x2 xy-plane AG2DPlan."""
    if len(coords) != 16:
        return None, f"ag2d requires 16 devices, got {len(coords)}"
    if any(c is None for c in coords):
        canon_z = tuple(tuple(range(xy, 16, 4)) for xy in range(4))
        canon_xy = tuple(tuple(range(4 * z, 4 * z + 4)) for z in range(4))
        return (
            AG2DPlan(
                z_groups=canon_z,
                xy_groups=canon_xy,
                inv_z_order=None,
                summary="no_coords_canonical",
            ),
            "no_coords_canonical",
        )
    resolved = [tuple(int(v) for v in c) for c in coords if c is not None]
    if any(len(c) != 3 for c in resolved):
        return None, "ag2d requires 3D device coords"
    extents = [len({c[ax] for c in resolved}) for ax in range(3)]
    if sorted(extents) != [2, 2, 4]:
        return None, f"ag2d requires 2x2x4 extents, got {extents}"
    z_ax = extents.index(4)
    plane_axes = [ax for ax in range(3) if ax != z_ax]

    quad_z: list[int] = []
    plane_orders: list[tuple[tuple[int, int], ...]] = []
    for q in range(4):
        ranks = range(4 * q, 4 * q + 4)
        z_vals = {resolved[r][z_ax] for r in ranks}
        if len(z_vals) != 1:
            return (
                None,
                f"quad {q} does not share constant axis {z_ax}: {sorted(z_vals)}",
            )
        quad_z.append(next(iter(z_vals)))
        order = tuple(
            (resolved[r][plane_axes[0]], resolved[r][plane_axes[1]]) for r in ranks
        )
        if len(set(order)) != 4:
            return None, f"quad {q} does not cover all 4 2x2 corners"
        plane_orders.append(order)
    if len(set(quad_z)) != 4:
        return None, f"quad axis-{z_ax} coords not distinct: {quad_z}"
    if any(order != plane_orders[0] for order in plane_orders[1:]):
        return None, "quads do not share identical 2x2 plane ordering"

    z_order = tuple(sorted(range(4), key=lambda q: quad_z[q]))
    inv_z_order = (
        None if z_order == (0, 1, 2, 3) else tuple(z_order.index(q) for q in range(4))
    )
    z_groups = tuple(tuple(4 * q + xy for q in z_order) for xy in range(4))
    xy_groups = tuple(tuple(range(4 * q, 4 * q + 4)) for q in range(4))
    summary = f"z_ax={z_ax} z_order={z_order}"
    return (
        AG2DPlan(
            z_groups=z_groups,
            xy_groups=xy_groups,
            inv_z_order=inv_z_order,
            summary=summary,
        ),
        summary,
    )


def two_stage_all_gather_2d_jax(
    x: jax.Array,
    axis_name: str,
    plan: AG2DPlan,
    *,
    force_dense: bool = True,
) -> jax.Array:
    """Gather 2D ``x`` along dim 0 via z-line -> 2x2 xy-plane (dim=1)."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {x.shape}")
    m_loc, k = x.shape

    def _run() -> jax.Array:
        y = jax.lax.all_gather(
            x,
            axis_name=axis_name,
            axis_index_groups=plan.z_groups,
            axis=0,
            tiled=True,
        )
        y = y.reshape(4, 1, m_loc, k)
        if plan.inv_z_order is not None:
            y = y[jnp.asarray(plan.inv_z_order)]
        y = jax.lax.all_gather(
            y,
            axis_name=axis_name,
            axis_index_groups=plan.xy_groups,
            axis=1,
            tiled=True,
        )
        return y.reshape(16 * m_loc, k)

    if force_dense:
        with xla_metadata.set_xla_metadata(_xla_compute_type="dense"):
            return _run()
    return _run()


_OP_CACHE: dict[tuple[Any, str, AG2DPlan], Any] = {}


def build_subgroup_all_gather_op(mesh: Any, axis_name: str) -> Any | None:
    """Build (and cache) a ``pallas.jax_op`` wrapping 16ch 2-stage 2D AG."""
    from vllm_torchtpu.distributed.hier_reduce_scatter import agreed_refusal_reason

    n = None if mesh is None else mesh.shape.get(axis_name)
    plan: AG2DPlan | None = None
    coords: list[tuple[int, ...] | None] = []
    coords_src = ""
    reason = ""
    refusal_reason: str | None = None

    if n not in SUPPORTED_AG2D_SIZES:
        refusal_reason = f"ag2d unsupported size {n}"
    else:
        raw = getattr(mesh, "devices", ())
        raw_devices = list(raw.flat) if hasattr(raw, "flat") else list(raw)
        if len(raw_devices) == n:
            from vllm_torchtpu.distributed.pallas_all_gather_3d import (
                resolve_mesh_device_coords,
            )

            coords, coords_src = resolve_mesh_device_coords(raw_devices)
        else:
            coords = [None] * n
            coords_src = "size_mismatch"
        plan, reason = make_ag2d_plan(coords)
        if plan is None:
            refusal_reason = reason

    agreed = agreed_refusal_reason(refusal_reason)
    if agreed is not None or plan is None:
        if n in SUPPORTED_AG2D_SIZES:
            logger.warning(
                "AG2D topology/rank check failed for TP=EP=%s (%s); "
                "returning None for stock all-gather fallback.",
                n,
                agreed or reason,
            )
        return None

    key = (mesh, axis_name, plan)
    cached = _OP_CACHE.get(key)
    if cached is not None:
        return cached

    logger.info(
        "AG2D plan | n=%d | coords_src=%s | summary=%s | coords=%s",
        n,
        coords_src,
        reason,
        coords,
    )
    from torch.tpu import pallas

    spec = P(axis_name, None)
    sharded_ag = jax.shard_map(
        lambda x: two_stage_all_gather_2d_jax(x, axis_name, plan),
        mesh=mesh,
        in_specs=(spec,),
        out_specs=spec,
        check_vma=False,
    )

    def fn(x: jax.Array) -> jax.Array:
        return sharded_ag(x)

    mesh_raw = getattr(mesh, "devices", ())
    mesh_devs = list(mesh_raw.flat) if hasattr(mesh_raw, "flat") else list(mesh_raw)
    dev_ids = tuple(getattr(d, "id", repr(d)) for d in mesh_devs)
    plan_tag = hashlib.sha256(f"{plan!r}|{dev_ids!r}".encode()).hexdigest()
    op = pallas.jax_op(
        f"pallas::subgroup_all_gather_2d_tp{n}_{plan_tag}",
        fn,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda x: x.new_empty((x.shape[0] * n, x.shape[1])))
    _OP_CACHE[key] = op
    return op
