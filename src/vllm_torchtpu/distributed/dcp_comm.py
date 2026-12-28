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
"""DCP merge of partial attention results (GQA and MLA)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, overload

import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_DCP_GRAY_GROUP_CACHE: dict[tuple[Any, ...], Any] = {}


def _resolve_dcp_mesh_device_coords(
    raw_devices: Sequence[Any],
) -> tuple[list[tuple[int, ...] | None], str]:
    """Resolve physical 3D coords in exact ``raw_devices`` mesh order."""
    n = len(raw_devices)
    if n == 0:
        return [], "empty"
    direct = [getattr(d, "coords", None) for d in raw_devices]
    typed_direct: list[tuple[int, ...] | None] = [
        tuple(int(v) for v in c) for c in direct if c is not None and len(c) == 3
    ]
    if len(typed_direct) == n:
        return typed_direct, "device.coords"
    dev_ids = [getattr(d, "id", None) for d in raw_devices]
    int_ids = [int(i) for i in dev_ids if i is not None]
    if len(int_ids) != n:
        return [None] * n, "fallback_none"
    try:
        from torch_tpu._internal.distributed import tpu_distributed

        gda_fn = getattr(tpu_distributed, "global_device_attributes", None)
        if callable(gda_fn):
            attrs = gda_fn()
            by_id = {
                int(a.id): tuple(int(v) for v in a.coords)
                for a in attrs
                if getattr(a, "coords", None) and len(a.coords) == 3
            }
            if all(i in by_id for i in int_ids):
                return [by_id[i] for i in int_ids], "global_device_attributes"
    except Exception as exc:  # noqa: BLE001
        logger.warning("global_device_attributes() lookup failed: %r", exc)
    return [None] * n, "fallback_none"


def compute_dcp_gray_order(
    coords: Sequence[tuple[int, ...] | None],
) -> tuple[tuple[int, ...] | None, str]:
    """Return a 1-hop Hamiltonian cycle permutation for a 2x4 or 2x2 DCP plane.

    For 2x4 (DCP=8), orders ``[(0,0),(0,1),(0,2),(0,3),(1,3),(1,2),(1,1),(1,0)]``
    so XLA's 1D ring cuts 14 hops down to 8 hops. For 2x2 (DCP=4), orders
    ``[(0,0),(0,1),(1,1),(1,0)]`` (6 -> 4 hops). All cyclic neighbors have
    Manhattan distance 1.
    """
    n = len(coords)
    if n not in (4, 8):
        return None, f"gray_order requires DCP in (4, 8), got {n}"
    if any(c is None or len(c) != 3 for c in coords):
        return None, "gray_order requires explicit 3D physical coords"
    typed = [(int(c[0]), int(c[1]), int(c[2])) for c in coords if c is not None]
    axes_vals = [sorted({c[d] for c in typed}) for d in range(3)]
    for d, vals in enumerate(axes_vals):
        if vals != list(range(vals[0], vals[0] + len(vals))):
            return None, f"non-contiguous axis {d}: {vals}"
    extents = (len(axes_vals[0]), len(axes_vals[1]), len(axes_vals[2]))
    if sorted(extents) not in ([1, 2, 4], [1, 2, 2]):
        return None, f"unsupported extents {extents}"
    norm = [
        (c[0] - axes_vals[0][0], c[1] - axes_vals[1][0], c[2] - axes_vals[2][0])
        for c in typed
    ]
    if len(set(norm)) != n:
        return None, "duplicate coords"
    rank_at = {c: i for i, c in enumerate(norm)}
    ax1 = extents.index(1)
    other = [d for d in range(3) if d != ax1]
    if extents[other[0]] <= extents[other[1]]:
        ax_short, ax_long = other[0], other[1]
    else:
        ax_short, ax_long = other[1], other[0]
    snake = [(0, ll) for ll in range(extents[ax_long])] + [
        (1, ll) for ll in range(extents[ax_long] - 1, -1, -1)
    ]
    order: list[int] = []
    for s_val, l_val in snake:
        key = [0, 0, 0]
        key[ax_short] = s_val
        key[ax_long] = l_val
        order.append(rank_at[(key[0], key[1], key[2])])
    dists = [
        sum(abs(norm[order[i]][d] - norm[order[(i + 1) % n]][d]) for d in range(3))
        for i in range(n)
    ]
    if any(dist != 1 for dist in dists):
        return None, f"non-unit cyclic Manhattan distances {dists}"
    return tuple(order), f"gray(ext={extents},dists={dists})"


def get_or_create_dcp_gray_group(group: Any | None) -> Any | None:
    """Build a Gray-ordered vLLM GroupCoordinator for pure-XLA DCP collectives.

    Keeps vLLM's original ``dcp_group`` (and ``get_or_create_dcp_mesh()``)
    untouched so TP/EP/KV sharding and Pallas kernels keep their rank-ordered
    DeviceAssignment.

    Must be called collectively across all ranks in deterministic order (at
    layer init, outside Dynamo tracing).
    """
    if group is None or int(group.world_size) not in (4, 8):
        return None
    import inspect

    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.dcp import get_or_create_dcp_mesh

    dcp_size = int(group.world_size)
    mesh = get_or_create_dcp_mesh()
    raw_devices = list(mesh.devices.flat)
    if len(raw_devices) % dcp_size != 0:
        logger.warning(
            "TPU_DCP_GRAY_ORDER skipped: len(raw_devices)=%d not divisible by "
            "dcp_size=%d.",
            len(raw_devices),
            dcp_size,
        )
        return None
    coords, coords_src = _resolve_dcp_mesh_device_coords(raw_devices)
    if any(c is None or len(c) != 3 for c in coords):
        logger.warning(
            "TPU_DCP_GRAY_ORDER skipped: invalid coords (dcp_size=%d, "
            "coords_src=%s, coords[:4]=%s).",
            dcp_size,
            coords_src,
            coords[:4],
        )
        return None
    lane_size = len(raw_devices) // dcp_size
    gray_groups: list[list[int]] = []
    lane_orders: list[tuple[int, ...]] = []
    for lane in range(lane_size):
        sub_coords = coords[lane * dcp_size : (lane + 1) * dcp_size]
        order, reason = compute_dcp_gray_order(sub_coords)
        if order is None:
            logger.warning(
                "TPU_DCP_GRAY_ORDER skipped: lane=%d failed (%s, coords_src=%s, "
                "coords=%s).",
                lane,
                reason,
                coords_src,
                sub_coords,
            )
            return None
        base = lane * dcp_size
        gray_groups.append([base + idx for idx in order])
        lane_orders.append(order)
    if all(o == tuple(range(dcp_size)) for o in lane_orders):
        logger.info(
            "TPU_DCP_GRAY_ORDER: DCP lanes already Gray-ordered (dcp_size=%d, "
            "coords_src=%s).",
            dcp_size,
            coords_src,
        )
        return None

    cache_key = tuple(tuple(g) for g in gray_groups)
    cached = _DCP_GRAY_GROUP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    original_new_group = dist.new_group
    if "sort_ranks" not in inspect.signature(original_new_group).parameters:
        logger.warning(
            "TPU_DCP_GRAY_ORDER skipped: torch.distributed.new_group lacks sort_ranks."
        )
        return None

    def _new_group_unsorted(*args, **kwargs):
        kwargs.setdefault("sort_ranks", False)
        return original_new_group(*args, **kwargs)

    world = parallel_state.get_world_group()
    backend = dist.get_backend(world.device_group)
    dist.new_group = _new_group_unsorted
    try:
        gray_pg = parallel_state.init_model_parallel_group(
            gray_groups,
            world.local_rank,
            backend,
            group_name="dcp_gray",
        )
    finally:
        dist.new_group = original_new_group

    expected_my_group = next(g for g in gray_groups if int(dist.get_rank()) in g)
    if list(gray_pg.ranks) != expected_my_group:
        raise RuntimeError(
            f"TPU_DCP_GRAY_ORDER failed: built group ranks {list(gray_pg.ranks)} "
            f"!= expected Gray order {expected_my_group}"
        )
    _DCP_GRAY_GROUP_CACHE[cache_key] = gray_pg
    logger.info(
        "TPU_DCP_GRAY_ORDER armed: dcp_size=%d, lanes=%d, coords_src=%s, "
        "lane0_order=%s, lane0_ranks=%s, lane0_coords=%s.",
        dcp_size,
        lane_size,
        coords_src,
        lane_orders[0],
        gray_groups[0],
        coords[:dcp_size],
    )
    return gray_pg


def weight_by_lse(
    output: torch.Tensor, lse: torch.Tensor, group: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's `softmax_r(lse) * o_r` term of the merge over `group`.

    Args:
      output: [T, H * group, D], this rank's partial.
      lse: [T, H * group], its log-sum-exps.

    Returns:
      The weighted partial [T, H * group, D] and the merged LSE [T, H * group],
      both f32. Summing the weighted partials over `group` gives the merge.
    """
    # TODO: Evaluate if we need LSE and reduce to be fp32.
    lse = lse.to(torch.float32)
    lses = group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
    merged_lse = torch.logsumexp(lses, dim=0)

    # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
    weight = torch.exp(lse - merged_lse).unsqueeze(-1)
    weighted = output.to(torch.float32) * weight
    weighted = torch.where(weight > 0, weighted, torch.zeros_like(weighted))
    return weighted, merged_lse


@overload
def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: Literal[False] = False,
    rs_dtype: torch.dtype | None = None,
) -> torch.Tensor: ...


@overload
def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: Literal[True],
    rs_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: bool = False,
    rs_dtype: torch.dtype | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Mirror vllm.v1.attention.ops.dcp.cp_lse_ag_out_rs.

    Args:
      output: [T, H * group, D]
      lse: [T, H * group]
      return_lse: also return the merged LSE.
      rs_dtype: dtype the weighted terms cross the reduce-scatter in; None
        keeps f32.

    Returns:
      merged_output [T, H, D] in output.dtype, plus merged_lse [T, H] in f32
      if return_lse. Computed in f32.

    Note: we do not implement Helix-style `dcp_a2a_lse_reduce` merge (one
      a2a of output + LSE, then a local combine), as we observe no benefit
      over AG-RS on TPU topologies.
    """
    if group is None or int(group.world_size) == 1:
        return (output, lse) if return_lse else output

    weighted, merged_lse = weight_by_lse(output, lse, group)
    if rs_dtype is not None:
        weighted = weighted.to(rs_dtype)
    merged = group.reduce_scatter(weighted.contiguous(), dim=1).to(output.dtype)
    if not return_lse:
        return merged

    heads = merged.shape[1]
    start = int(group.rank_in_group) * heads
    return merged, merged_lse[:, start : start + heads]
