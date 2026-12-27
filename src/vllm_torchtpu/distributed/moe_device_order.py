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
"""The EP MoE's dispatch and combine in ascending device-id order
(TPU_MOE_DEVICE_ORDER_DISPATCH).

`pipelined_fused_moe_gmm` gathers every rank's tokens over vLLM's DP group,
whose blocks come in rank order. On tpu7x hosts rank order is not device-id
order (local ranks 0..7 sit on devices [0, 1, 4, 5, 6, 7, 2, 3]), and XLA's
SparseCore all-gather takes its N-dimensional algorithm only over a group in
ascending device-id order (`ep_mesh._ep_mesh_order`). The MoE does not care in
which order the gathered tokens come, so here it gathers over
`ep_mesh.ep_sorted_gather_group` instead, and its combine reduce-scatter hands
block i back to device i. The gathers and the hierrs_tc reduce-scatter
(`hier_reduce_scatter`) move rows without changing them; the groups' own
reduce-scatter, where hierrs_tc does not serve a call, may sum the ranks'
partials in another order, which can change bf16 outputs in their last bits.

`arm_device_order_dispatch` decides once per process, at weight load, on every
rank; `device_order_view` then gives the MoE the group to use.
"""

from typing import Any, NamedTuple

import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class DeviceOrderGroup:
    """The collectives `pipelined_fused_moe_gmm` calls on a `GroupCoordinator`,
    over the same ranks taken in ascending device-id order: block i of a
    gather comes from, and block i of a reduce-scatter goes to, device i.

    `ranks` and `world_size` are the wrapped group's, so code that identifies
    the group by its ranks (`hier_reduce_scatter`) still recognizes it.
    """

    def __init__(self, group: Any, process_group: Any) -> None:
        self.ranks = group.ranks
        self.world_size = group.world_size
        self.process_group = process_group

    def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        from torch.distributed import _functional_collectives as funcol

        if dim != 0:
            raise NotImplementedError("DeviceOrderGroup gathers on dim 0 only")
        return _waited(funcol.all_gather_tensor(x.contiguous(), 0, self.process_group))

    def reduce_scatter(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        from torch.distributed import _functional_collectives as funcol

        if dim != 0:
            raise NotImplementedError("DeviceOrderGroup scatters on dim 0 only")
        return _waited(
            funcol.reduce_scatter_tensor(x.contiguous(), "sum", 0, self.process_group)
        )


def _waited(out: torch.Tensor) -> torch.Tensor:
    """A functional collective's result, waited for. Traced, the collective
    already waits on its own result, and a second wait on it does not lower."""
    from torch.distributed import _functional_collectives as funcol

    if isinstance(out, funcol.AsyncCollectiveTensor):
        return funcol.wait_tensor(out)
    return out


class _Armed(NamedTuple):
    ranks: tuple[int, ...]
    process_group: Any


_ARMED: _Armed | None = None
# Why arming refused, once it has; arming runs at most once per process.
_REFUSED: str | None = None


def _unsupported_reason() -> str | None:
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_dp_group

    from vllm_torchtpu.distributed.dcp import get_dcp_world_size
    from vllm_torchtpu.distributed.ep_mesh import ep_device_ids, get_ep_group
    from vllm_torchtpu.distributed.pcp import get_pcp_world_size

    ep = get_ep_group()
    if ep is None:
        return "expert parallelism is off"
    # A collective, so before any check that could differ by rank.
    device_ids = ep_device_ids()
    if int(ep.world_size) != int(dist.get_world_size()):
        return "the EP group does not span the whole torch.distributed world"
    # The MoE gathers over the DP group (`moe_collective_group`), which must be
    # the group reordered here.
    if list(get_dp_group().ranks) != list(ep.ranks):
        return "the DP group's ranks differ from the EP group's"
    if get_pcp_world_size() > 1 or get_dcp_world_size() > 1:
        # The EP mesh, and with it the hierrs_tc reduce-scatter, stays in rank
        # order then (`ep_mesh._ep_mesh_order`).
        return "PCP or DCP is on"
    if envs.MOE_FUSED_EP_SORTED_GATHER:
        return "MOE_FUSED_EP_SORTED_GATHER keeps the EP mesh in rank order"
    if device_ids is None or len(set(device_ids)) != len(device_ids):
        return f"the EP group's device ids are not distinct: {device_ids}"
    return None


def arm_device_order_dispatch() -> bool:
    """Returns whether the MoE dispatches in device-id order. Call once on
    every rank, outside Dynamo, before `prebuild_hier_reduce_scatter`: it
    builds a process group (a collective over the whole world)."""
    global _ARMED, _REFUSED
    if _ARMED is not None or _REFUSED is not None:
        return _ARMED is not None
    if not envs.TPU_MOE_DEVICE_ORDER_DISPATCH:
        return False

    from vllm_torchtpu.distributed.ep_mesh import ep_sorted_gather_group, get_ep_group
    from vllm_torchtpu.distributed.hier_reduce_scatter import _agreed_reason

    reason = _agreed_reason(_unsupported_reason())
    if reason is not None:
        _REFUSED = reason
        logger.warning_once(
            "TPU_MOE_DEVICE_ORDER_DISPATCH=1 is set, but the MoE keeps the DP "
            "group's rank order: %s.",
            reason,
        )
        return False
    sorted_gather = ep_sorted_gather_group()
    ep = get_ep_group()
    assert sorted_gather is not None and ep is not None
    process_group, positions = sorted_gather
    _ARMED = _Armed(ranks=tuple(int(r) for r in ep.ranks), process_group=process_group)
    logger.info_once(
        "MoE dispatch and combine run in ascending device-id order: EP rank i "
        "is block %s of the gathered tokens.",
        positions,
    )
    return True


def device_order_view(group: Any) -> Any:
    """`group` taken in device-id order when the MoE dispatches that way and
    `group` is the EP group, else `group` itself."""
    armed = _ARMED
    if (
        armed is None
        or group is None
        or tuple(int(r) for r in group.ranks) != armed.ranks
    ):
        return group
    return DeviceOrderGroup(group, armed.process_group)


def device_ordered(group: Any) -> bool:
    """Whether `group` is `device_order_view`'s reordered group."""
    return isinstance(group, DeviceOrderGroup)
