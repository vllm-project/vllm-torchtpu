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
"""The hierarchical TP4 all-reduce as the platform's `ModelAllReduce`
(distributed/tpu_communicator.py), installed through the shared feature
``model_all_reduce_module`` (`get_model_all_reduce`).

Every all-reduce on a TP group of four cores on two chips, ordered
``2 * chip + core``, reaches it: row-parallel linears, the MoE output, a
TP-sharded draft and the runner. It serves floating-point partials in bf16
whose hidden size the kernel takes, and returns None (vLLM's all-reduce) for
the rest; partials of more rows than the kernel stages use XLA's all-reduce
inside the same op.
"""

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING

import jax
import torch
from jax.sharding import PartitionSpec
from torch.tpu import pallas

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen3_5.experimental.kernels.tp4_all_reduce import (
    supports_hidden,
    tp4_all_reduce,
)

if TYPE_CHECKING:
    from vllm.config import ParallelConfig, VllmConfig

logger = init_logger(__name__)

DP_AXIS = "dp"
TP_AXIS = "tp"
# Column blocks per quarter of the hidden size: each step of the kernel starts
# on a block as soon as its inputs land.
NUM_BLOCKS = 4
# Partials of more rows than this reduce through XLA's all-reduce; so do those
# whose VMEM scratch (1.75 x rows x hidden bf16) takes more than half of the
# kernel's VMEM limit.
MAX_ROWS = 256
# The kernel's scoped VMEM limit, as a fraction of the chip's VMEM.
VMEM_LIMIT_FRACTION = 0.9
# The kernel's barrier semaphore: an id no other kernel uses, so a program that
# also holds another barrier kernel keeps their signals apart.
COLLECTIVE_ID = 7


def _tp_group_placement(dp_size: int, tp_size: int):
    """(chip, core) of every rank, per TP group, or None: each rank's own
    device, placed by device coordinates when JAX exposes them for every
    rank's device, else by global device id (two cores per chip, numbered
    consecutively). A wrong guess costs speed only: the kernel addresses its
    peers by TP rank."""
    from vllm.distributed.parallel_state import get_world_group

    from vllm_torchtpu.distributed.chip_topology import get_chip_topology
    from vllm_torchtpu.distributed.mesh_utils import get_cp_group_layout

    world = dp_size * tp_size
    # Global rank need not follow the runtime's device order: each rank
    # reports its own device.
    layout = get_cp_group_layout(get_world_group())
    if layout.ranks != tuple(range(world)):
        return None
    devices = layout.device_ids
    topology = get_chip_topology()
    chip_of = {}
    if topology is not None:
        chip_of = {
            d: (chip, ids.index(d))
            for chip, ids in enumerate(topology.chips)
            for d in ids
        }
    if all(d in chip_of for d in devices):
        source = "coords"
        place = [chip_of[d] for d in devices]
    elif sorted(devices) == list(range(world)):
        source = "device ids"
        place = [(d // 2, d % 2) for d in devices]
    else:
        return None
    logger.info("TP4 hierarchical all-reduce placement from %s: %s", source, place)
    return [place[d * tp_size : (d + 1) * tp_size] for d in range(dp_size)]


def _layout_reason(parallel_config: "ParallelConfig") -> str | None:
    """Why this rank's DP x TP layout does not take the kernel, or None."""
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_dp_group, get_tp_group

    from vllm_torchtpu import utils
    from vllm_torchtpu.distributed.mesh_utils import get_pipeline_stage

    dp, tp = get_dp_group(), get_tp_group()
    dp_size, tp_size = int(dp.world_size), int(tp.world_size)
    rank, world = int(dist.get_rank()), int(dist.get_world_size())
    _, stages = get_pipeline_stage()
    dp_rank, tp_rank = int(dp.rank_in_group), int(tp.rank_in_group)
    expected = {
        "tp size": (tp_size, 4),
        "world": (world, dp_size * tp_size),
        "pipeline stages": (stages, 1),
        # The op's mesh spans every DP engine; only EP steps them together,
        # at one token bucket.
        "dp engines in lockstep": (
            dp_size == 1 or utils.dp_engines_in_lockstep(parallel_config),
            True,
        ),
        "rank": (rank, dp_rank * tp_size + tp_rank),
        "tp group": (
            tuple(tp.ranks),
            tuple(range(dp_rank * tp_size, (dp_rank + 1) * tp_size)),
        ),
    }
    bad = {k: v for k, v in expected.items() if v[0] != v[1]}
    return f"layout {bad}" if bad else None


def _placement_reason(dp_size: int) -> str | None:
    """Why some TP group is not two cores on each of two chips, or None."""
    placement = _tp_group_placement(dp_size, 4)
    for d, placed in enumerate(placement or [None] * dp_size):
        if not (
            placed is not None
            and placed[0][0] == placed[1][0]
            and placed[2][0] == placed[3][0]
            and placed[0][0] != placed[2][0]
            and [core for _, core in placed] == [0, 1, 0, 1]
        ):
            return f"TP group {d} (chip, core) = {placed}"
    return None


def _mesh_order_reason() -> str | None:
    """Why the op's mesh, which orders the devices by rank, cannot join the
    programs of the EP meshes built at load, or None: every JAX op of one
    compiled program runs on one device order."""
    from vllm.distributed.parallel_state import get_world_group

    from vllm_torchtpu.distributed.ep_mesh import built_ep_mesh_orders, ep_device_ids
    from vllm_torchtpu.distributed.mesh_utils import get_cp_group_layout

    # Records the EP device placement, which the op's programs compile in, for
    # the compile cache key (no-op without EP).
    ep_device_ids()
    rank_order = get_cp_group_layout(get_world_group()).device_ids
    for order in built_ep_mesh_orders():
        if order != rank_order:
            return (
                f"an EP MoE kernel's mesh orders the devices {order}, and the "
                f"op's mesh needs them in rank order {rank_order}"
            )
    return None


# Cached: setup runs on every load_model, and each build would register the op
# name again.
@functools.cache
def _build_op(dp_size: int):
    from jax.experimental.pallas import tpu as pltpu
    from torch.tpu.pallas import get_pallas_mesh

    # No device array: get_pallas_mesh numbers mesh positions by PyTorch rank.
    mesh = get_pallas_mesh(axis_names=(DP_AXIS, TP_AXIS), mesh_shape=(dp_size, 4))
    # The worker owns the TPU by the time the model loads.
    vmem_limit_bytes = int(
        pltpu.get_tpu_info().vmem_capacity_bytes * VMEM_LIMIT_FRACTION
    )

    def fn(x: jax.Array) -> jax.Array:
        return tp4_all_reduce(
            x,
            mesh=mesh,
            dp_axis=DP_AXIS,
            tp_axis=TP_AXIS,
            num_blocks=NUM_BLOCKS,
            max_rows=MAX_ROWS,
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=vmem_limit_bytes,
        )

    spec = PartitionSpec(DP_AXIS, TP_AXIS)
    op = pallas.jax_op(
        "pallas::qwen3_5_tp4_hier_all_reduce",
        fn,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda x: torch.empty_like(x))
    return op


def _ineligible_reason(x: torch.Tensor) -> str | None:
    """Why the kernel does not take the floating-point partial `x`, or None.
    Its row count is decided inside the op, where it is concrete."""
    if x.dim() < 2:
        return f"the input has {x.dim()} dims, not 2 or more"
    if x.dtype != torch.bfloat16:
        return f"the input is {x.dtype}, not bfloat16"
    hidden = int(x.shape[-1])
    if not supports_hidden(hidden, NUM_BLOCKS):
        return (
            f"hidden size {hidden} does not split into 4 x {NUM_BLOCKS} column "
            "blocks of whole lane tiles"
        )
    return None


@torch.compiler.assume_constant_result
def _log_fallback(reason: str) -> None:
    """Trace-time log; takes no symbolic values."""
    logger.warning_once(
        "TP4 hierarchical all-reduce: a TP all-reduce keeps vLLM's all-reduce: %s.",
        reason,
    )


class Tp4HierAllReduce:
    """`ModelAllReduce` that reduces a TP group of four cores on two chips
    through the hierarchical kernel (kernels/tp4_all_reduce.py)."""

    def __init__(self) -> None:
        self._op = None

    def setup(
        self, model: torch.nn.Module, vllm_config: "VllmConfig", device: torch.device
    ) -> Sequence[int] | None:
        """The TP group's ranks when every rank's layout takes the kernel,
        else None on every rank. Runs collectives, after the weights load
        and build the EP MoE kernels' meshes: it checks their device order."""
        from vllm.distributed.parallel_state import get_dp_group, get_tp_group

        from vllm_torchtpu.distributed.hier_reduce_scatter import _agreed_reason

        dp_size = int(get_dp_group().world_size)
        # Agreed in two rounds: the placement and the EP mesh order gather
        # device ids from every rank, so every rank checks both.
        reason = _agreed_reason(_layout_reason(vllm_config.parallel_config))
        if reason is None:
            placement, order = _placement_reason(dp_size), _mesh_order_reason()
            reason = _agreed_reason(placement or order)
        if reason is not None:
            logger.warning(
                "TP4 hierarchical all-reduce off: %s. vLLM's all-reduce serves the "
                "TP group.",
                reason,
            )
            return None
        self._op = _build_op(dp_size)
        logger.info(
            "TP4 hierarchical all-reduce armed | dp=%d tp=4 | %d column blocks per "
            "quarter, up to %d rows whose scratch fits the VMEM limit (XLA "
            "all-reduce above)",
            dp_size,
            NUM_BLOCKS,
            MAX_ROWS,
        )
        return tuple(int(r) for r in get_tp_group().ranks)

    def all_reduce(self, ranks: Sequence[int], x: torch.Tensor) -> torch.Tensor | None:
        if not x.is_floating_point():
            return None  # Token ids or counts: the kernel sums activations.
        reason = _ineligible_reason(x)
        if reason is not None:
            _log_fallback(reason)
            return None
        assert self._op is not None
        shape = x.shape
        return self._op(x.reshape(1, 1, -1, shape[-1])).reshape(shape)


def get_model_all_reduce() -> Tp4HierAllReduce:
    """The `ModelAllReduce` that `install_model_all_reduce` installs when
    ``model_all_reduce_module`` names this module."""
    return Tp4HierAllReduce()
