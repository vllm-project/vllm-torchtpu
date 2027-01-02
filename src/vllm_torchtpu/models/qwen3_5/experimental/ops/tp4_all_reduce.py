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
(distributed/tpu_communicator.py), which the model hooks `Tp4AllReduceHooks`
give (`ModelHooks.get_model_all_reduce`).

Every all-reduce on a TP group of four cores on two chips, ordered
``2 * chip + core``, reaches it: row-parallel linears, the MoE output, a
TP-sharded draft and the runner. It serves floating-point partials in bf16
whose hidden size the kernel takes, and returns None (vLLM's all-reduce) for
the rest; partials of more rows than the kernel stages use XLA's all-reduce
inside the same op.
"""

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import jax
import torch
from jax.sharding import PartitionSpec
from torch.tpu import pallas

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen3_5.experimental.kernels.tp4_all_reduce import (
    COLLECTIVE_ID,
    MAX_ROWS,
    NUM_BLOCKS,
    VMEM_LIMIT_FRACTION,
    supports_hidden,
    tp4_all_reduce,
)
from vllm_torchtpu.runner.model_adapters import ModelHooks

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

DP_AXIS = "dp"
TP_AXIS = "tp"


def _tp_group_placement(dp_size: int, tp_size: int):
    """(chip, core) of every rank, per TP group, from the device coordinates
    of each rank's own device; None when JAX does not place every rank's
    device on a chip, or the layout does not list the ranks in order."""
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
    if topology is None:
        return None
    chip_of = {
        d: (chip, ids.index(d)) for chip, ids in enumerate(topology.chips) for d in ids
    }
    if not all(d in chip_of for d in devices):
        return None
    place = [chip_of[d] for d in devices]
    logger.info("TP4 hierarchical all-reduce placement from coords: %s", place)
    return [place[d * tp_size : (d + 1) * tp_size] for d in range(dp_size)]


def _layout_reason(vllm_config: "VllmConfig") -> str | None:
    """Why this rank's DP x TP layout, or the model it serves, does not take
    the kernel, or None."""
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_dp_group, get_tp_group

    from vllm_torchtpu import utils
    from vllm_torchtpu.distributed import ep_mesh
    from vllm_torchtpu.distributed.mesh_utils import get_pipeline_stage

    parallel_config = vllm_config.parallel_config
    dp, tp = get_dp_group(), get_tp_group()
    dp_size, tp_size = int(dp.world_size), int(tp.world_size)
    rank, world = int(dist.get_rank()), int(dist.get_world_size())
    _, stages = get_pipeline_stage()
    dp_rank, tp_rank = int(dp.rank_in_group), int(tp.rank_in_group)
    ep = ep_mesh.get_ep_group()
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
        # The compile cache key records the op mesh's device placement with the
        # EP group's (`ep_mesh.ep_mesh_order_reason`), at DP 1 too: vLLM
        # builds that group over every rank for a MoE model.
        "ep group over every rank": (0 if ep is None else int(ep.world_size), world),
        # Multimodal inputs embed outside the compiled forward, around
        # rank-local merges, where one DP engine may all-reduce without the
        # others (`dp_vocab_parallel._ineligible_reason`).
        "multimodal inputs at dp > 1": (
            dp_size > 1 and bool(vllm_config.model_config.supports_multimodal_inputs),
            False,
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
    programs of the EP meshes built at load, or None
    (`ep_mesh.ep_mesh_order_reason`, which also records the EP device
    placement for the compile cache key)."""
    from vllm.distributed.parallel_state import get_world_group

    from vllm_torchtpu.distributed.ep_mesh import ep_mesh_order_reason
    from vllm_torchtpu.distributed.mesh_utils import get_cp_group_layout

    return ep_mesh_order_reason(get_cp_group_layout(get_world_group()).device_ids)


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
    if hidden <= 0:
        return f"hidden size {hidden} is not positive"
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

        from vllm_torchtpu.distributed.hier_reduce_scatter import agreed_refusal_reason

        dp_size = int(get_dp_group().world_size)
        # Agreed in two rounds: the placement and the EP mesh order gather
        # device ids from every rank, so every rank checks both.
        reason = agreed_refusal_reason(_layout_reason(vllm_config))
        if reason is None:
            placement, order = _placement_reason(dp_size), _mesh_order_reason()
            reason = agreed_refusal_reason(placement or order)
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


class Tp4AllReduceHooks(ModelHooks):
    """Model hooks that give the hierarchical TP4 all-reduce as the TP
    all-reduce; every other hook keeps the runner's own path."""

    def get_model_all_reduce(self, runner: Any) -> Tp4HierAllReduce:
        return Tp4HierAllReduce()
