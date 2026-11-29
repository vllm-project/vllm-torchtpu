# SPDX-License-Identifier: Apache-2.0
"""Torch op for ``kernels/collectives/oneshot_all_gather`` over the TP group.

``build`` runs once after the model-parallel groups
exist, outside any traced forward: building the mesh and the jax_op calls into
torch_tpu, which Dynamo cannot trace."""

from typing import Any

import jax
import torch
from jax.sharding import PartitionSpec
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.collectives.oneshot_all_gather import oneshot_all_gather

TP_AXIS = "tp"
# The kernel holds the block and the gathered result in VMEM.
MAX_GATHERED_BYTES = 16 << 20

_op: Any = None
_size = 0


def build() -> None:
    """Build ``pallas::tp_oneshot_all_gather``: per rank ``[1, ...]`` ->
    ``[1, tp, ...]``, the TP ranks' blocks in rank order."""
    global _op, _size
    from torch_tpu._internal.pallas import get_pallas_mesh
    from vllm.distributed.parallel_state import get_pp_group, get_tp_group

    if get_pp_group().world_size > 1:
        raise NotImplementedError(
            "VLLM_TPU_TP_ONESHOT_AR_PALLAS under pipeline parallelism"
        )
    group = get_tp_group()
    size = int(group.world_size)
    mesh = get_pallas_mesh(
        axis_names=(TP_AXIS,),
        mesh_shape=(size,),
        process_group=group.device_group,
    )
    spec = PartitionSpec(TP_AXIS)

    def per_rank(x: jax.Array) -> jax.Array:
        return oneshot_all_gather(x[0], TP_AXIS, size)[None]

    def gather(x: jax.Array) -> jax.Array:
        return jax.shard_map(
            per_rank, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
        )(x)

    op = pallas.jax_op(
        f"pallas::tp_oneshot_all_gather_tp{size}",
        gather,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )
    # The row count may be symbolic (a bounded token bucket range).
    op.register_fake(lambda x: x.new_empty((x.shape[0], size, *x.shape[1:])))
    _op, _size = op, size


def fits(x: torch.Tensor) -> bool:
    """Whether the gathered ``x`` provably fits the kernel's VMEM budget (decided
    without a guard on a symbolic row count)."""
    gathered = (_size + 1) * x.numel() * x.element_size()
    return statically_known_true(gathered <= MAX_GATHERED_BYTES)


def tp_oneshot_all_gather(x: torch.Tensor) -> torch.Tensor:
    """``[tp, *x.shape]``: every TP rank's ``x`` in rank order, as
    ``all_gather(x.unsqueeze(0), dim=0)``, by one remote-DMA round."""
    assert _op is not None, "tp_oneshot_all_gather_op.build() first"
    return _op(x.unsqueeze(0))[0]
