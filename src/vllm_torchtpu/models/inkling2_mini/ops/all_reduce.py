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
"""The model's tensor-parallel all-reduce (`tpu_communicator.ModelAllReduce`).

Decode-sized activations (the embedding, attention-output and MoE-output
all-reduces of every layer visit) run the direct Pallas all-reduce
(`../kernels/direct_all_reduce.py`); larger ones keep vLLM's all-reduce.

The op runs on the EP mesh (`distributed/ep_mesh.py`), so it is installed
only where the TP group is the EP group and spans the world, as in the
model's TP8 + EP8 plan, and where that mesh puts the two cores of a chip at
indices 2c and 2c + 1, as the kernel assumes.
"""

import functools
from collections.abc import Sequence
from typing import Any

import torch
from vllm.config import VllmConfig

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::inkling2_mini_direct_all_reduce"
# Largest row count served by the kernel. bf16 [rows, 2304] over the 8 cores
# of a tpu7x 2x2x1, per call: 16 rows 6.8-7.1 us vs 15.1-15.4 for XLA's
# all-reduce, 32 rows 8.4-8.9 vs 15.9-16.3; at 128 rows the kernel without its
# split handshake tied XLA (20.5-20.9 vs 20.8-21.0), so 128 rows and prefill
# chunks stay on XLA's.
MAX_ROWS = 32
# The kernel's bf16 row tile, and its halves of the width in lane tiles.
_ROW_TILE = 16
_HALF_LANES = 2 * 128


def _unsupported_reason(vllm_config: VllmConfig) -> str | None:
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group

    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    if vllm_config.speculative_config is not None:
        return "a draft model is configured"
    tp = get_tp_group()
    if int(tp.world_size) == 1:
        return "tensor parallelism is off"
    ep = get_ep_group()
    if ep is None or list(ep.ranks) != list(tp.ranks):
        return "the TP group is not the EP group"
    if int(tp.world_size) != int(dist.get_world_size()):
        return "the TP group does not span the torch.distributed world"
    return None


def _chip_pairs_reason(mesh: Any) -> str | None:
    from vllm_torchtpu.distributed.chip_topology import get_chip_topology

    ids = [int(d.id) for d in mesh.devices.flat]
    topology = get_chip_topology()
    if topology is None:
        return "the chip topology is unknown"
    chips = {frozenset(chip) for chip in topology.chips}
    pairs = {frozenset(ids[i : i + 2]) for i in range(0, len(ids), 2)}
    if topology.cores_per_chip != 2 or chips != pairs:
        return f"mesh indices 2c, 2c + 1 are not one chip's cores: {ids}"
    return None


# torch registers an op name once per process, so a process builds one op
# (setup() runs per load_model, always over the same EP mesh).
@functools.cache
def _build_op(mesh: Any, axis_name: str) -> Any:
    import jax
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    from ..kernels.direct_all_reduce import direct_all_reduce_local

    num_devices = int(mesh.devices.size)
    spec = P(axis_name, None)

    def all_reduce(x: jax.Array) -> jax.Array:
        return jax.shard_map(
            lambda part: direct_all_reduce_local(
                part, axis_name=axis_name, num_devices=num_devices
            ),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=False,
        )(x)

    op = pallas.jax_op(
        OP_NAME,
        all_reduce,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda x: torch.empty_like(x))
    return op


def eligible(x: torch.Tensor) -> bool:
    """Whether the kernel serves `x`; decided from its shape and dtype only,
    so every rank and every trace of a bucket decides alike."""
    return (
        shape_variants.can_branch_on_token_count()
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.shape[0] % _ROW_TILE == 0
        and x.shape[0] <= MAX_ROWS
        and x.shape[1] % _HALF_LANES == 0
    )


class Inkling2AllReduce:
    """Implements `tpu_communicator.ModelAllReduce` for the TP group."""

    def __init__(self) -> None:
        self._op: Any = None

    def setup(
        self, model: torch.nn.Module, vllm_config: VllmConfig, device: torch.device
    ) -> Sequence[int] | None:
        from vllm.distributed.parallel_state import get_tp_group

        from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME, build_ep_mesh

        reason = _unsupported_reason(vllm_config)
        mesh = None
        if reason is None:
            mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
            assert mesh is not None
            reason = _chip_pairs_reason(mesh)
        if reason is not None:
            logger.warning_once("Inkling2 keeps vLLM's all-reduce: %s.", reason)
            return None
        self._op = _build_op(mesh, EP_AXIS_NAME)
        logger.info_once(
            "Inkling2 all-reduces of up to %d rows run the direct Pallas "
            "all-reduce over %d devices.",
            MAX_ROWS,
            mesh.devices.size,
        )
        return tuple(int(r) for r in get_tp_group().ranks)

    def all_reduce(self, ranks: Sequence[int], x: torch.Tensor) -> torch.Tensor | None:
        if not eligible(x):
            return None
        return self._op(x)
