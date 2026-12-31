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
"""The TP all-gather of small per-row payloads on the one-round Pallas kernel.

`TpSmallAllGather` gathers a rank's ``[rows, width]`` tensor into
``[rows, tp, width]``, the layout of
``tensor_model_parallel_all_gather(x, dim=-1).reshape(rows, tp, width)``, with
the same values: slot ``k`` holds TP rank ``k``'s rows. It flattens the
payload into lane-wide rows for `kernels/collectives/small_all_gather.py`,
which copies every rank's block to every peer in one round instead of XLA's
(n - 1)-step ring, and keeps vLLM's all-gather for payloads the kernel does
not take (the choice is static per traced shape).

The kernel addresses its peers by mesh position, so the mesh is the TP world
in torch rank order and `build` checks, on every rank, that slot ``k`` comes
back holding rank ``k``'s data.
"""

import faulthandler
from typing import Any

import jax
import torch
import torch.distributed as dist
import torch.nn.functional as F
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather

from vllm_torchtpu.kernels.collectives import small_all_gather
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::tp_small_all_gather"
AXIS = "tp_small_all_gather"
_LANES = 128
# A wrong mesh hangs the self-test's gather: dump every stack and exit instead.
SELFTEST_TIMEOUT_S = 300


def _lane_rows(numel: int) -> int:
    return -(-numel // _LANES)


class TpSmallAllGather:
    """``[rows, width]`` -> ``[rows, tp, width]`` over the TP group."""

    def __init__(self, mesh: Any) -> None:
        self._n = int(mesh.size)
        sharded = jax.shard_map(
            self._body,
            mesh=mesh,
            in_specs=(P(AXIS),),
            out_specs=P(),
            check_vma=False,
        )

        # torch_tpu reads the operand types from these annotations.
        def fn(x: jax.Array) -> jax.Array:
            return sharded(jax.device_put(x, NamedSharding(mesh, P(AXIS))))

        from torch.tpu import pallas

        self._op = pallas.jax_op(
            OP_NAME,
            fn,
            mesh=mesh,
            input_partition_specs=(P(AXIS),),
            output_partition_specs=P(),
        )
        n = self._n
        self._op.register_fake(
            lambda x: torch.empty((n, *x.shape), dtype=x.dtype, device=x.device)
        )

    def _body(self, x: jax.Array) -> jax.Array:
        m, w = x.shape
        return small_all_gather.all_gather_call(AXIS, self._n, m, w, x.dtype)(x)

    @staticmethod
    def supported(rows: int, width: int, dtype: torch.dtype) -> bool:
        # small_all_gather.supported for the flattened block, in plain Python:
        # this runs while dynamo traces the caller.
        block_bytes = _lane_rows(rows * width) * _LANES * dtype.itemsize
        return block_bytes <= small_all_gather.MAX_BLOCK_BYTES

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        rows, width = x.shape
        if not self.supported(rows, width, x.dtype):
            gathered = tensor_model_parallel_all_gather(x, dim=-1)
            return gathered.reshape(rows, self._n, width)
        numel = rows * width
        m = _lane_rows(numel)
        flat = F.pad(x.reshape(numel), (0, m * _LANES - numel))
        slots = self._op(flat.reshape(m, _LANES))
        slots = slots.reshape(self._n, m * _LANES)[:, :numel]
        return slots.reshape(self._n, rows, width).transpose(0, 1)


def build(device: torch.device) -> TpSmallAllGather | None:
    """The gather over the TP world, or None (logged) when the TP group is
    not the whole torch.distributed world. Collective: every rank calls it."""
    tp = get_tp_group()
    if tp.world_size < 2:
        return None
    if tuple(int(r) for r in tp.ranks) != tuple(range(dist.get_world_size())):
        logger.info(
            "TP small all-gather is off: the TP ranks %s are not the whole world.",
            tuple(tp.ranks),
        )
        return None
    from torch.tpu.pallas import get_pallas_mesh

    # Position r holds torch rank r, so slot r is TP rank r (checked below).
    gather = TpSmallAllGather(get_pallas_mesh(axis_names=(AXIS,)))
    _selftest(gather, device, tp.rank_in_group, tp.world_size)
    return gather


def _selftest(
    gather: TpSmallAllGather, device: torch.device, rank: int, n: int
) -> None:
    """Every rank gathers rows of its own rank id; slot k must hold k on
    every rank. Raises on any rank's mismatch."""
    x = torch.full((3, 19), rank, dtype=torch.int32, device=device)
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        out = gather(x).cpu()
    finally:
        faulthandler.cancel_dump_traceback_later()
    want = torch.arange(n, dtype=torch.int32).view(1, n, 1).expand(3, n, 19)
    ok = torch.tensor([int(torch.equal(out, want))])
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=get_tp_group().cpu_group)
    if not ok.item():
        raise RuntimeError(
            "TP small all-gather: a rank's slots do not hold the TP ranks in order"
        )
    logger.info("TP small all-gather serves %d ranks.", n)
