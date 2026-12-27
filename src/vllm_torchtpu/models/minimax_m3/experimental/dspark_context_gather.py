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
"""TPU_DSPARK_CONTEXT_RH_GATHER: the MiniMax DSpark context's column-parallel
fc gathers its columns with the RH all-reduce kernel's all-gather
(kernels/collectives/tp_all_reduce_rh.py `all_gather`) from
TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS rows on.

Each rank computes the column chunk it owns in the kernel's layout (chunk
tab[OWN, rank], not chunk rank), and the kernel's recursive-doubling gather
moves ~3/8 of the bytes per ICI link the flat small gather moves (served
decode capture j-2f0888d5, rank 0, T=128: tp_all_gather_small of the
[128, 768] fc chunks 21.6 us). Smaller steps keep the flat gather.
"""

import dataclasses
import faulthandler
from typing import Any

import jax
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather

from vllm_torchtpu import envs  # experimental-env-read: shared lever (envs.py)
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

SELFTEST_TIMEOUT_S = 300
# The decode leg's largest step (max-num-batched-tokens 512).
MAX_ROWS = 512


@dataclasses.dataclass(frozen=True)
class ContextGather:
    op: Any  # (part [rows, w], rank) -> [rows, 8 w] in chunk order
    chunk: int  # the column chunk this rank computes
    min_rows: int  # rows below this keep the flat gather

    def applies(self, rows: int, cols: int) -> bool:
        """Rows in [min_rows, MAX_ROWS] (the decode buckets) whose chunks and
        result fit the RH kernels' VMEM cap; larger steps (prefill chunks)
        keep vLLM's all-gather."""
        return (
            self.min_rows <= rows <= MAX_ROWS
            and rh.supported(rows, rh.RANKS * cols)
            and rh.ag_vmem_bytes(rows, cols) + (4 << 20)
            <= pallas_all_reduce.RH_EXT_VMEM_BYTES
        )


def _make_op(mesh, tab):
    axis = mesh.axis_names[0]
    specs = (P(axis), P(axis))
    f = jax.shard_map(
        lambda x, rank: rh.all_gather(x, rank, tab),
        mesh=mesh,
        in_specs=specs,
        out_specs=P(axis),
        check_vma=False,
    )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        args = (x, rank)
        return f(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::minimax_m3_dspark_context_rh_gather",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(lambda x, rank: x.new_empty((x.shape[0], rh.RANKS * x.shape[1])))
    return op


def _selftest(op, rank, own, rows: int, w: int) -> bool:
    """Whether the op gives this rank every rank's chunk at the columns of the
    chunk that rank owns, bitwise (against vLLM's all-gather)."""
    tp = get_tp_group()
    gen = torch.Generator().manual_seed(3 + tp.rank_in_group)
    x = torch.randn(rows, w, generator=gen).to(torch.bfloat16).to(rank.device)
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        blocks = tensor_model_parallel_all_gather(x, 0).view(-1, rows, w).cpu()
        got = op(x, rank).cpu()
    finally:
        faulthandler.cancel_dump_traceback_later()
    want = torch.empty(rows, len(own) * w, dtype=torch.bfloat16)
    for r, k in enumerate(own):
        want[:, k * w : (k + 1) * w] = blocks[r]
    return torch.equal(got, want)


def arm(draft_model: torch.nn.Module) -> int:
    """Give the MiniMax DSpark context of `draft_model` the RH gather
    (`MiniMaxM3DSparkModel.context_gather`); returns 1 when armed. Collective
    over the TP group."""
    from vllm_torchtpu.models.minimax_m3.experimental.dspark import MiniMaxM3DSparkModel

    models = [m for m in draft_model.modules() if isinstance(m, MiniMaxM3DSparkModel)]
    if len(models) != 1:  # another drafter: every rank returns here alike
        return 0
    model = models[0]
    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    tab = None if armed is None else armed.op_args[6]
    hidden = model.config.hidden_size
    min_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, 8)  # experimental-env-read: shared lever (envs.py)
    refusal = None
    if armed is None or armed.mesh is None or tp.world_size != rh.RANKS:
        refusal = "the Pallas all-reduce is not armed for an 8-rank TP group"
    elif tab is None:
        refusal = "the RH all-reduce kernel is not armed"
    elif not armed.rank_ordered:
        refusal = "mesh index != TP rank on some rank"
    elif not rh.supported(min_rows, hidden):
        refusal = f"hidden {hidden} does not split in 8 lane-aligned chunks"
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, refusal, group=tp.cpu_group)
    if any(seen):
        logger.warning("DSpark context RH gather not armed: %s", seen)
        return 0
    op = _make_op(armed.mesh, tab)
    own = [int(k) for k in tab[rh.OWN]]
    # Both ends of the row gate; every rank runs both (collective).
    oks = [
        _selftest(op, armed.rank, own, r, hidden // rh.RANKS)
        for r in (min_rows, MAX_ROWS)
    ]
    ok = all(oks)
    torch.distributed.all_gather_object(seen, ok, group=tp.cpu_group)
    if not all(seen):
        logger.warning("DSpark context RH gather: self-test failed %s", seen)
        return 0
    model.context_gather = ContextGather(op, own[tp.rank_in_group], min_rows)
    model.register_buffer("_mesh_rank", armed.rank, persistent=False)
    logger.info(
        "DSpark context: fc columns gathered by the RH all-gather at %d..%d rows"
        " (TPU_DSPARK_CONTEXT_RH_GATHER); self-test passed",
        min_rows,
        MAX_ROWS,
    )
    return 1
