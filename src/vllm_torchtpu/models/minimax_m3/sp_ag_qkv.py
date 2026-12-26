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
"""The attention input's all-gather fused with qkv_proj on sequence-parallel
MiniMax-M3 steps (TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS).

On an SP step each rank holds the e4m3 rows of its token shard; the usual
path all-gathers them (the TensorCore waits for the whole gather) and then
runs qkv_proj on the gathered rows (`quant._e4m3_rows_matmul`). Here the
layer hands attention its un-gathered rows with the gathered row scales
(`ShardRows`), and one Pallas call (kernels/collectives/ag_matmul_e4m3.py)
gathers the rows over the TP group while it multiplies each row chunk that
has landed: the same e4m3 x e4m3 products, f32 accumulation and scaling.
"""

from typing import NamedTuple

import jax
import numpy as np
from jax.experimental.pallas import tpu as pltpu
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch import nn
from torch_tpu._internal import pallas
from vllm.distributed import get_tp_group

from vllm_torchtpu import envs
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.kernels.collectives import ag_matmul_e4m3 as agm
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import sp_o_proj
from vllm_torchtpu.models.minimax_m3.quant import MiniMaxM3Mxfp8LinearMethod

logger = init_logger(__name__)


class ShardRows(NamedTuple):
    """This rank's e4m3 rows [T / TP, K], not yet all-gathered, and every
    rank's f32 row scales [T, 1] (rank order), or only this rank's
    [T / TP, 1] where `local_scales` (the fused call gathers them)."""

    q: torch.Tensor
    scales: torch.Tensor


# qkv_proj width -> op, built by `arm` over the Pallas TP all-reduce's mesh.
_OPS: dict[int, object] = {}


def _qkv_e4m3(attn: nn.Module) -> bool:
    qkv = attn.qkv_proj
    return (
        isinstance(qkv.quant_method, MiniMaxM3Mxfp8LinearMethod)
        and qkv.weight.dtype == torch.float8_e4m3fn
    )


def applies(attn: nn.Module, num_tokens: int) -> bool:
    """Whether an SP step of ``num_tokens`` tokens runs attn's input gather
    inside its qkv_proj: a step of at least
    TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS with the e4m3 gather and e4m3 qkv
    on, the op armed for this width, and a shard the kernel tiles."""
    min_tokens = envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS
    if not (min_tokens and _OPS and min_tokens <= num_tokens):
        return False
    if not (
        envs.TPU_MINIMAX_M3_SP_E4M3_QKV
        and envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER
        and _qkv_e4m3(attn)
    ):
        return False
    tp = get_tp_group().world_size
    k, n = sp_o_proj.local_weight(attn.qkv_proj).shape
    return n in _OPS and num_tokens % tp == 0 and agm.applies(num_tokens // tp, k, n)


def local_scales(shard_rows: int) -> bool:
    """Whether a ``shard_rows``-row shard hands the fused call its own row
    scales only (TPU_MINIMAX_M3_SP_AG_QKV_LOCAL_SCALES): the call then sends
    them to every rank after its entry barrier, in place of the scales'
    all-gather in front of it."""
    return envs.TPU_MINIMAX_M3_SP_AG_QKV_LOCAL_SCALES and agm.gathers_scales(
        shard_rows
    )


def ag_qkv(attn: nn.Module, rows: ShardRows) -> torch.Tensor:
    """attn.qkv_proj of the all-gathered ``rows`` (rank order), bf16 [T, N],
    the gather run inside the matmul. Reads qkv_proj's weight and scale in
    `quant.MiniMaxM3Mxfp8LinearMethod.apply_e4m3_rows`' order."""
    qkv = attn.qkv_proj
    w8 = sp_o_proj.local_weight(qkv)
    rank = pallas_all_reduce.armed_rank(get_tp_group().ranks)
    return _OPS[w8.shape[1]](rows.q, rows.scales, w8, qkv.weight_scale, rank)


def _make_op(mesh, n_cols: int, tab: np.ndarray):
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    specs = (P(axis),) * 5

    pin_rows = envs.TPU_MINIMAX_M3_SP_AG_QKV_HBM_ROWS

    def body(q, scales, w, w_scale, rank):
        if pin_rows:
            # The kernel reads the rows by DMA wherever they are; left free,
            # XLA stages them into VMEM with a copy in front of the call.
            q = pltpu.with_memory_space_constraint(q, pltpu.HBM)
        return agm.ag_matmul(q, scales, w, w_scale, rank.reshape(-1)[0], tab)

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )
    # torch_tpu reads a jax_op's operand types from its annotations.
    A = jax.Array

    def fn(q: A, scales: A, w: A, w_scale: A, rank: A) -> A:
        args = (q, scales, w, w_scale, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::minimax_m3_sp_ag_qkv_{n_cols}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(
        lambda q, scales, w, w_scale, rank: q.new_empty(
            (q.shape[0] * n, w.shape[1]), dtype=torch.bfloat16
        )
    )
    return op


def _selftest(op, rank: torch.Tensor, n: int, hidden: int, cols: int) -> bool:
    """Whether one fused call on known rows (every rank's, from one seed)
    gives the host's bits: integer e4m3 rows times a sparse ternary e4m3
    weight sum exactly in f32 in any order, so the output must equal
    bf16(f32(acc * scale) * w_scale) exactly; a misplaced row chunk or a
    wrong scale does not."""
    me = int(rank.reshape(-1)[0].item())
    rows = 4 * agm.ROW_ALIGN  # two chunks per half shard
    assert agm.gathers_scales(rows)
    gen = torch.Generator().manual_seed(97)
    q = torch.randint(-16, 17, (n * rows, hidden), generator=gen).float()
    s = torch.rand((n * rows, 1), generator=gen) / 448 + 1e-4
    w = torch.randint(-1, 2, (hidden, cols), generator=gen).float()
    w = w * (torch.rand((hidden, cols), generator=gen) < 0.1)
    ws = torch.exp2(torch.randint(-12, -6, (cols,), generator=gen).float())
    device = rank.device
    want = ((q.double() @ w.double()).float() * s * ws).to(torch.bfloat16)
    scales = [s]
    if local_scales(rows):
        scales.append(s[me * rows : (me + 1) * rows])
    exact = True
    for sc in scales:
        out = op(
            q[me * rows : (me + 1) * rows].to(torch.float8_e4m3fn).to(device),
            sc.to(device),
            w.to(torch.float8_e4m3fn).to(device),
            ws.to(device),
            rank,
        )
        # Values, not bit patterns: a sum that cancels to zero may carry
        # either sign.
        exact = exact and bool(torch.equal(out.cpu(), want))
    return exact


def arm(model: nn.Module) -> int:
    """Build the fused op (TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS) for the qkv
    widths of the model's attention layers, after `pallas_all_reduce.arm`;
    returns how many layers can take it. The kernel's ring is
    qar_reduce_scatter's (8 TensorCores of a tpu7x 2x2x1), so it arms only
    over that op's rank-ordered mesh and table."""
    from vllm_torchtpu.models.minimax_m3.attention import MiniMaxM3SparseAttention

    if not (
        envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS
        and envs.TPU_MINIMAX_M3_SP_E4M3_QKV
        and envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER
    ):
        return 0
    layers = [
        m
        for m in model.modules()
        if isinstance(m, MiniMaxM3SparseAttention) and _qkv_e4m3(m)
    ]
    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    if not layers or armed is None or armed.qrs_tab is None or not armed.rank_ordered:
        logger.warning(
            "TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS not armed: needs e4m3 qkv layers and "
            "qar_reduce_scatter armed on a rank-ordered mesh (TPU_MINIMAX_M3_SP_QRS)"
        )
        return 0
    for attn in layers:
        k, n_cols = sp_o_proj.local_weight(attn.qkv_proj).shape
        if n_cols in _OPS:
            continue
        op = _make_op(armed.mesh, n_cols, armed.qrs_tab)
        exact = _selftest(op, armed.rank, tp.world_size, k, n_cols)
        seen = [None] * tp.world_size
        torch.distributed.all_gather_object(seen, exact, group=tp.cpu_group)
        if not all(seen):
            raise RuntimeError(
                f"ag_matmul_e4m3 [{k}, {n_cols}]: self-test not bit-exact on ranks "
                f"{[r for r, ok in enumerate(seen) if not ok]}"
            )
        _OPS[n_cols] = op
    logger.info(
        "TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS=%d: attention input gather fused with "
        "qkv_proj on %d layers (widths %s); self-test bit-exact",
        envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS,
        len(layers),
        sorted(_OPS),
    )
    return len(layers)
