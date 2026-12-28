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
MiniMax-M3 steps (TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS), and the dense layers'
FFN input all-gather fused with their gate_up_proj the same way.

On an SP step each rank holds the e4m3 rows of its token shard; the usual
path all-gathers them (the TensorCore waits for the whole gather) and then
runs qkv_proj on the gathered rows. Here the layer hands attention its
un-gathered rows (`ShardRows`) and one Pallas call
(kernels/collectives/ag_matmul_e4m3.py) gathers them over the TP group while
it multiplies each row block that has landed. Same e4m3 x e4m3 products with
f32 accumulation as `quant._e4m3_rows_matmul` (bit-exact).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch import nn
from torch_tpu._internal import pallas
from vllm.distributed import get_tp_group

from vllm_torchtpu import envs
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.kernels.collectives import ag_matmul_e4m3 as agm
from vllm_torchtpu.kernels.collectives import tp_all_reduce
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import sp_o_proj
from vllm_torchtpu.models.minimax_m3.quant import MiniMaxM3Mxfp8LinearMethod

logger = init_logger(__name__)


class ShardRows(NamedTuple):
    """This rank's e4m3 rows [T / TP, K] and their f32 scales [T / TP, 1],
    not yet all-gathered."""

    q: torch.Tensor
    scale: torch.Tensor


# (column widths) -> op, built by `arm` over the Pallas TP all-reduce's mesh.
_OPS: dict[tuple[int, ...], object] = {}


def _e4m3_linear(linear: nn.Module) -> bool:
    return (
        isinstance(linear.quant_method, MiniMaxM3Mxfp8LinearMethod)
        and linear.weight.dtype == torch.float8_e4m3fn
    )


def _widths(attn: nn.Module, split: bool) -> tuple[int, ...]:
    """The op's output column groups: (query, KV) columns, or all at once."""
    n = sp_o_proj.local_weight(attn.qkv_proj).shape[1]
    return (attn.q_size, n - attn.q_size) if split else (n,)


def applies(attn: nn.Module, num_tokens: int) -> bool:
    """Whether an SP step of ``num_tokens`` tokens runs attn's input gather
    fused with its qkv_proj: a step of at least
    TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS with the e4m3 gather and e4m3 qkv on,
    an e4m3 qkv weight, the op armed, and a shard the kernel tiles."""
    min_tokens = envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS
    if not (min_tokens and _OPS and 0 < min_tokens <= num_tokens):
        return False
    if not (
        envs.TPU_MINIMAX_M3_SP_E4M3_QKV
        and envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER
        and _e4m3_linear(attn.qkv_proj)
    ):
        return False
    tp = get_tp_group().world_size
    k, n = sp_o_proj.local_weight(attn.qkv_proj).shape
    return num_tokens % tp == 0 and agm.applies(num_tokens // tp, k, n)


def mlp_applies(mlp: nn.Module, num_tokens: int) -> bool:
    """Whether a dense layer's SP step of ``num_tokens`` tokens runs its FFN
    input gather fused with ``mlp.gate_up_proj`` (`ag_gate_up`): as
    `applies`, with the FFN's e4m3 gather on and the op armed for the
    gate_up width (`arm`)."""
    min_tokens = envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS
    if not (min_tokens and _OPS and 0 < min_tokens <= num_tokens):
        return False
    proj = mlp.gate_up_proj
    if not (
        envs.TPU_MINIMAX_M3_SP_E4M3_QKV
        and envs.TPU_MINIMAX_M3_SP_FP8_GATHER
        and _e4m3_linear(proj)
    ):
        return False
    k, n = sp_o_proj.local_weight(proj).shape
    tp = get_tp_group().world_size
    return (n,) in _OPS and num_tokens % tp == 0 and agm.applies(num_tokens // tp, k, n)


def ag_gate_up(mlp: nn.Module, rows: ShardRows) -> torch.Tensor:
    """mlp.gate_up_proj of the all-gathered ``rows`` (rank order), the gather
    run inside the matmul (`mlp_applies`): bf16 [T, 2 * I], the bits of
    `quant.MiniMaxM3Mxfp8LinearMethod.apply_e4m3_rows` on the gathered rows."""
    proj = mlp.gate_up_proj
    w8 = sp_o_proj.local_weight(proj)
    rank = pallas_all_reduce.armed_rank(get_tp_group().ranks)
    (out,) = _OPS[(w8.shape[1],)](rows.q, rows.scale, w8, proj.weight_scale, rank)
    return out


def ag_qkv(attn: nn.Module, rows: ShardRows, split: bool) -> tuple[torch.Tensor, ...]:
    """attn.qkv_proj of the all-gathered ``rows`` (rank order), the gather run
    inside the matmul: (query columns, KV columns) with ``split``, else the
    whole qkv output, each bf16 [T, width]."""
    qkv = attn.qkv_proj
    op = _OPS[_widths(attn, split)]
    rank = pallas_all_reduce.armed_rank(get_tp_group().ranks)
    return op(rows.q, rows.scale, sp_o_proj.local_weight(qkv), qkv.weight_scale, rank)


def _make_op(mesh, widths: tuple[int, ...], tab: np.ndarray):
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    specs = (P(axis),) * 5

    def body(q, scale, w, w_scale, rank):
        scale = scale.astype(jnp.float32)
        if agm.takes_scale_view(q.shape[0]):
            scales = tp_all_reduce.all_gather_small_view(scale, rank, n)
        else:
            scales = tp_all_reduce.all_gather_small(scale, rank, n)
        return agm.ag_matmul(
            q, scales, w, w_scale, rank.reshape(-1)[0], tab, widths=widths
        )

    sharded = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=specs,
        out_specs=(P(axis),) * len(widths),
        check_vma=False,
    )
    # torch_tpu reads a jax_op's operand types from its annotations.
    A = jax.Array

    def fn(q: A, scale: A, w: A, w_scale: A, rank: A) -> tuple[A, ...]:
        args = (q, scale, w, w_scale, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    name = "pallas::minimax_m3_sp_ag_qkv_" + "_".join(map(str, widths))
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(P(axis),) * len(widths),
    )
    op.register_fake(
        lambda q, scale, w, w_scale, rank: tuple(
            q.new_empty((q.shape[0] * n, width), dtype=torch.bfloat16)
            for width in widths
        )
    )
    return op


def _selftest(op, widths, rank: torch.Tensor, n: int, hidden: int) -> float:
    """Worst rel L2, over the output groups, of one fused call on known e4m3
    rows (every rank's, from one seed) against the f32 host product: a row
    chunk gathered into the wrong place shows."""
    me = int(rank.reshape(-1)[0].item())
    rows = 4 * agm.ROW_ALIGN  # two chunks per half shard
    cols = sum(widths)
    rng = np.random.default_rng(97)
    q = np.clip(rng.standard_normal((n * rows, hidden)) * 64, -448, 448)
    s = (np.exp(rng.standard_normal((n * rows, 1))) / 448).astype(np.float32)
    w = np.clip(rng.standard_normal((hidden, cols)) * 32, -448, 448)
    ws = np.exp2(rng.integers(-12, -6, (cols,))).astype(np.float32)
    q8 = torch.from_numpy(q.astype(np.float32)).to(torch.float8_e4m3fn)
    w8 = torch.from_numpy(w.astype(np.float32)).to(torch.float8_e4m3fn)
    device = rank.device
    outs = op(
        q8[me * rows : (me + 1) * rows].to(device),
        torch.from_numpy(s[me * rows : (me + 1) * rows]).to(device),
        w8.to(device),
        torch.from_numpy(ws).to(device),
        rank,
    )
    exact = (q8.float().numpy() @ w8.float().numpy()).astype(np.float64) * s * ws
    worst, col = 0.0, 0
    for out, width in zip(outs, widths):
        want = exact[:, col : col + width]
        got = out.double().cpu().numpy()
        worst = max(worst, float(np.linalg.norm(got - want) / np.linalg.norm(want)))
        col += width
    return worst


def arm(model: nn.Module) -> int:
    """Build the fused ops (TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS) for the qkv
    widths of the model's attention layers and the gate_up width of its dense
    layers' FFN, over the Pallas TP all-reduce's mesh, after
    `pallas_all_reduce.arm`; returns how many attention layers take it.
    The kernel uses the 8-TensorCore 2x2x1 ring layout table over the armed
    rank-ordered mesh, independent of whether TPU_MINIMAX_M3_SP_QRS is on."""
    from vllm_torchtpu.models.minimax_m3.attention import MiniMaxM3SparseAttention
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3DecoderLayer

    if not (
        envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS
        and envs.TPU_MINIMAX_M3_SP_E4M3_QKV
        and envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER
    ):
        return 0
    layers = [
        m
        for m in model.modules()
        if isinstance(m, MiniMaxM3SparseAttention) and _e4m3_linear(m.qkv_proj)
    ]
    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    tab = pallas_all_reduce.ring_layout_table(armed) if armed is not None else None
    if not layers or armed is None or tab is None:
        logger.info(
            "TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS not armed: needs e4m3 qkv layers and "
            "an 8-core rank-ordered Pallas TP mesh"
        )
        return 0
    mesh = armed.mesh
    hidden = sp_o_proj.local_weight(layers[0].qkv_proj).shape[0]
    wanted = [_widths(attn, split) for attn in layers for split in (True, False)]
    # The dense layers' FFN (`_ffn_sp`'s `self.mlp`).
    mlps = [
        m.mlp
        for m in model.modules()
        if isinstance(m, MiniMaxM3DecoderLayer)
        and not m.is_moe_layer
        and _e4m3_linear(m.mlp.gate_up_proj)
        and sp_o_proj.local_weight(m.mlp.gate_up_proj).shape[0] == hidden
    ]
    if envs.TPU_MINIMAX_M3_SP_FP8_GATHER:
        wanted += [(sp_o_proj.local_weight(m.gate_up_proj).shape[1],) for m in mlps]
    for widths in wanted:
        if widths in _OPS:
            continue
        op = _make_op(mesh, widths, tab)
        worst = _selftest(op, widths, armed.rank, tp.world_size, hidden)
        seen = [None] * tp.world_size
        torch.distributed.all_gather_object(seen, worst, group=tp.cpu_group)
        if max(seen) >= 1e-2:
            raise RuntimeError(f"ag_matmul_e4m3 {widths}: self-test failed: {seen}")
        _OPS[widths] = op
    logger.info(
        "TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS=%d: attention input gather fused with "
        "qkv_proj on %d layers, FFN input gather with gate_up_proj on %d dense "
        "layers (widths %s); self-test passed",
        envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS,
        len(layers),
        len(mlps) if envs.TPU_MINIMAX_M3_SP_FP8_GATHER else 0,
        sorted(_OPS),
    )
    return len(layers)
