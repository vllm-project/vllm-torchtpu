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
"""The shared expert of a sequence-parallel MoE layer on the rank's own rows
(TPU_MINIMAX_M3_SP_LOCAL_SHARED).

The shared expert only needs each row, so with every rank's shard of its
weights on every rank it runs on this rank's own rows of an SP step, and its
output is added to the rank's residual rows; nothing about it needs the rows
all-gathered or its output reduce-scattered. The fused EP SP MoE step
(`MiniMaxM3MoE.sp_ep`, TPU_MINIMAX_M3_SP_EP_MOE) is its consumer.

prepare() keeps the layer's own TP shards as they are (every other path reads
them unchanged) and registers a replicated copy beside them as buffers of the
shared expert module: gate_up as every rank's [K, 2 I / TP] block in rank
order with each rank's per-channel scale, down_proj as every rank's
[I / TP, N] block rescaled onto the per-channel scale common to all ranks
(both are powers of two: only elements pushed below e4m3's range change), so
the down projection is one contraction over the full intermediate width.
"""

import jax
import torch
from torch import nn
from torch_tpu._internal import pallas
from vllm.distributed import get_tp_group

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import sp_o_proj
from vllm_torchtpu.models.minimax_m3.kernels import shared_down, shared_gate_up
from vllm_torchtpu.models.minimax_m3.ops.shared_gate_up import get_words_gate_up_act_op

logger = init_logger(__name__)

# The replicated copy's buffers on the shared expert module, in the order
# `shared_residual` reads them.
BUFFERS = (
    "sp_local_gate_up_w",
    "sp_local_gate_up_s",
    "sp_local_down_w",
    "sp_local_down_s",
)
_GATE_UP_OP = "_sp_local_gate_up_act"


def enabled() -> bool:
    """TPU_MINIMAX_M3_SP_LOCAL_SHARED with a consumer in this tree (the fused
    EP SP MoE step); alone it would replicate weights nothing reads."""
    if not envs.TPU_MINIMAX_M3_SP_LOCAL_SHARED:
        return False
    if not envs.TPU_MINIMAX_M3_SP_EP_MOE:
        logger.warning_once(
            "TPU_MINIMAX_M3_SP_LOCAL_SHARED not applied: its only consumer here is "
            "TPU_MINIMAX_M3_SP_EP_MOE, which is off"
        )
        return False
    return True


def prepared(shared_experts: nn.Module) -> bool:
    return all(shared_experts._buffers.get(name) is not None for name in BUFFERS)


def _refusal(layer: nn.Module) -> str | None:
    w = layer.weight
    if (
        w.dtype != torch.float8_e4m3fn
        or not getattr(layer, WEIGHT_FLIPPED_ATTR, False)
        or w.dim() != 2
        or layer.weight_scale.dim() != 1
        or getattr(layer, "bias", None) is not None
    ):
        return (
            f"{type(layer).__name__} has {w.dtype} {tuple(w.shape)} weights; needs "
            "bias-free e4m3 [K, N] with a per-channel scale"
        )
    return None


def prepare(
    shared_experts: nn.Module, swiglu: tuple[float, float, float]
) -> str | None:
    """Register the replicated copy (`BUFFERS`) on ``shared_experts`` and
    build `shared_residual`'s gate_up op for its SwiGLU-OAI ``swiglu``
    (limit, alpha, beta); a collective over TP, through the host, outside a
    traced forward. Returns why not (and registers nothing) when its linears
    are not e4m3 [K, N] with a per-channel scale."""
    gate_up, down = shared_experts.gate_up_proj, shared_experts.down_proj
    why = _refusal(gate_up) or _refusal(down)
    if why is not None:
        return why
    device = gate_up.weight.device
    # gloo carries no 8-bit float: the e4m3 bytes go as int32.
    gu_w = sp_o_proj._all_gather_cpu(
        gate_up.weight.data.cpu().contiguous().view(torch.int32)
    )
    gu_s = sp_o_proj._all_gather_cpu(gate_up.weight_scale.data.float().cpu())
    dn_scale = down.weight_scale.data
    scales = sp_o_proj._all_gather_cpu(dn_scale.float().cpu())
    common = scales.amax(dim=0)
    dn_w = sp_o_proj._all_gather_cpu(
        down.weight.data.cpu().contiguous().view(torch.int32)
    )
    dn_w = dn_w.view(torch.float8_e4m3fn).float() * (scales / common)[:, None, :]
    tensors = (
        gu_w.view(torch.float8_e4m3fn),
        gu_s.to(gate_up.weight_scale.dtype),
        dn_w.to(torch.float8_e4m3fn),
        common.to(dn_scale.dtype),
    )
    for name, t in zip(BUFFERS, tensors):
        shared_experts.register_buffer(
            name, t.contiguous().to(device), persistent=False
        )
    # A jax op cannot be built inside the traced forward.
    shared_experts.__dict__[_GATE_UP_OP] = get_words_gate_up_act_op(*swiglu)
    return None


_down_residual_op = pallas.jax_op(
    "pallas::minimax_m3_sp_local_shared_down_residual", shared_down.down_residual
)
_down_residual_op.register_fake(
    lambda act, w, ws, residual: residual.new_empty(residual.shape)
)


def _first_reads(
    logits: jax.Array,
    gate_up_w: jax.Array,
    gate_up_s: jax.Array,
    down_w: jax.Array,
    down_s: jax.Array,
    local_gate_up_w: jax.Array,
    local_gate_up_s: jax.Array,
    local_down_w: jax.Array,
    local_down_s: jax.Array,
) -> jax.Array:
    del gate_up_w, gate_up_s, down_w, down_s
    del local_gate_up_w, local_gate_up_s, local_down_w, local_down_s
    return logits


_first_reads_op = pallas.jax_op(
    "pallas::minimax_m3_sp_local_shared_reads", _first_reads
)
_first_reads_op.register_fake(lambda logits, *tensors: torch.empty_like(logits))


def order_reads(shared_experts: nn.Module, logits: torch.Tensor) -> torch.Tensor:
    """``logits``, after a first read of the shared expert's TP shards and
    of its replicated copy, in one order. A trace's graph inputs follow
    first use, and every trace of a compile range must take the same
    inputs in the same order (compilation/shape_variants.py hands buckets
    between traces only then). The fused EP SP step reads the copy and not
    the shards, every other path the shards and not the copy: each MoE path
    computes the router logits before it reads either, so routing them
    through this op (which reads nothing it is given) puts both sets at the
    same place in every trace."""
    gate_up, down = shared_experts.gate_up_proj, shared_experts.down_proj
    return _first_reads_op(
        logits,
        gate_up.weight,
        gate_up.weight_scale,
        down.weight,
        down.weight_scale,
        *(shared_experts._buffers[name] for name in BUFFERS),
    )


def supported(shared_experts: nn.Module, num_rows: int) -> bool:
    """Whether `shared_residual` tiles ``num_rows`` of this rank's rows
    against every rank's gate_up block. Reads no tensor."""
    proj = shared_experts.gate_up_proj
    tp = get_tp_group().world_size
    return shared_gate_up.supported(
        num_rows, proj.input_size, proj.output_size_per_partition, tp
    )


def shared_residual(
    shared_experts: nn.Module,
    q: torch.Tensor,
    row_scale: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    """``residual`` plus the shared expert's output for this rank's own e4m3
    rows ``q`` [R, hidden] (f32 row scales [R, 1]), from the replicated copy:
    every rank's gate_up block in one kernel (`shared_gate_up`), then one
    down projection over the full intermediate width with the add in its
    f32 epilogue (`shared_down`)."""
    gu_w, gu_s, dn_w, dn_s = (shared_experts._buffers[name] for name in BUFFERS)
    act = shared_experts.__dict__[_GATE_UP_OP](q, row_scale, gu_w, gu_s)
    return _down_residual_op(act, dn_w, dn_s, residual)
