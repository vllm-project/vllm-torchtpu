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

An SP step routed before its FFN all-gather (`MiniMaxM3MoE.route_before_gather`)
runs the shared expert on the gathered rows, after the all-gather lands, with
this rank's shard of its weights; its down projection is added in the combine
and summed over ranks by the reduce-scatter. The shared expert only needs each
row, so with every rank's shard of its weights on every rank it can run on this
rank's own rows instead, while the all-gather is in flight, and its output is
added to this rank's residual rows there (the next layer adds the
reduce-scattered routed rows to them).

prepare() replicates the weights at load, the way sp_o_proj's "replicate" does
for o_proj: every rank's block, rotated so this rank's comes first, and every
other path reads block 0 (`local_weight`, `local_scale`).
"""

import torch
from torch import nn
from torch_tpu._internal import pallas
from vllm.distributed import get_tp_group
from vllm.model_executor.utils import replace_parameter

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import sp_o_proj
from vllm_torchtpu.models.minimax_m3.kernels import shared_down, shared_gate_up

logger = init_logger(__name__)

# The shared expert's linears prepare() replicates: "column" (gate_up, output
# channels split over TP) or "row" (down_proj, input channels split).
PREPARE_ATTR = "_minimax_m3_sp_local_shared"
PREPARED_ATTR = "_minimax_m3_sp_local_shared_prepared"


def enabled() -> bool:
    """TPU_MINIMAX_M3_SP_LOCAL_SHARED, except where a path reads the shared
    expert's weights in its sharded layout (the mega MoE kernel, the TP-dense
    decode experts) or the gathered rows are not e4m3 (the fp4 word gather)."""
    if not envs.TPU_MINIMAX_M3_SP_LOCAL_SHARED:
        return False
    blockers = [
        name
        for name, on in (
            (
                "TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS",
                envs.TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS,
            ),
            ("TPU_MOE_TP_DENSE_FP4_MAX_TOKENS", envs.TPU_MOE_TP_DENSE_FP4_MAX_TOKENS),
            ("TPU_MINIMAX_M3_SP_FP4_GATHER", envs.TPU_MINIMAX_M3_SP_FP4_GATHER),
        )
        if on
    ]
    if blockers:
        logger.info_once(
            "TPU_MINIMAX_M3_SP_LOCAL_SHARED off: the shared expert stays TP-sharded "
            "under %s",
            ", ".join(blockers),
        )
    return not blockers


def mark(shared_experts: nn.Module) -> None:
    if enabled():
        setattr(shared_experts.gate_up_proj, PREPARE_ATTR, "column")
        setattr(shared_experts.down_proj, PREPARE_ATTR, "row")


def prepared(shared_experts: nn.Module) -> bool:
    return bool(
        getattr(shared_experts.gate_up_proj, PREPARED_ATTR, False)
        and getattr(shared_experts.down_proj, PREPARED_ATTR, False)
    )


def local_scale(layer: nn.Module) -> torch.Tensor:
    """This rank's per-channel scale [N] (block 0 of a replicated column
    linear's [TP, N/TP])."""
    s = layer.weight_scale
    return s if s.dim() == 1 else s[0]


def prepare(layer: nn.Module) -> None:
    """After loading (collective over TP, through the host): the e4m3 [K, N]
    shard becomes [TP, K, N], block j rank (rank + j) % TP's. A column linear
    keeps each rank's per-channel scale ([TP, N]); a row linear's blocks are
    rescaled onto the per-channel scale common to all ranks, as sp_o_proj
    does (both are powers of two: only elements pushed below e4m3's range
    change), so it stays [N]."""
    kind = getattr(layer, PREPARE_ATTR)
    if not (
        layer.weight.dtype == torch.float8_e4m3fn
        and getattr(layer, WEIGHT_FLIPPED_ATTR, False)
        and layer.weight.dim() == 2
        and layer.weight_scale.dim() == 1
    ):
        raise ValueError(
            "TPU_MINIMAX_M3_SP_LOCAL_SHARED needs e4m3 [K, N] shared-expert "
            f"weights with a per-channel scale; {type(layer).__name__} has "
            f"{layer.weight.dtype} {tuple(layer.weight.shape)}"
        )
    device = layer.weight.device
    rank = get_tp_group().rank_in_group
    scale = layer.weight_scale.data
    w = layer.weight.data
    if kind == "row":
        common = sp_o_proj._all_gather_cpu(scale.float()).amax(dim=0)
        shift = (scale.float().cpu() / common).to(device)
        w = (w.float() * shift).to(torch.float8_e4m3fn)
        scale = common.to(scale.dtype)
    else:
        scales = sp_o_proj._all_gather_cpu(scale.float()).to(scale.dtype)
        scale = torch.roll(scales, -rank, dims=0).contiguous()
    # gloo carries no 8-bit float: send the bytes as int32.
    blocks = sp_o_proj._all_gather_cpu(w.cpu().contiguous().view(torch.int32))
    blocks = torch.roll(blocks.view(torch.float8_e4m3fn), -rank, dims=0)
    replace_parameter(
        layer,
        "weight",
        nn.Parameter(blocks.contiguous().to(device), requires_grad=False),
    )
    replace_parameter(
        layer, "weight_scale", nn.Parameter(scale.to(device), requires_grad=False)
    )
    setattr(layer, PREPARED_ATTR, True)
    logger.info_once(
        "TPU_MINIMAX_M3_SP_LOCAL_SHARED: shared expert weights replicated over "
        "TP (e.g. %s -> %s)",
        tuple(w.shape),
        tuple(blocks.shape),
    )


_down_residual_op = pallas.jax_op(
    "pallas::minimax_m3_sp_local_shared_down_residual", shared_down.down_residual
)
_down_residual_op.register_fake(
    lambda act, w, ws, residual: residual.new_empty(residual.shape)
)


def supported(shared_experts: nn.Module, num_rows: int) -> bool:
    """Whether `shared_residual` tiles ``num_rows`` of this rank's rows
    against the prepared (replicated) gate_up blocks. Reads no tensor."""
    proj = shared_experts.gate_up_proj
    tp = get_tp_group().world_size
    return shared_gate_up.supported(
        num_rows, proj.input_size, proj.output_size_per_partition, tp
    )


def weight_views(shared_experts: nn.Module) -> tuple[torch.Tensor, ...]:
    """Views of the prepared gate_up's then down_proj's (weight, scale), read
    in `shared_residual`'s order: a caller that runs it later than it must
    read them (graph inputs follow first use) passes these as its
    ``weights``."""
    gate_up, down = shared_experts.gate_up_proj, shared_experts.down_proj
    return tuple(
        t.view(t.shape)
        for t in (gate_up.weight, gate_up.weight_scale, down.weight, down.weight_scale)
    )


def shared_residual(
    shared_experts: nn.Module,
    q: torch.Tensor,
    row_scale: torch.Tensor,
    residual: torch.Tensor,
    weights: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """``residual`` plus the shared expert's output for this rank's own
    e4m3 rows ``q`` [R, hidden] (f32 row scales [R, 1]), from the prepared
    (replicated) weights: every rank's gate_up block in one kernel
    (`shared_gate_up`), then one down projection over the full
    intermediate width with the add in its f32 epilogue. Reads gate_up's
    then down_proj's (weight, scale), the order every other path reads them
    in (graph inputs follow first use); ``weights``: `weight_views`."""
    if weights is None:
        gate_up, down = shared_experts.gate_up_proj, shared_experts.down_proj
        weights = (gate_up.weight, gate_up.weight_scale, down.weight, down.weight_scale)
    gate_up_w, gate_up_s, down_w, down_s = weights
    act = shared_experts.words_activation((q, row_scale), (gate_up_w, gate_up_s))
    return _down_residual_op(act, down_w, down_s, residual)
