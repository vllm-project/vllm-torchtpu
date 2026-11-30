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
"""Collective matmuls of a sequence-parallel MiniMax-M3 step
(TPU_MINIMAX_M3_SP_CMM).

"ag": the attention input's e4m3 all-gather and the qkv matmul run as one
Pallas call (kernels/collectives/ag_matmul_e4m3.py) that multiplies each row
block as it lands. The layer hands attention its un-gathered e4m3 rows
(`ShardRows`) and qkv_proj gathers them inside the call. Same e4m3 operands
and f32 products as the unfused path (TPU_MINIMAX_M3_SP_E4M3_QKV).
"""

from typing import NamedTuple

import torch
from torch import nn
from vllm.distributed import get_tp_group

from vllm_torchtpu import envs
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.models.minimax_m3 import sp_o_proj


class ShardRows(NamedTuple):
    """This rank's e4m3 rows [T / TP, K] and their f32 scales [T / TP, 1],
    not yet all-gathered."""

    q: torch.Tensor
    scale: torch.Tensor


def ag_applies(attn: nn.Module) -> bool:
    """Whether the attention input's gather fuses into attn.qkv_proj: "ag"
    in TPU_MINIMAX_M3_SP_CMM, the e4m3 qkv path on, an e4m3 weight, and the
    fused op armed for the TP group."""
    sites = {t.strip() for t in envs.TPU_MINIMAX_M3_SP_CMM.split(",")}
    return (
        "ag" in sites
        and envs.TPU_MINIMAX_M3_SP_E4M3_QKV
        and envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER
        and attn.qkv_proj.weight.dtype == torch.float8_e4m3fn
        and pallas_all_reduce.ag_matmul_armed(get_tp_group().ranks)
    )


def ag_qkv(qkv_proj: nn.Module, rows: ShardRows) -> torch.Tensor:
    """qkv_proj of the all-gathered rows, the gather fused into the matmul."""
    out = pallas_all_reduce.ag_matmul(
        get_tp_group().ranks,
        rows.q,
        rows.scale,
        sp_o_proj.local_weight(qkv_proj),
        qkv_proj.weight_scale,
    )
    if out is None:
        raise RuntimeError("TPU_MINIMAX_M3_SP_CMM=ag: the fused op is not armed")
    return out
