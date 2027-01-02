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
"""DCP2 parallelism helpers for GLM-Loop Decode.

Encapsulates DCP2 query all-gather (routing through ``cp_mla_attention``'s
Pallas ICI ``pallas_dcp_q_gather_w2``), non-persistent 0-d bool ``_dcp_is_rank0``
device buffers (guaranteeing byte-identical TP0/TP1 MLIR for peer-replayed
precompile), and out-dtype / all-to-all LSE combine.
"""

from __future__ import annotations

import torch

import vllm_torchtpu.envs as envs  # experimental-env-read: DCP Q gather toggle
from vllm_torchtpu.distributed.dcp import get_dcp_group
from vllm_torchtpu.layers.adapter import cp_mla_attention


def make_dcp_is_rank0_buffer(device: torch.device) -> torch.Tensor:
    """Create a 0-d bool device tensor indicating whether this rank is DCP rank 0.

    Registering this tensor as a non-persistent buffer on Cycle-1 layers keeps
    TP0 and TP1 FX/MLIR graphs byte-identical so peer-replayed parallel
    precompile hits 100% of peer artifacts.
    """
    dcp_group = get_dcp_group()
    is_rank0 = int(dcp_group.rank_in_group) == 0 if dcp_group is not None else True
    return torch.tensor(is_rank0, dtype=torch.bool, device=device)


def gather_dcp_queries(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_lora_rank: int,
    *,
    use_qrep: bool = False,
    spans_pcp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather ``(ql_nope, q_pe)`` across DCP ranks via Pallas ICI Q-gather."""
    if use_qrep:
        return ql_nope, q_pe
    if (
        envs.TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER  # experimental-env-read: DCP Q gather
        and ql_nope.dtype == q_pe.dtype
    ):
        return cp_mla_attention.all_gather_q_nope_pe_heads(
            ql_nope,
            q_pe,
            kv_lora_rank,
            spans_pcp=spans_pcp,
        )
    return (
        cp_mla_attention.all_gather_heads(ql_nope, spans_pcp=spans_pcp),
        cp_mla_attention.all_gather_heads(q_pe, spans_pcp=spans_pcp),
    )


def merge_dcp_decode_outputs(
    partial: torch.Tensor,
    lse: torch.Tensor,
    *,
    is_backbone: bool,
    spans_pcp: bool = False,
) -> torch.Tensor:
    """Combine DCP attention partials and scatter heads back to this TP rank."""
    return cp_mla_attention.merge_lse_partials_scatter_heads(
        partial,
        lse,
        is_backbone=is_backbone,
        spans_pcp=spans_pcp,
    )
