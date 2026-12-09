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
"""Torch bridge for the sort-free MoE router top-k.

On TPU the selection runs as the Pallas kernel in ``kernels/router_topk.py``,
elsewhere as the identical plain-torch algorithm in
``layers/core/rowmax_topk.py``.
"""

import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.router_topk import router_topk
from vllm_torchtpu.layers.core.rowmax_topk import rowmax_topk


def _fake_router_topk(scores: torch.Tensor, topk: int):
    rows = scores.shape[0]
    return (
        torch.empty((rows, topk), dtype=torch.float32, device=scores.device),
        torch.empty((rows, topk), dtype=torch.int32, device=scores.device),
    )


# Registered at import, not lazily: this op is called from inside the MoE
# forward, and Dynamo cannot trace a lock-guarded registration there.
_op = pallas.jax_op("pallas::moe_router_topk", router_topk)
_op.register_fake(_fake_router_topk)


def rowmax_select(scores: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort-free ``topk`` over the expert axis of ``[rows, experts]`` scores."""
    if scores.device.type != "tpu":
        return rowmax_topk(scores, topk)
    if scores.dim() != 2:
        raise ValueError(
            f"router top-k kernel expects [rows, experts], got {scores.shape}"
        )
    return _op(scores.float(), topk)


def _max_pass_group_mask(group_scores: torch.Tensor, k: int) -> torch.Tensor:
    """Boolean ``[rows, groups]`` mask of each row's ``k`` best groups.

    ``k`` argmax passes over the few groups: XLA's top-k of a short row is a
    sort, and building the mask from indices a scatter, both slow on TPU.
    """
    group_ids = torch.arange(group_scores.shape[-1], device=group_scores.device)
    keep = torch.zeros_like(group_scores, dtype=torch.bool)
    for _ in range(k):
        best = group_ids == group_scores.argmax(dim=-1, keepdim=True)
        keep = keep | best
        group_scores = group_scores.masked_fill(best, float("-inf"))
    return keep


def grouped_rowmax_select(
    scores: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    *,
    top2_group_score: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort-free group-limited top-k over ``[rows, experts]`` scores.

    The selection of vLLM's ``grouped_topk``: each group is scored by its best
    expert, or by the sum of its best two when ``top2_group_score`` (the
    ``e_score_correction_bias`` case), the ``topk_group`` best groups are kept,
    and ``rowmax_select`` picks the ``topk`` best experts among them.
    """
    rows, experts = scores.shape
    grouped = scores.view(rows, num_expert_group, experts // num_expert_group)
    best = grouped.max(dim=-1, keepdim=True)
    group_scores = best.values.squeeze(-1)
    if top2_group_score:
        lanes = torch.arange(grouped.shape[-1], device=scores.device)
        runner_up = grouped.masked_fill(lanes == best.indices, float("-inf"))
        group_scores = group_scores + runner_up.amax(dim=-1)
    keep = _max_pass_group_mask(group_scores, topk_group)
    keep = keep.repeat_interleave(experts // num_expert_group, dim=1)
    return rowmax_select(scores.masked_fill(~keep, float("-inf")), topk)
