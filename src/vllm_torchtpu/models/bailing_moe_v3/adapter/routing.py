# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Sort-free grouped top-k routing for Bailing's sigmoid-grouped MoE.

`install` wraps `moe_routing.select_experts` for a process serving a Bailing
architecture (`patch.maybe_patch_bailing_moe_v3`); every other model keeps the
shared routing, which sends grouped top-k to vLLM's `grouped_topk`.
"""

import torch

from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.router_topk import rowmax_select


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


def _uses_grouped_rowmax(layer, input_ids: torch.Tensor | None) -> bool:
    """Whether the shared `select_experts` would reach its grouped top-k branch
    (no routing simulation, no hash routing) under ``TPU_MOE_ROUTER_TOPK=rowmax``."""
    if moe_routing._ROUTER_TOPK != "rowmax":
        return False
    if moe_routing._SIMULATION_STRATEGY is not None:
        return False
    if getattr(layer, "hash_indices_table", None) is not None and input_ids is not None:
        return False
    return (
        layer is not None
        and layer.use_grouped_topk
        and layer.num_expert_group > 1
        and layer.topk_group < layer.num_expert_group
    )


def install() -> None:
    """Route grouped top-k through `grouped_rowmax_select` under
    ``TPU_MOE_ROUTER_TOPK=rowmax``; ``sort`` keeps vLLM's ``grouped_topk``.

    Idempotent. `moe_routing.route` looks `select_experts` up at call time, so
    every TPU MoE method in this process takes the wrapper.
    """
    original = moe_routing.select_experts
    if getattr(original, "_tpu_bailing_rowmax", False):
        return

    def select_experts(
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        topk: int,
        renormalize: bool,
        scoring_fn: str,
        layer=None,
        input_ids: torch.Tensor | None = None,
        topk_weights_float32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not _uses_grouped_rowmax(layer, input_ids):
            return original(
                hidden_states,
                router_logits,
                topk=topk,
                renormalize=renormalize,
                scoring_fn=scoring_fn,
                layer=layer,
                input_ids=input_ids,
                topk_weights_float32=topk_weights_float32,
            )
        # vLLM's grouped_topk selection, without its sorts and scatter.
        assert layer is not None
        scores = moe_routing._apply_scoring_fn(scoring_fn, router_logits.float())
        e_score_correction_bias = layer.e_score_correction_bias
        scores_for_choice = scores
        if e_score_correction_bias is not None:
            scores_for_choice = scores + e_score_correction_bias.float().view(1, -1)
        _, topk_ids = grouped_rowmax_select(
            scores_for_choice,
            layer.num_expert_group,
            layer.topk_group,
            topk,
            top2_group_score=e_score_correction_bias is not None,
        )
        topk_weights = scores.gather(-1, topk_ids.long())
        # The shared ungrouped tail: renormalize, scale, cast.
        if renormalize:
            topk_weights = topk_weights / torch.clamp(
                topk_weights.sum(dim=-1, keepdim=True), min=1e-20
            )
        if layer.routed_scaling_factor != 1.0:
            topk_weights = topk_weights * layer.routed_scaling_factor
        weights_dtype = moe_routing._get_topk_weights_dtype(
            hidden_states.dtype, topk_weights_float32
        )
        return topk_weights.to(weights_dtype), topk_ids.to(torch.int32)

    select_experts._tpu_bailing_rowmax = True  # pyrefly: ignore[missing-attribute]
    moe_routing.select_experts = select_experts
