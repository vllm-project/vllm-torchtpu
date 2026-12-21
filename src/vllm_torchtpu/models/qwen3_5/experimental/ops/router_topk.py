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
"""Torch bridge for the softmax router top-k of the Qwen3.8 decode profile
(`SharedFeatures.moe_router_topk_module`): the shared
`moe_routing.select_experts` takes the experts `softmax_select` returns.

On TPU the selection runs as the Pallas kernel `router_softmax_topk` in
`kernels/router_topk.py`, elsewhere as its plain-torch twin
`softmax_rowmax_topk`.
"""

import torch
from torch.tpu import pallas

import vllm_torchtpu.envs as envs  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
from vllm_torchtpu.layers.core.rowmax_topk import rowmax_topk

from ..kernels.router_topk import router_softmax_topk

# Resolved once, at import, so the compiled forward never reads the
# environment.
_ROUTER_TOPK = envs.TPU_MOE_ROUTER_TOPK  # noqa: E501  # experimental-env-read: main's MoE setting (move as is)
_ROUTER_SOFTMAX_TOPK = envs.TPU_MOE_ROUTER_SOFTMAX_TOPK  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)


def _fake_router_topk(scores: torch.Tensor, topk: int):
    rows = scores.shape[0]
    return (
        torch.empty((rows, topk), dtype=torch.float32, device=scores.device),
        torch.empty((rows, topk), dtype=torch.int32, device=scores.device),
    )


# Registered at import, not lazily: this op is called from inside the MoE
# forward, and Dynamo cannot trace a lock-guarded registration there.
_softmax_op = pallas.jax_op(
    "pallas::qwen3_5_moe_router_softmax_topk", router_softmax_topk
)
_softmax_op.register_fake(_fake_router_topk)


def softmax_rowmax_topk(
    logits: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``rowmax_topk`` of the f32 softmax of ``logits``, the weights divided by
    their sum: softmax scoring with renormalization. The kernel in
    ``kernels/router_topk.py`` computes it from the logits directly."""
    weights, ids = rowmax_topk(logits.float().softmax(dim=-1), k)
    return weights / weights.sum(dim=-1, keepdim=True), ids


def softmax_rowmax_select(
    logits: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``rowmax_select`` of ``logits.softmax(-1)``, renormalized: f32 weights
    summing to 1 per row and int32 ids, from ``[rows, experts]`` logits."""
    if logits.device.type != "tpu":
        return softmax_rowmax_topk(logits, topk)
    if logits.dim() != 2:
        raise ValueError(
            f"router top-k kernel expects [rows, experts], got {logits.shape}"
        )
    return _softmax_op(logits, topk)


def softmax_select(
    router_logits: torch.Tensor,
    topk: int,
    *,
    renormalize: bool,
    scoring_fn: str,
    e_score_correction_bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``softmax_rowmax_select`` of ``router_logits`` where the router top-k is
    ``rowmax``, TPU_MOE_ROUTER_SOFTMAX_TOPK is set, and the layer scores by
    softmax with renormalization and no correction bias; else None, and
    ``select_experts`` scores the logits itself."""
    if (
        _ROUTER_TOPK == "rowmax"
        and _ROUTER_SOFTMAX_TOPK
        and scoring_fn == "softmax"
        and renormalize
        and e_score_correction_bias is None
    ):
        # Selects on the logits: the top-k of a softmax are the top-k logits,
        # and renormalized their weights are those logits' own softmax.
        return softmax_rowmax_select(router_logits, topk)
    return None
