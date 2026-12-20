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

from vllm_torchtpu.kernels.router_topk import router_topk, router_topk_gather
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


def _fake_router_topk_gather(
    choice: torch.Tensor,
    scores: torch.Tensor,
    topk: int,
    renormalize: bool,
    scale: float,
):
    rows = choice.shape[0]
    return (
        torch.empty((rows, topk), dtype=scores.dtype, device=choice.device),
        torch.empty((rows, topk), dtype=torch.int32, device=choice.device),
    )


_gather_op = pallas.jax_op("pallas::moe_router_topk_gather", router_topk_gather)
_gather_op.register_fake(_fake_router_topk_gather)


def rowmax_select(scores: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort-free ``topk`` over the expert axis of ``[rows, experts]`` scores."""
    if scores.device.type != "tpu":
        return rowmax_topk(scores, topk)
    if scores.dim() != 2:
        raise ValueError(
            f"router top-k kernel expects [rows, experts], got {scores.shape}"
        )
    return _op(scores.float(), topk)


def rowmax_select_gather(
    choice: torch.Tensor,
    scores: torch.Tensor,
    topk: int,
    renormalize: bool = False,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``rowmax_select(choice, topk)``'s indices with ``scores`` gathered at
    them, as ``(weights, indices)``; ``renormalize`` divides each row's
    weights by their sum (clamped to 1e-20), and ``scale`` multiplies them."""
    if choice.device.type != "tpu":
        _, ids = rowmax_topk(choice, topk)
        weights = scores.gather(-1, ids.long())
        if renormalize:
            weights = weights / torch.clamp(
                weights.sum(dim=-1, keepdim=True), min=1e-20
            )
        if scale != 1.0:
            weights = weights * scale
        return weights, ids
    if choice.dim() != 2 or scores.shape != choice.shape:
        raise ValueError(
            f"router top-k kernel expects matching [rows, experts] choice and "
            f"scores, got {choice.shape} and {scores.shape}"
        )
    return _gather_op(choice.float(), scores.float(), topk, renormalize, scale)
