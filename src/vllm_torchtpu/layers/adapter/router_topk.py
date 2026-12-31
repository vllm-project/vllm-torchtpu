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

import functools

import torch
from torch.tpu import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.router_topk import router_topk, router_topk_with_weights
from vllm_torchtpu.layers.core.rowmax_topk import rowmax_topk

_ROUTER_TOPK = envs.TPU_MOE_ROUTER_TOPK


def _fake_router_topk(scores: torch.Tensor, topk: int):
    rows = scores.shape[0]
    return (
        torch.empty((rows, topk), dtype=torch.float32, device=scores.device),
        torch.empty((rows, topk), dtype=torch.int32, device=scores.device),
    )


def _fake_router_topk_with_weights(
    choice: torch.Tensor, weights: torch.Tensor, topk: int
):
    return _fake_router_topk(choice, topk)


def _build_kernel_fn(mode: str):
    """Build the JAX callable bound to ``pallas::moe_router_topk``."""
    return functools.partial(router_topk, mode=mode) if mode != "sort" else router_topk


# Registered at import, not lazily: this op is called from inside the MoE
# forward, and Dynamo cannot trace a lock-guarded registration there.
_KERNEL_FN = _build_kernel_fn(_ROUTER_TOPK)
_op = pallas.jax_op("pallas::moe_router_topk", _KERNEL_FN)
_op.register_fake(_fake_router_topk)
_op_with_weights = pallas.jax_op(
    "pallas::moe_router_topk_with_weights", router_topk_with_weights
)
_op_with_weights.register_fake(_fake_router_topk_with_weights)


def rowmax_select(scores: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort-free ``topk`` over the expert axis of ``[rows, experts]`` scores."""
    if scores.device.type != "tpu":
        return rowmax_topk(scores, topk)
    if scores.dim() != 2:
        raise ValueError(
            f"router top-k kernel expects [rows, experts], got {scores.shape}"
        )
    return _op(scores.float(), topk)


def rowmax_select_with_weights(
    choice: torch.Tensor, weights: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ids of the ``topk`` largest ``choice`` scores, with ``weights`` there."""
    if choice.device.type != "tpu":
        _, ids = rowmax_topk(choice, topk)
        return weights.gather(-1, ids.long()), ids
    if choice.dim() != 2 or choice.shape != weights.shape:
        raise ValueError(
            "router top-k kernel expects matching [rows, experts] inputs, "
            f"got {choice.shape} and {weights.shape}"
        )
    return _op_with_weights(choice.float(), weights.float(), topk)
