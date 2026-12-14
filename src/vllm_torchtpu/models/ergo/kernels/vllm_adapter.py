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
"""Torch binding of `routed_experts.routed_experts` as a Pallas custom op."""

import functools
from collections.abc import Callable

import torch
from torch.tpu import pallas

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.core.fused_moe_gmm import resolve_onehot_permute_threshold

from .routed_experts import routed_experts

# One op per static configuration, built outside torch.compile tracing.
_ops: dict[tuple[int, float, bool], Callable[..., torch.Tensor]] = {}


def prebuild_routed_experts_op(*, topk: int, eps: float, use_ep: bool) -> None:
    """Build and cache the op; call from the module's `__init__`."""
    key = (topk, eps, use_ep)
    if key in _ops:
        return
    fn = functools.partial(
        routed_experts,
        topk=topk,
        eps=eps,
        use_ep=use_ep,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
    )
    op = pallas.jax_op(f"pallas::ergo_routed_experts_{len(_ops)}", fn)
    op.register_fake(lambda hidden_states, *args: torch.empty_like(hidden_states))
    _ops[key] = op


def routed_experts_op(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    norm_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor,
    *,
    topk: int,
    eps: float,
    use_ep: bool,
) -> torch.Tensor:
    """See `routed_experts.routed_experts`."""
    return _ops[(topk, eps, use_ep)](
        hidden_states,
        w13,
        w13_scale,
        w2,
        w2_scale,
        norm_scale,
        topk_weights,
        topk_ids,
        experts_start,
    )
