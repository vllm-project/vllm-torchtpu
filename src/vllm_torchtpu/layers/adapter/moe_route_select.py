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
"""Decode MoE routing to physical replica slots in one kernel
(TPU_MOE_ROUTE_SELECT_MAX_TOKENS, kernels/moe_route_select.py).

Stands in for `moe_routing.route` + the padding mask + `moe_redundant.to_physical`
on the steps where those reduce to one sigmoid router with a choice bias and
the replica moves walk, with the same output.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import moe_route_select as _kernel
from vllm_torchtpu.layers.adapter import (
    moe_permute,
    moe_redundant,
    moe_route_trace,
    moe_routing,
    moe_tp_dense,
    token_padding,
)
from vllm_torchtpu.logger import init_logger

# Read at import, outside the compiled forward (as the other MoE selectors).
MAX_TOKENS: int = min(envs.TPU_MOE_ROUTE_SELECT_MAX_TOKENS, _kernel.MAX_TOKENS)
_ARMED: bool = (
    MAX_TOKENS > 0
    and moe_routing._ROUTER_TOPK == "rowmax"
    and moe_routing._SIMULATION_STRATEGY is None
    and not moe_route_trace.ENABLED
    and moe_redundant.MOVES
    and envs.TPU_MOE_NVFP4_SKIP_PADDED
    and envs.TPU_MOE_SKIP_PADDED_TOKENS
    # bf16 weights, as the device checks of the kernel against the chain ran.
    and not envs.TPU_MOE_TOPK_WEIGHTS_FLOAT32
)

logger = init_logger(__name__)
if _ARMED:
    # warning, not info: the worker's log level is set after this import, and
    # the line is the flag's proof in run logs (as moe_routing's).
    logger.warning(
        "TPU_MOE_ROUTE_SELECT_MAX_TOKENS=%d on: decode MoE routing to replica"
        " slots in one kernel (moe_route_select)",
        MAX_TOKENS,
    )


_ops: dict[tuple, Any] = {}


def _get_op(topk: int, scale: float, ep: int, local: int, slots: int):
    """The kernel as a torch op, its statics bound (one op per layer shape)."""
    key = (topk, scale, ep, local, slots)
    op = _ops.get(key)
    if op is None:

        def body(
            scores: jax.Array, bias: jax.Array, padding: jax.Array, moves: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return _kernel.route_select(
                scores,
                bias,
                padding,
                moves,
                topk=topk,
                scale=scale,
                ep=ep,
                local=local,
                slots=slots,
                weights_dtype=jnp.bfloat16,
            )

        op = pallas.jax_op(f"pallas::moe_route_select_{len(_ops)}", body)
        op.register_fake(
            lambda scores, bias, padding, moves: (
                torch.empty(
                    (scores.shape[0], topk), dtype=torch.bfloat16, device=scores.device
                ),
                torch.empty(
                    (scores.shape[0], topk), dtype=torch.int32, device=scores.device
                ),
            )
        )
        _ops[key] = op
    return op


def _op_key(layer: Any) -> tuple[int, float, int, int, int]:
    plan = layer._rx_plan
    return (
        layer.moe_config.experts_per_token,
        float(layer.routed_scaling_factor),
        plan.ep,
        plan.local_native,
        plan.slots_total,
    )


def prepare(layer: Any) -> None:
    """Build the layer's op at load (after `moe_redundant.install`), outside
    tracing: Dynamo cannot trace the registration inside the forward."""
    if (
        _ARMED
        and getattr(layer, "_rx_plan", None) is not None
        and layer.w13_weight.device.type == "tpu"
    ):
        _get_op(*_op_key(layer))


def _single_replica_group() -> bool:
    """No DP or PCP peers: the step's padding mask is this rank's own rows
    (`token_padding.zero_routing_weights_for_padding` gathers it otherwise)."""
    from vllm.distributed.parallel_state import get_dp_group

    from vllm_torchtpu.distributed.pcp import get_pcp_group

    for group in (get_dp_group(), get_pcp_group()):
        if group is not None and int(group.world_size) > 1:
            return False
    return True


def applies(layer: Any, x: torch.Tensor, router_logits: torch.Tensor | None) -> bool:
    """Whether this step's routing takes the fused kernel: a decode-sized
    call of a sigmoid router with a choice bias, renormalized top-k, the
    replica moves walk and no other routing override."""
    if not _ARMED or router_logits is None:
        return False
    num_tokens = router_logits.shape[0]
    topk = layer.moe_config.experts_per_token
    return (
        num_tokens <= MAX_TOKENS
        # Above this the chain maps every route to its native copy.
        and num_tokens * topk <= moe_redundant.MAX_ROUTES
        and router_logits.device.type == "tpu"
        and router_logits.dim() == 2
        and _kernel.supported(num_tokens, router_logits.shape[1], topk)
        and x.dtype == torch.bfloat16
        and layer.scoring_func == "sigmoid"
        and layer.renormalize
        and layer.e_score_correction_bias is not None
        and layer.custom_routing_function is None
        and getattr(layer, "hash_indices_table", None) is None
        and not (
            layer.use_grouped_topk
            and layer.num_expert_group > 1
            and layer.topk_group < layer.num_expert_group
        )
        and getattr(layer, "_rx_plan", None) is not None
        and (not moe_permute.ENABLED or getattr(layer, "_perm_router", False))
        and not moe_tp_dense.active(layer)
        and _single_replica_group()
    )


def route(layer: Any, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(weights [T, K], physical slot ids [T, K])``: what `moe_routing.route`,
    `token_padding.zero_routing_weights_for_padding` and
    `moe_redundant.to_physical` return for this step (`applies` holds)."""
    num_tokens = router_logits.shape[0]
    padding = token_padding.local_padding_mask(num_tokens)
    if padding is None:
        padding = torch.zeros(
            num_tokens, dtype=torch.int32, device=router_logits.device
        )
    return _ops[_op_key(layer)](
        router_logits.float().sigmoid(),
        layer.e_score_correction_bias.float(),
        padding.to(torch.int32),
        layer._rx_moves,
    )
