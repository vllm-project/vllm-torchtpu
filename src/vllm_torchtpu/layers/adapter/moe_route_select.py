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
the replica moves walk, with the same output. On steps that may take the
folded decode MoE a second variant makes that kernel's routing plan
(TPU_MOE_ROUTE_SELECT_FOLD), and on steps of at most
TPU_MOE_ROUTE_SELECT_ROUTER_MAX_TOKENS rows the router matmul, on the
router's gate weight (`attach_gate`).
"""

from __future__ import annotations

from typing import Any

import jax
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import moe_route_select as _kernel
from vllm_torchtpu.layers.adapter import (
    moe_half_experts,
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
ROUTER_MAX_TOKENS: int = min(envs.TPU_MOE_ROUTE_SELECT_ROUTER_MAX_TOKENS, MAX_TOKENS)
FOLD: bool = bool(envs.TPU_MOE_ROUTE_SELECT_FOLD)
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
        " slots in one kernel (moe_route_select); fold plan %s, router matmul"
        " up to %d rows",
        MAX_TOKENS,
        "on" if FOLD else "off",
        ROUTER_MAX_TOKENS,
    )


_ops: dict[tuple, Any] = {}


def _get_op(
    topk: int,
    scale: float,
    ep: int,
    local: int,
    slots: int,
    halves: int,
    router: bool,
    groups: int,
):
    """The kernel as a torch op, its statics bound (one op per layer shape and
    stage set): the [T, K] weights and slots, or with ``groups`` their fold
    plan. Inputs: rows and gate (``router``) or logits, then bias, padding,
    moves, the routed expert weights and scales (``w13, w2, w13_scale,
    w2_scale``, ignored in the body), and ``experts_start``. Every variant
    takes the weights, scales, and ``experts_start`` -- also without the fold
    plan (``groups`` 0) -- so traces that run `moe_route_select` first read
    the layer's operands in the exact order of the non-kernel routing chain
    and `fused_moe_gmm`, which `shape_variants` hand-over requires."""
    key = (topk, scale, ep, local, slots, halves, router, groups)
    op = _ops.get(key)
    if op is not None:
        return op
    kw = dict(
        topk=topk,
        scale=scale,
        ep=ep,
        local=local,
        slots=slots,
        groups=groups,
        halves=halves,
    )
    routes = 2 * topk if halves else topk

    def fold(start: jax.Array) -> dict:
        return dict(experts_start=start) if groups else {}

    if router:

        def body(
            rows: jax.Array,
            gate: jax.Array,
            bias: jax.Array,
            padding: jax.Array,
            moves: jax.Array,
            w13: jax.Array,
            w2: jax.Array,
            w13_scale: jax.Array,
            w2_scale: jax.Array,
            start: jax.Array,
        ) -> tuple[jax.Array, ...]:
            del w13, w2, w13_scale, w2_scale
            return _kernel.route_select(
                rows, bias, padding, moves, gate=gate, **fold(start), **kw
            )

    else:

        def body(
            logits: jax.Array,
            bias: jax.Array,
            padding: jax.Array,
            moves: jax.Array,
            w13: jax.Array,
            w2: jax.Array,
            w13_scale: jax.Array,
            w2_scale: jax.Array,
            start: jax.Array,
        ) -> tuple[jax.Array, ...]:
            del w13, w2, w13_scale, w2_scale
            return _kernel.route_select(
                logits, bias, padding, moves, **fold(start), **kw
            )

    op = pallas.jax_op(f"pallas::moe_route_select_{len(_ops)}", body)

    def fake(first, *args):
        t, dev = first.shape[0], first.device
        if not groups:
            return (
                torch.empty((t, routes), dtype=torch.bfloat16, device=dev),
                torch.empty((t, routes), dtype=torch.int32, device=dev),
            )
        tp = -(-t // 128) * 128
        return (
            torch.empty((groups,), dtype=torch.int32, device=dev),
            torch.empty((routes, tp), dtype=torch.int32, device=dev),
            torch.empty((t, routes), dtype=torch.bfloat16, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
        )

    op.register_fake(fake)
    _ops[key] = op
    return op


def _op_statics(layer: Any) -> tuple[int, float, int, int, int, int]:
    plan = layer._rx_plan
    return (
        layer.moe_config.experts_per_token,
        float(layer.routed_scaling_factor),
        plan.ep,
        plan.local_native,
        plan.slots_total,
        moe_half_experts.copies(layer),
    )


def _fold_groups(layer: Any) -> int:
    """This rank's slots when the fold plan can be made for the layer, else 0."""
    if not FOLD or layer._buffers.get("_experts_start") is None:
        return 0
    from vllm_torchtpu.layers.adapter.dense_fp4_dual import dual_operands

    # The dual layout's op takes no plan (fused_moe_gmm). The runner arms it
    # after load, so `route` asks again at run time.
    if dual_operands(layer) is not None:
        return 0
    return int(layer.w13_weight.shape[0])


def prepare(layer: Any) -> None:
    """Build the layer's ops at load (after `moe_redundant.install`), outside
    tracing: Dynamo cannot trace the registration inside the forward."""
    if not (
        _ARMED
        and layer.__dict__.get("_rx_plan") is not None
        and layer.w13_weight.device.type == "tpu"
    ):
        return
    groups = _fold_groups(layer)
    for router in (False, True) if ROUTER_MAX_TOKENS else (False,):
        _get_op(*_op_statics(layer), router, 0)
        if groups:
            _get_op(*_op_statics(layer), router, groups)


def makes_plan(layer: Any) -> bool:
    """Whether the layer's routing kernel can hand the fused MoE op a fold
    plan (its op then needs the plan variant, prebuilt at load)."""
    if not (_ARMED and layer.__dict__.get("_rx_plan") is not None):
        return False
    groups = _fold_groups(layer)
    return bool(groups) and (_op_statics(layer) + (False, groups)) in _ops


def attach_gate(layer: Any, weight: torch.Tensor) -> None:
    """Hand the routed layer its router's gate weight ``[E, H]`` (bf16), so the
    kernel can compute the router matmul itself. Kept out of the module tree
    (``__dict__``): the weight stays the router's parameter.

    Only for a model whose router reads exactly the rows its experts receive:
    the kernel then routes from the experts' ``x`` (`_router_applies` checks
    shapes only), and the model's own router logits go unused, left to XLA's
    dead-code elimination."""
    if ROUTER_MAX_TOKENS and weight.dtype == torch.bfloat16:
        layer.__dict__["_route_gate"] = weight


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
        and layer._buffers.get("hash_indices_table") is None
        and layer.__dict__.get("hash_indices_table") is None
        and not (
            layer.use_grouped_topk
            and layer.num_expert_group > 1
            and layer.topk_group < layer.num_expert_group
        )
        and layer.__dict__.get("_rx_plan") is not None
        and layer._buffers.get("_experts_start") is not None
        and (_op_statics(layer) + (False, 0)) in _ops
        and (not moe_permute.ENABLED or bool(layer.__dict__.get("_perm_router", False)))
        and not moe_tp_dense.active(layer)
        and _single_replica_group()
    )


def _router_applies(layer: Any, x: torch.Tensor, router_logits: torch.Tensor) -> bool:
    """The kernel computes the router matmul from ``x``: the gate is attached
    and ``x`` is the router's input rows."""
    gate = layer.__dict__.get("_route_gate")
    return (
        gate is not None
        and router_logits.shape[0] <= ROUTER_MAX_TOKENS
        and x.dim() == 2
        and x.shape[0] == router_logits.shape[0]
        and tuple(gate.shape) == (router_logits.shape[1], x.shape[1])
        and x.shape[1] % 128 == 0
    )


def route(
    layer: Any, x: torch.Tensor, router_logits: torch.Tensor, want_plan: bool = True
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None]:
    """``(weights [T, K], physical slot ids [T, K], fold plan or None)``: what
    `moe_routing.route`, `token_padding.zero_routing_weights_for_padding` and
    `moe_redundant.to_physical` return for this step (`applies` holds), and,
    when the step may take the route-plan fold and ``want_plan``, the plan
    `moe_route_plan.fold_plan` would make of them (fused_moe_func's
    ``fold_plan``)."""
    from vllm_torchtpu.layers.core.fused_moe_gmm import route_plan_fold_tokens

    num_tokens = router_logits.shape[0]
    statics = _op_statics(layer)
    groups = _fold_groups(layer) if want_plan else 0
    routes = moe_half_experts.routes(layer, statics[0])
    if groups and not route_plan_fold_tokens(num_tokens, routes, groups):
        groups = 0
    router = _router_applies(layer, x, router_logits)
    # Read operands in the first-use order of the non-kernel routing chain +
    # fused_moe_gmm (gate -> e_score_correction_bias -> local_padding_mask ->
    # _rx_moves -> w13/w2/w13_scale/w2_scale -> _experts_start) so
    # shape_variants can hand executables across <= MAX_TOKENS and > MAX_TOKENS
    # traces.
    head = (x, layer.__dict__["_route_gate"]) if router else (router_logits.float(),)
    bias = layer.e_score_correction_bias.float()
    padding = token_padding.local_padding_mask(num_tokens)
    if padding is None:
        padding = torch.zeros(
            num_tokens, dtype=torch.int32, device=router_logits.device
        )
    else:
        padding = padding.to(torch.int32)
    args = (
        *head,
        bias,
        padding,
        layer._rx_moves,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale,
        layer.w2_weight_scale,
        layer._experts_start,
    )
    plan = tuple(_ops[statics + (router, groups)](*args)) if groups else None
    # A step that folds reads only the plan: its weights and slots are then
    # dead and this call is dropped from the graph; one that takes another
    # path drops the plan's call instead. A reader of the [T, K] arrays on a
    # folding step (a route trace, load stats) keeps both calls.
    weights, ids = _ops[statics + (router, 0)](*args)
    return weights, ids, plan
