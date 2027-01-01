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
"""Entry points of the ragged all-to-all MoE exchange for the shared MoE call
sites (`SharedFeatures.moe_exchange_module`, which the decode profile names
only with the config's ``tpu_moe_exchange`` section).

- The NVFP4, FP8 and unquantized MoE methods offer their layers at weight
  load (`offer_nvfp4`, `offer_fp8`, `offer_unquantized`), arm the admitted
  ones (`prebuild`) and run them with `forward`.
- The MoE runner binds its owner-combine facts when it is built
  (`bind_runner`), reads each layer's owner combine (`owner_combine_armed`)
  and runs an owner-combine layer's shared experts first
  (`apply_owner_combine`).
- The model runner keeps its padded-row mask where an armed layer leaves
  padded tokens unrouted (`padding_mask_needed`).
"""

import functools

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)

from vllm_torchtpu.layers.adapter.token_padding import get_padding_mask_for_tokens
from vllm_torchtpu.logger import init_logger

from .. import decode_switches
from .ragged_a2a_adapter import (
    DROP_PADDED_ATTR,
    EXCHANGE_ATTR,
    OWNER_SHARED_OUTPUT_ATTR,
    PLACED_ATTR,
    admit_ragged_a2a,
    prebuild_ragged_a2a_moe,
    ragged_a2a_fused_moe_gmm,
)

__all__ = [
    "apply_owner_combine",
    "bind_runner",
    "drop_padded_routes",
    "forward",
    "offer_fp8",
    "offer_nvfp4",
    "offer_unquantized",
    "offers_unquantized",
    "owner_combine_armed",
    "padding_mask_needed",
    "prebuild",
]

logger = init_logger(__name__)


def drop_padded_routes(
    topk_ids: torch.Tensor, topk_weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Leave this rank's padded tokens unrouted: expert id -1 and weight 0.

    ``topk_ids`` and ``topk_weights`` are the routing of this rank's own
    tokens (not gathered across ranks). Padded rows of a partly filled step
    carry identical hidden states, so with their selected experts kept they
    all land on the same few experts. Id -1 is what the ragged EP exchange,
    its capacity check and the expert kernels read as no route: nothing is
    sent, counted or computed for the row, and its routed output is 0.
    """
    is_padding = get_padding_mask_for_tokens(topk_ids.shape[0], is_local_tensor=True)
    if is_padding is None:
        return topk_ids, topk_weights
    rows = is_padding[:, None]
    topk_ids = torch.where(rows, torch.full_like(topk_ids, -1), topk_ids)
    topk_weights = torch.where(rows, torch.zeros_like(topk_weights), topk_weights)
    return topk_ids, topk_weights


def offer_nvfp4(layer, method) -> bool:
    """Whether the NVFP4 MoE `method` puts `layer` on the exchange: unless its
    model runs the experts itself (`allow_fused_ep` false). Refuses the
    adaptive fused EP kernel and a layer the exchange cannot serve
    (`admit_ragged_a2a`). Runs before the method installs its weights."""
    if not method.allow_fused_ep:
        logger.info_once(
            "Ragged A2A MoE: NVFP4 MoE layers whose model runs the experts "
            "itself keep the model's own exchange"
        )
        return False
    if method._use_adaptive_fused_moe:
        raise NotImplementedError(
            f"The ragged all-to-all exchange (additional_config."
            f"{decode_switches.EXCHANGE}) and MOE_FUSED_EP_KERNEL_IMPL=adaptive "
            "both own the EP exchange; set one"
        )
    admit_ragged_a2a(layer, method)
    return True


def offer_fp8(layer, method) -> bool:
    """Whether the FP8 MoE `method` puts `layer` on the exchange: always.
    Refuses a layer the exchange cannot serve (`admit_ragged_a2a`). Runs
    before the method installs its weights."""
    admit_ragged_a2a(layer, method)
    return True


def _wants_ragged_a2a(method) -> bool:
    """Whether the path a2a_unquantized puts the method's layer, under EP, on
    the ragged all-to-all exchange. Asked while vLLM builds and loads the
    model, when it sets the current config."""
    return method.moe.moe_parallel_config.use_ep and decode_switches.get(
        get_current_vllm_config_or_none()
    ).path("a2a_unquantized")


def _ragged_a2a_opt_out(method) -> str | None:
    """Why the method keeps its layer off the ragged all-to-all exchange
    (expert biases), or None."""
    if method.moe.has_bias:
        return "with expert biases"
    return None


def _offers_ragged_a2a(method) -> bool:
    """Whether the method offers its layer to the ragged all-to-all exchange:
    `_wants_ragged_a2a` and no `_ragged_a2a_opt_out`."""
    return _wants_ragged_a2a(method) and _ragged_a2a_opt_out(method) is None


def offers_unquantized(method) -> bool:
    """Whether the unquantized MoE ``method`` offers its layer to the exchange
    (``_offers_ragged_a2a``); the method's padded-token fallback warning
    leaves such a layer out, as it leaves its padded tokens unrouted itself
    (``forward``)."""
    return _offers_ragged_a2a(method)


def offer_unquantized(layer, method) -> bool:
    """Whether the unquantized MoE ``method`` puts ``layer`` on the exchange
    (``_offers_ragged_a2a``), admitted by ``admit_ragged_a2a``; a layer it
    wants but does not offer logs why once. Runs before the method installs
    its weights."""
    ragged_a2a = _offers_ragged_a2a(method)
    if ragged_a2a:
        admit_ragged_a2a(layer, method)
    elif _wants_ragged_a2a(method):
        logger.info_once(
            "Ragged A2A MoE: unquantized MoE layers %s keep vLLM's "
            "all-gather and reduce-scatter",
            _ragged_a2a_opt_out(method),
        )
    return ragged_a2a


def prebuild(layer, method, *, activation: str, scaled: bool = True) -> None:
    """Arm ``layer`` (offered and admitted) for the exchange and build its ops
    at weight load (``prebuild_ragged_a2a_moe``); ``scaled=False``: unscaled
    (bf16) experts. Logs once per method and expert dtype."""
    prebuild_ragged_a2a_moe(layer, activation=activation, scaled=scaled)
    logger.info_once(
        "Ragged A2A MoE takes %s layers: %s experts, %s",
        type(method).__name__,
        layer.w13_weight.dtype,
        "scaled" if scaled else "unscaled",
    )


def padding_mask_needed(*models) -> bool:
    """Whether a layer of ``models`` (None skipped) that `prebuild` armed
    leaves padded tokens unrouted (``DROP_PADDED_ATTR``,
    ``tpu_moe_exchange.skip_padded_tokens``), so the model runner must keep
    each step's mask of padded token rows. Asked once every model has
    loaded."""
    return any(
        getattr(module, DROP_PADDED_ATTR, False)
        for model in models
        if model is not None
        for module in model.modules()
    )


def forward(
    layer,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
) -> torch.Tensor:
    """The MoE output of an armed layer for this engine's tokens ``x`` and
    their routing (``ragged_a2a_fused_moe_gmm``), padded tokens unrouted
    where the layer's section said so (``DROP_PADDED_ATTR``,
    ``tpu_moe_exchange.skip_padded_tokens``). Unscaled (bf16) experts pass
    ``None`` for both scales."""
    if getattr(layer, DROP_PADDED_ATTR):
        topk_ids, topk_weights = drop_padded_routes(topk_ids, topk_weights)
    return ragged_a2a_fused_moe_gmm(
        hidden_states=x,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        experts_start=layer._experts_start,
        topk=layer.moe_config.experts_per_token,
        activation=activation,
        exchange=getattr(layer, EXCHANGE_ATTR),
        # Set by the MoE runner when the owner combine takes the shared
        # expert's partial into the routed op.
        shared_output=getattr(layer, OWNER_SHARED_OUTPUT_ATTR),
        owner_combine=getattr(layer, decode_switches.OWNER_COMBINE_ATTR),
        placed=getattr(layer, PLACED_ATTR),
    )


def bind_runner(runner) -> None:
    """Give ``runner``'s routed experts its owner-combine facts
    (``owner_combine_facts``), which the quant method reads at weight load,
    after model patches have set the config
    (``decode_switches.arm_owner_combine``)."""
    setattr(
        runner.routed_experts,
        decode_switches.OWNER_FACTS_ATTR,
        functools.partial(owner_combine_facts, runner),
    )


def owner_combine_facts(runner) -> decode_switches.OwnerCombineFacts:
    """What ``runner``'s layer's owner combine is decided from, as configured
    now (a model patch may set ``skip_final_all_reduce`` after the runner
    is built)."""
    config = runner.moe_config
    return decode_switches.OwnerCombineFacts(
        sequence_parallel=bool(config.is_sequence_parallel),
        pcp_size=config.pcp_size,
        skip_final_all_reduce=bool(config.skip_final_all_reduce),
        has_output_transform=runner.routed_output_transform is not None,
        scaling_factor=runner.routed_scaling_factor,
        zero_expert_router=isinstance(runner.router, ZeroExpertRouter),
    )


def owner_combine_armed(routed_experts) -> bool:
    """Whether the ragged all-to-all op returns this rank's tokens summed
    over TP, shared expert included (the owner combine). Decided once per
    layer, at weight load, by ``decode_switches.arm_owner_combine`` for
    the op and for the runner; False for a layer the exchange does not
    serve."""
    return getattr(routed_experts, decode_switches.OWNER_COMBINE_ATTR, False)


def apply_owner_combine(
    runner,
    hidden_states,
    router_logits,
    shared_experts_input,
    input_ids=None,
    shared_experts_overlapping=False,
    hidden_states_scale=None,
):
    """``runner._apply_quant_method`` for an owner-combine layer
    (``owner_combine_armed``): the monolithic branch of upstream
    ``MoERunner._apply_quant_method`` (vLLM v0.34), with the shared experts
    first so the routed op can add their partial before its TP sum. Only
    monolithic TPU methods arm the owner combine."""
    assert runner.routed_experts.quant_method.is_monolithic
    runner._maybe_apply_shared_experts(
        shared_experts_input, SharedExpertsOrder.NO_OVERLAP
    )
    if shared_experts_overlapping and runner._shared_experts is not None:
        runner._shared_experts.wait()
    shared = (
        runner._shared_experts.output if runner._shared_experts is not None else None
    )
    routed = runner.routed_experts
    setattr(routed, OWNER_SHARED_OUTPUT_ATTR, shared)
    try:
        fused_out = routed.forward_monolithic(
            x=hidden_states,
            router_logits=runner.router.prepare_monolithic_logits(router_logits),
            input_ids=input_ids,
            x_scale=hidden_states_scale,
        )
    finally:
        setattr(routed, OWNER_SHARED_OUTPUT_ATTR, None)
    return None, fused_out
