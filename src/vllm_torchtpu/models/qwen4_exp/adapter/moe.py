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
"""PyTorch-to-JAX bridge of the Qwen4Exp MoE block to tokamax's routing MoE."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import jax.numpy as jnp
import torch
from tokamax._src.ops.experimental.routing_moe.layer import config, modular, plan
from torch.tpu import pallas

from vllm_torchtpu.models.qwen4_exp.adapter.cache_key import hashed_op_name

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.sharding import Mesh


@functools.cache
def build_moe(
    *,
    mesh: Mesh,
    activation: str,
    sequence_parallel: bool,
    moe_plan: plan.RoutingMoEPlan | None,
) -> tuple[Callable[..., torch.Tensor], bool]:
    """Builds the routed experts of a model as a function of torch tensors.

    Every EP rank runs the same program over the EP mesh. A rank gives tokens
    and its own experts' weights. Without sequence parallel every rank gives
    all tokens. With it a rank gives its share of the tokens.

    The op returns the complete output of all experts for those tokens if
    sequence parallel or the plan's remote scatter needs it to. Otherwise it
    returns this rank's part of that output, which leaves the sum over the
    ranks to the caller, who can then sum other partial results with it.

    Remote scatter gives every token to one rank, so it needs the number of
    tokens to divide by the number of ranks. The program is compiled once per
    number of tokens, and the other numbers of tokens use local scatter.

    Call it when the model is constructed, because the compiled forward cannot
    create an op. Calls with the same arguments return the same function, so
    the layers of a model share one op.

    Args:
      mesh: One-axis mesh over the EP ranks.
      activation: Activation of the experts, by routing MoE's name for it.
      sequence_parallel: Whether a rank gives its share of the tokens instead
        of all tokens.
      moe_plan: Routing MoE's plan. None fields, or None, use its defaults.

    Returns:
      A function, and whether its output is complete. The function has
      keyword-only arguments, where tokens are the tokens that the rank gives:
        hidden_states: [tokens, hidden].
        topk_weights: [tokens, topk].
        topk_ids: [tokens, topk], global expert ids.
        w1: [local_experts, hidden, 2 * intermediate].
        w2: [local_experts, intermediate, hidden].
        w1_scale: [local_experts, 1, 1, 2 * intermediate].
        w2_scale: [local_experts, 1, 1, hidden].
        experts_start: int32 scalar, the first expert id of this rank.
      It returns [tokens, hidden].
    """
    (ep_axis,) = mesh.axis_names
    resolved_plan = plan.ResolvedMoEPlan.create(moe_plan, x_dtype=jnp.bfloat16)
    reduce_output = sequence_parallel or resolved_plan.remote_scatter
    # The sharding of the op, which is the same for every number of tokens.
    # Its partition specs are routing MoE's own for this sharding.
    cfg = config.RoutingMoEConfig.create(
        tp_axis=None,
        ep_axis=ep_axis,
        use_sp=sequence_parallel,
        reduce_output=reduce_output,
        activation=activation,
        plan=resolved_plan,
        mesh=mesh,
        w1_scale_shape=None,
        w2_scale_shape=None,
    )

    def routing_moe(
        hidden_states: jnp.ndarray,
        topk_weights: jnp.ndarray,
        topk_indices: jnp.ndarray,
        w1: jnp.ndarray,
        w2: jnp.ndarray,
        w1_scale: jnp.ndarray,
        w2_scale: jnp.ndarray,
        experts_start: jnp.ndarray,
    ) -> jnp.ndarray:
        # The arrays have the shapes of all ranks together.
        token_plan = moe_plan
        if resolved_plan.remote_scatter and hidden_states.shape[0] % mesh.size:
            assert moe_plan is not None
            token_plan = dataclasses.replace(
                moe_plan, remote_scatter=False, scatter_format=None
            )
        # Logged when JAX traces the op, which is once per number of tokens.
        # The name is under vLLM's logger, which this package must not import.
        logging.getLogger(f"vllm.{__name__}").info(
            "routing_moe traced for %s: use_sp=%s, reduce_output=%s, %s",
            hidden_states.shape,
            cfg.use_sp,
            cfg.reduce_output,
            token_plan,
        )
        local_experts = w1.shape[0] // mesh.size
        return modular.routing_moe(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_indices=topk_indices,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=None,
            w2_bias=None,
            mesh=mesh,
            activation=cfg.activation,
            tp_axis=cfg.tp_axis,
            ep_axis=cfg.ep_axis,
            use_sp=cfg.use_sp,
            reduce_output=cfg.reduce_output,
            moe_plan=token_plan,
            ep_shard_idx=experts_start // local_experts,
        )

    # The hash covers this file and routing MoE's sources. The suffix keeps the
    # ops of different arguments apart.
    plan_hash = hashlib.sha256(repr(moe_plan).encode()).hexdigest()[:8]
    tokens = "sp" if sequence_parallel else "replicated"
    name = hashed_op_name("pallas::qwen4_exp_moe", Path(modular.__file__).parents[1])
    name = f"{name}_{activation}_{tokens}_{plan_hash}"
    op = pallas.jax_op(
        name,
        routing_moe,
        mesh=mesh,
        input_partition_specs=(
            cfg.act_pspec,  # hidden_states
            cfg.act_pspec,  # topk_weights
            cfg.act_pspec,  # topk_indices
            cfg.w1_pspec,
            cfg.w2_pspec,
            cfg.w1_scale_pspec,
            cfg.w2_scale_pspec,
            cfg.ep_shard_idx_pspec,
        ),
        output_partition_specs=(cfg.out_pspec,),
    )

    def fake(hidden_states: torch.Tensor, *_inputs: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(hidden_states)

    op.register_fake(fake)

    def moe(
        *,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        experts_start: torch.Tensor,
    ) -> torch.Tensor:
        return op(
            hidden_states,
            topk_weights,
            topk_ids.to(torch.int32),
            w1,
            w2,
            w1_scale,
            w2_scale,
            experts_start.reshape(1),
        )

    return moe, reduce_output
