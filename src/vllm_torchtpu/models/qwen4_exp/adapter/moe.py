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


def _resolve_mesh_axes(mesh: Mesh) -> tuple[str, str | None, str | None]:
    """Extracts the single MoE mesh axis as (axis_name, ep_axis, tp_axis)."""
    (axis_name,) = mesh.axis_names
    if axis_name == "ep":
        return axis_name, axis_name, None
    if axis_name == "tp":
        return axis_name, None, axis_name
    raise ValueError(f"Unsupported MoE mesh axis {axis_name!r}; expected 'ep' or 'tp'.")


def _register_moe_jax_op(
    *,
    name: str,
    mesh: Mesh,
    cfg: config.RoutingMoEConfig,
    run_fn: Callable[..., jnp.ndarray],
) -> Callable[..., torch.Tensor]:
    """Registers the EP or TP pallas.jax_op for routing_moe."""
    base_pspecs = (
        cfg.act_pspec,
        cfg.act_pspec,
        cfg.act_pspec,
        cfg.w1_pspec,
        cfg.w2_pspec,
        cfg.w1_scale_pspec,
        cfg.w2_scale_pspec,
    )
    if cfg.ep_axis is not None:

        def routing_moe_ep(
            hidden_states: jnp.ndarray,
            topk_weights: jnp.ndarray,
            topk_indices: jnp.ndarray,
            w1: jnp.ndarray,
            w2: jnp.ndarray,
            w1_scale: jnp.ndarray,
            w2_scale: jnp.ndarray,
            experts_start: jnp.ndarray,
        ) -> jnp.ndarray:
            return run_fn(
                hidden_states,
                topk_weights,
                topk_indices,
                w1,
                w2,
                w1_scale,
                w2_scale,
                experts_start,
            )

        op = pallas.jax_op(
            name,
            routing_moe_ep,
            mesh=mesh,
            input_partition_specs=(*base_pspecs, cfg.ep_shard_idx_pspec),
            output_partition_specs=(cfg.out_pspec,),
        )
    else:

        def routing_moe_tp(
            hidden_states: jnp.ndarray,
            topk_weights: jnp.ndarray,
            topk_indices: jnp.ndarray,
            w1: jnp.ndarray,
            w2: jnp.ndarray,
            w1_scale: jnp.ndarray,
            w2_scale: jnp.ndarray,
        ) -> jnp.ndarray:
            return run_fn(
                hidden_states,
                topk_weights,
                topk_indices,
                w1,
                w2,
                w1_scale,
                w2_scale,
                None,
            )

        op = pallas.jax_op(
            name,
            routing_moe_tp,
            mesh=mesh,
            input_partition_specs=base_pspecs,
            output_partition_specs=(cfg.out_pspec,),
        )

    def fake(hidden_states: torch.Tensor, *_inputs: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(hidden_states)

    op.register_fake(fake)
    return op


@functools.cache
def build_moe(
    *,
    mesh: Mesh,
    activation: str,
    sequence_parallel: bool,
    moe_plan: plan.RoutingMoEPlan | None,
) -> tuple[Callable[..., torch.Tensor], bool]:
    """Builds the routed experts of a model as a function of torch tensors.

    Supports one-axis EP (`mesh.axis_names == ("ep",)`) and one-axis MoE-TP
    (`mesh.axis_names == ("tp",)`). Without sequence parallel every rank gives
    all tokens. With it a rank gives its share of the tokens.

    The op returns the complete output of all experts for those tokens if
    sequence parallel or the plan's remote scatter needs it to. Otherwise it
    returns this rank's part of that output, which leaves the sum over the
    ranks to the caller, who can then sum other partial results with it.

    Call it when the model is constructed, because the compiled forward cannot
    create an op. Calls with the same arguments return the same function, so
    the layers of a model share one op.

    Args:
      mesh: One-axis mesh over the EP or TP ranks.
      activation: Activation of the experts, by routing MoE's name for it.
      sequence_parallel: Whether a rank gives its share of the tokens instead
        of all tokens.
      moe_plan: Routing MoE's plan. None fields, or None, use its defaults.

    Returns:
      A function, and whether its output is complete.
    """
    axis_name, ep_axis, tp_axis = _resolve_mesh_axes(mesh)

    resolved_plan = plan.ResolvedMoEPlan.create(moe_plan, x_dtype=jnp.bfloat16)
    reduce_output = sequence_parallel or resolved_plan.remote_scatter
    # Under MoE-TP, VllmFp8MoEMethodTPU requantizes each TP rank's local w2
    # slice independently, producing per-shard 4D scales [E, 1, 1, H] whose
    # values differ across TP ranks. Passing global block dim == mesh.size
    # makes RoutingMoEConfig shard w2_scale along axis 1 over tp_axis instead
    # of declaring it replicated across ranks.
    w2_scale_shape = (1, mesh.size, 1, 1) if tp_axis is not None else None
    cfg = config.RoutingMoEConfig.create(
        tp_axis=tp_axis,
        ep_axis=ep_axis,
        use_sp=sequence_parallel,
        reduce_output=reduce_output,
        activation=activation,
        plan=resolved_plan,
        mesh=mesh,
        w1_scale_shape=None,
        w2_scale_shape=w2_scale_shape,
    )

    def _run_routing_moe(
        hidden_states: jnp.ndarray,
        topk_weights: jnp.ndarray,
        topk_indices: jnp.ndarray,
        w1: jnp.ndarray,
        w2: jnp.ndarray,
        w1_scale: jnp.ndarray,
        w2_scale: jnp.ndarray,
        experts_start: jnp.ndarray | None,
    ) -> jnp.ndarray:
        token_plan = moe_plan
        if resolved_plan.remote_scatter and hidden_states.shape[0] % mesh.size:
            assert moe_plan is not None
            token_plan = dataclasses.replace(
                moe_plan, remote_scatter=False, scatter_format=None
            )
        logging.getLogger(f"vllm.{__name__}").info(
            "routing_moe traced for %s: ep_axis=%s, tp_axis=%s, use_sp=%s, "
            "reduce_output=%s, w1=%s, w2=%s, w2_scale=%s, %s",
            hidden_states.shape,
            cfg.ep_axis,
            cfg.tp_axis,
            cfg.use_sp,
            cfg.reduce_output,
            w1.shape,
            w2.shape,
            w2_scale.shape,
            token_plan,
        )
        ep_shard_idx = None
        if ep_axis is not None:
            assert experts_start is not None
            local_experts = w1.shape[0] // mesh.size
            ep_shard_idx = experts_start // local_experts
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
            ep_shard_idx=ep_shard_idx,
        )

    plan_hash = hashlib.sha256(repr(moe_plan).encode()).hexdigest()[:8]
    tokens = "sp" if sequence_parallel else "replicated"
    name = hashed_op_name("pallas::qwen4_exp_moe", Path(modular.__file__).parents[1])
    name = f"{name}_{axis_name}_{activation}_{tokens}_{plan_hash}"

    op = _register_moe_jax_op(name=name, mesh=mesh, cfg=cfg, run_fn=_run_routing_moe)

    def moe(
        *,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        experts_start: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if ep_axis is not None:
            assert experts_start is not None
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
        return op(
            hidden_states,
            topk_weights,
            topk_ids.to(torch.int32),
            w1,
            w2,
            w1_scale,
            w2_scale,
        )

    return moe, reduce_output
