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
"""Torch bridge for tokamax's routing MoE kernel (TPU_USE_ROUTING_MOE=1).

tokamax's routing_moe (tokamax/_src/ops/experimental/routing_moe) all-gathers
the tokens over the EP axis; each device then gathers its experts' token rows
by index, runs gate/up and down, and sends each result row straight to the
device that owns the token, which sums the token's top-k rows weighted by the
routing weights. No device builds a full [tokens, hidden] partial sum and there
is no reduce-scatter.

TPU_ROUTING_MOE_REMOTE_SCATTER=0 selects the kernel's local mode instead of the
remote scatter above: each device sums its experts' rows into a partial result
for every token, and a reduce-scatter combines the partial results.

That is for devices holding their own tokens. When every device holds the
same tokens (DP = 1 without MoE SP), remote scatter gives each device an equal
share of them and all-gathers the results, and local mode all-reduces the
partial results.

The experts are picked before the op by the shared router
(moe_routing.route). The whole layer is one op over the EP mesh that takes
this rank's tokens and returns this rank's tokens, built at weight load.
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    ep_rank_order,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ROUTING_MOE_OP_NAME = "pallas::routing_moe"

# The attribute prebuild's op is recorded under, on the quant method that owns
# the layer (one per MoE layer).
ROUTING_MOE_OP_ATTR = "_routing_moe_op"

# The layer buffer holding this rank's index in the EP mesh. The kernel takes
# it as data: `lax.axis_index` lowers to `partition-id`, which torch_tpu's
# jax.export bridge rejects.
ROUTING_MOE_EP_SHARD_IDX_ATTR = "routing_moe_ep_shard_idx"


def routing_moe_supported(owner: Any) -> bool:
    """Whether prebuild_routing_moe armed this layer's quant method."""
    return getattr(owner, ROUTING_MOE_OP_ATTR, None) is not None


def unsupported_reason(layer) -> str | None:
    """Why this integration can't run the layer, or None if it can.

    Only what the integration itself doesn't handle; routing is the shared
    router's, and the kernel raises for what it doesn't support.
    """
    if not layer.moe_config.moe_parallel_config.use_ep:
        return "the experts are not expert-parallel"
    if layer.moe_config.pcp_size > 1:
        return "prefill context parallelism isn't wired up here"
    return None


def _relabel_table(order: tuple[int, ...], local_experts: int) -> list[int]:
    """Kernel expert id of each global expert id.

    Mesh index m holds the experts of EP rank order[m], and the kernel reads
    expert id e as mesh index e // local_experts.
    """
    index = {rank: m for m, rank in enumerate(order)}
    return [
        index[g // local_experts] * local_experts + g % local_experts
        for g in range(len(order) * local_experts)
    ]


def _moe_config(mesh, activation: str, moe_plan, use_sp: bool):
    """tokamax's static layer config: the partition specs and kernel options."""
    # Imported here, where TPU_USE_ROUTING_MOE has asked for the kernel: this
    # module is imported for every model, and only this path needs tokamax.
    from tokamax._src.ops.experimental.routing_moe.layer import config as tk_config
    from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan

    return tk_config.RoutingMoEConfig.create(
        tp_axis=None,
        ep_axis=EP_AXIS_NAME,
        use_sp=use_sp,
        reduce_output=True,
        activation=activation,
        plan=tk_plan.ResolvedMoEPlan.create(moe_plan, x_dtype=jnp.bfloat16),
        mesh=mesh,
        # The FP8 MoE scales are [E, blocks, 1, N]; without TP their specs
        # depend only on the rank.
        w1_scale_shape=(1, 1, 1, 1),
        w2_scale_shape=(1, 1, 1, 1),
    )


def _moe_fn(mesh, cfg, moe_plan, mesh_expert_order: tuple[int, ...] | None):
    """The JAX function _build_op exports, on global operands laid out by
    cfg's partition specs."""
    from tokamax._src.ops.experimental.routing_moe.layer import modular as tk_modular

    ep = mesh.shape[EP_AXIS_NAME]

    # Every operand is annotated jax.Array: torch_tpu infers static argnums
    # from the signature and refuses an unannotated one.
    def moe(
        x: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        ep_shard_idx: jax.Array,
    ) -> jax.Array:
        if cfg.plan.remote_scatter and not cfg.use_sp and x.shape[0] % ep:
            raise NotImplementedError(
                f"routing_moe's remote scatter splits {x.shape[0]} replicated "
                f"tokens evenly over {ep} EP ranks. Use token buckets that are "
                "multiples of the EP size, TPU_MOE_SEQUENCE_PARALLEL=1, or "
                "TPU_ROUTING_MOE_REMOTE_SCATTER=0."
            )
        if mesh_expert_order is not None:
            relabel = _relabel_table(mesh_expert_order, w1.shape[0] // ep)
            topk_ids = jnp.asarray(relabel, jnp.int32)[topk_ids]
        return tk_modular.routing_moe(
            x,
            topk_weights,
            topk_ids,
            w1,
            w2,
            w1_scale,
            w2_scale,
            None,
            None,
            mesh=mesh,
            activation=cfg.activation,
            tp_axis=cfg.tp_axis,
            ep_axis=cfg.ep_axis,
            use_sp=cfg.use_sp,
            reduce_output=cfg.reduce_output,
            moe_plan=moe_plan,
            ep_shard_idx=ep_shard_idx,
        )

    return moe


@functools.cache
def _build_op(
    mesh,
    activation: str,
    mesh_expert_order: tuple[int, ...] | None,
    remote_scatter: bool,
    use_sp: bool,
):
    from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan

    moe_plan = tk_plan.RoutingMoEPlan(remote_scatter=remote_scatter)
    cfg = _moe_config(mesh, activation, moe_plan, use_sp)
    # A distinct name per configuration (the mesh and the expert order are the
    # process's EP group's): ops registered under one name share a dispatch
    # entry.
    scatter = "remote" if remote_scatter else "local"
    tokens = "sp" if use_sp else "replicated"
    op = pallas.jax_op(
        f"{ROUTING_MOE_OP_NAME}_{activation}_{scatter}_{tokens}",
        _moe_fn(mesh, cfg, moe_plan, mesh_expert_order),
        mesh=mesh,
        input_partition_specs=(
            cfg.act_pspec,  # x
            cfg.act_pspec,  # topk_weights
            cfg.act_pspec,  # topk_ids
            cfg.w1_pspec,
            cfg.w2_pspec,
            cfg.w1_scale_pspec,
            cfg.w2_scale_pspec,
            cfg.ep_shard_idx_pspec,
        ),
        output_partition_specs=cfg.out_pspec,
    )

    # The op returns the rows it was given, so the output shape is known
    # without exporting.
    def _fake(x, *_args, **_kwargs):
        return torch.empty_like(x)

    op.register_fake(_fake)
    return op


def _refusal(reason: str) -> ValueError:
    return ValueError(
        f"routing_moe can't run this MoE layer: {reason}. "
        "Unset TPU_USE_ROUTING_MOE to use another MoE kernel."
    )


def prebuild_routing_moe(layer, activation: str) -> Any | None:
    """Build the routing MoE op for one layer, or None if TPU_USE_ROUTING_MOE is
    off. Raises for a layer it can't run rather than falling back to another
    backend.

    Called from process_weights_after_loading: resolving the mesh gathers from
    every rank, which a compiled forward can't do.
    """
    if not envs.TPU_USE_ROUTING_MOE:
        return None
    reason = unsupported_reason(layer)
    if reason is not None:
        raise _refusal(reason)
    mesh = build_ep_mesh()
    order = ep_rank_order()
    if mesh is None or order is None:
        raise _refusal("there is no EP group")
    ep = mesh.shape[EP_AXIS_NAME]
    local_experts = layer.w13_weight.shape[0]
    if layer.global_num_experts != local_experts * ep:
        raise _refusal(
            f"{layer.global_num_experts} experts don't split evenly over "
            f"{ep} EP ranks of {local_experts}"
        )

    layer.register_buffer(
        ROUTING_MOE_EP_SHARD_IDX_ATTR,
        torch.tensor(
            [ep_mesh_index()], dtype=torch.int32, device=layer.w13_weight.device
        ),
        persistent=False,
    )
    # tokamax's use_sp=False means every device holds the same tokens, which
    # is so only at DP = 1 without MoE SP. Otherwise each device's rows count
    # as its own: at DP > 1 a TP group's ranks pass the same rows, and each
    # rank's copy is computed.
    moe_config = layer.moe_config
    replicated = moe_config.dp_size == 1 and not moe_config.is_sequence_parallel
    order = tuple(order)
    logger.info_once(
        "[MoE]: routing_moe over %d devices, %d experts each, %s tokens; %s scatter.",
        ep,
        local_experts,
        "replicated" if replicated else "per-device",
        "remote" if envs.TPU_ROUTING_MOE_REMOTE_SCATTER else "local",
    )
    return _build_op(
        mesh,
        activation,
        None if order == tuple(range(ep)) else order,
        envs.TPU_ROUTING_MOE_REMOTE_SCATTER,
        not replicated,
    )


def routing_moe(
    owner: Any,
    layer,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Run one MoE layer through the routing MoE op prebuild recorded on
    `owner`, the layer's quant method.

    hidden_states [tokens, hidden] and the router's topk_weights and topk_ids
    [tokens, topk] (global expert ids) are this rank's; the layer holds this
    rank's experts, w13 [E, H, 2I] (gate | up) and w2 [E, I, H], and their
    scales [E, blocks, 1, N]. Returns this rank's [tokens, hidden].
    """
    op = getattr(owner, ROUTING_MOE_OP_ATTR)
    return op(
        hidden_states,
        topk_weights,
        topk_ids.to(torch.int32),
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        getattr(layer, ROUTING_MOE_EP_SHARD_IDX_ATTR),
    )
