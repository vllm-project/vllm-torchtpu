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
by index and runs gate/up and down. The results are combined by remote scatter
when additional_config["tpu_moe_remote_scatter"] is set, and as the kernel's
default plan picks otherwise:

- remote scatter: each result row goes straight to the device that owns the
  token, which sums the token's top-k rows weighted by the routing weights;
- local mode: each device sums its experts' rows into a partial result for
  every token, and a reduce-scatter combines the partial results.

That is for devices holding their own tokens. When every device holds the
same tokens (DP = 1 without MoE SP), local mode all-reduces the partial
results, and remote scatter is refused. Under MoE SP, buckets that keep every
token on every rank (TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS) run a second op
built for replicated tokens, inside `replicated_tokens()`: remote scatter then
sends each row to the rank that owns its token's shard, and the op all-gathers
the shards: on the 32 TensorCores of a 2x2x4 tpu7x slice with the staged
all-gather of kernels/collectives/staged_tp32.py (TPU_STAGED_TP32_COLLECTIVES),
elsewhere with XLA's. That op runs on kernels/routing_moe_replicated.py where
its shapes allow, which computes tokamax's index glue in one kernel.

The experts are picked before the op by the shared router
(moe_routing.route), except in the replicated-token op of a plain softmax
router, which takes the router logits and picks the experts in the dispatch
kernel. The whole layer is one op over the EP mesh that takes this rank's
tokens and returns this rank's tokens, built at weight load.

Expert slices (TPU_ROUTING_MOE_EXPERT_SPLIT=S): routing_gmm streams the
weights of every expert a device holds rows for, and each call waits for the
device with the most such experts. At a decode step few rows reach each
device, so which experts they hit varies a lot from device to device. With
S > 1 each group of S neighbouring devices on the mesh holds slice r of the
intermediate width of every expert of the group on its member r: the kernel
sees S times the experts, each 1/S as wide, and a token routes to all S
slices of each of its experts with the expert's weight. SiLU(gate) * up is
per column and the down projection sums over the intermediate width, so the
slices' outputs add up to the expert's, up to the rounding of each slice's
activations and partial output to the kernel's FP8 formats. A device's
weight stream then follows the experts hit across its group, whose spread is
smaller, at the price of every row being gathered and scattered S times. The
slices are exchanged once, at weight load.
"""

import contextlib
import dataclasses
import functools
import inspect
from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import lax
from jax.sharding import PartitionSpec
from tokamax._src.ops.experimental.routing_moe.collective import (
    packed_gather as tk_packed_gather,
)
from tokamax._src.ops.experimental.routing_moe.combine import kernel as tk_combine
from tokamax._src.ops.experimental.routing_moe.common import arg as tk_arg
from tokamax._src.ops.experimental.routing_moe.common import (
    extended_tpu_info as tk_tpu_info,
)
from tokamax._src.ops.experimental.routing_moe.common import spec as tk_spec
from tokamax._src.ops.experimental.routing_moe.gmm import kernel as tk_gmm
from tokamax._src.ops.experimental.routing_moe.gmm import plan as tk_gmm_plan
from tokamax._src.ops.experimental.routing_moe.layer import config as tk_config
from tokamax._src.ops.experimental.routing_moe.layer import modular as tk_modular
from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as tk_moe_spec
from tokamax._src.ops.experimental.routing_moe.pack import kernel as tk_pack
from torch.tpu import pallas
from vllm.config import get_current_vllm_config_or_none

import vllm_torchtpu.envs as envs
from vllm_torchtpu.additional_config_flags import (
    MOE_REMOTE_SCATTER_KEY,
    additional_config_bool,
)
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    ep_rank_order,
    mesh_device_attributes,
)
from vllm_torchtpu.kernels import router_topk, routing_moe_replicated
from vllm_torchtpu.kernels.collectives import staged_tp32
from vllm_torchtpu.layers.adapter import moe_routing, routing_moe_eplb, token_padding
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

# The layer attribute holding the op for replicated tokens under MoE SP, or
# None when TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS is 0.
ROUTING_MOE_REPLICATED_OP_ATTR = "_routing_moe_replicated_op"

# The layer attribute holding the replicated-token op that takes the router
# logits and routes them itself, or None (`_router_refusal`).
ROUTING_MOE_ROUTED_OP_ATTR = "_routing_moe_routed_op"

# The layer attribute holding that op's variant that also runs the layer's
# replicated shared expert beside its staged gather (TPU_ROUTING_MOE_SHARED_EXPERT),
# or None; set to None at arming for a layer whose shared expert it cannot run.
ROUTING_MOE_ROUTED_SHARED_OP_ATTR = "_routing_moe_routed_shared_op"

# Set while tracing a layer whose tokens are on every rank (see module doc).
_replicated_tokens = False


def replicated_tokens_active() -> bool:
    """Whether the layer being traced holds every token on every rank."""
    return _replicated_tokens


@contextlib.contextmanager
def replicated_tokens() -> Iterator[None]:
    """Inside, MoE SP layers take and return every token of the step."""
    global _replicated_tokens
    saved = _replicated_tokens
    _replicated_tokens = True
    try:
        yield
    finally:
        _replicated_tokens = saved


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
    if layer.moe_config.skip_final_all_reduce:
        return "the model reduces the MoE output itself"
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


def _slice_table(
    order: tuple[int, ...] | None, local_experts: int, ep: int, split: int
) -> list[list[int]]:
    """Kernel expert ids of each global expert's `split` slices.

    Global expert g is relabelled to mesh index m, slot j (`_relabel_table`).
    Mesh index m is member q = m % split of group m // split; slice h of every
    expert of the group lives on member h, at slot q * local_experts + j of
    its split * local_experts slots (`_split_experts_fn`).
    """
    relabel = (
        list(range(ep * local_experts))
        if order is None
        else _relabel_table(order, local_experts)
    )
    table = []
    for kernel_id in relabel:
        m, j = divmod(kernel_id, local_experts)
        group, q = divmod(m, split)
        table.append(
            [
                (group * split + h) * split * local_experts + q * local_experts + j
                for h in range(split)
            ]
        )
    return table


def _moe_spec(mesh, activation: str, use_sp: bool):
    """tokamax's layer spec, which fixes the operands' partition specs."""

    # Workaround until routing moe is exposed as torch-tpu op in tokamax.
    ep = mesh.shape[EP_AXIS_NAME]
    size = 128

    def weight(out_size: int, *, fused_gate_up: bool):
        return tk_spec.WeightSpec(
            group_size=ep,
            in_size=size,
            out_size=out_size,
            dtype=jnp.dtype(jnp.float8_e4m3fn),
            quant=tk_spec.SubchannelQuantSpec(
                block_size=size, is_replicated_scale=False
            ),
            has_bias=False,
            fused_gate_up=fused_gate_up,
        )

    return tk_moe_spec.RoutingMoESpec.create(
        x=tk_spec.ActivationSpec(
            row_size=ep, col_size=size, dtype=jnp.dtype(jnp.bfloat16), quant=None
        ),
        topk=1,
        w1=weight(2 * size, fused_gate_up=True),
        w2=weight(size, fused_gate_up=False),
        activation=activation,
        mesh=mesh,
        ep_axis=EP_AXIS_NAME,
        tp_axis=None,
        use_sp=use_sp,
        reduce_output=True,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _OwnedRowsConfig(tk_config.RoutingMoEConfig):
    """tokamax's config with the output collective left to the caller: each
    device returns the rows its remote scatter combined."""

    @property
    def output_collective(self) -> tk_config.OutputCollective:
        return tk_config.OutputCollective.NONE


# Mirrors tk_modular.routing_moe (tokamax 0.0.19.dev20261210) for replicated
# tokens with remote scatter: the same spec, plan and shard_map around
# _routing_moe_local, with its output collective (an all-gather) left out of
# the config and run by staged_tp32 after it.
def _replicated_routing_moe_staged(
    x,
    topk_weights,
    topk_ids,
    w1,
    w2,
    w1_scale,
    w2_scale,
    ep_shard_idx,
    *,
    mesh,
    spec,
    plan,
    gather_layout,
):
    """tk_modular.routing_moe for replicated tokens with remote scatter, whose
    output all-gather runs on staged_tp32 instead of XLA's ring."""
    moe_spec = tk_moe_spec.RoutingMoESpec.create(
        x=tk_spec.ActivationSpec(
            row_size=x.shape[0], col_size=x.shape[1], dtype=x.dtype, quant=None
        ),
        topk=topk_ids.shape[1],
        w1=tk_arg.SingleWeightWrapper.create(
            w1, w1_scale, None, fused_gate_up=True
        ).spec,
        w2=tk_arg.SingleWeightWrapper.create(w2, w2_scale, None).spec,
        activation=spec.activation,
        mesh=mesh,
        ep_axis=spec.ep_axis,
        tp_axis=spec.tp_axis,
        use_sp=False,
        reduce_output=True,
    )
    cfg = _OwnedRowsConfig(
        spec=moe_spec,
        plan=tk_plan.ResolvedMoEPlan.create(
            plan,
            spec=moe_spec,
            tpu_info=tk_tpu_info.get_extended_tpu_info(mesh=mesh),
        ),
    )
    table, qs = gather_layout

    def local(x, topk_weights, topk_ids, w1, w2, w1_scale, w2_scale, ep_shard_idx):
        rows = tk_modular._routing_moe_local(
            x,
            topk_weights,
            topk_ids,
            w1,
            w2,
            w1_scale,
            w2_scale,
            None,
            None,
            ep_shard_idx,
            cfg=cfg,
        )
        row = jnp.asarray(table)[ep_shard_idx[0]]
        gathered = staged_tp32.all_gather(rows, row, qs)
        return gathered.reshape(-1, rows.shape[1])

    return jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(
            moe_spec.act_pspec,
            moe_spec.act_pspec,
            moe_spec.act_pspec,
            moe_spec.w1_pspec,
            moe_spec.w2_pspec,
            moe_spec.w1_scale_pspec,
            moe_spec.w2_scale_pspec,
            moe_spec.ep_shard_idx_pspec,
        ),
        out_specs=moe_spec.out_pspec,
        check_vma=False,
    )(x, topk_weights, topk_ids, w1, w2, w1_scale, w2_scale, ep_shard_idx)


# Mirrors tk_modular.routing_moe (tokamax 0.0.19.dev20261210) for sharded
# tokens with remote scatter, but for the expert group sizes: each rank counts
# its own picks and the counts travel with the picks' all-gather, where
# tokamax one-hot sums every rank's picks on every rank (at a 2048-token step
# with 2 slices, 40960 picks over 1024 groups: 21.9 us per layer on one
# TensorCore against 2.0 us for this).
def _sp_routing_moe(
    x,
    topk_weights,
    topk_ids,
    w1,
    w2,
    w1_scale,
    w2_scale,
    ep_shard_idx,
    *,
    mesh,
    spec,
    plan,
    with_group_sizes: bool = False,
):
    """tk_modular.routing_moe for tokens sharded over the EP mesh with
    remote scatter: each rank returns its own tokens' rows. with_group_sizes:
    also return every rank's rows per kernel expert, the same on every rank."""
    moe_spec = tk_moe_spec.RoutingMoESpec.create(
        x=tk_spec.ActivationSpec(
            row_size=x.shape[0], col_size=x.shape[1], dtype=x.dtype, quant=None
        ),
        topk=topk_ids.shape[1],
        w1=tk_arg.SingleWeightWrapper.create(
            w1, w1_scale, None, fused_gate_up=True
        ).spec,
        w2=tk_arg.SingleWeightWrapper.create(w2, w2_scale, None).spec,
        activation=spec.activation,
        mesh=mesh,
        ep_axis=spec.ep_axis,
        tp_axis=spec.tp_axis,
        use_sp=True,
        reduce_output=spec.reduce_output,
    )
    cfg = tk_config.RoutingMoEConfig(
        spec=moe_spec,
        plan=tk_plan.ResolvedMoEPlan.create(
            plan,
            spec=moe_spec,
            tpu_info=tk_tpu_info.get_extended_tpu_info(mesh=mesh),
        ),
    )
    if cfg.output_collective != tk_config.OutputCollective.NONE:
        raise ValueError(f"unexpected output collective {cfg.output_collective}")

    def local(x, topk_weights, topk_ids, w1, w2, w1_scale, w2_scale, ep_shard_idx):
        num_experts, group_offset, topk_ids, topk_weights = tk_modular._prepare_inputs(
            topk_ids,
            topk_weights,
            ep_shard_idx,
            local_num_experts=w1.shape[0],
            cfg=cfg,
        )
        x_compact = tk_pack.input_pack(x, cfg.gmm_in_format, plan=cfg.plan.pack_plan)
        rows, topk = topk_ids.shape
        if rows * topk >= num_experts:
            # This rank's picks per expert (the skip id counts nowhere), laid
            # out as columns beside its picks so that one gather carries both.
            # Below one pick per expert per rank, the extra columns would
            # outweigh the one-hot they save.
            width = -(-num_experts // rows)
            counts = jax.nn.one_hot(topk_ids.reshape(-1), num_experts, dtype=jnp.int32)
            counts = jnp.pad(counts.sum(axis=0), (0, rows * width - num_experts))
            x_compact, (gathered,) = tk_packed_gather.all_gather_data(
                x_compact,
                (jnp.concatenate([topk_ids, counts.reshape(rows, width)], axis=1),),
                axis_name=cfg.spec.reduction_axis,
            )
            topk_ids = gathered[:, :topk]
            counts = gathered[:, topk:].reshape(-1, rows * width)[:, :num_experts]
            group_sizes = counts.sum(axis=0)
        else:
            x_compact, (topk_ids,) = tk_packed_gather.all_gather_data(
                x_compact, (topk_ids,), axis_name=cfg.spec.reduction_axis
            )
            group_sizes = jax.nn.one_hot(
                topk_ids.reshape(-1), num_experts, dtype=jnp.int32
            ).sum(axis=0)
        flat = topk_ids.reshape(-1)
        row_group, order = lax.sort_key_val(
            flat, jnp.arange(flat.size, dtype=jnp.int32), is_stable=True
        )
        rows_out = tk_gmm.routing_gmm(
            x=x_compact,
            w=tk_arg.SingleWeightWrapper.create(w1, w1_scale, None, fused_gate_up=True),
            w2=tk_arg.SingleWeightWrapper.create(w2, w2_scale, None),
            group_sizes=group_sizes,
            gather=tk_arg.RoutingWrapper.create(order // topk),
            scatter=tk_arg.RoutingWrapper.create(order, remote_axis=cfg.spec.ep_axis),
            fuse_act=cfg.spec.activation,
            out_format=cfg.gmm_out_format,
            group_offset=group_offset,
            row_group=row_group,
            custom_plan=cfg.plan.gmm_plan,
        )
        out = tk_combine.output_reduce_unpack(
            rows_out, topk_weights, plan=cfg.plan.combine_plan
        )
        return (out, group_sizes) if with_group_sizes else out

    return jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(
            moe_spec.act_pspec,
            moe_spec.act_pspec,
            moe_spec.act_pspec,
            moe_spec.w1_pspec,
            moe_spec.w2_pspec,
            moe_spec.w1_scale_pspec,
            moe_spec.w2_scale_pspec,
            moe_spec.ep_shard_idx_pspec,
        ),
        out_specs=(moe_spec.out_pspec, PartitionSpec())
        if with_group_sizes
        else moe_spec.out_pspec,
        check_vma=False,
    )(x, topk_weights, topk_ids, w1, w2, w1_scale, w2_scale, ep_shard_idx)


def _route_in_op(
    router_logits: jax.Array, padding: jax.Array, router, mesh
) -> tuple[jax.Array, jax.Array]:
    """moe_routing.select_experts for `router` (a softmax router that
    renormalizes its top-k weights), then zero_routing_weights_for_padding,
    on every rank's copy of the replicated tokens: for buckets the dispatch
    kernel does not route."""

    def select(router_logits, padding):
        scores = jax.nn.softmax(router_logits.astype(jnp.float32), axis=-1)
        weights, ids = router_topk.select(scores, router.topk)
        weights = weights / jnp.maximum(weights.sum(-1, keepdims=True), 1e-20)
        weights = weights.astype(router.weights_dtype)
        return jnp.where(padding[:, None], jnp.zeros_like(weights), weights), ids

    # The top-k kernel runs per device, on the replicated rows.
    replicated = PartitionSpec()
    return jax.shard_map(
        select,
        mesh=mesh,
        in_specs=(replicated, replicated),
        out_specs=(replicated, replicated),
        check_vma=False,
    )(router_logits, padding)


def _moe_fn(
    mesh,
    spec,
    remote_scatter: bool,
    mesh_expert_order: tuple[int, ...] | None,
    gather_layout=None,
    split: int = 1,
    router: routing_moe_replicated.Router | None = None,
    shared_expert: bool = False,
    norm_eps: float | None = None,
    count_streams: bool = False,
):
    """The JAX function _build_op exports, on global operands laid out by
    spec's partition specs. gather_layout: staged_tp32.layout of the mesh,
    for a replicated-token op with remote scatter whose output all-gather
    runs on staged_tp32. With split > 1 the weights hold expert slices
    (`_split_experts_fn`) and topk_ids are global expert ids. With `router`
    (replicated tokens, global expert ids in mesh order) the op takes the
    router logits and the padding mask in place of the picks. shared_expert:
    the function also takes the replicated shared expert's (gate, w13,
    w13_scale, w2) and returns routed + gated shared expert
    (routing_moe_replicated, `shared`), for the buckets whose kernel routes
    and gathers on staged_tp32 (`shared_expert_in_op`); with norm_eps also
    the residual and the next layer's input norm weight, returning (residual,
    normed rows) (`SharedExpert`). count_streams: the function takes
    routing_moe_eplb's counts and the layer's first row in them after
    ep_shard_idx and returns the counts after its result, with the weight
    slices each expert's device group streams for this call added in the
    layer's rows: one per picked expert in the decode half where the dispatch
    kernel runs (replicated tokens), the expert's row tiles in the prefill half
    in the token-sharded op, nothing elsewhere."""
    if router is not None and (spec.use_sp or mesh_expert_order is not None):
        raise ValueError("routing in the op needs replicated tokens in mesh order")
    ep = mesh.shape[EP_AXIS_NAME]

    # Every operand is annotated jax.Array: torch_tpu infers static argnums
    # from the signature and refuses an unannotated one.
    def moe(
        x,
        topk_weights,
        topk_ids,
        w1,
        w2,
        w1_scale,
        w2_scale,
        ep_shard_idx,
        *shared,
        counts=None,
        counts_row=None,
    ):
        topk = topk_ids.shape[1] if router is None else router.topk
        # With a router the op takes the router logits and the padding mask in
        # place of the picks: the dispatch kernel routes them where it runs.
        kernel_router = None
        if router is not None:
            if (
                remote_scatter
                and routing_moe_replicated.routed_supported(
                    topk_weights.dtype, topk_weights.shape[1]
                )
                and routing_moe_replicated.supported(
                    x.shape[0], topk, w1.shape[0] // split, ep, split
                )
            ):
                kernel_router = router
            else:
                topk_weights, topk_ids = _route_in_op(
                    topk_weights, topk_ids, router, mesh
                )
        if mesh_expert_order is not None:
            relabel = _relabel_table(mesh_expert_order, w1.shape[0] // (ep * split))
            topk_ids = jnp.asarray(relabel, jnp.int32)[topk_ids]
        # A bucket whose gather does not fit staged_tp32's VMEM keeps XLA's.
        rows_per_rank = (x.shape[0] // ep, x.shape[1])
        staged_layout = (
            gather_layout
            if gather_layout is not None
            and staged_tp32.all_gather_fits(rows_per_rank, x.dtype, gather_layout[1])
            else None
        )
        if shared and (kernel_router is None or staged_layout is None):
            # shared_expert_in_op admits only buckets the kernel routes and
            # gathers on staged_tp32.
            raise ValueError(
                f"routing_moe: no shared-expert kernel for {x.shape[0]} tokens"
            )
        # Shapes are static here, so each compiled token bucket gets its plan.
        moe_plan = _moe_plan(
            remote_scatter,
            num_tokens=x.shape[0],
            topk=topk * split,
            num_experts=w1.shape[0],
            intermediate_size=w2.shape[1],
            split=split,
        )
        if (
            remote_scatter
            and not spec.use_sp
            and routing_moe_replicated.supported(
                x.shape[0], topk, w1.shape[0] // split, ep, split
            )
        ):
            return routing_moe_replicated.routing_moe(
                x,
                topk_weights,
                topk_ids,
                w1,
                w2,
                w1_scale,
                w2_scale,
                ep_shard_idx,
                mesh=mesh,
                activation=spec.activation,
                ep_axis=spec.ep_axis,
                plan=moe_plan,
                gather_layout=staged_layout,
                split=split,
                router=kernel_router,
                shared=shared,
                norm_eps=norm_eps,
                counts=counts,
                counts_row=counts_row,
                fused_front=envs.TPU_ROUTING_MOE_FUSED_FRONT,
            )
        if split > 1:
            # [tokens, topk * split]: every slice of each picked expert (ids
            # already relabelled to mesh order), with the expert's weight.
            table = _slice_table(None, w1.shape[0] // (ep * split), ep, split)
            topk_ids = jnp.asarray(table, jnp.int32)[topk_ids].reshape(
                topk_ids.shape[0], -1
            )
            topk_weights = jnp.repeat(topk_weights, split, axis=1)
        uncounted = () if counts is None else (counts,)
        if staged_layout is not None:
            out = _replicated_routing_moe_staged(
                x,
                topk_weights,
                topk_ids,
                w1,
                w2,
                w1_scale,
                w2_scale,
                ep_shard_idx,
                mesh=mesh,
                spec=spec,
                plan=moe_plan,
                gather_layout=staged_layout,
            )
            return (out, *uncounted) if uncounted else out
        if remote_scatter and spec.use_sp:
            out = _sp_routing_moe(
                x,
                topk_weights,
                topk_ids,
                w1,
                w2,
                w1_scale,
                w2_scale,
                ep_shard_idx,
                mesh=mesh,
                spec=spec,
                plan=moe_plan,
                with_group_sizes=counts is not None,
            )
            if counts is None:
                return out
            out, sizes = out
            if split > 1:
                # Every slice of an expert gets the expert's rows: its first
                # slice's, which `_slice_table` puts in the first split *
                # local slots of each group's block (a slice, not a gather).
                sizes = sizes.reshape(ep // split, split, -1)[:, 0].reshape(-1)
            # Rows per tile: the plan's; for buckets where `_gmm_plan` leaves
            # the tiling to tokamax (64+ rows per expert), its floor of the
            # slice width / 16, an approximation that only weighs placement.
            tile = moe_plan.gmm_plan.tile_m or w2.shape[1] // 16
            half = sizes.shape[0] // routing_moe_replicated.LANES
            tiles = ((sizes + tile - 1) // tile).reshape(half, -1)
            # The layer's prefill half: rows counts_row + half on, a multiple
            # of half (register_counts). Elementwise over the whole buffer, so
            # XLA fuses every layer's update into one op rather than updating
            # the buffer in place once per layer.
            rows = jax.lax.broadcasted_iota(jnp.int32, counts.shape, 0)
            rows = rows - (counts_row.reshape(()) + half)
            spread = jnp.tile(tiles, (counts.shape[0] // half, 1))
            mine = (rows >= 0) & (rows < half)
            return out, jnp.where(mine, counts + spread, counts)
        out = tk_modular.routing_moe(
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
            activation=spec.activation,
            tp_axis=spec.tp_axis,
            ep_axis=spec.ep_axis,
            use_sp=spec.use_sp,
            reduce_output=spec.reduce_output,
            plan=moe_plan,
            ep_shard_idx=ep_shard_idx,
        )
        return (out, *uncounted) if uncounted else out

    # Every operand is annotated jax.Array: torch_tpu infers static argnums
    # from the signature and refuses an unannotated one.
    if shared_expert and norm_eps is not None:

        def moe_shared_norm(
            x: jax.Array,
            topk_weights: jax.Array,
            topk_ids: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            ep_shard_idx: jax.Array,
            shared_gate: jax.Array,
            shared_w13: jax.Array,
            shared_w13_scale: jax.Array,
            shared_w2: jax.Array,
            residual: jax.Array,
            norm_weight: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return moe(
                x,
                topk_weights,
                topk_ids,
                w1,
                w2,
                w1_scale,
                w2_scale,
                ep_shard_idx,
                shared_gate,
                shared_w13,
                shared_w13_scale,
                shared_w2,
                residual,
                norm_weight,
            )

        return _counted(moe_shared_norm, moe) if count_streams else moe_shared_norm

    if shared_expert:

        def moe_shared(
            x: jax.Array,
            topk_weights: jax.Array,
            topk_ids: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            ep_shard_idx: jax.Array,
            shared_gate: jax.Array,
            shared_w13: jax.Array,
            shared_w13_scale: jax.Array,
            shared_w2: jax.Array,
        ) -> jax.Array:
            return moe(
                x,
                topk_weights,
                topk_ids,
                w1,
                w2,
                w1_scale,
                w2_scale,
                ep_shard_idx,
                shared_gate,
                shared_w13,
                shared_w13_scale,
                shared_w2,
            )

        return _counted(moe_shared, moe) if count_streams else moe_shared

    def moe_routed(
        x: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        ep_shard_idx: jax.Array,
    ) -> jax.Array:
        return moe(x, topk_weights, topk_ids, w1, w2, w1_scale, w2_scale, ep_shard_idx)

    return _counted(moe_routed, moe) if count_streams else moe_routed


# The operands before routing_moe_eplb's counts in a counted op: the routed
# op's x, picks (or logits, padding), the four expert parameters and
# ep_shard_idx. The counts come right after them, before any shared-expert
# operand, so that every trace reads them where the token-sharded one does
# (shape_variants hands buckets between traces whose inputs match in order).
_COUNTS_POSITION = 8


def _counted(signature_fn, moe):
    """`moe` with signature_fn's operands and the counts and the layer's first
    row in them at _COUNTS_POSITION, returning signature_fn's result and then
    the counts: torch_tpu builds the op's schema from the signature."""
    sig = inspect.signature(signature_fn)
    params = list(sig.parameters.values())
    params[_COUNTS_POSITION:_COUNTS_POSITION] = [
        inspect.Parameter(
            name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
        )
        for name in ("eplb_counts", "eplb_row")
    ]
    result = sig.return_annotation
    results = (
        result.__args__ if getattr(result, "__origin__", None) is tuple else (result,)
    )

    def counted(*args):
        counts, row = args[_COUNTS_POSITION : _COUNTS_POSITION + 2]
        rest = args[:_COUNTS_POSITION] + args[_COUNTS_POSITION + 2 :]
        return moe(*rest, counts=counts, counts_row=row)

    counted.__signature__ = sig.replace(
        parameters=params, return_annotation=tuple[(*results, jax.Array)]
    )
    return counted


# Width of the intermediate (w2 input) slices routing_gmm streams per step.
_GMM_TILE_K2 = 256


def _gmm_plan(
    num_tokens: int,
    topk: int,
    num_experts: int,
    intermediate_size: int,
    remote_scatter: bool,
    split: int = 1,
) -> tk_gmm_plan.RoutingGmmPlan:
    """routing_gmm's row tiling for one call; `intermediate_size` is a slice's
    width when experts are served in `split` slices.

    routing_gmm computes each expert's rows in buckets of `bucket_base` rows up
    to `tile_m` and streams the expert's weights once per tile. tokamax's
    planner keeps tile_m at or above the intermediate width / 16 with a single
    bucket, so with wide experts every expert computes 128 rows however few it
    holds, and with FP8 weights that compute outlasts the expert's weight DMA.
    Two buckets sized to the rows an expert expects keep the DMA the bound:
    32/64-row buckets when experts expect under 16 rows (decode: one 32-row
    bucket covers the Poisson tail of a few rows), 64/128 up to 64 rows (a
    2048-token chunk with top-10 of 512 experts expects 40), so an expert of up to
    128 rows still streams its weights once (a slice's tiles stop at 64 rows
    for 1024-wide slices: see below). Above that tokamax's own multi-bucket
    tiling applies. Measured on 2048-wide FP8 experts and their 1024-wide
    halves on tpu7x.
    """
    rows_per_expert = num_tokens * topk / num_experts
    fields = {}
    if rows_per_expert < 64:
        bucket = 32 if rows_per_expert < 16 else 64
        # Whole pairs of 8-row sublanes, and at least 32 rows: below that
        # tokamax switches the down projection's input to bf16.
        tile_m = min(2 * bucket, max(32, -(-num_tokens // 16) * 16))
        if split > 1:
            # A slice streams fewer weight bytes per tile, so its tiles stop
            # at tokamax's floor of the intermediate width / 16 rows.
            tile_m = min(tile_m, max(bucket, intermediate_size // 16))
        fields = dict(tile_m=tile_m, bucket_base=min(bucket, tile_m))
    # Measured on 2048-wide experts and on their 1024-wide halves (expert
    # slices); other widths keep tokamax's choice.
    measured = intermediate_size >= 2048 or (split > 1 and intermediate_size >= 1024)
    sliceable = measured and intermediate_size % _GMM_TILE_K2 == 0
    # Measured with remote scatter and our row tiles only: local mode, which
    # tokamax keeps unsliced by design, and its own tilings are left alone.
    # Decode tiles only: with 128-row tiles slicing gave no step gain.
    if remote_scatter and sliceable and "tile_m" in fields and fields["tile_m"] < 128:
        # Thinner weight slices: a shorter pipeline fill and drain per call.
        fields["tile_k2"] = _GMM_TILE_K2
    return tk_gmm_plan.RoutingGmmPlan(
        vmem_usage_fraction=envs.RMOE_GMM_VMEM_USAGE_FRACTION, **fields
    )


# Fewest tokens per rank whose rows tokamax all-gathers in FP8 (its quantized
# gather: input_pack quantizes each rank's rows as routing_gmm would after the
# gather, so routing_gmm takes the same FP8 rows; tokamax's default is 256).
# Tuned for the TP 32, 8192-wide serve config: 16 rows of 8704 FP8 bytes (with
# their scales) per rank still gather >= 4 MiB, its SparseCore offload size.
_QUANT_GATHER_MIN_LOCAL_TOKENS = 16


def _moe_plan(
    remote_scatter: bool,
    *,
    num_tokens: int,
    topk: int,
    num_experts: int,
    intermediate_size: int,
    split: int = 1,
):
    """The kernel's plan: remote scatter when asked for, routing_gmm's row
    tiling (`_gmm_plan`), and the FP8 token gather from 16 rows per rank."""
    return tk_plan.RoutingMoEPlan(
        quant_gather_min_local_tokens=_QUANT_GATHER_MIN_LOCAL_TOKENS,
        remote_scatter=True if remote_scatter else None,
        gmm_plan=_gmm_plan(
            num_tokens, topk, num_experts, intermediate_size, remote_scatter, split
        ),
    )


def _split_experts_fn(mesh, split: int):
    """The JAX function that turns each mesh index's whole experts into the
    expert slices of its group (module doc, "Expert slices"), on global
    operands sharded over the EP axis: w13 [E, H, 2I] (gate | up), w2
    [E, I, H] and their scales [E, blocks, 1, N], plus each mesh index's
    `ep_shard_idx`. Member r of a group ends with slice r of the group's
    experts, member q's in slots [q * E_local, (q + 1) * E_local).
    """
    ep = mesh.shape[EP_AXIS_NAME]
    sharded = PartitionSpec(EP_AXIS_NAME)

    def gate_up_cols(a: jax.Array, h: int) -> jax.Array:
        inter = a.shape[-1] // 2
        cols = inter // split
        return jnp.concatenate(
            [
                a[..., h * cols : (h + 1) * cols],
                a[..., inter + h * cols : inter + (h + 1) * cols],
            ],
            axis=-1,
        )

    def rows(a: jax.Array, h: int) -> jax.Array:
        # A per-channel scale (one block over the intermediate) is the same
        # for every slice.
        n = a.shape[1] // split
        return a if a.shape[1] == 1 else a[:, h * n : (h + 1) * n]

    def exchange(slices: jax.Array, member: jax.Array) -> jax.Array:
        """slices [split, E_local, ...]: slice h of this member's experts.
        Returns slice `member` of each group member's experts, stacked."""
        out = jnp.zeros_like(slices)
        for shift in range(split):
            # Member r sends slice (r + shift) % split to that member, so it
            # receives slice r from member (r - shift) % split.
            send = lax.dynamic_index_in_dim(
                slices, (member + shift) % split, keepdims=False
            )
            if shift:
                send = lax.ppermute(
                    send,
                    EP_AXIS_NAME,
                    perm=[(m, m - m % split + (m + shift) % split) for m in range(ep)],
                )
            out = lax.dynamic_update_index_in_dim(
                out, send, (member - shift) % split, 0
            )
        return out.reshape(-1, *out.shape[2:])

    def local(w13, w2, w13_scale, w2_scale, ep_shard_idx):
        member = ep_shard_idx[0] % split
        return tuple(
            exchange(jnp.stack([cut(a, h) for h in range(split)]), member)
            for a, cut in (
                (w13, gate_up_cols),
                (w2, rows),
                (w13_scale, gate_up_cols),
                (w2_scale, rows),
            )
        )

    # torch_tpu infers static argnums from the annotations (see _moe_fn).
    def split_experts(
        w13: jax.Array,
        w2: jax.Array,
        w13_scale: jax.Array,
        w2_scale: jax.Array,
        ep_shard_idx: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(sharded,) * 5,
            out_specs=(sharded,) * 4,
            check_vma=False,
        )(w13, w2, w13_scale, w2_scale, ep_shard_idx)

    return split_experts


@functools.cache
def _build_split_op(mesh, split: int):
    sharded = PartitionSpec(EP_AXIS_NAME)
    return pallas.jax_op(
        f"{ROUTING_MOE_OP_NAME}_split{split}_experts",
        _split_experts_fn(mesh, split),
        mesh=mesh,
        input_partition_specs=(sharded,) * 5,
        output_partition_specs=(sharded,) * 4,
    )


def _swap_slots_fn(mesh, split: int, masks: tuple[int, ...]):
    """The JAX function that swaps expert slots between device groups (groups
    of `split` neighbouring mesh indices, routing_moe_eplb), on global
    operands sharded over the EP axis: one expert parameter (w13, w2 or a
    scale) indexed by slot along dim 0, and each mesh index's `ep_shard_idx`;
    and the plan slots, active [len(masks), groups], the same on every rank.
    In round r group g and group g ^ masks[r] trade slot slots[r, g] for slot
    slots[r, g ^ masks[r]], member h with member h, where active[r, g]."""
    ep = mesh.shape[EP_AXIS_NAME]
    sharded = PartitionSpec(EP_AXIS_NAME)
    replicated = PartitionSpec()

    def local(w, ep_shard_idx, slots, active):
        group = ep_shard_idx[0] // split
        for r, mask in enumerate(masks):
            # Mesh index m's partner is the same member of group g ^ mask.
            perm = [(m, (m // split ^ mask) * split + m % split) for m in range(ep)]

            # Every round trades, an idle group sending its slot back unchanged:
            # no collective under a conditional (suspected in a 4-host hang).
            slot = slots[r, group]
            send = lax.dynamic_index_in_dim(w, slot, keepdims=False)
            got = lax.ppermute(send, EP_AXIS_NAME, perm=perm)
            w = lax.dynamic_update_index_in_dim(
                w, jnp.where(active[r, group] != 0, got, send), slot, 0
            )
        return w

    # torch_tpu infers static argnums from the annotations (see _moe_fn).
    def swap_slots(
        w: jax.Array, ep_shard_idx: jax.Array, slots: jax.Array, active: jax.Array
    ) -> jax.Array:
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(sharded, sharded, replicated, replicated),
            out_specs=sharded,
            check_vma=False,
        )(w, ep_shard_idx, slots, active)

    return swap_slots


@functools.cache
def _build_swap_op(mesh, split: int, masks: tuple[int, ...], param: str):
    sharded = PartitionSpec(EP_AXIS_NAME)
    # A distinct name per pairing: ops registered under one name share a
    # dispatch entry.
    pairings = "_".join(map(str, masks))
    return pallas.jax_op(
        f"{ROUTING_MOE_OP_NAME}_split{split}_swap_{param}_m{pairings}",
        _swap_slots_fn(mesh, split, masks),
        mesh=mesh,
        input_partition_specs=(sharded, sharded, PartitionSpec(), PartitionSpec()),
        output_partition_specs=sharded,
        # The parameter in place: undonated, every round would copy the whole
        # parameter to move two of its slots.
        donate_argnums=[0],
    )


def _swappable(ep: int, split: int) -> bool:
    """Whether routing_moe_eplb can move experts between the device groups of
    `split` neighbouring mesh indices: a power-of-two group count (the swap
    rounds pair groups by XOR)."""
    groups = ep // split
    return groups > 1 and groups & (groups - 1) == 0


def swap_groups(layer) -> tuple[int, tuple[int, ...]]:
    """The layer's device groups (EP ranks / expert slices) and the group
    pairings of one sweep of swap rounds."""
    ep, split = _ep_and_split(layer)
    groups = ep // split
    return groups, tuple(range(1, groups))


def swap_expert_slots(layer, slots, active) -> None:
    """Run the swap rounds slots, active [rounds, groups]
    (routing_moe_eplb.schedule: round r pairs the groups by
    `swap_groups`' mask r % sweep) on the layer's expert parameters. A round
    with no swap is skipped: each round that runs moves one slot of every
    device (a group without a swap sends its slot back to itself)."""
    _, split = _ep_and_split(layer)
    _, masks = swap_groups(layer)
    mesh = build_ep_mesh()
    device = layer.w13_weight.device
    shard = getattr(layer, ROUTING_MOE_EP_SHARD_IDX_ATTR)
    for r in range(len(slots)):
        if not np.any(active[r]):
            continue
        plan = (
            torch.tensor(slots[r : r + 1], dtype=torch.int32, device=device),
            torch.tensor(active[r : r + 1], dtype=torch.int32, device=device),
        )
        mask = (masks[r % len(masks)],)
        # One parameter at a time; the op updates it in place (donated), and
        # the copy_ back is aliased.
        for name in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale_inv",
            "w2_weight_scale_inv",
        ):
            param = getattr(layer, name)
            op = _build_swap_op(mesh, split, mask, name)
            param.data.copy_(op(param, shard, *plan))


# The slice count a layer's expert parameters hold, set by _split_layer_experts.
_EXPERT_SPLIT_ATTR = "_routing_moe_expert_split"


def _split_layer_experts(layer, mesh, split: int) -> None:
    """Replace the layer's whole experts by its group's expert slices
    (`_split_experts_fn`), once at weight load."""
    # Cutting slices again would cut the slices.
    if getattr(layer, _EXPERT_SPLIT_ATTR, 1) != 1:
        raise RuntimeError("the layer's experts are already served in slices")
    op = _build_split_op(mesh, split)
    params = (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
    )
    outs = op(*params, getattr(layer, ROUTING_MOE_EP_SHARD_IDX_ATTR))
    for param, out in zip(params, outs, strict=True):
        param.data = out
    setattr(layer, _EXPERT_SPLIT_ATTR, split)


@functools.cache
def _build_op(
    mesh,
    activation: str,
    mesh_expert_order: tuple[int, ...] | None,
    remote_scatter: bool,
    use_sp: bool,
    staged_gather: bool = False,
    split: int = 1,
    router: routing_moe_replicated.Router | None = None,
    shared_expert: bool = False,
    norm_eps: float | None = None,
    count_streams: bool = False,
):
    spec = _moe_spec(mesh, activation, use_sp)
    gather_layout = (
        staged_tp32.layout(staged_tp32.device_coords(mesh_device_attributes(mesh)))
        if staged_gather
        else None
    )
    # A distinct name per configuration (the mesh and the expert order are the
    # process's EP group's): ops registered under one name share a dispatch
    # entry.
    scatter = "remote" if remote_scatter else "local"
    tokens = "sp" if use_sp else "replicated"
    gather = "_staged" if staged_gather else ""
    slices = f"_split{split}" if split > 1 else ""
    routed = (
        ""
        if router is None
        else f"_routed_top{router.topk}_{jnp.dtype(router.weights_dtype).name}"
    )
    shared = "_shared_expert" if shared_expert else ""
    shared_operands = (
        0
        if not shared_expert
        else routing_moe_replicated.SHARED_EXPERT_OPERANDS
        if norm_eps is None
        else routing_moe_replicated.SHARED_EXPERT_NORM_OPERANDS
    )
    if norm_eps is not None:
        # The exact epsilon: ops registered under one name share a dispatch entry.
        eps = float(norm_eps).hex().replace("-", "m").replace(".", "_")
        shared += "_norm_eps" + eps.replace("+", "p")
    counted = "_counted" if count_streams else ""
    outputs = (spec.out_pspec,) if norm_eps is None else (spec.out_pspec,) * 2
    outputs += (PartitionSpec(),) * count_streams
    op = pallas.jax_op(
        f"{ROUTING_MOE_OP_NAME}_{activation}_{scatter}_{tokens}{gather}{slices}"
        f"{routed}{shared}{counted}",
        _moe_fn(
            mesh,
            spec,
            remote_scatter,
            mesh_expert_order,
            gather_layout,
            split,
            router,
            shared_expert,
            norm_eps,
            count_streams,
        ),
        mesh=mesh,
        input_partition_specs=(
            spec.act_pspec,  # x
            spec.act_pspec,  # topk_weights (router: router logits)
            spec.act_pspec,  # topk_ids (router: padding mask)
            spec.w1_pspec,
            spec.w2_pspec,
            spec.w1_scale_pspec,
            spec.w2_scale_pspec,
            spec.ep_shard_idx_pspec,
            # routing_moe_eplb's counts and row and the shared expert's
            # operands, the same on every rank.
            *(PartitionSpec(),) * (2 * count_streams + shared_operands),
        ),
        output_partition_specs=outputs[0] if len(outputs) == 1 else outputs,
        # The kernels update the counts in place; keep_counts' copy_ back is
        # then aliased by XLA.
        donate_argnums=[_COUNTS_POSITION] if count_streams else None,
    )

    # The op returns the rows it was given (with the next norm: the residual
    # and the normalized rows), then the counts it was given, so the output
    # shape is known without exporting.
    def _fake(x, *args, **_kwargs):
        rows = tuple(torch.empty_like(x) for _ in range(1 if norm_eps is None else 2))
        if count_streams:
            rows += (torch.empty_like(args[_COUNTS_POSITION - 1]),)
        return rows[0] if len(rows) == 1 else rows

    op.register_fake(_fake)
    return op


def _staged_gather_ok(mesh) -> bool:
    """Whether the replicated-token op's output all-gather runs on staged_tp32:
    TPU_STAGED_TP32_COLLECTIVES and a mesh of the 32 TensorCores of a 2x2x4
    slice. The mesh is every rank's same mesh, so the ranks decide alike. A
    bucket whose gather does not fit the kernel's VMEM keeps XLA's
    (`_moe_fn`)."""
    if not envs.TPU_STAGED_TP32_COLLECTIVES:
        return False
    if reason := staged_tp32.unsupported_reason(mesh_device_attributes(mesh)):
        logger.info_once(
            "Replicated-token MoE outputs use XLA's all-gather: %s.", reason
        )
        return False
    logger.info_once(
        "Replicated-token MoE outputs are all-gathered by staged_tp32 (stages %s).",
        staged_tp32.DEFAULT_STAGES,
    )
    return True


def _split_refusal(layer, ep: int, split: int) -> str | None:
    """Why the layer's experts can't be served in `split` slices, or None."""
    if split < 1:
        return f"TPU_ROUTING_MOE_EXPERT_SPLIT={split} is not a slice count"
    if split == 1:
        return None
    inter = layer.w2_weight.shape[1]
    w2_blocks = layer.w2_weight_scale_inv.shape[1]
    if ep % split:
        return f"TPU_ROUTING_MOE_EXPERT_SPLIT={split} does not divide {ep} EP ranks"
    # Slices keep whole 128-lane columns, and whole scale blocks of w2's input.
    if inter % (128 * split) or (w2_blocks > 1 and w2_blocks % split):
        return (
            f"TPU_ROUTING_MOE_EXPERT_SPLIT={split} does not cut an intermediate "
            f"width of {inter} with {w2_blocks} w2 scale block(s) into whole "
            "128-column slices"
        )
    return None


def _router_refusal(layer) -> str | None:
    """Why the replicated-token op can't pick the layer's experts itself
    (`routing_moe_replicated.Router`), or None: its router must be the one
    moe_routing.select_experts runs as a plain softmax top-k with
    renormalized weights."""
    if moe_routing._SIMULATION_STRATEGY is not None:
        return "routing is simulated"
    if moe_routing._ROUTER_TOPK != "rowmax":
        return f"TPU_MOE_ROUTER_TOPK={moe_routing._ROUTER_TOPK}"
    if layer.custom_routing_function is not None:
        return "the layer has a custom routing function"
    if getattr(layer, "hash_indices_table", None) is not None:
        return "the layer routes by token hash"
    if layer.use_grouped_topk and layer.num_expert_group > 1:
        return "the layer uses grouped top-k"
    if layer.scoring_func != "softmax" or not layer.renormalize:
        return f"scoring {layer.scoring_func}, renormalize={layer.renormalize}"
    if layer.e_score_correction_bias is not None:
        return "the layer has a score correction bias"
    if layer.routed_scaling_factor != 1.0:
        return f"routed scaling factor {layer.routed_scaling_factor}"
    return None


def _refusal(reason: str) -> ValueError:
    return ValueError(
        f"routing_moe can't run this MoE layer: {reason}. "
        "Unset TPU_USE_ROUTING_MOE to use another MoE kernel."
    )


def prebuild_routing_moe(
    layer, activation: str, *, topk_weights_float32: bool = False
) -> Any | None:
    """Build the routing MoE op for one layer, or None if TPU_USE_ROUTING_MOE is
    off. Raises for a layer it can't run rather than falling back to another
    backend. topk_weights_float32: the dtype of the routing weights
    (moe_routing.route's argument), for the op that routes itself.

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
    # tokamax's use_sp=False means every device holds the same tokens, which
    # is so only at DP = 1 without MoE SP. Otherwise each device's rows count
    # as its own: at DP > 1 a TP group's ranks pass the same rows, and each
    # rank's copy is computed.
    moe_config = layer.moe_config
    use_sp = moe_config.dp_size > 1 or moe_config.is_sequence_parallel
    remote_scatter = additional_config_bool(
        get_current_vllm_config_or_none(), MOE_REMOTE_SCATTER_KEY
    )
    # This guards the main op's token layout only: the replicated-token op
    # below runs remote scatter with use_sp=False, which tokamax supports by
    # slicing each shard's routing weights and all-gathering the output.
    if remote_scatter and not use_sp:
        raise _refusal(
            f"additional_config[{MOE_REMOTE_SCATTER_KEY!r}] needs each device to "
            "hold its own tokens (TPU_MOE_SEQUENCE_PARALLEL or DP > 1)"
        )

    split = envs.TPU_ROUTING_MOE_EXPERT_SPLIT
    reason = _split_refusal(layer, ep, split)
    if reason is not None:
        raise _refusal(reason)

    order = None if tuple(order) == tuple(range(ep)) else tuple(order)
    replicated_op = routed_op = routed_shared_op = build_shared = None
    # Expert balancing (routing_moe_eplb) moves the experts of layers whose
    # replicated-token op routes; every op of such a layer counts the weight
    # slices each call streams.
    count_streams = False
    if moe_config.is_sequence_parallel and envs.TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS:
        if moe_config.dp_size > 1:
            raise _refusal(
                "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS needs DP = 1, where every "
                "rank of the EP group can hold the same tokens"
            )
        staged = remote_scatter and _staged_gather_ok(mesh)
        reason = _router_refusal(layer)
        count_streams = (
            envs.TPU_ROUTING_MOE_EPLB_STEPS > 0
            and reason is None
            and order is None
            and _swappable(ep, split)
            and layer.global_num_experts % routing_moe_replicated.LANES == 0
        )
        replicated_op = _build_op(
            mesh,
            activation,
            order,
            remote_scatter,
            False,
            staged,
            split=split,
            count_streams=count_streams,
        )
        if reason is None and order is None:
            router = routing_moe_replicated.Router(
                topk=layer.moe_config.experts_per_token,
                weights_dtype=jnp.float32 if topk_weights_float32 else jnp.bfloat16,
            )
            routed_op = _build_op(
                mesh,
                activation,
                order,
                remote_scatter,
                False,
                staged,
                split=split,
                router=router,
                count_streams=count_streams,
            )
            # Kept only for a layer whose shared expert it can run (the MoE
            # runner's arm_shared_experts).
            if staged and envs.TPU_ROUTING_MOE_SHARED_EXPERT:
                build_shared = functools.partial(
                    _build_op,
                    mesh,
                    activation,
                    order,
                    remote_scatter,
                    False,
                    staged,
                    split=split,
                    router=router,
                    shared_expert=True,
                    count_streams=count_streams,
                )
                routed_shared_op = build_shared()
        else:
            logger.info_once(
                "[MoE]: replicated-token routing_moe takes picked experts: %s.",
                reason or "the EP ranks are not in mesh order",
            )
    setattr(layer, ROUTING_MOE_REPLICATED_OP_ATTR, replicated_op)
    setattr(layer, ROUTING_MOE_ROUTED_OP_ATTR, routed_op)
    setattr(layer, ROUTING_MOE_ROUTED_SHARED_OP_ATTR, routed_shared_op)
    setattr(layer, _SHARED_BUILD_ATTR, build_shared)

    layer.register_buffer(
        ROUTING_MOE_EP_SHARD_IDX_ATTR,
        torch.tensor(
            [ep_mesh_index()], dtype=torch.int32, device=layer.w13_weight.device
        ),
        persistent=False,
    )
    if split > 1:
        _split_layer_experts(layer, mesh, split)
    if count_streams:
        routing_moe_eplb.register_counts(
            layer,
            routing_moe_eplb.new_counts(
                layer.global_num_experts, layer.w13_weight.device
            ),
            0,
        )
    elif envs.TPU_ROUTING_MOE_EPLB_STEPS > 0:
        logger.info_once(
            "[MoE]: TPU_ROUTING_MOE_EPLB_STEPS leaves the experts of layers in "
            "place whose replicated-token op does not route itself, whose EP "
            "ranks are not in mesh order, whose device group count is not a "
            "power of two or whose expert count is not a multiple of %d.",
            routing_moe_replicated.LANES,
        )
    logger.info_once(
        "[MoE]: routing_moe over %d devices, %d experts each in %d slice(s), "
        "%s tokens; %s scatter.",
        ep,
        local_experts,
        split,
        "per-device" if use_sp else "replicated",
        "remote" if remote_scatter else "default",
    )
    return _build_op(
        mesh,
        activation,
        order,
        remote_scatter,
        use_sp,
        split=split,
        count_streams=count_streams,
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
    scales [E, blocks, 1, N] (with expert slices, [S * E, H, 2I / S] and
    [S * E, I / S, H]; the op expands topk_ids to the slices). Returns this
    rank's [tokens, hidden].
    """

    if _replicated_tokens:
        op = getattr(layer, ROUTING_MOE_REPLICATED_OP_ATTR)
        if op is None:
            raise RuntimeError(
                "routing_moe: replicated tokens need "
                "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS at weight load"
            )
        sharded_tokens = False
    else:
        op = getattr(owner, ROUTING_MOE_OP_ATTR)
        sharded_tokens = layer.moe_config.is_sequence_parallel
    # Zero out the weights of padded tokens so the kernel can skip them.
    if envs.TPU_MOE_SKIP_PADDED_TOKENS:
        topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
            topk_ids,
            topk_weights,
            is_local_tensor=True,
            is_sequence_parallel=sharded_tokens,
        )
    counts = routing_moe_eplb.counted_operands(layer)
    out = op(
        hidden_states,
        topk_weights,
        topk_ids.to(torch.int32),
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        getattr(layer, ROUTING_MOE_EP_SHARD_IDX_ATTR),
        *counts,
    )
    return routing_moe_eplb.keep_counts(layer, out)


def routes_in_op(layer) -> bool:
    """Whether `routing_moe_from_logits` runs this layer now: replicated
    tokens, an op that routes (`_router_refusal`), and no routed-experts
    capture, which reads the picks."""
    return (
        _replicated_tokens
        and getattr(layer, ROUTING_MOE_ROUTED_OP_ATTR, None) is not None
        and layer.capture_fn is None
    )


# The layer attribute holding the routed shared op's builder, which takes the
# next layer's input norm's epsilon (`arm_shared_expert_norm`), and the one
# holding {epsilon: that op}.
_SHARED_BUILD_ATTR = "_routing_moe_shared_build"
ROUTING_MOE_SHARED_NORM_OPS_ATTR = "_routing_moe_shared_norm_ops"


@dataclasses.dataclass(frozen=True)
class SharedExpert:
    """A replicated shared expert (vLLM's Qwen2MoeMLP) as the routed shared op
    takes it: the per-token gate sigmoid(shared_expert_gate(x)) [tokens, 1]
    bf16 (or on every lane of [tokens, 128]), gate_up's FP8 weight [hidden, 2I]
    (gate | up columns) and gmm_v2 block scales [1, hidden / 512, 1, 2I], and
    down's bf16 weight [I, hidden]."""

    gate: torch.Tensor
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    # With the residual [tokens, hidden] and the next layer's input norm (a
    # Gemma RMS norm armed by `arm_shared_expert_norm`), the op returns that
    # layer's input: (residual + the MoE output, its norm).
    residual: torch.Tensor | None = None
    norm_weight: torch.Tensor | None = None
    norm_eps: float | None = None


# The layer attribute holding the most tokens whose replicated-token bucket
# fits the shared expert beside the staged gather (`arm_shared_expert`).
ROUTING_MOE_SHARED_MAX_TOKENS_ATTR = "_routing_moe_shared_max_tokens"


def _ep_and_split(layer) -> tuple[int, int]:
    split = getattr(layer, _EXPERT_SPLIT_ATTR, 1)
    return layer.global_num_experts * split // layer.w13_weight.shape[0], split


def arm_shared_expert(layer, hidden: int, shared_intermediate: int) -> bool:
    """Let the layer's routed shared op run a shared expert of
    `shared_intermediate` in the replicated-token buckets whose staged gather,
    with the expert beside it, fits VMEM (both fits taken with a staging copy,
    as for ranks not in mesh order; both grow with the tokens). Records the
    most such tokens; False (and the op dropped) when no bucket fits. At
    weight load: the fits are not computed under torch.compile."""
    if getattr(
        layer, ROUTING_MOE_ROUTED_SHARED_OP_ATTR, None
    ) is None or not routing_moe_replicated.routed_supported(
        jnp.bfloat16, layer.global_num_experts
    ):
        drop_shared_expert_op(layer)
        return False
    ep, split = _ep_and_split(layer)
    fit = [
        t
        for t in range(ep, routing_moe_replicated._MAX_TOKENS + 1, ep)
        if staged_tp32.all_gather_fits((t // ep, hidden), jnp.bfloat16, ())
        and routing_moe_replicated.shared_expert_fits(
            t,
            hidden,
            shared_intermediate,
            ep,
            layer.moe_config.experts_per_token * split,
        )
    ]
    if not fit:
        drop_shared_expert_op(layer)
        return False
    setattr(layer, ROUTING_MOE_SHARED_MAX_TOKENS_ATTR, max(fit))
    return True


def shared_expert_in_op(layer, hidden_states: torch.Tensor) -> bool:
    """Whether this replicated-token bucket runs the layer's shared expert in
    its routing MoE op: the op is armed for the layer (`arm_shared_expert`),
    routes now (`routes_in_op`), and the bucket's kernel routes and
    all-gathers on staged_tp32 (`_moe_fn`) with the expert beside it and its
    combine takes the bucket. Plain integer arithmetic: asked under
    torch.compile."""
    max_tokens = getattr(layer, ROUTING_MOE_SHARED_MAX_TOKENS_ATTR, 0)
    if not max_tokens or not routes_in_op(layer):
        return False
    ep, split = _ep_and_split(layer)
    num_tokens = hidden_states.shape[0]
    # The runner's gate gives bf16 logits (the MoE runner's arming checks
    # it), which routed_supported takes (arm_shared_expert).
    return (
        num_tokens <= max_tokens
        and routing_moe_replicated.shared_expert_combines(num_tokens, ep)
        and routing_moe_replicated.supported(
            num_tokens,
            layer.moe_config.experts_per_token,
            layer.global_num_experts,
            ep,
            split,
        )
    )


def drop_shared_expert_op(layer) -> None:
    """The layer's shared expert stays on the MoE runner."""
    setattr(layer, ROUTING_MOE_ROUTED_SHARED_OP_ATTR, None)
    setattr(layer, ROUTING_MOE_SHARED_MAX_TOKENS_ATTR, 0)
    setattr(layer, ROUTING_MOE_SHARED_NORM_OPS_ATTR, None)


def shared_expert_norm_max_tokens(layer, hidden: int, shared_intermediate: int) -> int:
    """The most replicated tokens, up to the shared expert's own bound
    (`arm_shared_expert`), whose bucket fits the shared expert and the next
    layer's input norm beside the staged gather. At weight load."""
    ep, split = _ep_and_split(layer)
    max_tokens = getattr(layer, ROUTING_MOE_SHARED_MAX_TOKENS_ATTR, 0)
    fit = [
        t
        for t in range(ep, max_tokens + 1, ep)
        if routing_moe_replicated.shared_expert_fits(
            t,
            hidden,
            shared_intermediate,
            ep,
            layer.moe_config.experts_per_token * split,
            next_norm=True,
        )
    ]
    return max(fit, default=0)


def arm_shared_expert_norm(layer, eps: float) -> None:
    """Build the layer's routed shared op variant that also runs the next
    layer's input norm of epsilon `eps` (`SharedExpert`). At weight load, on a
    layer armed for the shared expert."""
    build = getattr(layer, _SHARED_BUILD_ATTR, None)
    if build is None or getattr(layer, ROUTING_MOE_ROUTED_SHARED_OP_ATTR) is None:
        raise RuntimeError("arm_shared_expert_norm: the layer has no routed shared op")
    ops = dict(getattr(layer, ROUTING_MOE_SHARED_NORM_OPS_ATTR, None) or {})
    if eps not in ops:
        ops[eps] = build(norm_eps=float(eps))
    setattr(layer, ROUTING_MOE_SHARED_NORM_OPS_ATTR, ops)


def padding_mask(num_tokens: int, device, suffix: bool = False) -> torch.Tensor:
    """The replicated tokens' bool padding mask `routing_moe_from_logits`
    passes its op: the step's padding rows with TPU_MOE_SKIP_PADDED_TOKENS,
    else none. suffix: the reader takes it for a suffix of rows (a valid-row
    count), which the padding of a row selection
    (`token_padding.padding_of_rows`) is not: refused."""
    if (
        suffix
        and envs.TPU_MOE_SKIP_PADDED_TOKENS
        and isinstance(token_padding._padding_state, token_padding._RowSubsetPadding)
    ):
        raise NotImplementedError(
            "routing MoE: the padding of a row selection is not a suffix of rows"
        )
    padding = (
        token_padding.local_padding_mask(num_tokens)
        if envs.TPU_MOE_SKIP_PADDED_TOKENS
        else None
    )
    if padding is None:
        padding = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    return padding


def routing_moe_from_logits(
    layer,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared: SharedExpert | None = None,
) -> torch.Tensor:
    """`routing_moe` for replicated tokens with the router's picks made in
    the op (`routes_in_op`), from router_logits [tokens, experts]: the
    experts moe_routing.route picks, weighted alike up to the last float32
    bits before the weights' rounding (routing_moe_replicated._route). With
    `shared` (admitted by `shared_expert_in_op`), returns routed + gated
    shared expert; with its next norm (`SharedExpert`), that layer's input."""
    if not routes_in_op(layer):
        raise RuntimeError(
            "routing_moe_from_logits: the layer does not route in the op"
        )
    # The shared expert's side counts its valid rows from the mask.
    padding = padding_mask(
        hidden_states.shape[0], hidden_states.device, suffix=shared is not None
    )
    if shared is None:
        op, extra = getattr(layer, ROUTING_MOE_ROUTED_OP_ATTR), ()
    else:
        op = getattr(layer, ROUTING_MOE_ROUTED_SHARED_OP_ATTR)
        extra = (shared.gate, shared.w13, shared.w13_scale, shared.w2)
        if shared.norm_eps is not None:
            op = getattr(layer, ROUTING_MOE_SHARED_NORM_OPS_ATTR)[shared.norm_eps]
            extra = (*extra, shared.residual, shared.norm_weight)
    out = op(
        hidden_states,
        router_logits,
        padding,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        getattr(layer, ROUTING_MOE_EP_SHARD_IDX_ATTR),
        *routing_moe_eplb.counted_operands(layer),
        *extra,
    )
    return routing_moe_eplb.keep_counts(layer, out)
