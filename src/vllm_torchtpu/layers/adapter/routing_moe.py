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
(moe_routing.route). The whole layer is one op over the EP mesh that takes
this rank's tokens and returns this rank's tokens, built at weight load.
"""

import contextlib
import dataclasses
import functools
from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp
import torch
from tokamax._src.ops.experimental.routing_moe.common import arg as tk_arg
from tokamax._src.ops.experimental.routing_moe.common import (
    extended_tpu_info as tk_tpu_info,
)
from tokamax._src.ops.experimental.routing_moe.common import spec as tk_spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as tk_gmm_plan
from tokamax._src.ops.experimental.routing_moe.layer import config as tk_config
from tokamax._src.ops.experimental.routing_moe.layer import modular as tk_modular
from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as tk_moe_spec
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
from vllm_torchtpu.kernels import routing_moe_replicated
from vllm_torchtpu.kernels.collectives import staged_tp32
from vllm_torchtpu.layers.adapter import token_padding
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

# Set while tracing a layer whose tokens are on every rank (see module doc).
_replicated_tokens = False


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


def _moe_fn(
    mesh,
    spec,
    remote_scatter: bool,
    mesh_expert_order: tuple[int, ...] | None,
    gather_layout=None,
):
    """The JAX function _build_op exports, on global operands laid out by
    spec's partition specs. gather_layout: staged_tp32.layout of the mesh,
    for a replicated-token op with remote scatter whose output all-gather
    runs on staged_tp32."""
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
        if mesh_expert_order is not None:
            relabel = _relabel_table(mesh_expert_order, w1.shape[0] // ep)
            topk_ids = jnp.asarray(relabel, jnp.int32)[topk_ids]
        # Shapes are static here, so each compiled token bucket gets its plan.
        moe_plan = _moe_plan(
            remote_scatter,
            num_tokens=x.shape[0],
            topk=topk_ids.shape[1],
            num_experts=w1.shape[0],
            intermediate_size=w2.shape[1],
        )
        # A bucket whose gather does not fit staged_tp32's VMEM keeps XLA's.
        rows_per_rank = (x.shape[0] // ep, x.shape[1])
        staged_layout = (
            gather_layout
            if gather_layout is not None
            and staged_tp32.all_gather_fits(rows_per_rank, x.dtype, gather_layout[1])
            else None
        )
        if (
            remote_scatter
            and not spec.use_sp
            and routing_moe_replicated.supported(
                x.shape[0], topk_ids.shape[1], w1.shape[0], ep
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
            )
        if staged_layout is not None:
            return _replicated_routing_moe_staged(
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
            activation=spec.activation,
            tp_axis=spec.tp_axis,
            ep_axis=spec.ep_axis,
            use_sp=spec.use_sp,
            reduce_output=spec.reduce_output,
            plan=moe_plan,
            ep_shard_idx=ep_shard_idx,
        )

    return moe


# Width of the intermediate (w2 input) slices routing_gmm streams per step.
_GMM_TILE_K2 = 256


def _gmm_plan(
    num_tokens: int,
    topk: int,
    num_experts: int,
    intermediate_size: int,
    remote_scatter: bool,
) -> tk_gmm_plan.RoutingGmmPlan:
    """routing_gmm's row tiling for one call.

    routing_gmm computes each expert's rows in buckets of `bucket_base` rows up
    to `tile_m` and streams the expert's weights once per tile. tokamax's
    planner keeps tile_m at or above the intermediate width / 16 with a single
    bucket, so with wide experts every expert computes 128 rows however few it
    holds, and with FP8 weights that compute outlasts the expert's weight DMA.
    Two buckets sized to the rows an expert expects keep the DMA the bound:
    32/64-row buckets when experts expect under 16 rows (decode: one 32-row
    bucket covers the Poisson tail of a few rows), 64/128 up to 64 rows (a
    2048-token chunk with top-10 of 512 experts expects 40), so an expert of up to
    128 rows still streams its weights once. Above that tokamax's own
    multi-bucket tiling applies. Measured on 2048-wide FP8 experts on tpu7x.
    """
    rows_per_expert = num_tokens * topk / num_experts
    fields = {}
    if rows_per_expert < 64:
        bucket = 32 if rows_per_expert < 16 else 64
        # Whole pairs of 8-row sublanes, and at least 32 rows: below that
        # tokamax switches the down projection's input to bf16.
        tile_m = min(2 * bucket, max(32, -(-num_tokens // 16) * 16))
        fields = dict(tile_m=tile_m, bucket_base=min(bucket, tile_m))
    # Measured on 2048-wide experts; narrower ones keep tokamax's choice.
    sliceable = intermediate_size >= 2048 and intermediate_size % _GMM_TILE_K2 == 0
    # Measured with remote scatter and our row tiles only: local mode, which
    # tokamax keeps unsliced by design, and its own tilings are left alone.
    # Decode tiles only: with 128-row tiles slicing gave no step gain.
    if remote_scatter and sliceable and "tile_m" in fields and fields["tile_m"] < 128:
        # Thinner weight slices: a shorter pipeline fill and drain per call.
        fields["tile_k2"] = _GMM_TILE_K2
    return tk_gmm_plan.RoutingGmmPlan(
        vmem_usage_fraction=envs.RMOE_GMM_VMEM_USAGE_FRACTION, **fields
    )


def _moe_plan(
    remote_scatter: bool,
    *,
    num_tokens: int,
    topk: int,
    num_experts: int,
    intermediate_size: int,
):
    """The kernel's plan: remote scatter when asked for, and routing_gmm's
    row tiling (`_gmm_plan`)."""
    return tk_plan.RoutingMoEPlan(
        remote_scatter=True if remote_scatter else None,
        gmm_plan=_gmm_plan(
            num_tokens, topk, num_experts, intermediate_size, remote_scatter
        ),
    )


@functools.cache
def _build_op(
    mesh,
    activation: str,
    mesh_expert_order: tuple[int, ...] | None,
    remote_scatter: bool,
    use_sp: bool,
    staged_gather: bool = False,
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
    op = pallas.jax_op(
        f"{ROUTING_MOE_OP_NAME}_{activation}_{scatter}_{tokens}{gather}",
        _moe_fn(mesh, spec, remote_scatter, mesh_expert_order, gather_layout),
        mesh=mesh,
        input_partition_specs=(
            spec.act_pspec,  # x
            spec.act_pspec,  # topk_weights
            spec.act_pspec,  # topk_ids
            spec.w1_pspec,
            spec.w2_pspec,
            spec.w1_scale_pspec,
            spec.w2_scale_pspec,
            spec.ep_shard_idx_pspec,
        ),
        output_partition_specs=spec.out_pspec,
    )

    # The op returns the rows it was given, so the output shape is known
    # without exporting.
    def _fake(x, *_args, **_kwargs):
        return torch.empty_like(x)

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

    order = None if tuple(order) == tuple(range(ep)) else tuple(order)
    replicated_op = None
    if moe_config.is_sequence_parallel and envs.TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS:
        if moe_config.dp_size > 1:
            raise _refusal(
                "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS needs DP = 1, where every "
                "rank of the EP group can hold the same tokens"
            )
        staged = remote_scatter and _staged_gather_ok(mesh)
        replicated_op = _build_op(
            mesh, activation, order, remote_scatter, False, staged
        )
    setattr(layer, ROUTING_MOE_REPLICATED_OP_ATTR, replicated_op)

    layer.register_buffer(
        ROUTING_MOE_EP_SHARD_IDX_ATTR,
        torch.tensor(
            [ep_mesh_index()], dtype=torch.int32, device=layer.w13_weight.device
        ),
        persistent=False,
    )
    logger.info_once(
        "[MoE]: routing_moe over %d devices, %d experts each, %s tokens; %s scatter.",
        ep,
        local_experts,
        "per-device" if use_sp else "replicated",
        "remote" if remote_scatter else "default",
    )
    return _build_op(mesh, activation, order, remote_scatter, use_sp)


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
