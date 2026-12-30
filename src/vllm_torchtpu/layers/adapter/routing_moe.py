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
results, and remote scatter is refused.

The experts are picked before the op by the shared router
(moe_routing.route). The whole layer is one op over the EP mesh that takes
this rank's tokens and returns this rank's tokens, built at weight load.
"""

import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import PartitionSpec
from tokamax._src.ops.experimental.routing_moe.combine import kernel as tk_combine
from tokamax._src.ops.experimental.routing_moe.common import arg as tk_arg
from tokamax._src.ops.experimental.routing_moe.common import (
    extended_tpu_info as tk_extended_tpu_info,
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
    routing_moe_gmm_vmem_fraction,
)
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    ep_rank_order,
)
from vllm_torchtpu.kernels import routing_moe_replicated
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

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
    out = []
    for g_idx in relabel:
        m, j = divmod(g_idx, local_experts)
        group, q = divmod(m, split)
        base = group * split
        slot = q * local_experts + j
        out.append([(base + h) * split * local_experts + slot for h in range(split)])
    return out


def _expand_split_routing(
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    mesh_expert_order: tuple[int, ...] | None,
    num_w1_experts: int,
    ep: int,
    split: int,
) -> tuple[jax.Array, jax.Array]:
    """Relabel (and when split > 1, expand) global topk_ids to kernel slots."""
    if split > 1:
        table = _slice_table(
            mesh_expert_order, num_w1_experts // (ep * split), ep, split
        )
        topk_ids = jnp.asarray(table, jnp.int32)[topk_ids]
        topk_weights = jnp.broadcast_to(
            topk_weights[..., None], topk_ids.shape
        ).reshape(topk_ids.shape[0], -1)
        return topk_weights, topk_ids.reshape(topk_ids.shape[0], -1)
    if mesh_expert_order is not None:
        relabel = _relabel_table(mesh_expert_order, num_w1_experts // ep)
        topk_ids = jnp.asarray(relabel, jnp.int32)[topk_ids]
    return topk_weights, topk_ids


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


_DECODE_TILE_K2 = 256


def _gmm_plan_for_call(
    base_gmm_plan: Any | None,
    *,
    num_tokens: int,
    topk: int,
    num_experts: int,
    intermediate_size: int,
    remote_scatter: bool,
    split: int = 1,
    small_row_buckets: bool = False,
) -> Any | None:
    """Optionally attach small-row decode buckets and `tile_k2` to `gmm_plan`.

    Controlled by `TPU_RMOE_GMM_SMALL_ROW_BUCKETS` (default False). Floors
    `tile_m` at 16 to avoid inflating small decode buckets (e.g. T=16), and
    sets `tile_k2=256` on remote-scatter decode tiles (`tile_m < 128`) whose
    intermediate width meets the measured cutoff (`>= 2048`, or `>= 1024` when
    `split > 1`) and is divisible by 256.
    """
    if not small_row_buckets:
        return base_gmm_plan
    if not (
        isinstance(num_tokens, int)
        and isinstance(topk, int)
        and isinstance(num_experts, int)
        and num_experts > 0
        and isinstance(intermediate_size, int)
    ):
        return base_gmm_plan
    rows_per_expert = num_tokens * topk / num_experts
    if rows_per_expert >= 64:
        return base_gmm_plan
    bucket = 32 if rows_per_expert < 16 else 64
    tile_m = min(2 * bucket, max(16, -(-num_tokens // 16) * 16))
    if split > 1:
        # Cap expert-slice tiles at intermediate_size // 16.
        tile_m = min(tile_m, max(bucket, intermediate_size // 16))
    fields: dict[str, Any] = {
        "tile_m": tile_m,
        "bucket_base": min(bucket, tile_m),
    }
    measured = intermediate_size >= 2048 or (split > 1 and intermediate_size >= 1024)
    if (
        remote_scatter
        and measured
        and tile_m < 128
        and intermediate_size % _DECODE_TILE_K2 == 0
    ):
        fields["tile_k2"] = _DECODE_TILE_K2
    if base_gmm_plan is None:
        return tk_gmm_plan.RoutingGmmPlan(**fields)
    return dataclasses.replace(base_gmm_plan, **fields)


def _tk_packed_gather():
    """Import tokamax's packed_gather on demand for TPU_MOE_SP_LOCAL_EXPERT_COUNTS."""
    try:
        from tokamax._src.ops.experimental.routing_moe.collective import packed_gather
    except ImportError as exc:
        raise ImportError(
            "TPU_MOE_SP_LOCAL_EXPERT_COUNTS requires "
            "tokamax._src.ops.experimental.routing_moe.collective.packed_gather, "
            "which is unavailable in this tokamax version."
        ) from exc
    return packed_gather


# Workaround copied from tokamax's `routing_moe` / `_routing_moe_local`
# (`tokamax/_src/ops/experimental/routing_moe/layer/modular.py`, pinned at
# 0.0.20.dev20261218) for `use_sp=True, remote_scatter=True, tp_axis=None,
# reduce_output=True` (`output_collective == NONE`). Changes Step 3/4 to
# compute per-rank expert counts locally and gather them alongside `topk_ids`
# when `rows * topk >= num_experts` instead of a global `one_hot` sum.
# TODO(hmhsu): Upstream the packed-counts option to tokamax and remove this
# copy once it lands in the pinned tokamax release.
def _sp_routing_moe(
    x: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    ep_shard_idx: jax.Array | None,
    *,
    mesh,
    spec,
    plan,
    is_stable_sort: bool = True,
) -> jax.Array:
    """Token-sharded remote scatter with per-rank expert counts gathered
    alongside the picks. Falls back to global one-hot when a rank holds fewer
    picks than expert groups (`rows * topk < num_experts`)."""
    tk_packed_gather = _tk_packed_gather()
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
            tpu_info=tk_extended_tpu_info.get_extended_tpu_info(mesh=mesh),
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
            flat,
            jnp.arange(flat.size, dtype=jnp.int32),
            is_stable=is_stable_sort,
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
        return tk_combine.output_reduce_unpack(
            rows_out, topk_weights, plan=cfg.plan.combine_plan
        )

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
    moe_plan,
    mesh_expert_order: tuple[int, ...] | None,
    *,
    split: int = 1,
    sp_local_expert_counts: bool = False,
    small_row_buckets: bool = False,
):
    """The JAX function _build_op exports, on global operands laid out by
    spec's partition specs."""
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
        topk_weights, topk_ids = _expand_split_routing(
            topk_weights, topk_ids, mesh_expert_order, w1.shape[0], ep, split
        )
        is_remote = bool(moe_plan is not None and moe_plan.remote_scatter)
        num_tokens = x.shape[0]
        use_replicated_dispatch = (
            is_remote
            and not spec.use_sp
            and envs.TPU_ROUTING_MOE_REPLICATED_DISPATCH
            and split == 1
            and not spec.tp_axis
            and spec.reduce_output
            and isinstance(num_tokens, int)
            and not (
                moe_plan is not None
                and moe_plan.gmm_plan is not None
                and moe_plan.gmm_plan.live_group_walk
            )
            and routing_moe_replicated.supported(
                num_tokens, topk_ids.shape[1], w1.shape[0], ep
            )
        )
        base_gmm = None if moe_plan is None else moe_plan.gmm_plan
        call_gmm_plan = _gmm_plan_for_call(
            base_gmm,
            num_tokens=num_tokens,
            topk=topk_ids.shape[1],
            num_experts=w1.shape[0],
            intermediate_size=w2.shape[1],
            remote_scatter=(
                use_replicated_dispatch
                if (is_remote and not spec.use_sp)
                else is_remote
            ),
            split=split,
            small_row_buckets=small_row_buckets,
        )
        if call_gmm_plan is base_gmm:
            plan = moe_plan
        elif moe_plan is None:
            plan = tk_plan.RoutingMoEPlan(gmm_plan=call_gmm_plan)
        else:
            plan = dataclasses.replace(moe_plan, gmm_plan=call_gmm_plan)
        if use_replicated_dispatch and plan is not None:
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
                plan=plan,
            )
        if is_remote and not spec.use_sp:
            # Shapes outside replicated dispatch fall back to local mode so
            # non-divisible, prefill, or symbolic token buckets stay valid.
            plan = (
                None
                if call_gmm_plan is None
                else tk_plan.RoutingMoEPlan(gmm_plan=call_gmm_plan)
            )
        if (
            sp_local_expert_counts
            and spec.use_sp
            and plan is not None
            and plan.remote_scatter
        ):
            return _sp_routing_moe(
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
                plan=plan,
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
            plan=plan,
            ep_shard_idx=ep_shard_idx,
        )

    return moe


def _moe_plan(remote_scatter: bool, vmem_fraction: float | None):
    """The kernel's plan: remote scatter and the routing_gmm VMEM budget when
    asked for, None to leave every choice to tokamax."""
    gmm_plan = (
        None
        if vmem_fraction is None
        else tk_gmm_plan.RoutingGmmPlan(vmem_usage_fraction=vmem_fraction)
    )
    if not remote_scatter and gmm_plan is None:
        return None
    return tk_plan.RoutingMoEPlan(
        remote_scatter=True if remote_scatter else None, gmm_plan=gmm_plan
    )


def _split_experts_fn(mesh, split: int):
    """Turn each mesh index's whole experts into its group's slices."""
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
        n = a.shape[1] // split
        return a if a.shape[1] == 1 else a[:, h * n : (h + 1) * n]

    def exchange(slices: jax.Array, member: jax.Array) -> jax.Array:
        out = jnp.zeros_like(slices)
        for shift in range(split):
            send = jax.lax.dynamic_index_in_dim(
                slices, (member + shift) % split, keepdims=False
            )
            if shift:
                send = jax.lax.ppermute(
                    send,
                    EP_AXIS_NAME,
                    perm=[(m, m - m % split + (m + shift) % split) for m in range(ep)],
                )
            out = jax.lax.dynamic_update_index_in_dim(
                out, send, (member - shift) % split, 0
            )
        return out.reshape(-1, *out.shape[2:])

    def local(w13, w2, w13_scale, w2_scale, ep_shard_idx):
        member = ep_shard_idx[0] % split

        def slice_and_exchange(a: jax.Array, cut) -> jax.Array:
            return exchange(jnp.stack([cut(a, h) for h in range(split)]), member)

        return (
            slice_and_exchange(w13, gate_up_cols),
            slice_and_exchange(w2, rows),
            slice_and_exchange(w13_scale, gate_up_cols),
            slice_and_exchange(w2_scale, rows),
        )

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


_EXPERT_SPLIT_ATTR = "_routing_moe_expert_split"


def _layer_scales(layer):
    # FP8 layers expose *_weight_scale_inv; NVFP4 layers expose *_weight_scale.
    w13_scale = getattr(layer, "w13_weight_scale_inv", None)
    w2_scale = getattr(layer, "w2_weight_scale_inv", None)
    if w13_scale is None or w2_scale is None:
        return layer.w13_weight_scale, layer.w2_weight_scale
    return w13_scale, w2_scale


def _split_layer_experts(layer, mesh, split: int) -> None:
    """Replace the layer's whole experts by its group's expert slices once."""
    if getattr(layer, _EXPERT_SPLIT_ATTR, 1) != 1:
        raise RuntimeError("the layer's experts are already served in slices")
    op = _build_split_op(mesh, split)
    w13_scale, w2_scale = _layer_scales(layer)
    params = (layer.w13_weight, layer.w2_weight, w13_scale, w2_scale)
    outs = op(*params, getattr(layer, ROUTING_MOE_EP_SHARD_IDX_ATTR))
    if layer.w13_weight.device.type == "tpu":
        # Materialize the split copies before rebinding .data so the pre-split
        # weights are released immediately rather than accumulating lazily.
        synchronize_tensors(list(outs))
    for param, out in zip(params, outs, strict=True):
        param.data = out
    setattr(layer, _EXPERT_SPLIT_ATTR, split)


def _split_refusal(layer, ep: int, split: int) -> str | None:
    """Why the layer's experts can't be served in `split` slices, or None."""
    if split < 1:
        return f"TPU_ROUTING_MOE_EXPERT_SPLIT={split} is not a slice count"
    if split == 1:
        return None
    w13_scale = getattr(layer, "w13_weight_scale_inv", None)
    w2_scale = getattr(layer, "w2_weight_scale_inv", None)
    if w13_scale is None or w2_scale is None:
        return (
            f"TPU_ROUTING_MOE_EXPERT_SPLIT={split} requires FP8 MoE layers "
            "with w13_weight_scale_inv and w2_weight_scale_inv"
        )
    inter = layer.w2_weight.shape[1]
    w2_blocks = w2_scale.shape[1]
    if ep % split:
        return f"TPU_ROUTING_MOE_EXPERT_SPLIT={split} does not divide {ep} EP ranks"
    if (
        inter % (128 * split)
        or (w2_blocks > 1 and w2_blocks % split)
        or layer.w13_weight.shape[-1] % (2 * split)
        or w13_scale.shape[-1] % (2 * split)
    ):
        return (
            f"TPU_ROUTING_MOE_EXPERT_SPLIT={split} does not cut an intermediate "
            f"width of {inter} with {w2_blocks} w2 scale block(s) into whole "
            "128-column slices"
        )
    return None


@functools.cache
def _build_op(
    mesh,
    activation: str,
    mesh_expert_order: tuple[int, ...] | None,
    remote_scatter: bool,
    use_sp: bool,
    vmem_fraction: float | None,
    split: int = 1,
    sp_local_expert_counts: bool = False,
    small_row_buckets: bool | None = None,
):
    if small_row_buckets is None:
        small_row_buckets = envs.TPU_RMOE_GMM_SMALL_ROW_BUCKETS
    moe_plan = _moe_plan(remote_scatter, vmem_fraction)
    spec = _moe_spec(mesh, activation, use_sp)
    # A distinct name per configuration (the mesh and the expert order are the
    # process's EP group's): ops registered under one name share a dispatch
    # entry.
    scatter = "remote" if remote_scatter else "local"
    tokens = "sp" if use_sp else "replicated"
    # An op name can't hold "." or "-": 0.8 reads "_vmem0p8".
    vmem = (
        ""
        if vmem_fraction is None
        else "_vmem" + repr(vmem_fraction).replace(".", "p").replace("-", "m")
    )
    slices = f"_split{split}" if split > 1 else ""
    sp_counts = "_spcounts" if sp_local_expert_counts else ""
    small_buckets = "_smallbuckets" if small_row_buckets else ""
    op = pallas.jax_op(
        (
            f"{ROUTING_MOE_OP_NAME}_{activation}_{scatter}_{tokens}"
            f"{vmem}{slices}{sp_counts}{small_buckets}"
        ),
        _moe_fn(
            mesh,
            spec,
            moe_plan,
            mesh_expert_order,
            split=split,
            sp_local_expert_counts=sp_local_expert_counts,
            small_row_buckets=small_row_buckets,
        ),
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
    vllm_config = get_current_vllm_config_or_none()
    remote_scatter = additional_config_bool(vllm_config, MOE_REMOTE_SCATTER_KEY)
    vmem_fraction = routing_moe_gmm_vmem_fraction(vllm_config)
    replicated_dispatch = (
        remote_scatter and not use_sp and envs.TPU_ROUTING_MOE_REPLICATED_DISPATCH
    )
    if remote_scatter and not use_sp and not replicated_dispatch:
        raise _refusal(
            f"additional_config[{MOE_REMOTE_SCATTER_KEY!r}] needs each device to "
            "hold its own tokens (TPU_MOE_SEQUENCE_PARALLEL or DP > 1)"
        )
    split = envs.TPU_ROUTING_MOE_EXPERT_SPLIT
    sp_local_expert_counts = envs.TPU_MOE_SP_LOCAL_EXPERT_COUNTS
    small_row_buckets = envs.TPU_RMOE_GMM_SMALL_ROW_BUCKETS
    split_reason = _split_refusal(layer, ep, split)
    if split_reason is not None:
        raise _refusal(split_reason)
    if sp_local_expert_counts and use_sp and remote_scatter:
        _tk_packed_gather()

    layer.register_buffer(
        ROUTING_MOE_EP_SHARD_IDX_ATTR,
        torch.tensor(
            [ep_mesh_index()], dtype=torch.int32, device=layer.w13_weight.device
        ),
        persistent=False,
    )
    if split > 1:
        _split_layer_experts(layer, mesh, split)
    order = tuple(order)
    logger.info_once(
        "[MoE]: routing_moe over %d devices, %d experts each, %s tokens; %s "
        "scatter; routing_gmm VMEM fraction %s.",
        ep,
        local_experts,
        "per-device" if use_sp else "replicated",
        "remote" if remote_scatter else "default",
        "default" if vmem_fraction is None else vmem_fraction,
    )
    return _build_op(
        mesh,
        activation,
        None if order == tuple(range(ep)) else order,
        remote_scatter,
        use_sp,
        vmem_fraction,
        split=split,
        sp_local_expert_counts=sp_local_expert_counts,
        small_row_buckets=small_row_buckets,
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

    # Zero out the weights of padded tokens so the kernel can skip them.
    if envs.TPU_MOE_SKIP_PADDED_TOKENS:
        topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
            topk_ids,
            topk_weights,
            is_local_tensor=True,
            is_sequence_parallel=layer.moe_config.is_sequence_parallel,
        )
    op = getattr(owner, ROUTING_MOE_OP_ATTR)
    w13_scale, w2_scale = _layer_scales(layer)
    return op(
        hidden_states,
        topk_weights,
        topk_ids.to(torch.int32),
        layer.w13_weight,
        layer.w2_weight,
        w13_scale,
        w2_scale,
        getattr(layer, ROUTING_MOE_EP_SHARD_IDX_ATTR),
    )
