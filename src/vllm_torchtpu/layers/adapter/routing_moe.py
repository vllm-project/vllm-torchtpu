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

import functools
from typing import Any

import jax
import jax.numpy as jnp
import torch
from tokamax._src.ops.experimental.routing_moe.common import spec as tk_spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as tk_gmm_plan
from tokamax._src.ops.experimental.routing_moe.layer import modular as tk_modular
from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as tk_moe_spec
from torch.tpu import pallas
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import parallel_state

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
    get_ep_group,
)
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


def routing_moe_supported(owner: Any) -> bool:
    """Whether prebuild_routing_moe armed this layer's quant method."""
    return getattr(owner, ROUTING_MOE_OP_ATTR, None) is not None


def _is_unreduced_overlap_layer(layer) -> bool:
    return bool(
        envs.TPU_ROUTING_MOE_UNREDUCED
        and getattr(layer, "_tpu_routing_moe_unreduced_overlap", False)
    )


def _tp_matches_ep_group(*, expected_size: int) -> bool:
    """True when EP and TP groups exist, have size ``expected_size``, and
    share identical ordered ranks."""
    ep_group = get_ep_group()
    if ep_group is None:
        return False
    try:
        tp_group = parallel_state.get_tp_group()
    except Exception:  # pylint: disable=broad-exception-caught
        return False
    if tp_group is None:
        return False
    ep_ranks = tuple(int(r) for r in ep_group.ranks)
    tp_ranks = tuple(int(r) for r in tp_group.ranks)
    return (
        len(ep_ranks) == expected_size
        and len(tp_ranks) == expected_size
        and ep_ranks == tp_ranks
    )


def unsupported_reason(layer) -> str | None:
    """Why this integration can't run the layer, or None if it can.

    Only what the integration itself doesn't handle; routing is the shared
    router's, and the kernel raises for what it doesn't support.
    """
    if not layer.moe_config.moe_parallel_config.use_ep:
        return "the experts are not expert-parallel"
    if layer.moe_config.pcp_size > 1:
        return "prefill context parallelism isn't wired up here"
    if layer.moe_config.skip_final_all_reduce and not _is_unreduced_overlap_layer(
        layer
    ):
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


def _moe_spec(mesh, activation: str, use_sp: bool, *, reduce_output: bool = True):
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
        reduce_output=reduce_output,
    )


def _moe_fn(mesh, spec, moe_plan, mesh_expert_order: tuple[int, ...] | None):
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
            activation=spec.activation,
            tp_axis=spec.tp_axis,
            ep_axis=spec.ep_axis,
            use_sp=spec.use_sp,
            reduce_output=spec.reduce_output,
            plan=moe_plan,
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


@functools.cache
def _build_op(
    mesh,
    activation: str,
    mesh_expert_order: tuple[int, ...] | None,
    remote_scatter: bool,
    use_sp: bool,
    vmem_fraction: float | None,
    reduce_output: bool = True,
):
    moe_plan = _moe_plan(remote_scatter, vmem_fraction)
    spec = _moe_spec(mesh, activation, use_sp, reduce_output=reduce_output)
    # A distinct name per configuration (the mesh and the expert order are the
    # process's EP group's): ops registered under one name share a dispatch
    # entry.
    scatter = "remote" if remote_scatter else "local"
    tokens = "sp" if use_sp else "replicated"
    reduced = "" if reduce_output else "_unreduced"
    # An op name can't hold "." or "-": 0.8 reads "_vmem0p8".
    vmem = (
        ""
        if vmem_fraction is None
        else "_vmem" + repr(vmem_fraction).replace(".", "p").replace("-", "m")
    )
    op = pallas.jax_op(
        f"{ROUTING_MOE_OP_NAME}_{activation}_{scatter}_{tokens}{reduced}{vmem}",
        _moe_fn(mesh, spec, moe_plan, mesh_expert_order),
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
    unreduced_overlap = _is_unreduced_overlap_layer(layer)
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    if unreduced_overlap:
        if not moe_config.skip_final_all_reduce:
            raise _refusal(
                "TPU_ROUTING_MOE_UNREDUCED requires skip_final_all_reduce=True"
            )
        if not envs.TPU_ATTN_MOE_OVERLAP or envs.USE_MOE_FUSED_EP_KERNEL:
            raise _refusal(
                "TPU_ROUTING_MOE_UNREDUCED requires TPU_ATTN_MOE_OVERLAP=1 with "
                "USE_MOE_FUSED_EP_KERNEL off"
            )
        if remote_scatter:
            raise _refusal(
                "TPU_ROUTING_MOE_UNREDUCED is mutually exclusive with remote scatter"
            )
        if parallel_cfg is None:
            raise _refusal(
                "TPU_ROUTING_MOE_UNREDUCED requires vllm_config.parallel_config "
                "to verify DP=PP=PCP=1 and TP == EP > 1"
            )
        if (
            use_sp
            or moe_config.dp_size != 1
            or moe_config.pcp_size != 1
            or parallel_cfg.data_parallel_size != 1
            or parallel_cfg.pipeline_parallel_size != 1
            or getattr(parallel_cfg, "prefill_context_parallel_size", 1) != 1
        ):
            raise _refusal("TPU_ROUTING_MOE_UNREDUCED requires DP=PP=PCP=1 and SP=0")
        # Under EP, vLLM rewrites moe_config.tp_size to 1; check the real
        # world TP size from parallel_config and the TP/EP process groups.
        tp_size = parallel_cfg.tensor_parallel_size
        if ep <= 1 or tp_size != ep:
            raise _refusal(
                f"TPU_ROUTING_MOE_UNREDUCED requires EP == TP > 1 "
                f"(got ep={ep}, tp={tp_size})"
            )
        if tuple(order) != tuple(range(ep)):
            raise _refusal(
                f"TPU_ROUTING_MOE_UNREDUCED requires identity EP mesh order "
                f"(got {tuple(order)})"
            )
        if not _tp_matches_ep_group(expected_size=ep):
            raise _refusal(
                "TPU_ROUTING_MOE_UNREDUCED requires TP and EP groups to have "
                "identical ordered ranks"
            )
    if remote_scatter and not use_sp:
        raise _refusal(
            f"additional_config[{MOE_REMOTE_SCATTER_KEY!r}] needs each device to "
            "hold its own tokens (TPU_MOE_SEQUENCE_PARALLEL or DP > 1)"
        )

    layer.register_buffer(
        ROUTING_MOE_EP_SHARD_IDX_ATTR,
        torch.tensor(
            [ep_mesh_index()], dtype=torch.int32, device=layer.w13_weight.device
        ),
        persistent=False,
    )
    order = tuple(order)
    scatter_desc = (
        "unreduced-overlap"
        if unreduced_overlap
        else ("remote" if remote_scatter else "default")
    )
    logger.info_once(
        "[MoE]: routing_moe over %d devices, %d experts each, %s tokens; %s "
        "scatter; routing_gmm VMEM fraction %s.",
        ep,
        local_experts,
        "per-device" if use_sp else "replicated",
        scatter_desc,
        "default" if vmem_fraction is None else vmem_fraction,
    )
    if unreduced_overlap:
        if envs.TPU_SUBGROUP_REDUCE_SCATTER:
            from vllm_torchtpu.distributed.subgroup_reduce_scatter import (
                SUPPORTED_SGRS_SIZES,
                build_subgroup_reduce_scatter_op,
            )
            from vllm_torchtpu.models.vllm import qwen3_5_patch

            if ep not in SUPPORTED_SGRS_SIZES:
                raise _refusal(
                    f"TPU_SUBGROUP_REDUCE_SCATTER requires TP=EP in "
                    f"{SUPPORTED_SGRS_SIZES} (got ep={ep})"
                )
            sgrs_mode = envs.TPU_SGRS_MODE
            sgrs_compute_type = envs.TPU_SGRS_COMPUTE_TYPE
            raw_min_tokens = envs.TPU_SGRS_MIN_TOKENS
            sgrs_min_tokens = (
                (
                    1024
                    if (sgrs_mode.startswith("a2a_") or sgrs_mode == "pallas_3d_bf16")
                    else 0
                )
                if raw_min_tokens < 0
                else raw_min_tokens
            )
            rs_op = build_subgroup_reduce_scatter_op(
                mesh,
                EP_AXIS_NAME,
                mode=sgrs_mode,
                compute_type=sgrs_compute_type,
            )
            if rs_op is not None:
                fp8_mode = str(envs.TPU_PALLAS_RS3D_FP8_WIRE or "off").strip().lower()
                fp8_scope = (
                    str(envs.TPU_PALLAS_RS3D_FP8_WIRE_SCOPE or "all").strip().lower()
                )
                rs_attn_op = rs_op
                rs_moe_op = rs_op
                if (
                    sgrs_mode == "pallas_3d_bf16"
                    and fp8_mode != "off"
                    and fp8_scope in ("attn", "moe")
                ):
                    rs_attn_op = (
                        build_subgroup_reduce_scatter_op(
                            mesh,
                            EP_AXIS_NAME,
                            mode=sgrs_mode,
                            compute_type=sgrs_compute_type,
                            fp8_wire_override=(
                                fp8_mode if fp8_scope == "attn" else "off"
                            ),
                        )
                        or rs_op
                    )
                    rs_moe_op = (
                        build_subgroup_reduce_scatter_op(
                            mesh,
                            EP_AXIS_NAME,
                            mode=sgrs_mode,
                            compute_type=sgrs_compute_type,
                            fp8_wire_override=(
                                fp8_mode if fp8_scope == "moe" else "off"
                            ),
                        )
                        or rs_op
                    )
                qwen3_5_patch.set_subgroup_rs_op(
                    rs_op,
                    divisor=ep,
                    min_tokens=sgrs_min_tokens,
                    attn_op=rs_attn_op,
                    moe_op=rs_moe_op,
                )
                if (
                    envs.TPU_PALLAS_RS3D_PURE_PREFILL_GUARD
                    and sgrs_mode == "pallas_3d_bf16"
                    and fp8_mode != "off"
                    and parallel_cfg is not None
                    and parallel_cfg.data_parallel_size == 1
                ):
                    from vllm_torchtpu.distributed.subgroup_reduce_scatter import (
                        build_subgroup_rs_prefill_cond_op,
                    )

                    cond_op = build_subgroup_rs_prefill_cond_op(
                        mesh, EP_AXIS_NAME, wire_mode=fp8_mode
                    )
                    qwen3_5_patch.set_subgroup_rs_prefill_cond_op(
                        cond_op, scope=fp8_scope
                    )
                    if cond_op is not None:
                        rs_bf16 = (
                            build_subgroup_reduce_scatter_op(
                                mesh,
                                EP_AXIS_NAME,
                                mode=sgrs_mode,
                                compute_type=sgrs_compute_type,
                                fp8_wire_override="off",
                            )
                            or rs_op
                        )
                        qwen3_5_patch.set_subgroup_rs_op(
                            rs_bf16,
                            divisor=ep,
                            min_tokens=sgrs_min_tokens,
                            attn_op=(
                                rs_bf16 if fp8_scope in ("all", "attn") else rs_attn_op
                            ),
                            moe_op=(
                                rs_bf16 if fp8_scope in ("all", "moe") else rs_moe_op
                            ),
                        )
                else:
                    qwen3_5_patch.set_subgroup_rs_prefill_cond_op(None)
                if envs.TPU_PALLAS_RS3D_FP8_HBM_INPUT and sgrs_mode == "pallas_3d_bf16":
                    from vllm_torchtpu.distributed.subgroup_reduce_scatter import (
                        build_subgroup_rs_prequant_op,
                    )

                    pq_op, pq_mode = build_subgroup_rs_prequant_op(mesh, EP_AXIS_NAME)
                    qwen3_5_patch.set_subgroup_rs_prequant_op(
                        pq_op,
                        mode=pq_mode,
                        scope=envs.TPU_PALLAS_RS3D_FP8_WIRE_SCOPE,
                    )
                else:
                    qwen3_5_patch.set_subgroup_rs_prequant_op(None)
                if envs.TPU_RS3D_FUSE_SHARED_DOWN and sgrs_mode == "pallas_3d_bf16":
                    from vllm_torchtpu.distributed.subgroup_reduce_scatter import (
                        build_subgroup_rs_shared_down_op,
                    )

                    shdn_sg1 = build_subgroup_rs_shared_down_op(
                        mesh, EP_AXIS_NAME, has_sg=True
                    )
                    shdn_sg0 = build_subgroup_rs_shared_down_op(
                        mesh, EP_AXIS_NAME, has_sg=False
                    )
                    qwen3_5_patch.set_subgroup_rs_shared_down_ops(shdn_sg1, shdn_sg0)
                else:
                    qwen3_5_patch.set_subgroup_rs_shared_down_ops(None, None)
                logger.info_once(
                    "[MoE]: subgroup reduce-scatter armed "
                    "(TP=%d, mode=%s, compute_type=%s, min_tokens=%d).",
                    ep,
                    sgrs_mode,
                    sgrs_compute_type,
                    sgrs_min_tokens,
                )
            else:
                qwen3_5_patch.set_subgroup_rs_op(None)
                qwen3_5_patch.set_subgroup_rs_prequant_op(None)
                qwen3_5_patch.set_subgroup_rs_prefill_cond_op(None)
                qwen3_5_patch.set_subgroup_rs_shared_down_ops(None, None)
                logger.warning_once(
                    "[MoE]: subgroup reduce-scatter topology check failed "
                    "for TP=EP=%d (mode=%s); falling back to stock reduce-scatter.",
                    ep,
                    sgrs_mode,
                )
        if envs.TPU_SUBGROUP_ALL_GATHER:
            from vllm_torchtpu.distributed.subgroup_all_gather import (
                SUPPORTED_AG2D_SIZES,
                build_subgroup_all_gather_op,
                set_subgroup_ag_op,
            )

            ag_mode = envs.TPU_SUBGROUP_AG_MODE
            if ag_mode == "pallas_3d":
                from vllm_torchtpu.distributed.pallas_all_gather_3d import (
                    SUPPORTED_PALLAS_AG3D_SIZES,
                    build_pallas_3d_all_gather_op,
                )

                if ep in SUPPORTED_PALLAS_AG3D_SIZES:
                    ag_op = build_pallas_3d_all_gather_op(mesh, EP_AXIS_NAME)
                    if ag_op is not None:
                        set_subgroup_ag_op(ag_op, factor=ep)
                        logger.info_once(
                            "[MoE]: pallas_3d TP=%d 3-color open-line "
                            "all-gather armed.",
                            ep,
                        )
                    else:
                        set_subgroup_ag_op(None)
                        logger.warning_once(
                            "[MoE]: pallas_3d TP=%d topology check failed; "
                            "falling back to stock all-gather.",
                            ep,
                        )
                else:
                    set_subgroup_ag_op(None)
                    logger.warning_once(
                        "[MoE]: TPU_SUBGROUP_AG_MODE=pallas_3d only supports "
                        "TP=EP in %s (got %d); falling back to stock all-gather.",
                        SUPPORTED_PALLAS_AG3D_SIZES,
                        ep,
                    )
            elif ep in SUPPORTED_AG2D_SIZES:
                ag_op = build_subgroup_all_gather_op(mesh, EP_AXIS_NAME)
                if ag_op is not None:
                    set_subgroup_ag_op(ag_op, factor=ep)
                    logger.info_once(
                        "[MoE]: 2-stage TP=%d z->xy 2D all-gather armed.",
                        ep,
                    )
                else:
                    set_subgroup_ag_op(None)
                    logger.warning_once(
                        "[MoE]: 2-stage TP=%d all-gather topology check "
                        "failed; falling back to stock all-gather.",
                        ep,
                    )
            else:
                set_subgroup_ag_op(None)
                logger.warning_once(
                    "[MoE]: TPU_SUBGROUP_ALL_GATHER only supports TP=EP in %s "
                    "(got %d); falling back to stock all-gather.",
                    SUPPORTED_AG2D_SIZES,
                    ep,
                )
        if envs.TPU_PALLAS_3D_AR:
            from vllm_torchtpu.distributed.pallas_all_reduce_3d import (
                SUPPORTED_PALLAS_AR3D_SIZES,
                build_pallas_3d_all_reduce_op,
            )
            from vllm_torchtpu.distributed.tpu_communicator import (
                set_pallas_3d_ar_op,
            )

            if ep in SUPPORTED_PALLAS_AR3D_SIZES and _tp_matches_ep_group(
                expected_size=ep
            ):
                ar_op = build_pallas_3d_all_reduce_op(mesh, EP_AXIS_NAME)
                if ar_op is not None:
                    tp_ranks = tuple(
                        int(r) for r in parallel_state.get_tp_group().ranks
                    )
                    ar_min = envs.TPU_PALLAS_3D_AR_MIN_TOKENS
                    ar_max = envs.TPU_PALLAS_3D_AR_MAX_TOKENS
                    set_pallas_3d_ar_op(
                        ar_op,
                        tp_ranks,
                        min_tokens=ar_min,
                        max_tokens=ar_max,
                    )
                    logger.info_once(
                        "[MoE]: pallas_3d_ar_bf16 armed "
                        "(TP=%d, min_tokens=%d, max_tokens=%d).",
                        ep,
                        ar_min,
                        ar_max,
                    )
                else:
                    set_pallas_3d_ar_op(None)
                    logger.warning_once(
                        "[MoE]: pallas_3d_ar_bf16 topology check failed "
                        "for TP=%d; falling back to stock all-reduce.",
                        ep,
                    )
            else:
                set_pallas_3d_ar_op(None)
                logger.warning_once(
                    "[MoE]: TPU_PALLAS_3D_AR skipped (TP=EP=%d, supported=%s, "
                    "tp_matches_ep=%s).",
                    ep,
                    SUPPORTED_PALLAS_AR3D_SIZES,
                    _tp_matches_ep_group(expected_size=ep),
                )
        return _build_op(
            mesh,
            activation,
            None,
            False,
            False,
            vmem_fraction,
            reduce_output=False,
        )
    return _build_op(
        mesh,
        activation,
        None if order == tuple(range(ep)) else order,
        remote_scatter,
        use_sp,
        vmem_fraction,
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
