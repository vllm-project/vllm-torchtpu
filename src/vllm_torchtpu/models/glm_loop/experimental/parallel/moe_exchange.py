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
"""GLM-Loop MoE exchanges via ``SharedFeatures.moe_exchange_module``.

Owns both model-specific FP8 MoE exchanges behind one standard seam:
1. **Prefill Paired EP4** (migrated from ``layers/adapter/paired_moe.py``):
   canonical chip-descending EP4 stage mesh, packed FP8 LHS + SparseCore
   combine + ``paired_reduce_scatter_f32_masked``, and folded FP8 shared
   experts.
2. **Decode EP32** (migrated from ``layers/adapter/fused_moe_ep.py``):
   routes ``T in (16, 32, 48)`` through ``glm52_moe.decode`` (preserving
   in-kernel TP2 shared-expert peer DMA, epilogue ``routed_output_scale``,
   and ``tp2_gather_output=True``) and larger buckets (e.g. ``T=1024``)
   through ``fused_ep_moe_v2`` inside one shape-agnostic JAX op.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec
from torch.tpu.pallas import jax_op
from vllm import envs as vllm_envs  # experimental-env-read: sim conflict
from vllm.distributed.parallel_state import get_dp_group

import vllm_torchtpu.envs as envs  # experimental-env-read: deploy config
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_device_ids,
    ep_mesh_index,
    ep_token_replica_groups,
    get_ep_group,
)
from vllm_torchtpu.distributed.mesh_utils import get_pipeline_stage, get_stage_mesh
from vllm_torchtpu.kernels.fused_moe.v2.host import (
    TILE_M,
    prefill_tile_rows,
    token_gather_smem_bytes,
)
from vllm_torchtpu.layers.adapter import fused_moe_ep as _fused_moe_ep_mod
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.core.fused_moe_gmm import resolve_onehot_permute_threshold
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.glm_loop.experimental import plan as glm_plan
from vllm_torchtpu.models.glm_loop.experimental.adapter.paired_moe_ops import (
    build_logits_ag_op as _build_logits_ag_op,
)
from vllm_torchtpu.models.glm_loop.experimental.adapter.paired_moe_ops import (
    build_paired_moe_op as _build_op,
)
from vllm_torchtpu.models.glm_loop.experimental.adapter.paired_moe_ops import (
    build_shared_paired_moe_op as _build_shared_op,
)
from vllm_torchtpu.tpu_info import get_chip_version

logger = init_logger(__name__)

SHARED_EXPERT_BUFFERS = (
    "_paired_moe_sw13",
    "_paired_moe_ss13",
    "_paired_moe_sw2",
    "_paired_moe_ss2",
)
_OPS_ATTR = "_glm_loop_paired_moe_ops"

# Decode EP32 monolithic op state (keyed by closure configuration so one
# exported program serves every MoE layer in the deployment).
_DECODE_EP32_ATTR = "_glm_loop_decode_ep32_op"
_DECODE_EP32_OPS: dict[tuple, Any] = {}
_DECODE_EP32_SHARED_OPS: dict[int, Any] = {}
_DECODE_EP32_RANK_BUFFER: Any = None
_DECODE_EP32_OP_NAME = "pallas::glm_loop_decode_ep32_moe"


class PairedMoeOps(NamedTuple):
    """Stage-aligned ops sharing one EP4 mesh for router logits and MoE."""

    logits_all_gather: Any
    moe: Any
    mesh: jax.sharding.Mesh | None = None
    threshold: int = 0
    use_paired_rs: bool = False
    has_shared_experts: bool = False


def _paired(ids: tuple[int, ...]) -> bool:
    # Check runtime device IDs. PCI enumeration can differ from rank order.
    return ids[0] ^ 1 == ids[1] and ids[2] ^ 1 == ids[3]


def _canonical_paired_mesh_ids(ids: tuple[int, ...]) -> tuple[int, ...]:
    """Order a 2-chip x 2-core stage with the higher-ID chip first."""
    if ids[0] < ids[2]:
        return (ids[2], ids[3], ids[0], ids[1])
    return ids


def _deployment_allows_paired_moe() -> bool:
    return (
        bool(envs.USE_MOE_SPARSE_CORE)  # experimental-env-read: SC toggle
        and not envs.USE_MOE_FUSED_EP_KERNEL  # experimental-env-read: conflict
        and not envs.TPU_USE_ROUTING_MOE  # experimental-env-read: conflict
        and not envs.TPU_MOE_SKIP_PADDED_TOKENS  # experimental-env-read: conflict
        and envs.TPU_MOE_EP_HIER_RS == "off"  # experimental-env-read: conflict
        and not envs.TPU_MOE_DENSE_EXPERT_THRESHOLD  # experimental-env-read: cfg
        and not (
            vllm_envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY  # experimental-env-read: sim
        )
    )


def _device_order_configured() -> bool:
    return bool(envs.VLLM_TPU_DEVICE_ORDER)  # experimental-env-read: dev order


def prebuild_paired_moe(layer: Any, activation: str) -> PairedMoeOps | None:
    """Resolve and build EP4 paired MoE ops if ``layer`` is eligible."""
    if not _deployment_allows_paired_moe():
        return None
    config = layer.moe_config
    parallel = config.moe_parallel_config
    if not (
        parallel.use_ep
        and parallel.ep_size == parallel.dp_size == 4
        and getattr(layer, "global_num_experts", None) == 64 * parallel.ep_size
        and parallel.tp_size == parallel.pcp_size == 1
        and not config.is_sequence_parallel
        and config.experts_per_token == 8
        and activation == "silu"
        and layer.custom_routing_function is None
        and getattr(layer, "hash_indices_table", None) is None
        and not (layer.use_grouped_topk and layer.num_expert_group > 1)
        and getattr(layer, "w13_bias", None) is None
        and getattr(layer, "w2_bias", None) is None
        and layer.w13_weight.dtype == layer.w2_weight.dtype == torch.float8_e4m3fn
        and layer.w13_weight.shape == (64, 6144, 4096)
        and layer.w2_weight.shape == (64, 2048, 6144)
        and layer.w13_weight_scale_inv.shape == (64, 1, 1, 4096)
        and layer.w2_weight_scale_inv.shape == (64, 1, 1, 6144)
        and get_chip_version() == pltpu.ChipVersion.TPU_7X
        and get_pipeline_stage()[1] == 4
    ):
        return None
    threshold = resolve_onehot_permute_threshold()
    group = get_ep_group()
    if group is None or group.ranks != get_dp_group().ranks or threshold >= 4096 * 8:
        return None
    ids = ep_device_ids()
    if ids is None or len(ids) != 4 or len(set(ids)) != 4:
        return None
    ranked = get_stage_mesh((EP_AXIS_NAME,), (4,), group, ids)
    use_paired_rs = _device_order_configured() and _paired(ids)
    mesh_ids = _canonical_paired_mesh_ids(ids) if use_paired_rs else ids
    if mesh_ids != ids:
        by_id = {int(d.id): d for d in ranked.devices.flat}
        mesh = jax.sharding.Mesh(
            np.asarray([by_id[d] for d in mesh_ids]),
            axis_names=(EP_AXIS_NAME,),
        )
    else:
        mesh = ranked
    return PairedMoeOps(
        logits_all_gather=_build_logits_ag_op(mesh),
        moe=_build_op(mesh, threshold, use_paired_rs),
        mesh=mesh,
        threshold=threshold,
        use_paired_rs=use_paired_rs,
    )


def _extract_shared_fp8_weights(
    runner: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return this rank's ungated SiLU FP8 shared-expert tensors, or None."""
    from vllm.model_executor.layers.activation import SiluAndMul

    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        WEIGHT_FLIPPED_ATTR,
    )
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    shared = getattr(runner, "_shared_experts", None)
    if shared is None or getattr(runner, "shared_expert_gate", None) is not None:
        return None
    if (
        getattr(runner, "routed_input_transform", None) is not None
        or getattr(runner, "routed_output_transform", None) is not None
    ):
        return None
    mlp = getattr(shared, "_layer", None)
    if mlp is None or not isinstance(getattr(mlp, "act_fn", None), SiluAndMul):
        return None
    if getattr(mlp, "expert_gate", None) is not None:
        return None
    gate_up = getattr(mlp, "gate_up_proj", None)
    down = getattr(mlp, "down_proj", None)
    if gate_up is None or down is None or getattr(down, "reduce_results", False):
        return None
    for lin in (gate_up, down):
        if not isinstance(getattr(lin, "quant_method", None), VllmFp8LinearMethodTPU):
            return None
        if not getattr(lin, WEIGHT_FLIPPED_ATTR, False) or getattr(
            lin, KEEP_VLLM_LAYOUT_ATTR, False
        ):
            return None
        if getattr(lin, "bias", None) is not None:
            return None
        w = getattr(lin, "weight", None)
        s = getattr(lin, "weight_scale", None)
        if w is None or s is None or w.dtype != torch.float8_e4m3fn or s.dim() != 1:
            return None
    return (
        gate_up.weight.data,
        gate_up.weight_scale.data,
        down.weight.data,
        down.weight_scale.data,
    )


def arm_shared_experts(model: torch.nn.Module) -> int:
    """Fold eligible FP8 shared experts into armed paired EP4 MoE ops."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    armed = 0
    seen: set[int] = set()
    for module in model.modules():
        if not isinstance(module, MoERunner) or id(module) in seen:
            continue
        seen.add(id(module))
        layer = module.routed_experts
        qm = getattr(layer, "quant_method", None)
        if qm is None:
            continue
        paired_ops = getattr(qm, _OPS_ATTR, None)
        if (
            paired_ops is None
            or paired_ops.has_shared_experts
            or paired_ops.mesh is None
        ):
            continue
        shared = _extract_shared_fp8_weights(module)
        if shared is None:
            continue
        routed_scale = float(getattr(module, "routed_scaling_factor", 1.0))
        for buf_name, tensor in zip(SHARED_EXPERT_BUFFERS, shared, strict=True):
            layer.register_buffer(buf_name, tensor, persistent=False)
        setattr(
            qm,
            _OPS_ATTR,
            PairedMoeOps(
                logits_all_gather=paired_ops.logits_all_gather,
                moe=_build_shared_op(
                    paired_ops.mesh,
                    paired_ops.threshold,
                    paired_ops.use_paired_rs,
                    routed_scale,
                ),
                mesh=paired_ops.mesh,
                threshold=paired_ops.threshold,
                use_paired_rs=paired_ops.use_paired_rs,
                has_shared_experts=True,
            ),
        )
        module._shared_experts = None
        module._forward_entry = module._select_forward()
        module.routed_scaling_factor = 1.0
        armed += 1
    if armed:
        logger.info(
            "glm_loop paired_moe: folded FP8 shared experts into %d EP4 MoE layers",
            armed,
        )
    return armed


# ---------------------------------------------------------------------------
# Decode EP32 MoE exchange (glm52_moe.decode + fused_ep_moe_v2 fallback)
# ---------------------------------------------------------------------------


def _build_decode_ep32_op(
    mesh: jax.sharding.Mesh,
    *,
    renormalize: bool,
    mesh_expert_order: tuple[int, ...] | None,
    sharded_plan: bool,
    routed_scaling_factor: float,
    token_replica_groups: tuple[tuple[int, ...], ...],
    agq_min_local_tokens: int,
    has_shared_partial: bool = False,
    routed_output_scale: float = 1.0,
) -> Any:
    """Build or reuse a GLM-Loop Decode EP32 monolithic ``jax_op``.

    Dispatches Decode buckets ``T in (16, 32, 48)`` (``x.shape[0]`` in
    ``{512, 1024, 1536}`` across EP32) to ``glm52_moe.decode`` — preserving
    in-kernel TP2 shared-expert peer DMA, epilogue ``routed_output_scale``,
    and ``tp2_gather_output=True`` — and larger buckets (e.g. ``T=1024``) to
    ``fused_ep_moe_v2``.
    """
    from vllm_torchtpu.kernels.fused_moe.v2 import WeightFormat, fused_ep_moe_v2

    key = (
        renormalize,
        mesh_expert_order,
        sharded_plan,
        float(routed_scaling_factor),
        token_replica_groups,
        int(agq_min_local_tokens),
        bool(has_shared_partial),
        float(routed_output_scale),
    )
    cached = _DECODE_EP32_OPS.get(key)
    if cached is not None:
        return cached

    suffix = "" if not _DECODE_EP32_OPS else f"_{len(_DECODE_EP32_OPS)}"
    name = f"{_DECODE_EP32_OP_NAME}{suffix}"

    def call(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        score_bias: jax.Array,
        shared_partial: jax.Array | None = None,
    ) -> jax.Array:
        if w1.shape == (256, 6144, 4096) and x.shape in (
            (48 * 32, 6144),
            (32 * 32, 6144),
            (16 * 32, 6144),
        ):
            from vllm_torchtpu.kernels.experimental.glm52_moe.decode import decode

            return decode(
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                gating,
                rank,
                score_bias,
                mesh=mesh,
                groups=token_replica_groups,
                mesh_ep_ranks=mesh_expert_order,
                scale=routed_scaling_factor,
                renormalize=renormalize,
                shared_partial=shared_partial,
                routed_output_scale=routed_output_scale,
            )
        extra_kw: dict[str, Any] = {"score_bias": score_bias}
        if shared_partial is not None:
            extra_kw["shared_partial"] = shared_partial
        return fused_ep_moe_v2(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating.astype(jnp.float32),
            rank=rank,
            topk=8,
            renormalize=renormalize,
            mesh=mesh,
            capacity=None,
            block=None,
            ragged_stride=None,
            weight_format=WeightFormat("fp8"),
            rhs_qb=None,
            act_fn="silu",
            mesh_ep_ranks=mesh_expert_order,
            sharded_plan=sharded_plan,
            agq_min_local_tokens=agq_min_local_tokens,
            token_replica_groups=token_replica_groups,
            routed_output_scale=routed_output_scale,
            scoring_fn="sigmoid",
            routed_scaling_factor=routed_scaling_factor,
            **extra_kw,
        )

    def moe_with_bias(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        score_bias: jax.Array,
    ) -> jax.Array:
        return call(
            x, w1, w2, w1_scale, w2_scale, gating, rank, score_bias.astype(jnp.float32)
        )

    def moe_with_bias_and_shared(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        score_bias: jax.Array,
        shared_partial: jax.Array,
    ) -> jax.Array:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            score_bias.astype(jnp.float32),
            shared_partial=shared_partial,
        )

    spec = PartitionSpec(EP_AXIS_NAME)
    input_specs = (
        (spec,) * 7 + (PartitionSpec(),) + ((spec,) if has_shared_partial else ())
    )
    op = jax_op(
        name,
        moe_with_bias_and_shared if has_shared_partial else moe_with_bias,
        mesh=mesh,
        input_partition_specs=input_specs,
        output_partition_specs=spec,
    )
    op.register_fake(lambda x, *_args, **_kwargs: torch.empty_like(x))
    _DECODE_EP32_OPS[key] = op
    return op


def prebuild_decode_ep32_moe(layer: Any, activation: str) -> Any | None:
    """Resolve and build the GLM-Loop Decode EP32 MoE op if ``layer`` qualifies."""
    if not envs.USE_MOE_FUSED_EP_KERNEL:  # experimental-env-read: fused EP toggle
        return None
    if not envs.TPU_GLM52_SGL_MOE_DECODE:  # experimental-env-read: SGL decode toggle
        return None
    if envs.MOE_FUSED_EP_SORTED_GATHER:  # experimental-env-read: sorted gather conflict
        return None

    parallel = layer.moe_config.moe_parallel_config
    if not parallel.use_ep:
        return None
    if activation != "silu" or layer.moe_config.experts_per_token != 8:
        return None
    if getattr(layer, "hash_indices_table", None) is not None:
        return None

    mesh = build_ep_mesh()
    if mesh is None or mesh.size != 32:
        return None
    ep = mesh.shape[EP_AXIS_NAME]

    weights = (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
    )
    w1, w2, _, _ = weights
    local_experts, hidden = w1.shape[0], w1.shape[1]
    inter = w1.shape[2] // 2
    if (
        layer.global_num_experts != 256
        or local_experts * ep != 256
        or tuple(w1.shape) != (8, 6144, 4096)
        or tuple(w2.shape) != (8, 2048, 6144)
    ):
        return None

    pcp = _fused_moe_ep_mod._pcp_size(layer)
    prefill_tile = prefill_tile_rows(local_experts, hidden, inter, "fp8", None)
    needed_smem = _fused_moe_ep_mod._SMEM_OVERHEAD_BYTES + token_gather_smem_bytes(
        prefill_tile
    )
    if needed_smem > _fused_moe_ep_mod._smem_capacity_bytes():
        return None

    max_node_tokens = _fused_moe_ep_mod._max_node_tokens(ep, pcp)
    if (
        max_node_tokens
        < envs.MOE_FUSED_EP_KERNEL_MIN_TOKENS  # experimental-env-read: min tokens
    ):
        return None

    reason = _fused_moe_ep_mod.fused_moe_ep_unsupported_reason(
        layer, weights, activation, weight_format="fp8"
    )
    if reason is not None:
        return None

    scoring_fn, has_score_bias, routed_scale = _fused_moe_ep_mod._routing_config(layer)
    if scoring_fn != "sigmoid" or not has_score_bias:
        return None

    token_replica_groups = ep_token_replica_groups(
        is_sequence_parallel=parallel.is_sequence_parallel
    )
    if not token_replica_groups or not all(
        len(group) == 2 for group in token_replica_groups
    ):
        return None

    global _DECODE_EP32_RANK_BUFFER
    _DECODE_EP32_RANK_BUFFER = torch.tensor(
        [[ep_mesh_index()]], dtype=torch.int32, device=layer.w13_weight.device
    )
    mesh_expert_order = _fused_moe_ep_mod._mesh_expert_order(ep)
    sharded_plan = bool(
        envs.MOE_FUSED_EP_V2_SHARDED_PLAN  # experimental-env-read: sharded plan
    )
    agq_min = int(
        envs.MOE_FUSED_EP_V2_AGQ_MIN_LOCAL_TOKENS  # experimental-env-read: agq min
    )
    op = _build_decode_ep32_op(
        mesh,
        renormalize=bool(layer.renormalize),
        mesh_expert_order=mesh_expert_order,
        sharded_plan=sharded_plan,
        routed_scaling_factor=routed_scale,
        token_replica_groups=token_replica_groups,
        agq_min_local_tokens=agq_min,
        has_shared_partial=False,
        routed_output_scale=1.0,
    )
    runner_routed_scale = float(
        getattr(layer, "_tpu_runner_routed_scaling_factor", 1.0)
    )
    _DECODE_EP32_SHARED_OPS[id(op)] = _build_decode_ep32_op(
        mesh,
        renormalize=bool(layer.renormalize),
        mesh_expert_order=mesh_expert_order,
        sharded_plan=sharded_plan,
        routed_scaling_factor=routed_scale,
        token_replica_groups=token_replica_groups,
        agq_min_local_tokens=agq_min,
        has_shared_partial=True,
        routed_output_scale=runner_routed_scale,
    )
    _fused_moe_ep_mod.register_score_bias_buffer(layer)
    logger.info_once(
        "Fused EP MoE armed (glm_loop decode EP32) | hidden=%d inter=%d "
        "local_experts=%d ep=%d pcp=%d topk=8 capacity=%d prefill_capacity=%d "
        "routed_scale=%s runner_routed_scale=%s token_replica_groups=%s",
        hidden,
        inter,
        local_experts,
        ep,
        pcp,
        TILE_M,
        prefill_tile,
        routed_scale,
        runner_routed_scale,
        token_replica_groups,
    )
    return op


# ---------------------------------------------------------------------------
# SharedFeatures.moe_exchange_module protocol for VllmFp8MoEMethodTPU & MoERunner
# ---------------------------------------------------------------------------


def offer_fp8(layer: Any, method: Any, *, activation: str) -> bool:
    """Ask whether GLM-Loop's exchange claims an FP8 MoE layer."""
    bound = glm_plan.bound_plan()
    mode = glm_plan.value("moe_exchange") if bound is not None else None
    if mode == "decode_ep32" or mode is None:
        decode_op = prebuild_decode_ep32_moe(layer, activation)
        if decode_op is not None:
            setattr(method, _DECODE_EP32_ATTR, decode_op)
            return True
    if mode == "paired_ep4" or mode is None:
        ops = prebuild_paired_moe(layer, activation)
        if ops is not None:
            setattr(method, _OPS_ATTR, ops)
            return True
    return False


def prebuild(layer: Any, method: Any, *, activation: str, scaled: bool = True) -> None:
    """Arm an admitted FP8 MoE layer (already prebuilt by ``offer_fp8``)."""
    del scaled
    if (
        getattr(method, _OPS_ATTR, None) is None
        and getattr(method, _DECODE_EP32_ATTR, None) is None
    ):
        offer_fp8(layer, method, activation=activation)


def is_monolithic_exchange(method: Any) -> bool:
    """Whether ``method`` is armed with Decode EP32 monolithic routing+exchange."""
    return getattr(method, _DECODE_EP32_ATTR, None) is not None


def supports_shared_partial(method: Any) -> bool:
    """Whether ``method`` accepts an unreduced TP2 shared-expert partial."""
    op = getattr(method, _DECODE_EP32_ATTR, None)
    return op is not None and id(op) in _DECODE_EP32_SHARED_OPS


def forward_monolithic(
    method: Any,
    layer: Any,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    is_sequence_parallel: bool = False,
    shared_partial: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run an armed Decode EP32 monolithic MoE op (with optional TP2 shared partial)."""
    base_op = getattr(method, _DECODE_EP32_ATTR)
    op = _DECODE_EP32_SHARED_OPS[id(base_op)] if shared_partial is not None else base_op
    w1_scale = _fused_moe_ep_mod._squeeze_channel_scale_checked(
        layer.w13_weight_scale_inv
    )
    w2_scale = _fused_moe_ep_mod._squeeze_channel_scale_checked(
        layer.w2_weight_scale_inv
    )
    score_bias = _fused_moe_ep_mod.score_bias_operand(layer)
    router_logits, score_bias, _ = _fused_moe_ep_mod._simulated_routing_operands(
        router_logits, score_bias, None
    )
    if envs.TPU_MOE_SKIP_PADDED_TOKENS:  # experimental-env-read: skip padded tokens
        router_logits = token_padding.mask_router_logits_for_padding(
            router_logits, is_sequence_parallel
        )
    assert score_bias is not None
    if shared_partial is not None:
        return op(
            hidden_states,
            layer.w13_weight,
            layer.w2_weight,
            w1_scale,
            w2_scale,
            router_logits,
            _DECODE_EP32_RANK_BUFFER,
            score_bias,
            shared_partial,
        )
    return op(
        hidden_states,
        layer.w13_weight,
        layer.w2_weight,
        w1_scale,
        w2_scale,
        router_logits,
        _DECODE_EP32_RANK_BUFFER,
        score_bias,
    )


def prepare_router_logits(
    layer: Any, method: Any, router_logits: torch.Tensor
) -> torch.Tensor:
    """Gather router logits on the canonical EP4 stage mesh before routing."""
    del layer
    ops: PairedMoeOps | None = getattr(method, _OPS_ATTR, None)
    assert ops is not None, "prepare_router_logits called on unarmed FP8 MoE layer"
    return ops.logits_all_gather(router_logits)


def forward(
    layer: Any,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Run the armed paired EP4 MoE op for ``layer``."""
    del activation
    qm = getattr(layer, "quant_method", None)
    ops: PairedMoeOps | None = getattr(qm, _OPS_ATTR, None)
    assert ops is not None, "moe_exchange.forward called on unarmed FP8 MoE layer"
    assert layer._experts_start is not None
    assert w1_scale is not None and w2_scale is not None
    if ops.has_shared_experts:
        shared_args = tuple(getattr(layer, n) for n in SHARED_EXPERT_BUFFERS)
        return ops.moe(
            x,
            layer.w13_weight,
            layer.w2_weight,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            layer._experts_start.reshape(1),
            *shared_args,
        )
    return ops.moe(
        x,
        layer.w13_weight,
        layer.w2_weight,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        layer._experts_start.reshape(1),
    )


def offer_nvfp4(layer: Any, method: Any) -> bool:
    del layer, method
    return False


def offer_unquantized(layer: Any, method: Any) -> bool:
    del layer, method
    return False


def offers_unquantized(method: Any) -> bool:
    del method
    return False


def padding_mask_needed(*models: Any) -> bool:
    del models
    return False


class GlmLoopPrefillPairedMoEExchange:
    """Namespace facade over GLM-Loop's Paired EP4 FP8 MoE exchange."""

    offer_fp8 = staticmethod(offer_fp8)
    prebuild = staticmethod(prebuild)
    prepare_router_logits = staticmethod(prepare_router_logits)
    forward = staticmethod(forward)
    arm_shared_experts = staticmethod(arm_shared_experts)
