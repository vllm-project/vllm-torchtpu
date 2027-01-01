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
"""Select EP4 packed dispatch and the stage's reduction at weight load."""

import functools
from typing import NamedTuple

import jax
import numpy as np
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec
from vllm import envs as vllm_envs
from vllm.distributed.parallel_state import get_dp_group

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    ep_device_ids,
    get_ep_group,
)
from vllm_torchtpu.distributed.mesh_utils import get_pipeline_stage, get_stage_mesh
from vllm_torchtpu.layers.core.fused_moe_gmm import resolve_onehot_permute_threshold
from vllm_torchtpu.layers.core.paired_moe import paired_ep_moe
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tpu_info import get_chip_version

logger = init_logger(__name__)

SHARED_EXPERT_BUFFERS = (
    "_paired_moe_sw13",
    "_paired_moe_ss13",
    "_paired_moe_sw2",
    "_paired_moe_ss2",
)


class PairedMoeOps(NamedTuple):
    """Stage-aligned ops sharing one EP4 mesh for router logits and MoE."""

    logits_all_gather: torch.library.CustomOpDef
    moe: torch.library.CustomOpDef
    mesh: jax.sharding.Mesh | None = None
    threshold: int = 0
    use_paired_rs: bool = False
    has_shared_experts: bool = False


@functools.cache
def _build_logits_ag_op(mesh: jax.sharding.Mesh) -> torch.library.CustomOpDef:
    from torch.tpu.pallas import jax_op

    spec = PartitionSpec(EP_AXIS_NAME)
    world_size = mesh.shape[EP_AXIS_NAME]
    mapped = jax.shard_map(
        lambda x: jax.lax.all_gather(x, EP_AXIS_NAME, axis=0, tiled=True),
        mesh=mesh,
        in_specs=(spec,),
        out_specs=spec,
        check_vma=False,
    )

    def gather(x: jax.Array) -> jax.Array:
        return mapped(x)

    op = jax_op(
        "pallas::paired_ep_logits_all_gather",
        gather,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=spec,
    )
    op.register_fake(lambda x: x.new_empty((x.shape[0] * world_size, *x.shape[1:])))
    return op


@functools.cache
def _build_op(
    mesh: jax.sharding.Mesh, threshold: int, use_paired_rs: bool
) -> torch.library.CustomOpDef:
    from torch.tpu.pallas import jax_op

    spec = PartitionSpec(EP_AXIS_NAME)
    local = functools.partial(
        paired_ep_moe,
        axis_name=EP_AXIS_NAME,
        onehot_threshold=threshold,
        use_paired_rs=use_paired_rs,
    )
    mapped = jax.shard_map(
        local, mesh=mesh, in_specs=(spec,) * 8, out_specs=spec, check_vma=False
    )

    def moe(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        s1: jax.Array,
        s2: jax.Array,
        weights: jax.Array,
        ids: jax.Array,
        experts_start: jax.Array,
    ) -> jax.Array:
        return mapped(x, w1, w2, s1, s2, weights, ids, experts_start)

    op = jax_op(
        "pallas::paired_ep_moe" if use_paired_rs else "pallas::packed_ep_moe",
        moe,
        mesh=mesh,
        input_partition_specs=(spec,) * 8,
        output_partition_specs=spec,
    )
    op.register_fake(lambda x, *args: torch.empty_like(x))
    return op


@functools.cache
def _build_shared_op(
    mesh: jax.sharding.Mesh,
    threshold: int,
    use_paired_rs: bool,
    routed_scale: float,
) -> torch.library.CustomOpDef:
    from torch.tpu.pallas import jax_op

    spec = PartitionSpec(EP_AXIS_NAME)
    local = functools.partial(
        paired_ep_moe,
        axis_name=EP_AXIS_NAME,
        onehot_threshold=threshold,
        use_paired_rs=use_paired_rs,
        routed_scale=routed_scale,
    )
    mapped = jax.shard_map(
        local, mesh=mesh, in_specs=(spec,) * 12, out_specs=spec, check_vma=False
    )

    def moe_shared(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        s1: jax.Array,
        s2: jax.Array,
        weights: jax.Array,
        ids: jax.Array,
        experts_start: jax.Array,
        sw13: jax.Array,
        ss13: jax.Array,
        sw2: jax.Array,
        ss2: jax.Array,
    ) -> jax.Array:
        return mapped(
            x, w1, w2, s1, s2, weights, ids, experts_start, sw13, ss13, sw2, ss2
        )

    base = (
        "pallas::paired_ep_moe_shared"
        if use_paired_rs
        else "pallas::packed_ep_moe_shared"
    )
    suffix = "" if routed_scale == 1.0 else f"_s{routed_scale!r}".replace(".", "_")
    op = jax_op(
        f"{base}{suffix}",
        moe_shared,
        mesh=mesh,
        input_partition_specs=(spec,) * 12,
        output_partition_specs=spec,
    )
    op.register_fake(lambda x, *args: torch.empty_like(x))
    return op


def _extract_shared_fp8_weights(
    runner,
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


def arm_paired_moe_shared_experts(model: torch.nn.Module) -> int:
    """Fold eligible FP8 shared experts into armed ``paired_ep_moe`` ops.

    Called once after model loading so shared-expert compute overlaps the
    SparseCore combine wait inside ``paired_ep_moe`` instead of serializing
    after ``paired_reduce_scatter``.
    """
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
        paired_ops = getattr(qm, "_paired_moe_ops", None)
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
        qm._paired_moe_ops = PairedMoeOps(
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
        )
        module._shared_experts = None
        module._forward_entry = module._select_forward()
        module.routed_scaling_factor = 1.0
        armed += 1
    if armed:
        logger.info(
            "paired_moe: folded FP8 shared experts into %d armed EP4 MoE layers",
            armed,
        )
    return armed


def _paired(ids: tuple[int, ...]) -> bool:
    # Check runtime device IDs. PCI enumeration can differ from rank order.
    return ids[0] ^ 1 == ids[1] and ids[2] ^ 1 == ids[3]


def _canonical_paired_mesh_ids(ids: tuple[int, ...]) -> tuple[int, ...]:
    """Order a 2-chip x 2-core stage with the higher-ID chip first.

    On TPU v7x 2x2x2 paired stages, ascending and chip-descending device
    assignments over the same chip pair compile to different XLA all-gather
    schedules; putting the higher-ID chip first avoids the slower path on
    ascending-host slices.

    TODO: Remove once XLA selects the faster all-gather schedule regardless
    of whether the 2-chip stage assignment is ascending or chip-descending.
    """
    if ids[0] < ids[2]:
        return (ids[2], ids[3], ids[0], ids[1])
    return ids


def prebuild_paired_moe(layer, activation: str) -> PairedMoeOps | None:
    if (
        not envs.USE_MOE_SPARSE_CORE
        or envs.USE_MOE_FUSED_EP_KERNEL
        or envs.TPU_USE_ROUTING_MOE
        or envs.TPU_MOE_SKIP_PADDED_TOKENS
        or envs.TPU_MOE_EP_HIER_RS != "off"
        or envs.TPU_MOE_DENSE_EXPERT_THRESHOLD
        or vllm_envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY
    ):
        return None

    config = layer.moe_config
    parallel = config.moe_parallel_config
    if not (
        parallel.use_ep
        and parallel.ep_size == parallel.dp_size == 4
        # Uneven placement can leave only some ranks with 64 experts.
        # All ranks must agree before ep_device_ids() gathers the layout.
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
    # Packing is row-local. Only the two-hop reduction requires chip pairs
    # and an explicit deployment choice of the BF16 summation tree.
    use_paired_rs = bool(envs.VLLM_TPU_DEVICE_ORDER) and _paired(ids)
    # Only reorder when paired reduction is opted in via VLLM_TPU_DEVICE_ORDER;
    # otherwise keep the default rank-ordered mesh and BF16 reduction tree.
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
