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
"""The few-token MoE layer with its dispatch and combine in the kernel, as a torch op.

On a DP x TP layout (DP >= 2, TP = 2) whose TP pairs are consecutive cores of
the EP mesh, a replicated sequence-parallel MoE step of a layer the few-token
kernel serves (every TP core holds its engine's rows; the DP engines' rows are
gathered for the expert pass) runs its DP all-gather, the moe_lowtok expert
pass and the DP reduce-scatter plus TP all-reduce as one Pallas call over the
(dp, tp) view of the mesh (kernels/experimental/moe_lowtok/fused_collectives.py).
Steps above the few-token cap keep the served path inside the op: XLA's
all-gather, the grouped-matmul MoE and XLA's reduce-scatter and all-reduce.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import lax
from jax.sharding import Mesh, PartitionSpec

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
)
from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
from vllm_torchtpu.kernels.experimental.moe_lowtok import fused_collectives
from vllm_torchtpu.layers.adapter import (
    sequence_parallel,
    small_all_reduce_op,
    token_padding,
)
from vllm_torchtpu.layers.adapter.quantization import moe_lowtok_scores
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    GmmFp8MoeSchedule,
    _get_topk_weights_dtype,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Keyed on (top-k, float32 top-k weights, the scores op's statics): each
# combination is its own program.
_OpKey = tuple[int, bool, moe_lowtok_scores.OpStatics]
_OPS: dict[_OpKey, torch.library.CustomOpDef] = {}
# The program's operand and result specs: rows by DP engine; the experts'
# weights, scales and experts_start, and the core's index, by core.
_OUT_SPEC = PartitionSpec(fused_collectives.DP_AXIS)
_IN_SPECS = (_OUT_SPEC, _OUT_SPEC) + (
    PartitionSpec((fused_collectives.DP_AXIS, fused_collectives.TP_AXIS)),
) * 6
# This core's (dp, tp) index on the mesh view, as an int32 [2] device tensor.
_RANK = None
_DP = 0
_TP = 0
_ARMED = False
_CHECKED = False
# The scores op's statics (moe_lowtok_scores.op_statics), read when the op is
# armed, outside any trace: apply() builds the op inside the forward, and the
# program's path above the cap runs moe_scores_fn with them.
_STATICS: moe_lowtok_scores.OpStatics | None = None


def maybe_prebuild(layer, scores_op) -> None:
    """:func:`prebuild` for a MoE layer whose steps can reach the op, then,
    once armed, the op for the layer's top-k on ``layer._lowtok_fused_op``
    when the fused kernel can run the layer's sizes; nothing for any other
    layer.

    The op's only caller is the FP8 method's fused EP v3 entry
    (``_apply_owning_dispatch_v3``), so the FP8 method calls this only for a
    layer whose one MoE decision is fused EP v3
    (``served_before_fused_decode``), after v3's prebuild. There the op serves
    the steps v3's kernel does not take when the few-token kernel's scores
    entry (``scores_op``, from ``moe_lowtok_scores.prebuild``) serves the
    layer without copy slots under expert parallelism.
    Elsewhere nothing can call the op, so nothing is checked, allocated,
    built or logged for it.
    """
    if not (
        scores_op is not None
        and not layer._lowtok_has_copies
        and layer.moe_config.moe_parallel_config.use_ep
    ):
        return
    prebuild()
    if not _ARMED:
        return
    reason = fused_collectives.unsupported_reason(
        hidden=int(layer.w13_weight.shape[1]),
        inter=int(layer.w2_weight.shape[1]),
        n_experts=int(layer.w13_weight.shape[0]),
        n_logits=int(layer.global_num_experts),
        dp=_DP,
        tp=_TP,
    )
    if reason is not None:
        logger.warning_once(
            "moe_lowtok fused collectives not used for a MoE layer: %s; its "
            "steps keep the XLA collectives",
            reason,
        )
        return
    # Built here, outside the traced region, for each layer's own top-k (a
    # drafter's layer can differ from the target's); apply() calls it.
    layer._lowtok_fused_op = _build_op(int(layer.moe_config.experts_per_token))


def prebuild() -> None:
    """Arm the op for this deployment, outside any traced region.

    ``maybe_prebuild`` calls it for a layer the op can serve. Armed when the
    layout is DP x TP over the EP mesh with TP pairs on consecutive cores;
    otherwise a no-op.
    """
    global _RANK, _DP, _TP, _ARMED, _CHECKED, _STATICS
    if _CHECKED:
        return
    _CHECKED = True
    from vllm.distributed.parallel_state import get_dp_group, get_tp_group

    mesh = build_ep_mesh()
    if mesh is None:
        return
    cores = mesh.shape[EP_AXIS_NAME]
    tp = int(get_tp_group().world_size)
    dp = int(get_dp_group().world_size)
    index = ep_mesh_index()
    assert index is not None  # build_ep_mesh found the EP group
    if dp * tp != cores or dp < 2 or tp != fused_collectives.TP_PAIR:
        logger.debug(
            "moe_lowtok fused collectives not armed: dp=%d x tp=%d is not a "
            "DP x TP%d layout of the %d-core EP mesh",
            dp,
            tp,
            fused_collectives.TP_PAIR,
            cores,
        )
        return
    # Each check below logs once when it keeps the op off a DP x TP2 layout.
    if not small_all_reduce_op.tp_group_is_one_chip(
        tp, "The moe_lowtok fused collectives"
    ):
        return
    if not small_all_reduce_op.groups_match_mesh(index, tp, dp):
        logger.warning_once(
            "moe_lowtok fused collectives not armed: on this dp=%d x tp=%d "
            "layout the TP groups are not the EP mesh's blocks of %d "
            "consecutive cores, or the DP groups not the cores with one TP "
            "index; the layer keeps the XLA collectives",
            dp,
            tp,
            tp,
        )
        return
    _DP, _TP = dp, tp
    _RANK = torch.tensor([index // tp, index % tp], dtype=torch.int32, device="tpu")
    _STATICS = moe_lowtok_scores.op_statics()
    _ARMED = True
    logger.info(
        "moe_lowtok fused collectives armed | dp=%d tp=%d | few-token cap %d rows",
        dp,
        tp,
        moe_lowtok_scores.armed_max_tokens(),
    )


def program(
    mesh: Mesh,
    topk: int,
    cap: int,
    *,
    topk_weights_dtype: jnp.dtype,
    statics: moe_lowtok_scores.OpStatics,
) -> Callable[..., jax.Array]:
    """The op's JAX program over ``mesh``, whose axes are (DP_AXIS, TP_AXIS)
    of fused_collectives.

    Operands in :func:`apply`'s order: each engine's rows and router logits,
    then w13, w2, their scales, experts_start and the core's (dp, tp) index,
    by core. A step of at most ``cap`` rows over the DP engines whose VMEM
    plan fits the chip (``fused_collectives.fits_vmem``) runs the fused
    kernel; any other takes the served path inside the op: XLA's DP
    all-gather, ``moe_lowtok_scores.moe_scores_fn``, XLA's DP reduce-scatter
    and TP all-reduce. Returns each engine's rows summed over every rank.

    ``topk_weights_dtype`` is the fused kernel's routing-weight dtype:
    :func:`_build_op` picks it by fused_moe_gmm's rule (float32 under
    TPU_MOE_TOPK_WEIGHTS_FLOAT32, else the rows' bf16), the rule
    ``moe_scores_fn`` follows for the unfused kernel and ``fused_moe_func``
    above the cap. ``statics`` are the scores op's (``moe_lowtok_scores.
    op_statics``, read when the op is built), which that served path runs
    ``moe_scores_fn`` with.
    """
    dp_axis, tp_axis = fused_collectives.DP_AXIS, fused_collectives.TP_AXIS
    dp, tp = mesh.shape[dp_axis], mesh.shape[tp_axis]

    def body(x, scores, w13, w2, s13, s2, experts_start, rank):
        start = experts_start[0]
        rows_l = x.shape[0]
        if 0 < dp * rows_l <= cap and fused_collectives.fits_vmem(
            rows_l,
            x.shape[1],
            w13.shape[2] // 2,
            w13.shape[0],
            scores.shape[1],
            scores.dtype,
            dp,
        ):
            # The rows travel as per-row FP8 wherever the kernel takes them.
            return fused_collectives.moe_lowtok_fused(
                x,
                scores,
                w13,
                s13,
                w2,
                s2,
                start,
                rank=rank,
                topk=topk,
                dp=dp,
                tp=tp,
                dispatch_fp8=fused_collectives.fp8_dispatch_fits(rows_l),
                topk_weights_dtype=topk_weights_dtype,
            )
        # Above the cap: the served path, inside the op.
        xg = lax.all_gather(x, dp_axis, axis=0, tiled=True)
        lg = lax.all_gather(scores, dp_axis, axis=0, tiled=True)
        # Without num_primary_experts: a layer the op serves has no copy
        # slots (serves() refuses one with copy tables, and the scores entry
        # gives any other layer a scores op only when its slots times the EP
        # size are the global experts), so the bound the scores op passes,
        # if any, is every local slot, which is what None means.
        out = moe_lowtok_scores.moe_scores_fn(
            xg, lg, w13, w2, s13, s2, start, topk=topk, **statics._asdict()
        )
        out = lax.psum_scatter(out, dp_axis, scatter_dimension=0, tiled=True)
        return lax.psum(out, tp_axis)

    def fn(
        x: jax.Array,
        scores: jax.Array,
        w13: jax.Array,
        w2: jax.Array,
        s13: jax.Array,
        s2: jax.Array,
        experts_start: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=_IN_SPECS,
            out_specs=_OUT_SPEC,
            check_vma=False,
        )(x, scores, w13, w2, s13, s2, experts_start, rank)

    return fn


def _build_op(topk: int) -> torch.library.CustomOpDef:
    # The routing weights' dtype for the op's bf16 rows, by fused_moe_gmm's
    # rule, chosen once: it picks the op's key, its name and the program's
    # dtype, so they cannot disagree. bf16 and float32 are two programs.
    topk_weights_dtype = jnp.dtype(_get_topk_weights_dtype(jnp.bfloat16))
    weights_f32 = topk_weights_dtype == jnp.float32
    # The scores op's statics read when the op was armed (its cap, router
    # and options, and the grouped matmul schedule) run above the cap, so
    # they are part of the key, and the schedule of the name, as in the
    # scores ops.
    statics = _STATICS
    assert statics is not None  # prebuild armed the op
    gmm = GmmFp8MoeSchedule(statics.gmm_rhs_stream, statics.gmm_tuned_fp8_moe)
    key = (topk, weights_f32, statics)
    op = _OPS.get(key)
    if op is not None:
        return op
    mesh = build_ep_mesh()
    assert mesh is not None  # prebuild armed the op on this mesh
    mesh2 = Mesh(
        np.asarray(mesh.devices).reshape(_DP, _TP),
        axis_names=(fused_collectives.DP_AXIS, fused_collectives.TP_AXIS),
    )

    def fake(x, scores, w13, w2, s13, s2, experts_start, rank):
        return torch.empty_like(x)

    op = sharded_jax_op(
        f"pallas::moe_lowtok_fused_k{topk}"
        + ("_wf32" if weights_f32 else "")
        + moe_lowtok_scores.gmm_op_name_suffix(gmm),
        program(
            mesh2,
            topk,
            statics.max_tokens,
            topk_weights_dtype=topk_weights_dtype,
            statics=statics,
        ),
        mesh=mesh2,
        input_partition_specs=_IN_SPECS,
        output_partition_specs=_OUT_SPEC,
        fake=fake,
    )
    _OPS[key] = op
    return op


def serves(layer, is_sequence_parallel: bool) -> bool:
    """Whether this layer's step takes the fused op: the op is armed,
    :func:`maybe_prebuild` kept an op on the layer, and the step's rows are
    replicated over TP. The FP8 method sets ``_lowtok_fused_op`` on every
    layer of its fused EP v3 path."""
    return (
        _ARMED
        and layer._lowtok_fused_op is not None
        and sequence_parallel.rows_are_replicated(is_sequence_parallel)
    )


def retain(out: torch.Tensor) -> torch.Tensor:
    """``out`` plus a zero read from this op's rank buffer
    (``small_all_reduce_op.retain``), for a MoE path that does not take the op
    while another token-count branch of the same model does: a bucket is
    handed over only between traces that lift the same buffers."""
    if _RANK is None:
        return out
    return small_all_reduce_op.retain(out, _RANK)


def apply(layer, x: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
    """This engine's rows summed over every rank."""
    logits = router_logits
    if envs.TPU_MOE_SKIP_PADDED_TOKENS:
        # The op takes this engine's own rows, so the mask is the local one.
        is_padding = token_padding.padding_mask_for(
            logits.shape[0], is_local_tensor=True
        )
        if is_padding is not None:
            logits = torch.where(
                is_padding[:, None], torch.full_like(logits, float("-inf")), logits
            )
    return layer._lowtok_fused_op(
        x,
        logits,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        layer._experts_start.reshape(1),
        _RANK,
    )
