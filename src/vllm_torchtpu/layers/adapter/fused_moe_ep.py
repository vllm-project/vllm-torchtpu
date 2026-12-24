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
"""Torch bridge for the fused expert-parallel MoE kernel.

The default MoE path pays the expert-parallel exchange as two separate
collectives around a per-rank compute chain: vLLM all-gathers the tokens, this
rank routes them, permutes, runs two grouped matmuls, combines, and then vLLM
reduce-scatters the result. A phased profile of Qwen3.5-397B at 8k1k/c256 puts
that reduce-scatter at 1190 us per MoE layer and shows it fully exposed --
nothing in the layer is left to overlap it with -- while the symmetric
all-gather of the same 134 MB is hidden behind the compute at 36 us.

This path hands the whole layer to one SPMD program instead. The kernel selects
its own top-k, pushes each routed row straight to the rank that owns its
expert, runs the expert matmuls, and pushes results back, so the transport
overlaps the matmuls rather than bracketing them. It replaces, per layer: the
router's full 512-wide sort, both routed-row argsorts, the SparseCore permute,
both grouped matmuls, the combine, and both collectives.

``MOE_FUSED_EP_KERNEL_MIN_TOKENS`` decides once, at weight load, against the
scheduler's largest batch, whether to arm this for the deployment. Where it is
armed it serves every step, decode included.

Upstream's recipe instead picks per step and leaves decode on the grouped-matmul
path, on the reasoning that decode is weight-bandwidth bound with no transport
to hide. That is right for their configuration and wrong for Qwen3.5-397B at
DP8+EP, measured: arming everything gives 33,304 tok/s against 30,888 for the
grouped-matmul path, and decode gets *faster* too, 54.87 ms median TPOT against
56.86. At hidden 4096 the combine this replaces is worth paying a kernel for
even at decode. The 35B proxy predicts the opposite (TPOT +3.9%), which is the
usual story for anything that scales with hidden size.
"""

from enum import StrEnum
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

import vllm_torchtpu.envs as envs
from vllm_torchtpu import expert_placement
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    ep_rank_order,
    ep_token_replica_groups,
)
from vllm_torchtpu.kernels.fused_moe.v2.host import (
    PACK4,
    U32_SUBLANE_TILE,
    token_gather_smem_bytes,
)
from vllm_torchtpu.layers.adapter import expert_load as expert_load_tap
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class FusedEPPolicy(StrEnum):
    LEGACY = "legacy"
    REQUIRED = "required"


# The tile height the kernel slabs rows into, and the unit its ragged stride
# rounds to. The kernel's routing tables are built against this value, so it
# is not free to change here alone.
_TILE_M = 128

# SMEM used by the resident routing tables and Mosaic's scalar working set,
# excluding the two fixed token-gather windows. Measured by subtracting the
# former full token-gather scalar-prefetch table at the allocation boundary.
_SMEM_OVERHEAD_BYTES = 236 * 1024

# One op for every shape: `fused_ep_moe_v2` derives its routing block and ragged
# stride from the operands when they are not given, so nothing here has to vary
# with the token count -- which is what keeps the token count out of the traced
# graph.
FUSED_MOE_EP_OP_NAME = "pallas::fused_moe_ep"

# Ops are built at weight-load time and the compiled forward may only look them
# up: a `jax.sharding.Mesh` holds a numpy object array of TpuDevice, and Dynamo
# tries to turn anything it sees into a tensor, so the mesh must never appear in
# a traced frame.
#
# Keyed by what the op closes over rather than held in one slot, because
# `prebuild_fused_moe_ep` runs once per MoE layer and a single slot is
# last-writer-wins: a model whose layers disagree on topk, renormalize or the
# activation would run every layer through whichever one loaded last. Keyed
# rather than one object per layer because the op object is what torch_tpu
# exports and compiles, so a per-layer object re-exports the same program once
# per MoE layer -- 60 times on Qwen3.5-397B.
#
# WHICH layers are armed is a separate question, and not one this key can
# answer: two of prebuild's refusals -- the SMEM bound and the weight contract
# -- read things that are not in it. So prebuild hands the op back to the caller
# and the caller records it on the layer's own quant method; see
# `fused_moe_ep_supported`.
_OPS: dict[tuple, Any] = {}
# This is a fact about the mesh, not about a layer, so one copy for the process
# is what it is: every layer in a deployment sees the same EP group.
# This rank's mesh index, as a device tensor. The kernel needs it as data;
# see the note in fused_ep_moe_v2 on why a value computed inside the traced
# function turns into a `partition-id` XLA will not accept.
_RANK_BUFFER: Any = None

# The attribute prebuild's result is recorded under, on the quant method that
# owns the layer. vLLM builds one quant method per MoE layer
# (`Fp8Config.get_quant_method`), so this is per-layer state without a registry
# that has to be torn down between models in one process.
FUSED_MOE_EP_OP_ATTR = "_fused_moe_ep_op"
_SPLIT_ROUTED_OPS: dict[int, Any] = {}
_SPLIT_PROJ_MHC_OP: Any = None
_SPLIT_NUM = 8
_SPLIT_STATE: dict[str, Any] = {"defer": False, "proj": None, "routed": None}


def split_proj_mhc_armed_for(owner: Any) -> bool:
    op = getattr(owner, FUSED_MOE_EP_OP_ATTR, None)
    return (
        op is not None
        and id(op) in _SPLIT_ROUTED_OPS
        and _SPLIT_PROJ_MHC_OP is not None
    )


def split_proj_mhc_begin_layer() -> None:
    if _SPLIT_STATE["proj"] is not None or _SPLIT_STATE["routed"] is not None:
        raise RuntimeError("split_proj_mhc_begin_layer: stale state from prior layer")
    _SPLIT_STATE["defer"] = True
    _SPLIT_STATE["proj"] = None
    _SPLIT_STATE["routed"] = None


def split_proj_mhc_end_layer(check_empty: bool = False) -> None:
    proj = _SPLIT_STATE["proj"]
    routed = _SPLIT_STATE["routed"]
    _SPLIT_STATE["defer"] = False
    _SPLIT_STATE["proj"] = None
    _SPLIT_STATE["routed"] = None
    if check_empty and (proj is not None or routed is not None):
        raise RuntimeError(
            "split_proj_mhc_end_layer: unconsumed state "
            f"proj={proj is not None} routed={routed is not None}"
        )


def split_proj_mhc_maybe_defer_project_out(output, wa, sa, wb, sb):
    if not _SPLIT_STATE["defer"]:
        return None
    _SPLIT_STATE["defer"] = False
    placeholder = output.reshape(output.shape[0], -1)
    _SPLIT_STATE["proj"] = (placeholder, (output, wa, sa, wb, sb))
    return placeholder


def split_proj_mhc_pop_deferred_project_out(x):
    proj = _SPLIT_STATE["proj"]
    if proj is not None and x is proj[0]:
        _SPLIT_STATE["proj"] = None
        return proj[1]
    return None


def split_proj_mhc_set_routed(routed) -> None:
    if _SPLIT_STATE["routed"] is not None:
        raise RuntimeError(
            "split_proj_mhc_set_routed: previous routed tuple unconsumed"
        )
    _SPLIT_STATE["routed"] = routed


def split_proj_mhc_op():
    return _SPLIT_PROJ_MHC_OP


def _split_halves(t_loc: int) -> tuple[int, int]:
    s0 = (t_loc * _SPLIT_NUM + 15) // 16
    s1 = (t_loc * (16 - _SPLIT_NUM) + 15) // 16
    return s0, s1


def _is_split_eligible(t_loc: int, s0: int, s1: int) -> bool:
    return (
        t_loc >= 1536
        and t_loc % 256 == 0
        and s0 + s1 == t_loc
        and s0 % 128 == 0
        and s1 % 128 == 0
    )


def _get_or_build_split_proj_mhc_op(mesh):
    global _SPLIT_PROJ_MHC_OP
    if _SPLIT_PROJ_MHC_OP is not None:
        return _SPLIT_PROJ_MHC_OP
    from vllm_torchtpu.kernels.deepseek_v41 import output_projection as op_mod
    from vllm_torchtpu.kernels.deepseek_v41.mhc import shifted_post_pre_rms as mhc_mod
    from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41 import (
        deepseek_v41_mhc_op,
    )
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.csa2_adapter import _project_out

    ep = int(mesh.size)
    p = PartitionSpec(EP_AXIS_NAME)
    r = PartitionSpec()
    in_sp = (p, r, r, r, r, p, p, p, r, r, r, p, r)

    def _split_fn(
        output: jax.Array,
        wa: jax.Array,
        sa: jax.Array,
        wb: jax.Array,
        sb: jax.Array,
        flat: jax.Array,
        post: jax.Array,
        comb: jax.Array,
        weight: jax.Array,
        scale: jax.Array,
        base: jax.Array,
        pre: jax.Array,
        norm_weight: jax.Array,
        rms_eps: float,
        pre_eps: float,
        sinkhorn_eps: float,
        post_multiplier: float,
        repeats: int,
        norm_eps: float,
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        def _local(
            out_l,
            wa_r,
            sa_r,
            wb_r,
            sb_r,
            flat_l,
            post_l,
            comb_l,
            w_r,
            sc_r,
            b_r,
            pre_l,
            nw_r,
        ):
            t_loc, mult = pre_l.shape
            dim = flat_l.shape[1] // mult
            s0, s1 = _split_halves(t_loc)
            if _is_split_eligible(t_loc, s0, s1):
                sa_1d = sa_r.reshape(-1)
                if not (
                    op_mod.is_supported(out_l, wa_r, sa_1d, wb_r, sb_r)
                    and mhc_mod.is_supported_shape(t_loc, mult, dim)
                    and out_l.shape[0] >= t_loc
                ):
                    raise RuntimeError(
                        f"split_proj_mhc unsupported shape: t={t_loc} "
                        f"out={out_l.shape} mult={mult} dim={dim}"
                    )
                ep_flag = envs.TPU_DEEPSEEK_V41_MHC_EARLY_PREP
                mhc_kw = dict(
                    rms_eps=rms_eps,
                    hc_pre_eps=pre_eps,
                    hc_sinkhorn_eps=sinkhorn_eps,
                    hc_post_mult_value=post_multiplier,
                    sinkhorn_repeat=repeats,
                    norm_weight=nw_r,
                    norm_eps=norm_eps,
                    early_prep=ep_flag,
                    return_fp8=True,
                )
                po0 = op_mod.fused_output_projection(
                    out_l, wa_r, sa_1d, wb_r, sb_r, row_start=0, row_count=s0
                ).astype(flat_l.dtype)
                carry, q0, rs0 = mhc_mod.shifted_post_pre_rms(
                    po0,
                    flat_l,
                    post_l,
                    comb_l,
                    w_r,
                    sc_r,
                    b_r,
                    pre_l,
                    row_start=0,
                    row_count=s0,
                    return_raw_carry=True,
                    **mhc_kw,
                )
                g0 = jax.lax.all_gather(
                    q0.reshape(s0, dim // 128, 128), EP_AXIS_NAME, axis=0, tiled=True
                )
                po1 = op_mod.fused_output_projection(
                    out_l, wa_r, sa_1d, wb_r, sb_r, row_start=s0, row_count=s1
                ).astype(flat_l.dtype)
                fn_l, np_l, nc_l, val_l, npr_l, q1, rs1 = mhc_mod.shifted_post_pre_rms(
                    po1,
                    flat_l,
                    post_l,
                    comb_l,
                    w_r,
                    sc_r,
                    b_r,
                    pre_l,
                    row_start=s0,
                    row_count=s1,
                    out_buffers_in=carry,
                    **mhc_kw,
                )
                g0, q1 = jax.lax.optimization_barrier((g0, q1))
                g1 = jax.lax.all_gather(
                    q1.reshape(s1, dim // 128, 128), EP_AXIS_NAME, axis=0, tiled=True
                )
                return (
                    fn_l,
                    np_l,
                    nc_l,
                    val_l,
                    npr_l,
                    jax.lax.bitcast_convert_type(g0, jnp.uint8),
                    jax.lax.bitcast_convert_type(g1, jnp.uint8),
                    rs0,
                    rs1,
                )
            po = _project_out(out_l, wa_r, sa_r, wb_r, sb_r)
            fn_l, np_l, nc_l, val_l, npr_l = deepseek_v41_mhc_op._post_pre_rms_jax(
                po,
                flat_l,
                post_l,
                comb_l,
                w_r,
                sc_r,
                b_r,
                pre_l,
                nw_r,
                rms_eps,
                pre_eps,
                sinkhorn_eps,
                post_multiplier,
                repeats,
                norm_eps,
            )
            return (
                fn_l,
                np_l,
                nc_l,
                val_l,
                npr_l,
                jnp.zeros((ep * s0, dim // 128, 128), jnp.uint8),
                jnp.zeros((ep * s1, dim // 128, 128), jnp.uint8),
                jnp.zeros((s0, 1), jnp.float32),
                jnp.zeros((s1, 1), jnp.float32),
            )

        return jax.shard_map(
            _local, mesh=mesh, in_specs=in_sp, out_specs=(p,) * 9, check_vma=False
        )(
            output,
            wa,
            sa,
            wb,
            sb,
            flat,
            post,
            comb,
            weight,
            scale,
            base,
            pre,
            norm_weight,
        )

    op = jax_op(
        "pallas::dsv41_split_proj_mhc_ag",
        _split_fn,
        mesh=mesh,
        input_partition_specs=in_sp + (None,) * 6,
        output_partition_specs=(p,) * 9,
    )

    def _fake(
        output, wa, sa, wb, sb, flat, post, comb, weight, scale, base, pre, *args
    ):
        tokens, mult = pre.shape
        dim = flat.shape[1] // mult
        s0, s1 = _split_halves(tokens)
        return (
            torch.empty_like(flat),
            scale.new_empty((tokens, mult, 1)),
            scale.new_empty((tokens, mult, mult)),
            flat.new_empty((tokens, dim)),
            scale.new_empty((tokens, mult)),
            flat.new_empty((ep * s0, dim // 128, 128), dtype=torch.uint8),
            flat.new_empty((ep * s1, dim // 128, 128), dtype=torch.uint8),
            flat.new_empty((s0, 1), dtype=torch.float32),
            flat.new_empty((s1, 1), dtype=torch.float32),
        )

    op.register_fake(_fake)
    _SPLIT_PROJ_MHC_OP = op
    logger.info("Built split_proj_mhc_ag op | ep=%d split_num=%d/16", ep, _SPLIT_NUM)
    return op


# Set beside the op when it was built with the layer's shared expert inside
# (MOE_FUSED_EP_PUSH_SHARED_EXPERT): the swiglu limit it closed over.
FUSED_MOE_EP_SHARED_LIMIT_ATTR = "_fused_moe_ep_shared_limit"

# Set on a DSpark draft layer's routed experts (the object prebuild receives)
# by `mark_dspark_draft_moe`, so that prebuild can build that layer's op with
# draft-only knobs without the target model's layers seeing them.
DSPARK_DRAFT_MOE_ATTR = "_dspark_draft_moe"


def mark_dspark_draft_moe(experts) -> None:
    """Tag a DSpark draft layer's `ffn.experts` (a MoE runner, or the routed
    experts themselves) before its weights are processed."""
    setattr(getattr(experts, "routed_experts", experts), DSPARK_DRAFT_MOE_ATTR, True)


def _squeeze_channel_scale(
    scale: torch.Tensor, experts: int, channels: int
) -> torch.Tensor | None:
    """Our GMM scales are 4-D ``[E, blocks, 1, N]``; the kernel takes ``[E, N]``.

    Only the per-output-channel form (one block) converts: a real block-scaled
    weight is a different kernel format and is refused rather than silently
    flattened.
    """
    if scale is None:
        return None
    s = scale
    while s.ndim > 2:
        if s.shape[1] != 1:
            return None
        s = s.squeeze(1)
    if s.shape != (experts, channels):
        return None
    return s.contiguous()


def fused_moe_ep_supported(owner: Any) -> bool:
    """Whether `prebuild_fused_moe_ep` armed the fused path for this layer.

    `owner` is the layer's quant method -- one per MoE layer -- or anything
    else prebuild's result was recorded on. Asked per layer rather than per
    process because prebuild refuses on things that vary by layer, so a
    process-wide answer would let a refused layer run through an armed one's
    program.

    Takes no tensor on purpose. A per-step choice would have to branch on the
    token count, and vLLM traces the backbone once with that dimension dynamic,
    so the first bucket traced freezes the decision for every other bucket:
    measured, gating that way fused one of eleven buckets and gave back the
    whole win (30,667 tok/s against 33,304). vllm-torchtpu #474 exists to fix
    exactly that, by reading Dynamo's shape guards and retracing per bucket. It
    was tried here and reverted -- its warmup ladder goes out of step with a
    partition that falls mid-ladder ("artifact_compile_range_8_8 was left to a
    later trace (s18 >= 128) and never compiled"), and every request failed.
    Revisit if that PR lands with the ladder issue resolved; the gain on offer
    is decode steps skipping this kernel's ~180 us per-call fixed cost.
    """
    return getattr(owner, FUSED_MOE_EP_OP_ATTR, None) is not None


def _build_op(
    mesh,
    topk: int,
    renormalize: bool,
    activation: str,
    mesh_expert_order: tuple[int, ...] | None,
    sharded_plan: bool,
    weight_format="fp8",
    rhs_qb=None,
    scoring_fn="softmax",
    has_score_bias=False,
    routed_scaling_factor=1.0,
    has_hash_ids=False,
    *,
    token_replica_groups=None,
    logical_intermediate_size: int | None = None,
    has_expert_slot=False,
    has_expert_load=False,
    row_score_bias=False,
    dspark_draft=False,
    shared_limit: float | None = None,
    has_split_routed: bool = False,
):
    """The op for this closure, built once per distinct closure and reused.

    `row_score_bias` takes `score_bias` as [tokens, experts], sharded like the
    tokens, instead of one replicated row.

    `dspark_draft` marks a DSpark draft layer (`mark_dspark_draft_moe`). Under
    the push build and TPU_DSPARK_DRAFT_MOE_TUNING it gets its own knobs,
    sc_prepush=1 and two tile-height rungs, in place of the process-wide envs;
    every other layer is built exactly as before.

    `has_expert_slot` adds the expert layout's slot table as one more
    replicated operand (expert_placement.py): the table's values are data, so
    every placed layer of a model shares this one op and one exported program
    per shape. A `shared_limit` adds the layer's FP8 shared expert (w13, s13,
    w2, s2; replicated) as four trailing operands, computed inside the op
    (push only), and the op returns (routed, shared).
    """
    from vllm_torchtpu.compilation.moe_preprocessing import prepare_moe_preprocessing
    from vllm_torchtpu.kernels.fused_moe.v2 import WeightFormat, fused_ep_moe_v2

    moe_layer = fused_ep_moe_v2
    impl_kw = {}
    if envs.MOE_FUSED_EP_KERNEL_IMPL == "push":
        # Same operands and admission as v2; only the dispatch differs. The
        # push build's own knobs are read here, never inside kernels/.
        from vllm_torchtpu.kernels.experimental.push_fused_moe import (
            fused_ep_moe_push as moe_layer,
        )

        impl_kw = dict(
            sc_prepush=envs.MOE_FUSED_EP_PUSH_SC_PREPUSH,
            tc_exchange=envs.MOE_FUSED_EP_PUSH_TC_EXCHANGE,
            height_rungs_override=envs.MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE,
            tail_barrier=envs.MOE_FUSED_EP_PUSH_TAIL_BARRIER,
            onehot_slots=envs.MOE_FUSED_EP_PUSH_ONEHOT_SLOTS,
            hbm_staging=envs.MOE_FUSED_EP_PUSH_HBM_STAGING,
            dispatch_ahead=envs.MOE_FUSED_EP_PUSH_DISPATCH_AHEAD,
            matmul_scale_repeat=envs.MOE_FUSED_EP_PUSH_MATMUL_SCALE_REPEAT,
            exchange_row_gather=envs.MOE_FUSED_EP_PUSH_EXCHANGE_ROW_GATHER,
            bf16_sort_counts=envs.MOE_FUSED_EP_PUSH_BF16_SORT_COUNTS,
            slim_prepush_barrier=envs.MOE_FUSED_EP_PUSH_SLIM_PREPUSH_BARRIER,
            fused_dispatch_meta=envs.MOE_FUSED_EP_PUSH_FUSED_DISPATCH_META,
            table_kernel=envs.MOE_FUSED_EP_PUSH_TABLE_KERNEL,
            exchange_tables=envs.MOE_FUSED_EP_PUSH_EXCHANGE_TABLES,
            kernel_plan_tables=envs.MOE_FUSED_EP_PUSH_KERNEL_PLAN_TABLES,
            light_prepush=envs.MOE_FUSED_EP_PUSH_LIGHT_PREPUSH,
            single_barrier=envs.MOE_FUSED_EP_PUSH_SINGLE_BARRIER,
            early_scale_scatter=envs.MOE_FUSED_EP_PUSH_EARLY_SCALE_SCATTER,
        )
        if dspark_draft and envs.TPU_DSPARK_DRAFT_MOE_TUNING:
            impl_kw.update(sc_prepush=1, height_rungs_override=2)

    preprocess_topology = prepare_moe_preprocessing(mesh)

    key = (
        preprocess_topology,
        topk,
        renormalize,
        activation,
        mesh_expert_order,
        sharded_plan,
        weight_format,
        rhs_qb,
        scoring_fn,
        has_score_bias,
        routed_scaling_factor,
        has_hash_ids,
        token_replica_groups,
        logical_intermediate_size,
        has_expert_slot,
        has_expert_load,
        row_score_bias,
        envs.MOE_FUSED_EP_KERNEL_IMPL,
        tuple(sorted(impl_kw.items())),
        has_expert_slot,
        shared_limit,
        has_split_routed,
    )
    cached = _OPS.get(key)
    if cached is not None:
        return cached

    # Each distinct closure gets its own torch op name: two `CustomOpDef`s
    # registered under one qualname do not raise, they silently share a
    # dispatch entry, and the second closure would then serve the first.
    name = FUSED_MOE_EP_OP_NAME if not _OPS else f"{FUSED_MOE_EP_OP_NAME}_{len(_OPS)}"

    routing_kw = dict(
        scoring_fn=scoring_fn, routed_scaling_factor=routed_scaling_factor
    )

    if shared_limit is not None and envs.MOE_FUSED_EP_KERNEL_IMPL != "push":
        raise ValueError("MOE_FUSED_EP_PUSH_SHARED_EXPERT needs the push kernel")

    def call(x, w1, w2, w1_scale, w2_scale, gating, rank, **bias_kw):
        if shared_limit is not None:
            bias_kw["shared_expert"] = tuple(bias_kw.pop(n) for n in _SHARED_OPERANDS)
            bias_kw["shared_limit"] = shared_limit
        if has_split_routed:
            g0, g1, rs0, rs1 = (bias_kw.pop(n) for n in _SPLIT_RO_OPERANDS)
            ep = int(mesh.size)
            t_loc = x.shape[0] // ep
            s0, s1 = _split_halves(t_loc)
            if _is_split_eligible(t_loc, s0, s1):
                if (
                    g0.shape[0] != ep * ep * s0
                    or g1.shape[0] != ep * ep * s1
                    or rs0.shape[0] != ep * s0
                    or rs1.shape[0] != ep * s1
                ):
                    raise ValueError(
                        f"split routed shape mismatch: g0={g0.shape} g1={g1.shape} "
                        f"rs0={rs0.shape} rs1={rs1.shape} ep={ep} s0={s0} s1={s1}"
                    )
                bias_kw["stage"] = "compute"
                bias_kw["routed"] = (
                    jax.lax.bitcast_convert_type(g0, jnp.float8_e4m3fn),
                    jax.lax.bitcast_convert_type(g1, jnp.float8_e4m3fn),
                    rs0,
                    rs1,
                )
        # The router's top-k selector writes into an f32 accumulator ref, so a
        # bf16 gate output -- which is what the model's gate matmul produces --
        # fails inside the kernel on a dtype mismatch. Widen at the boundary;
        # softmax runs in f32 on this path anyway.
        return moe_layer(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating.astype(jnp.float32),
            rank=rank,
            topk=topk,
            renormalize=renormalize,
            mesh=mesh,
            preprocess_topology=preprocess_topology,
            capacity=_TILE_M,
            block=None,
            ragged_stride=None,
            weight_format=WeightFormat(weight_format),
            rhs_qb=rhs_qb,
            act_fn=activation,
            mesh_ep_ranks=mesh_expert_order,
            sharded_plan=sharded_plan,
            token_replica_groups=token_replica_groups,
            logical_intermediate_size=logical_intermediate_size,
            **impl_kw,
            **bias_kw,
            **routing_kw,
        )

    # Every operand is annotated jax.Array: torch_tpu infers static argnums
    # from the signature and refuses an unannotated one.
    def moe(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return call(x, w1, w2, w1_scale, w2_scale, gating, rank)

    def moe_with_score_bias(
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
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            score_bias=score_bias.astype(jnp.float32),
        )

    def moe_with_hash_ids(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        hash_ids: jax.Array,
    ) -> jax.Array:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            hash_topk_ids=hash_ids.astype(jnp.int32),
        )

    def moe_with_expert_slot(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        expert_slot: jax.Array,
    ) -> jax.Array:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            expert_slot=expert_slot,
        )

    def moe_with_score_bias_expert_slot(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        score_bias: jax.Array,
        expert_slot: jax.Array,
    ) -> jax.Array:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            score_bias=score_bias.astype(jnp.float32),
            expert_slot=expert_slot,
        )

    def moe_with_hash_ids_expert_slot(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        hash_ids: jax.Array,
        expert_slot: jax.Array,
    ) -> jax.Array:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            hash_topk_ids=hash_ids.astype(jnp.int32),
            expert_slot=expert_slot,
        )

    def moe_with_expert_slot_expert_load(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        expert_slot: jax.Array,
        expert_load: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            expert_slot=expert_slot,
            expert_load=expert_load,
        )

    def moe_with_score_bias_expert_slot_expert_load(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        score_bias: jax.Array,
        expert_slot: jax.Array,
        expert_load: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            score_bias=score_bias.astype(jnp.float32),
            expert_slot=expert_slot,
            expert_load=expert_load,
        )

    def moe_with_hash_ids_expert_slot_expert_load(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        hash_ids: jax.Array,
        expert_slot: jax.Array,
        expert_load: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            hash_topk_ids=hash_ids.astype(jnp.int32),
            expert_slot=expert_slot,
            expert_load=expert_load,
        )

    assert not (has_score_bias and has_hash_ids)
    assert not (has_expert_load and not has_expert_slot)
    spec = PartitionSpec(EP_AXIS_NAME)
    # The score-correction bias is indexed by GLOBAL expert id and read by
    # every shard for its own tokens, so it is replicated where the other
    # seven are sharded on axis 0. The spec tuple goes straight to shard_map,
    # so a heterogeneous tuple is what it wants; the bias is NOT closed over
    # as a constant because it differs per layer and `_OPS` would then key one
    # exported program per MoE layer.
    input_specs = (
        (spec,) * 7
        + (((spec if row_score_bias else PartitionSpec()),) if has_score_bias else ())
        + ((spec,) if has_hash_ids else ())
        # The slot table is indexed by global expert id too: replicated.
        + ((PartitionSpec(),) if has_expert_slot else ())
        # The routed-row accumulator is per physical slot and identical on
        # every shard: replicated, donated, returned as a second output.
        + ((PartitionSpec(),) if has_expert_load else ())
        # Every rank holds the whole shared expert.
        + (PartitionSpec(),)
        * (len(_SHARED_OPERANDS) if shared_limit is not None else 0)
        + ((spec,) * 4 if has_split_routed else ())
    )
    load_argnum = 7 + has_score_bias + has_hash_ids + has_expert_slot
    # Stock jax_op. It used to size its outputs from the export's avals, where
    # a shard_map result is recorded as replicated, so this rank's 2048 rows
    # came back claiming the mesh-wide 16384; `sharded_jax_op`, a local copy of
    # JaxCallable with that one line replaced, was the way around it. Torchtpu
    # takes output_partition_specs itself now, which is the same information
    # without a copy of anyone's source.
    if has_expert_slot or shared_limit is not None or has_split_routed:
        fn = _operand_fn(
            call,
            ("score_bias",) * has_score_bias
            + ("hash_ids",) * has_hash_ids
            + ("expert_slot",) * has_expert_slot
            + ("expert_load",) * has_expert_load
            + (_SHARED_OPERANDS if shared_limit is not None else ())
            + (_SPLIT_RO_OPERANDS if has_split_routed else ()),
            outputs=1 + has_expert_load + (shared_limit is not None),
        )
    elif has_score_bias:
        fn = moe_with_score_bias
    elif has_hash_ids:
        fn = moe_with_hash_ids
    else:
        fn = moe
    # One spec per output (a single spec for a tuple fails Dynamo's output
    # pytree): the accumulator is replicated, the shared expert sharded like x.
    out_specs = (
        (spec,)
        + ((PartitionSpec(),) if has_expert_load else ())
        + ((spec,) if shared_limit is not None else ())
    )
    op = jax_op(
        name,
        fn,
        mesh=mesh,
        # x, w1, w2, w1_scale, w2_scale, gating, rank [, score_bias | hash_ids]
        # [, expert_slot] [, expert_load] -- and the output is sharded on
        # axis 0 like x, followed by the updated accumulator when it is taken
        # and the shared expert when it is computed in the op.
        input_partition_specs=input_specs,
        output_partition_specs=out_specs if len(out_specs) > 1 else spec,
        donate_argnums=(load_argnum,) if has_expert_load else None,
    )

    # Replaces the fake jax_op installs, which resolves the output aval by
    # running a real `jax.export` every time Dynamo traces the op. This kernel
    # returns the rows it was given, so the answer is known without exporting.
    def _fake(x, *args, **_kwargs):
        outs = (torch.empty_like(x),)
        if has_expert_load:
            outs += (torch.empty_like(args[load_argnum - 1]),)
        if shared_limit is not None:
            outs += (torch.empty_like(x),)
        return outs if len(outs) > 1 else outs[0]

    op.register_fake(_fake)
    _OPS[key] = op
    return op


# The dtype each optional operand is handed to fused_ep_moe_v2 in; None keeps it.
_OPERAND_DTYPES = {
    "score_bias": jnp.float32,
    "hash_ids": jnp.int32,
    "expert_slot": None,
    "expert_load": jnp.int32,
    **dict.fromkeys(("shared_w13", "shared_s13", "shared_w2", "shared_s2")),
    **dict.fromkeys(("split_g0", "split_g1", "split_rs0", "split_rs1")),
}
# Operands whose keyword in the kernel call differs from their operand name.
_KERNEL_KWARGS = {"hash_ids": "hash_topk_ids"}
_SHARED_OPERANDS = ("shared_w13", "shared_s13", "shared_w2", "shared_s2")
_SPLIT_RO_OPERANDS = ("split_g0", "split_g1", "split_rs0", "split_rs1")


def _operand_fn(call, names, outputs=1):
    """`call` behind the signature (x, w1, w2, w1_scale, w2_scale, gating,
    rank, *names), every operand annotated jax.Array as torch_tpu requires.

    The three fixed-arity functions in _build_op cover the unplaced layers and
    keep their programs as they were; every combination with a slot table goes
    through here instead of one more hand-written function per combination.
    """
    import inspect
    import types

    fixed = ("x", "w1", "w2", "w1_scale", "w2_scale", "gating", "rank")

    def fn(*operands):
        extra = dict(zip(names, operands[len(fixed) :], strict=True))
        kw = {
            _KERNEL_KWARGS.get(n, n): (
                v if _OPERAND_DTYPES[n] is None else v.astype(_OPERAND_DTYPES[n])
            )
            for n, v in extra.items()
        }
        return call(*operands[: len(fixed)], **kw)

    param = inspect.Parameter.POSITIONAL_OR_KEYWORD
    ret = (
        jax.Array if outputs == 1 else types.GenericAlias(tuple, (jax.Array,) * outputs)
    )
    fn.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter(n, param, annotation=jax.Array) for n in fixed + names],
        return_annotation=ret,
    )
    fn.__annotations__ = {n: jax.Array for n in fixed + names} | {"return": ret}
    fn.__name__ = "moe_with_" + "_".join(names)
    return fn


def _route_padded_rows_nowhere(
    router_logits: torch.Tensor, *, counted: bool = False
) -> torch.Tensor:
    """Padded rows get -inf logits, which the kernel's router reads as an
    invalid row (`_row_routes`): no expert computes or returns it. Real rows
    keep their logits, so their routing and output do not change. `counted`
    says this layer's routed rows reach the expert-load counts (it has an
    accumulator)."""
    padded = token_padding.local_padding_rows(router_logits.shape[0], counted=counted)
    if padded is None:
        return router_logits
    return router_logits.masked_fill(padded[:, None], float("-inf"))


def fused_moe_ep(
    owner: Any,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    router_logits: torch.Tensor,
    score_bias: torch.Tensor | None = None,
    hash_ids: torch.Tensor | None = None,
    expert_slot: torch.Tensor | None = None,
    expert_load: torch.Tensor | None = None,
    shared_expert: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run one MoE layer through the fused EP kernel.

    Takes this rank's own tokens and returns this rank's own tokens: the
    dispatch and combine happen inside the program, so the caller must not
    all-gather the input or reduce-scatter the output. `owner` is the layer's
    quant method, the same object `fused_moe_ep_supported` was asked about;
    only call this when that said yes.

    `score_bias` is the layer's `e_score_correction_bias`, [global experts]
    f32, or [tokens, global experts] with one row per token when prebuild was
    given `row_score_bias`; `hash_ids` is `hash_topk_ids_operand`'s [tokens,
    topk] i32 table lookup; `expert_slot` is a placed layer's slot table
    (`expert_placement.expert_slot_table`); `expert_load` is the layer's
    routed-row accumulator (`expert_load.operand`), donated to the op and
    written back here. Each must be passed exactly when
    prebuild saw the corresponding thing on the layer -- prebuild built the
    op's signature around that. Getting it wrong is a torch arity error at the
    first call, not a wrong answer. `shared_expert` (w13, s13, w2, s2) goes
    with an op built with a shared limit, which then returns (routed, shared).
    """
    op = getattr(owner, FUSED_MOE_EP_OP_ATTR)
    router_logits = _route_padded_rows_nowhere(
        router_logits, counted=expert_load is not None
    )
    if w1.dtype == torch.float4_e2m1fn_x2:
        # FP4 scales are already [E, K/block, N] (or the kernel's row-padded
        # flat [E * rows, N]). Even a single block must retain its axis; the
        # per-channel helper would incorrectly drop it.
        scales = (w1_scale, w2_scale)
    else:
        scales = (
            _squeeze_channel_scale_checked(w1_scale),
            _squeeze_channel_scale_checked(w2_scale),
        )
    extra = tuple(
        t for t in (score_bias, hash_ids, expert_slot, expert_load) if t is not None
    )
    extra += tuple(shared_expert or ())
    routed = _SPLIT_STATE["routed"]
    if routed is not None and id(op) in _SPLIT_ROUTED_OPS:
        _SPLIT_STATE["routed"] = None
        result = _SPLIT_ROUTED_OPS[id(op)](
            hidden_states, w1, w2, *scales, router_logits, _RANK_BUFFER, *extra, *routed
        )
    else:
        if routed is not None:
            raise RuntimeError("split routed tuple left unconsumed on unarmed MoE op")
        result = op(hidden_states, w1, w2, *scales, router_logits, _RANK_BUFFER, *extra)
    if expert_load is None:
        return result
    out, updated, *shared = result
    # The operand was donated: the buffer holds nothing useful until this.
    expert_load.copy_(updated)
    return (out, *shared) if shared else out


# The buffer `register_score_bias_buffer` stages the bias operand under, and
# the name callers read back to hand to `fused_moe_ep`.
FUSED_MOE_EP_SCORE_BIAS_ATTR = "_tpu_fused_score_bias"


def register_score_bias_buffer(layer) -> torch.Tensor | None:
    """Stage `e_score_correction_bias` as the f32 operand the op takes.

    Done once at weight load for the same reason the scale buffers are: the
    parameter is f32 already on every checkpoint seen so far, but `.float()`
    inside the compiled forward would be a cast per layer per step on a
    tensor that never changes. Returns the buffer, or None when the layer has
    no bias -- which is also what `fused_moe_ep` wants to be handed.
    """
    bias = getattr(layer, "e_score_correction_bias", None)
    if bias is None:
        return None
    staged = bias.detach().to(torch.float32).contiguous()
    layer.register_buffer(FUSED_MOE_EP_SCORE_BIAS_ATTR, staged, persistent=False)
    return staged


def score_bias_operand(layer) -> torch.Tensor | None:
    """The staged bias for this layer, or None. Safe inside a traced forward."""
    return getattr(layer, FUSED_MOE_EP_SCORE_BIAS_ATTR, None)


def hash_topk_ids_operand(layer, input_ids: torch.Tensor | None) -> torch.Tensor | None:
    """DeepSeek-V4's per-token expert ids, or None for a top-k layer.

    The table lookup stays out here rather than moving into the kernel: it is
    one gather of `[tokens, topk]` int32 against a table the kernel would
    otherwise have to hold, and it is the same expression the grouped-matmul
    path routes with (`moe_routing._hash_moe_select`), so the two paths cannot
    drift into selecting different experts.

    `input_ids` must be this rank's OWN ids, one per row of the hidden states
    the kernel is about to be handed -- an armed layer owns its dispatch, so
    vLLM does not DP-gather the rows and the ids must not be gathered either.
    """
    table = getattr(layer, "hash_indices_table", None)
    if table is None:
        return None
    if input_ids is None:
        raise ValueError(
            "the fused EP MoE kernel is armed for a hash-routed layer, which "
            "selects its experts from input_ids, and none were supplied"
        )
    return table[input_ids.long().flatten()].to(torch.int32)


def _mesh_expert_order(ep: int) -> tuple[int, ...] | None:
    """Which EP rank's expert block belongs at each mesh index, or None.

    The tuple is static configuration closed into the JAX op. The router keeps
    its original EP-rank order; only the selected expert IDs are mapped inside
    the op after top-k.
    """
    order = ep_rank_order()
    if order is None:
        return None
    order = tuple(order)
    if tuple(sorted(order)) != tuple(range(ep)):
        raise ValueError(f"EP rank order must permute range({ep}); got {order}")
    if order == tuple(range(ep)):
        return None
    # A tuple, not a list: `info_once` keys its cache on the arguments.
    logger.info_once(
        "Fused EP MoE: EP ranks are not in device-id order, so the expert "
        "IDs are relabelled after top-k | ep_rank_at_mesh_index=%s",
        order,
    )
    return order


def _squeeze_channel_scale_checked(scale: torch.Tensor) -> torch.Tensor:
    """`_squeeze_channel_scale` without the shape arguments, for the hot path.

    Prebuild already proved the layout converts for THIS layer, so this only
    has to do it. The `shape[1] == 1` condition is what prebuild proved and is
    kept here anyway: without it a non-singleton axis makes `squeeze` a no-op
    and the loop cannot terminate, and the only in-trace way to say so --
    raising -- reaches the operator as `Unsupported: Observed exception` with
    the message discarded, because vLLM compiles the backbone with
    `fullgraph=True`.
    """
    s = scale
    while s.ndim > 2 and s.shape[1] == 1:
        s = s.squeeze(1)
    return s


def prebuild_fused_moe_ep(
    layer,
    topk: int,
    renormalize: bool,
    activation: str,
    *,
    weight_format="fp8",
    rhs_qb=None,
    weights=None,
    supplies_hash_ids=False,
    logical_intermediate_size: int | None = None,
    policy: FusedEPPolicy = FusedEPPolicy.LEGACY,
    row_score_bias: bool = False,
    shared_limit: float | None = None,
) -> Any | None:
    """Resolve the mesh and build the fused-EP op for one layer.

    Called once per layer from `process_weights_after_loading`. Everything here
    is forbidden inside a compiled forward: mapping EP ranks to TPU device ids
    is an `all_gather_object`, and a `Mesh` cannot survive Dynamo's tracing.

    Returns the op to serve this layer with, or None on any refusal. The caller
    records it, which is what makes arming per layer rather than per process --
    several of the refusals below read things that vary by layer.

    `supplies_hash_ids` says the caller will pass `hash_topk_ids_operand` on
    every forward. Hash routing is a property of the LAYER, but whether it can
    be served is a property of the quant method calling this: only the
    DeepSeek-V4 MXFP4 method is handed `input_ids`, and arming a hash-routed
    layer under a method that is not would route every token by top-k instead,
    silently. So the layer's table alone does not admit it; the caller's
    promise does.

    `weights` optionally supplies (w1, w2, w1_scale, w2_scale) before they are
    installed on the layer. NVFP4 uses meta tensors describing the proposed
    requantized layout so admission precedes any lossy weight conversion.
    The caller must validate the actual prepared tensors before installing
    them; the built op closes over configuration, never these tensors.
    `logical_intermediate_size` certifies trailing zero-padded gate/up and
    down weights; only the loader that creates that padding may supply it.
    `row_score_bias` says the caller will pass `score_bias` as [tokens,
    experts], one row per token, instead of the staged [experts] vector.
    `shared_limit` builds the op with the layer's shared expert inside (see
    `_build_op`); the caller then passes it on every forward.
    """
    if policy == FusedEPPolicy.LEGACY:
        if not envs.USE_MOE_FUSED_EP_KERNEL:
            return None
        if weight_format == "fp4" and not envs.MOE_FUSED_EP_ENABLE_W4A8:
            return None

    # The experts have to actually be expert-parallel. vLLM builds an EP group
    # for every MoE model whether or not `--enable-expert-parallel` was passed
    # (`initialize_model_parallel` gates only on `model_config.is_moe`), so the
    # mesh alone does not answer this. With the experts replicated, each rank
    # holds the WHOLE expert set, and the kernel would read its shard as one
    # 1/ep block of a global set ep times too large -- a mis-addressed expert
    # lookup, or a late shape error, never a clear refusal.
    if not layer.moe_config.moe_parallel_config.use_ep:
        logger.info_once(
            "Fused EP MoE not engaged: the experts are replicated rather than "
            "expert-parallel, so each shard would hold the whole expert set."
        )
        return None

    # The token-gather table remains in HBM and is streamed through two fixed
    # SMEM windows, so TP and a 4K bucket do not exceed the compile-time SMEM
    # limit. The fused EP program assigns disjoint slices of replicated TP
    # inputs and restores their outputs using native TP groups. The TPU MoERunner
    # patch suppresses its explicit PCP all-gather/reduce-scatter only for a
    # layer this function actually arms; refused layers keep the old fallback.
    # Consequently the kernel is the sole dispatch/combine owner under PCP,
    # independent of whether the separate GMM chunk pipeline is enabled.
    pcp = _pcp_size(layer)
    mesh = build_ep_mesh()
    if mesh is None:
        logger.info_once(
            "Fused EP MoE requested but there is no EP group; "
            "the grouped-matmul path serves every step."
        )
        return None
    ep = mesh.shape[EP_AXIS_NAME]

    gather_bytes = token_gather_smem_bytes(_TILE_M)
    needed_smem = _SMEM_OVERHEAD_BYTES + gather_bytes
    smem = _smem_capacity_bytes()
    if needed_smem > smem:
        logger.warning_once(
            "Fused EP MoE not engaged: its fixed routing working set needs "
            "%d B of this chip's %d B SMEM (%d B for two streamed "
            "token-gather windows and about %d B for resident tables and "
            "compiler working memory).",
            needed_smem,
            smem,
            gather_bytes,
            _SMEM_OVERHEAD_BYTES,
        )
        return None
    global _RANK_BUFFER
    # The kernel's index is this rank's position in the mesh, which since
    # #3522 is ordered by rank, so the position is the EP rank.
    _RANK_BUFFER = torch.tensor(
        [[ep_mesh_index()]], dtype=torch.int32, device=layer.w13_weight.device
    )
    mesh_expert_order = _mesh_expert_order(ep)

    if weights is None:
        if weight_format == "fp4":
            weights = (
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale,
                layer.w2_weight_scale,
            )
        else:
            weights = (
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight_scale_inv,
            )
    w1, w2, w1_scale, w2_scale = weights
    local_experts, hidden = w1.shape[0], w1.shape[1]
    # Torch stores two FP4 output elements per byte; JAX sees the logical
    # width after the bridge converts the native FP4 tensor.
    inter = w1.shape[2] if weight_format == "fp4" else w1.shape[2] // 2

    # The threshold is applied here rather than per step: the op is shape
    # agnostic, so the only place a token count is known outside the traced
    # forward is the scheduler's cap. A deployment whose largest batch is below
    # the threshold never builds the op at all; one above it uses the kernel
    # for every step, decode included.
    max_node_tokens = _max_node_tokens(ep, pcp)
    if (
        policy == FusedEPPolicy.LEGACY
        and max_node_tokens < envs.MOE_FUSED_EP_KERNEL_MIN_TOKENS
    ):
        logger.info_once(
            "Fused EP MoE not engaged: the largest node-wide batch is %d "
            "tokens, below MOE_FUSED_EP_KERNEL_MIN_TOKENS=%d.",
            max_node_tokens,
            envs.MOE_FUSED_EP_KERNEL_MIN_TOKENS,
        )
        return None

    # The kernel reads a token's expert id as `mesh_index * (e_total // ep) +
    # j`, so it assumes every shard owns the same contiguous block. vLLM does
    # not: `determine_expert_map` hands the first `global % ep` ranks one extra
    # expert, and EPLB gives a rank more experts still. The grouped-matmul path
    # copes because it subtracts a per-rank `experts_start`; this one would
    # address the wrong shard for every id past the first uneven boundary,
    # silently. `local_experts * ep` is exactly the `e_total` the kernel will
    # derive from the global weight, so requiring the gate width to match it is
    # the same check the kernel would make if it made one.
    placed = expert_placement.expert_slot_table(layer)
    if placed is None:
        if layer.global_num_experts != local_experts * ep:
            logger.warning_once(
                "Fused EP MoE not engaged: the kernel needs one equal contiguous "
                "expert block per shard, but %d global experts over ep=%d does "
                "not divide into this rank's %d.",
                layer.global_num_experts,
                ep,
                local_experts,
            )
            return None
    else:
        # A placed layer keeps `global_num_experts` logical (the gate width)
        # and holds `slots` physical experts per rank; the kernel's e_total is
        # the physical count, which the layout fixes.
        physical = expert_placement.physical_experts(layer)
        if (
            local_experts * ep != physical
            or placed.shape[0] != layer.global_num_experts
        ):
            logger.warning_once(
                "Fused EP MoE not engaged: the expert layout places %d physical "
                "slots over %d logical experts, but this rank holds %d over "
                "ep=%d with a %d-wide gate.",
                physical,
                placed.shape[0],
                local_experts,
                ep,
                layer.global_num_experts,
            )
            return None

    reason = fused_moe_ep_unsupported_reason(
        layer,
        weights,
        activation,
        weight_format=weight_format,
        rhs_qb=rhs_qb,
        supplies_hash_ids=supplies_hash_ids,
    )
    if reason is not None:
        logger.warning_once("Fused EP MoE not engaged: %s", reason)
        return None

    sharded_plan = policy == FusedEPPolicy.REQUIRED or envs.MOE_FUSED_EP_V2_SHARDED_PLAN
    token_replica_groups = ep_token_replica_groups(
        is_sequence_parallel=layer.moe_config.moe_parallel_config.is_sequence_parallel
    )
    scoring_fn, has_score_bias, routed_scale = _routing_config(layer)
    has_hash_ids = getattr(layer, "hash_indices_table", None) is not None
    op = _build_op(
        mesh,
        topk,
        renormalize,
        activation,
        mesh_expert_order,
        sharded_plan,
        weight_format,
        rhs_qb,
        scoring_fn,
        has_score_bias,
        routed_scale,
        has_hash_ids,
        token_replica_groups=token_replica_groups,
        logical_intermediate_size=logical_intermediate_size,
        has_expert_slot=placed is not None,
        has_expert_load=placed is not None and expert_load_tap.enabled(),
        row_score_bias=row_score_bias,
        dspark_draft=bool(getattr(layer, DSPARK_DRAFT_MOE_ATTR, False)),
        shared_limit=shared_limit,
    )
    if (
        envs.MOE_FUSED_EP_KERNEL_IMPL != "push"
        and shared_limit is None
        and weight_format == "fp4"
        and not bool(getattr(layer, DSPARK_DRAFT_MOE_ATTR, False))
        and token_replica_groups is not None
        and len(token_replica_groups) == ep
        and all(len(g) == 1 for g in token_replica_groups)
        and id(op) not in _SPLIT_ROUTED_OPS
    ):
        _get_or_build_split_proj_mhc_op(mesh)
        _SPLIT_ROUTED_OPS[id(op)] = _build_op(
            mesh,
            topk,
            renormalize,
            activation,
            mesh_expert_order,
            sharded_plan,
            weight_format,
            rhs_qb,
            scoring_fn,
            has_score_bias,
            routed_scale,
            has_hash_ids,
            token_replica_groups=token_replica_groups,
            logical_intermediate_size=logical_intermediate_size,
            has_expert_slot=placed is not None,
            has_expert_load=placed is not None and expert_load_tap.enabled(),
            row_score_bias=row_score_bias,
            dspark_draft=False,
            shared_limit=None,
            has_split_routed=True,
        )
    logger.info_once(
        "Fused EP MoE armed | hidden=%d inter=%d local_experts=%d ep=%d "
        "pcp=%d topk=%d capacity=%d sharded_plan=%s format=%s rhs_qb=%s "
        "act=%s scoring=%s score_bias=%s hash_routing=%s routed_scale=%s "
        "token_replica_groups=%s expert_slot=%s",
        hidden,
        inter,
        local_experts,
        ep,
        pcp,
        topk,
        _TILE_M,
        sharded_plan,
        weight_format,
        rhs_qb,
        activation,
        scoring_fn,
        has_score_bias,
        has_hash_ids,
        routed_scale,
        token_replica_groups,
        None if placed is None else tuple(placed.shape),
    )
    # The chunked path stops applying the moment this arms, and would not say
    # so on its own: the fused call returns before `apply_monolithic` reaches
    # it.
    if envs.TPU_MOE_COLLECTION_CHUNK_SIZE:
        logger.warning_once(
            "Fused EP MoE armed, so TPU_MOE_COLLECTION_CHUNK_SIZE=%s is not in "
            "effect for this layer: the kernel exchanges inside its own "
            "program.",
            envs.TPU_MOE_COLLECTION_CHUNK_SIZE,
        )
    return op


def fused_moe_ep_unsupported_reason(
    layer,
    weights,
    activation,
    *,
    weight_format="fp8",
    rhs_qb=None,
    supplies_hash_ids=False,
) -> str | None:
    """Validate prepared (or meta) weights and routing before installation."""
    w1, w2, w1_scale, w2_scale = weights
    if w1.ndim != 3 or w2.ndim != 3 or w2.shape[0] != w1.shape[0]:
        return f"weight rank/expert mismatch {tuple(w1.shape)} {tuple(w2.shape)}"
    local_experts, hidden = w1.shape[:2]
    inter = w1.shape[2] if weight_format == "fp4" else w1.shape[2] // 2
    packing = 2 if weight_format == "fp4" else 1
    if w2.shape[1] != inter or w2.shape[2] * packing != hidden:
        return f"w2 {tuple(w2.shape)} is not [E, {inter}, {hidden}]"
    from vllm_torchtpu.kernels.fused_moe.v2.kernel import ACT_FNS

    if activation not in ACT_FNS:
        return (
            f"activation {activation!r} is not wired to the kernel's ACT_FNS {ACT_FNS}"
        )
    if weight_format == "fp4":
        if w1.dtype != torch.float4_e2m1fn_x2 or w2.dtype != w1.dtype:
            return "the FP4 form requires native float4_e2m1fn_x2 weights"
        if not isinstance(rhs_qb, int) or rhs_qb <= 0:
            return "NVFP4 fused EP requires a positive integer block size"
        # Match the packed-row geometry used by the kernel's FP4 readers.
        packed_row_tile = U32_SUBLANE_TILE * PACK4
        if rhs_qb % packed_row_tile:
            return (
                f"NVFP4 fused EP block-{rhs_qb} must be a multiple of "
                f"the packed-weight row tile ({packed_row_tile})"
            )
        if hidden % rhs_qb or inter % rhs_qb:
            return (
                f"NVFP4 fused EP block-{rhs_qb} must divide both "
                f"hidden={hidden} and inter={inter}"
            )
        for name, scale, k, n in (
            ("w1_scale", w1_scale, hidden, 2 * inter),
            ("w2_scale", w2_scale, inter, hidden),
        ):
            if tuple(scale.shape) != (local_experts, k // rhs_qb, 1, n):
                return f"{name} is not the block-{rhs_qb} K-major scale layout"
    elif weight_format == "fp8":
        if w1.dtype != torch.float8_e4m3fn or w2.dtype != w1.dtype:
            return "the kernel's fp8 form takes float8_e4m3fn expert weights"
        if _squeeze_channel_scale(w1_scale, local_experts, 2 * inter) is None:
            return "w1_scale is not the per-output-channel form the kernel takes"
        if _squeeze_channel_scale(w2_scale, local_experts, hidden) is None:
            return "w2_scale is not the per-output-channel form the kernel takes"
    else:
        return f"unsupported fused EP weight format {weight_format!r}"
    # The kernel takes expert biases (`has_w1_bias`/`has_w2_bias`) but this
    # bridge does not pass them, and dropping a bias is silent: the output is
    # simply wrong by the bias term on every routed token. Refuse until they
    # are wired through as operands.
    if (
        getattr(layer, "w13_bias", None) is not None
        or getattr(layer, "w2_bias", None) is not None
    ):
        return "expert biases are not wired through the fused EP op"
    return _unsupported_routing_reason(layer, supplies_hash_ids=supplies_hash_ids)


def _routing_config(layer) -> tuple[str, bool, float]:
    """The three routing knobs the op closes over, read off the layer.

    Read here rather than taken from the caller so that the values baked into
    the op and the values `_unsupported_routing_reason` admitted are the same
    read of the same layer. A caller that passed its own could disagree with
    what was admitted and route every token differently, silently.
    """
    scoring_fn = layer.scoring_func
    has_bias = layer.e_score_correction_bias is not None
    scale = float(layer.routed_scaling_factor)
    return scoring_fn, has_bias, scale


def _unsupported_routing_reason(layer, *, supplies_hash_ids=False) -> str | None:
    """Why this layer's ROUTING cannot go through the kernel, or None.

    The fused path never calls `moe_routing.route`: the kernel scores with a
    plain softmax and selects top-k itself, with `renormalize` as its only
    option. Everything else `select_experts` can do -- a different scoring
    function, an expert-score correction bias, expert grouping, a supplied
    `custom_routing_function` -- is not that, and taking the fused path anyway
    routes tokens to a DIFFERENT set of experts with different gate weights,
    with nothing raised and nothing logged. Each of these is a refusal rather
    than a silent divergence.

    Hash routing is the one that is now served rather than refused: the
    caller looks the ids up and hands them to the kernel in place of its own
    selection. It is still refused for a caller that did not promise to supply
    them -- see `supplies_hash_ids` on `prebuild_fused_moe_ep`.
    """
    from vllm_torchtpu.kernels.fused_moe.v2.layer import SCORING_FNS
    from vllm_torchtpu.layers.adapter import moe_routing

    if layer.custom_routing_function is not None:
        return (
            "the layer supplies a custom_routing_function; the kernel "
            "routes with its own top-k"
        )
    scoring_fn, has_bias, _ = _routing_config(layer)
    if scoring_fn not in SCORING_FNS:
        return (
            f"scoring_func {scoring_fn!r}; the kernel's router scores "
            f"with {SCORING_FNS}"
        )
    if has_bias:
        bias = layer.e_score_correction_bias
        # The bias is an operand, not a constant, so it has to be a real
        # per-global-expert vector this rank can hand over whole.
        if bias.ndim != 1 or bias.shape[0] != layer.global_num_experts:
            return (
                f"e_score_correction_bias {tuple(bias.shape)} is not one "
                f"value per global expert [{layer.global_num_experts}]"
            )
    if (
        layer.use_grouped_topk
        and layer.num_expert_group > 1
        and layer.topk_group < layer.num_expert_group
    ):
        return "grouped top-k routing is not implemented in the kernel"
    table = getattr(layer, "hash_indices_table", None)
    if table is not None:
        if not supplies_hash_ids:
            return (
                "this layer routes by hash table and its quant method "
                "does not supply input_ids to the fused op"
            )
        if has_bias:
            # Nothing selects with the biased scores on this path, so a bias
            # here would be dropped rather than applied.
            return (
                "hash routing with an e_score_correction_bias: the table "
                "makes the selection the bias exists to shift"
            )
        topk = layer.moe_config.experts_per_token
        if table.ndim != 2 or table.shape[1] != topk:
            return (
                f"hash_indices_table {tuple(table.shape)} is not one row "
                f"per token id with the layer's topk={topk} expert ids"
            )
    # The routing simulator replaces the routing output wholesale, so a run
    # that asked for it and got real routing is a profiling result that is
    # quietly not the thing it claims to measure.
    if moe_routing._SIMULATION_STRATEGY is not None:
        return (
            "VLLM_MOE_ROUTING_SIMULATION_STRATEGY is set and the kernel "
            "does its own routing, so the simulation would not be in "
            "effect"
        )
    return None


def _max_node_tokens(ep: int, pcp: int = 1) -> int:
    """The largest node-wide token count a step can carry, or 0 if unknown.

    A DP scheduler cap is per independent batch, so every DP rank contributes
    another cap's worth of tokens.  PCP ranks partition one scheduler batch;
    multiplying by the full flattened EP width would count the same logical
    tokens once per PCP shard. ``ep // pcp`` is the number of independent DP
    batches represented here.
    """
    from vllm.config import get_current_vllm_config

    try:
        cfg = get_current_vllm_config()
    except Exception:  # noqa: BLE001 - no config outside a served model
        return 0
    cap = cfg.scheduler_config.max_num_batched_tokens
    if not isinstance(cap, int):
        return 0
    pcp = max(int(pcp), 1)
    return int(cap) * max(ep // pcp, 1)


def _smem_capacity_bytes() -> int:
    """This chip's scalar memory, or tpu7x's outside a device process."""
    try:
        from jax.experimental.pallas import tpu as pltpu

        return int(pltpu.get_tpu_info().smem_capacity_bytes)
    except Exception:  # noqa: BLE001 - CPU host, or an unknown device kind
        return 1024 * 1024


def _pcp_size(layer) -> int:
    """Returns the layer's configured prefill-context-parallel width."""
    return int(layer.moe_config.moe_parallel_config.pcp_size)
