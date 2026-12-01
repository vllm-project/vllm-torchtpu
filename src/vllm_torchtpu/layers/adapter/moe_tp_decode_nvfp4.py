# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Torch bridge for kernels/experimental/moe_tp_decode with Nvfp4Format.

Mirrors ``layers/adapter/moe_tp_decode.py`` for ``VllmNvfp4MoEMethod`` layers
behind ``USE_MOE_TP_DECODE_NVFP4_KERNEL`` (default off):
  - At ``n < 16``, pads ``x`` and ``scores`` to ``m = 16``, runs
    ``moe_tp_decode_nvfp4`` (W4A8 grouped FP4 decode kernel + in-kernel
    all-reduce), and slices ``[:n]``.
  - At ``n`` in ``ROW_BUCKETS`` (16, 32, 64, 80, 96, and 128 where the
    kernel's VMEM plan fits), runs ``moe_tp_decode_nvfp4`` directly.
  - Above the largest admitted bucket (mixed / prefill buckets), runs
    ``fused_moe_prefill_nvfp4_stage_a`` (W4A16 default, Stage-A whole-expert
    ring + fused online-FP8 shared expert + chunked RS/AG combine) when
    ``FUSED_MOE_PREFILL_NVFP4_KERNEL`` is enabled, the layer and traced
    activations admit it, and ``n`` meets the mode cutoff (``n >= 2048`` for
    ``"w4a16"``, ``n >= 512`` for ``"w4a8"``);
    otherwise runs ``moe_tp_decode._tp_chain`` (``fused_moe_func`` ->
    ``gmm_v2`` W4A16 + online-FP8 shared expert) plus ``lax.psum`` on the same
    K-major FP4 weights and 4D block scales, with zero weight duplication.
  - Under ``TPU_PREFILL_SEQ_PARALLEL`` with ``TPU_PREFILL_SEQ_PARALLEL_EP`` an
    expert-parallel layer's prefill buckets hold each core's own rows: the op
    all-gathers them with their routes, runs the prefill kernel above (or the
    ``_routed_partial`` path) on every row and reduce-scatters the sum.

Supports both EP x TP MoE (e.g. ``EP2xTP4`` via ``ENABLE_EXPERT_PARALLEL=true``
and ``TPU_MOE_EP_TP_SIZE=4``, where ``ep_size * tp_size == n_ranks`` with
linear expert placement) and plain TP MoE (``tp_size == n_ranks``).
"""

import dataclasses
import types
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental.moe_tp_decode import nvfp4 as kernel
from vllm_torchtpu.layers.adapter import moe_tp_decode as fp8_decode
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import align_to

if TYPE_CHECKING:
    from vllm_torchtpu.kernels.experimental import (
        fused_moe_prefill_nvfp4 as prefill_nvfp4,
    )

logger = init_logger(__name__)

_ENV_FLAG = "USE_MOE_TP_DECODE_NVFP4_KERNEL"
_OP_ATTR = "_moe_tp_decode_nvfp4_op"
# TPU_PREFILL_SEQ_PARALLEL_EP: the op's variant over this core's rows of the
# step (`arm_token_split_op`).
_OP_SPLIT_ATTR = "_moe_tp_decode_nvfp4_op_split"
# This rank's mesh index (int32 [1, 1]), the op's rank operand.
RANK_BUFFER = "_moe_tp_decode_nvfp4_rank"
_PREFILL_PROBE_ROWS = 128
_PREFILL_MIN_TOKENS: dict["prefill_nvfp4.ActMode", int] = {
    "w4a16": 2048,
    "w4a8": 512,
}
_BUFFERS = (
    "_moe_tp_decode_nvfp4_sw13",
    "_moe_tp_decode_nvfp4_ss13",
    "_moe_tp_decode_nvfp4_sw2",
    "_moe_tp_decode_nvfp4_ss2",
    "_moe_tp_decode_nvfp4_bias",
    RANK_BUFFER,
    "_moe_tp_decode_nvfp4_e0",
)

_OPS: dict[tuple, Any] = {}


def _prefill_kernel() -> types.ModuleType:
    """The NVFP4 prefill kernel package, imported on first use: only
    FUSED_MOE_PREFILL_NVFP4_KERNEL=1 admission and the prefill buckets it
    admits reach it."""
    from vllm_torchtpu.kernels.experimental import fused_moe_prefill_nvfp4

    return fused_moe_prefill_nvfp4


@dataclasses.dataclass(frozen=True)
class _OpStatics(fp8_decode._OpStatics):
    prefill_act_mode: "prefill_nvfp4.ActMode" = "w4a16"
    split_meta: bool = True
    w2_n_chunk: int = 2048


def moe_tp_decode_nvfp4_supported(quant_method: Any) -> bool:
    """Whether arming gave this layer's NVFP4 quant method the fused TP op."""
    return getattr(quant_method, _OP_ATTR, None) is not None


def _proposed_routed_sds(
    layer: Any,
    *,
    requant_block: int,
    clamp_per_matrix: bool = True,
) -> (
    tuple[
        jax.ShapeDtypeStruct,
        jax.ShapeDtypeStruct,
        tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct],
    ]
    | str
):
    """Describe the K-major FP4 weights and 4D scales ``_prepare_moe_weights``
    will emit for ``layer`` before checkpoint tensors are mutated."""
    if requant_block <= 0:
        return f"invalid requant_block {requant_block}"
    w13_u8, w2_u8 = layer.w13_weight.data, layer.w2_weight.data
    experts = int(w13_u8.shape[0])
    hidden = int(w13_u8.shape[-1]) * 2
    inter = int(w2_u8.shape[-1]) * 2
    b13 = min(requant_block, hidden) if clamp_per_matrix else requant_block
    b2 = min(requant_block, inter) if clamp_per_matrix else requant_block
    if (
        hidden % b13 == 0
        and inter % b2 == 0
        and (not clamp_per_matrix or (b13 % 16 == 0 and b2 % 16 == 0))
    ):
        inter_out = inter
    else:
        if hidden % requant_block != 0:
            return (
                f"hidden ({hidden}) is not divisible by weight block ({requant_block})"
            )
        inter_out = align_to(inter, requant_block)
        b13 = b2 = requant_block
    return (
        jax.ShapeDtypeStruct((experts, hidden, 2 * inter_out), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((experts, inter_out, hidden), jnp.float4_e2m1fn),
        (
            jax.ShapeDtypeStruct(
                (experts, hidden // b13, 1, 2 * inter_out), jnp.float32
            ),
            jax.ShapeDtypeStruct((experts, inter_out // b2, 1, hidden), jnp.float32),
        ),
    )


def _admit(
    runner: Any,
    n_ranks: int,
    *,
    proposed_routed: tuple[Any, Any, tuple[Any, Any]] | None = None,
    pre_load: bool = False,
) -> fp8_decode._Admitted | str:
    """Admission check for one ``MoERunner``, or a human-readable refusal."""
    from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
        enable_pipelined_collective_and_compute,
    )
    from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod

    def _pre_check() -> str | None:
        if enable_pipelined_collective_and_compute():
            return "the MoE path owns its collectives (TPU_MOE_COLLECTION_CHUNK_SIZE)"
        return None

    def _get_scales(layer: Any) -> tuple[torch.Tensor, torch.Tensor] | str:
        w13_scale = getattr(layer, "w13_weight_scale", None)
        w2_scale = getattr(layer, "w2_weight_scale", None)
        if w13_scale is None or w2_scale is None:
            return "missing w13_weight_scale / w2_weight_scale"
        return (w13_scale, w2_scale)

    def _build_statics(
        base: dict[str, Any],
        rnr: Any,
        hidden: int,
        topk: int,
        scales: tuple[torch.Tensor, torch.Tensor],
        shared: tuple[torch.Tensor, ...],
    ) -> _OpStatics:
        layer = rnr.routed_experts
        w13_scale, w2_scale = scales
        sw13_t, ss13_t, sw2_t, ss2_t = shared
        # Probe the weights being admitted: before load-time requantization
        # (precheck_admission) the layer still holds the checkpoint's packed
        # uint8 tensors, which the prefill kernel never sees.
        w13_probe, w2_probe = (
            (proposed_routed[0], proposed_routed[1])
            if proposed_routed is not None
            else (layer.w13_weight, layer.w2_weight)
        )
        prefill_above: int | None = None
        prefill_act_mode: prefill_nvfp4.ActMode = "w4a16"
        if envs.FUSED_MOE_PREFILL_NVFP4_KERNEL:
            cand_act_mode = cast(
                "prefill_nvfp4.ActMode", envs.FUSED_MOE_PREFILL_NVFP4_ACT_MODE
            )
            reason = _prefill_kernel().fused_moe_prefill_nvfp4_unsupported_reason(
                jax.ShapeDtypeStruct((_PREFILL_PROBE_ROWS, hidden), jnp.bfloat16),
                fp8_decode._sds(w13_probe),
                fp8_decode._sds(w2_probe),
                fp8_decode._sds(w13_scale),
                fp8_decode._sds(w2_scale),
                fp8_decode._sds(sw13_t),
                fp8_decode._sds(ss13_t),
                fp8_decode._sds(sw2_t),
                fp8_decode._sds(ss2_t),
                jax.ShapeDtypeStruct((_PREFILL_PROBE_ROWS, topk), jnp.bfloat16),
                jax.ShapeDtypeStruct((_PREFILL_PROBE_ROWS, topk), jnp.int32),
                act_mode=cand_act_mode,
            )
            if reason is None:
                min_tokens = _PREFILL_MIN_TOKENS[cand_act_mode]
                prefill_above = max(kernel.ROW_BUCKETS[-1], min_tokens - 1)
                prefill_act_mode = cand_act_mode
            else:
                logger.warning_once(
                    "moe_tp_decode_nvfp4: FUSED_MOE_PREFILL_NVFP4_KERNEL=1 "
                    "refused prefill (act_mode=%s, w13=%s %s, w2=%s, "
                    "s13=%s, s2=%s, shared_w13=%s): %s",
                    cand_act_mode,
                    tuple(w13_probe.shape),
                    str(w13_probe.dtype),
                    tuple(w2_probe.shape),
                    tuple(w13_scale.shape),
                    tuple(w2_scale.shape),
                    tuple(sw13_t.shape),
                    reason,
                )
        return _OpStatics(
            **base,
            prefill_above=prefill_above,
            prefill_act_mode=prefill_act_mode,
            split_meta=bool(envs.TPU_MOE_TP_DECODE_SPLIT_META),
            # The shared all-reduce's levers and row padding (#2681), as the
            # FP8 op reads them.
            ag_pairs=int(envs.TPU_MOE_TP_DECODE_AG_PAIRS),
            exchange_pieces=int(envs.TPU_MOE_TP_DECODE_EXCHANGE_PIECES),
            pad_rows=bool(envs.TPU_MOE_TP_DECODE_PAD_ROWS),
        )

    return fp8_decode._admit_common(
        runner,
        n_ranks,
        quant_cls=VllmNvfp4MoEMethod,
        pre_check=_pre_check,
        get_scales=_get_scales,
        row_buckets=kernel.ROW_BUCKETS,
        can_use_fn=kernel.can_use_moe_tp_decode_nvfp4,
        no_rows_msg=lambda w13, scales, shared: (
            f"the kernel admits no token count (w13 {list(w13.shape)} "
            f"{w13.dtype}, s13 {list(scales[0].shape)}, "
            f"s2 {list(scales[1].shape)}, shared w13 {list(shared[0].shape)})"
        ),
        build_statics=_build_statics,
        proposed_routed=proposed_routed,
        pre_load=pre_load,
    )


def precheck_admission(
    layer: Any,
    *,
    requant_block: int,
    clamp_per_matrix: bool = True,
) -> str | None:
    """Return ``None`` if ``layer`` will arm after load-time requantization,
    else a human-readable refusal reason."""
    runner = fp8_decode.routed_experts_runner(layer)
    if runner is None:
        return "routed experts layer has no MoERunner"
    qm = layer.quant_method
    if moe_tp_decode_nvfp4_supported(qm):
        return None
    if fp8_decode.moe_tp_decode_supported(qm):
        return "moe_tp_decode already serves this layer"
    proposed = _proposed_routed_sds(
        layer,
        requant_block=requant_block,
        clamp_per_matrix=clamp_per_matrix,
    )
    if isinstance(proposed, str):
        return proposed
    topo = fp8_decode._topology()
    res = fp8_decode._admit_runner(
        runner,
        topo,
        lambda r, n: _admit(r, n, proposed_routed=proposed, pre_load=True),
        pre_load=True,
    )
    return res if isinstance(res, str) else None


def _prefill_chain(
    x,
    scores,
    bias,
    is_pad,
    w13,
    w2,
    s13,
    s2,
    sw13,
    ss13,
    sw2,
    ss2,
    st: _OpStatics,
    axis: str,
    e0,
):
    """Reduced layer output via ``fused_moe_prefill_nvfp4_stage_a``."""
    logger.info(
        "moe_tp_decode_nvfp4: fused MoE prefill kernel (%s) traced for %d tokens",
        st.prefill_act_mode,
        x.shape[0],
    )
    w, ids = fp8_decode._route(x, scores, bias, is_pad, st)
    return _prefill_kernel().fused_moe_prefill_nvfp4_stage_a(
        x,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        None,
        w,
        ids.astype(jnp.int32),
        axis_name=axis,
        expert_start=e0.astype(jnp.int32) if st.use_ep else None,
        routed_scale=st.routed_scale,
        act_mode=st.prefill_act_mode,
        w2_n_chunk=st.w2_n_chunk,
    )


def _op_body(statics: _OpStatics, n_ranks: int, axis: str):
    """Per-rank body under ``shard_map`` over ``axis``."""

    def _above(
        x,
        scores,
        bias,
        is_pad,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        *,
        statics,
        axis,
        e0,
        prequant,
    ):
        del prequant
        if not _prefill_kernel().can_use_fused_moe_prefill_nvfp4(
            x,
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            jax.ShapeDtypeStruct((x.shape[0], statics.topk), jnp.bfloat16),
            jax.ShapeDtypeStruct((x.shape[0], statics.topk), jnp.int32),
            act_mode=statics.prefill_act_mode,
            w2_n_chunk=statics.w2_n_chunk,
        ):
            partial = fp8_decode._tp_chain(
                x,
                scores,
                bias,
                is_pad,
                w13,
                w2,
                s13,
                s2,
                sw13,
                ss13,
                sw2,
                ss2,
                statics,
                e0.reshape(()),
            )
            return jax.lax.psum(partial, axis)
        return _prefill_chain(
            x,
            scores,
            bias,
            is_pad,
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            statics,
            axis,
            e0.reshape(()),
        )

    return fp8_decode._make_op_body(
        statics,
        n_ranks,
        axis,
        row_buckets=kernel.ROW_BUCKETS,
        can_use_fn=lambda x, scores, bias, *weights: kernel.can_use_moe_tp_decode_nvfp4(
            x,
            scores,
            bias,
            *weights,
            topk=statics.topk,
            n_ranks=n_ranks,
            w2_n_chunk=statics.w2_n_chunk,
        ),
        decode_fn=lambda x, scores, bias, n_valid, rank, *weights_and_e0: (
            kernel.moe_tp_decode_nvfp4(
                x,
                scores,
                bias,
                n_valid,
                rank,
                *weights_and_e0,
                routed_scale=statics.routed_scale,
                topk=statics.topk,
                n_ranks=n_ranks,
                fast=statics.fast,
                hbm_operands=statics.hbm_operands,
                split_meta=statics.split_meta,
                w2_n_chunk=statics.w2_n_chunk,
                ag_pairs=statics.ag_pairs,
                exchange_pieces=statics.exchange_pieces,
            )
        ),
        above_fn=_above,
    )


def _split_prefill(
    x,
    w,
    ids,
    w13,
    w2,
    s13,
    s2,
    sw13,
    ss13,
    sw2,
    ss2,
    e0,
    *,
    statics: _OpStatics,
    axis: str,
):
    """The split op's prefill hook (``fp8_decode._ep_split_body``): every
    core's rows ``x`` and routes ``(w, ids)`` in token order through
    ``fused_moe_prefill_nvfp4_stage_a`` with ``scatter``, so this core's rows
    of the sum; None (the ``_routed_partial`` path) at or below
    ``statics.prefill_above`` or where the kernel refuses the shapes."""
    n = x.shape[0]
    if statics.prefill_above is None or n <= statics.prefill_above:
        return None
    prefill = _prefill_kernel()
    if not prefill.can_use_fused_moe_prefill_nvfp4(
        x,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        jax.ShapeDtypeStruct((n, statics.topk), jnp.bfloat16),
        jax.ShapeDtypeStruct((n, statics.topk), jnp.int32),
        act_mode=statics.prefill_act_mode,
        w2_n_chunk=statics.w2_n_chunk,
    ):
        return None
    logger.info(
        "moe_tp_decode_nvfp4: split fused MoE prefill kernel (%s) traced for %d tokens",
        statics.prefill_act_mode,
        n,
    )
    return prefill.fused_moe_prefill_nvfp4_stage_a(
        x,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        None,
        w,
        ids.astype(jnp.int32),
        axis_name=axis,
        expert_start=e0.astype(jnp.int32) if statics.use_ep else None,
        routed_scale=statics.routed_scale,
        act_mode=statics.prefill_act_mode,
        w2_n_chunk=statics.w2_n_chunk,
        scatter=True,
    )


def _get_op(mesh: Any, statics: _OpStatics, split: bool = False):
    """One ``pallas.jax_op`` per distinct closure, built at arming. ``split``:
    the expert-parallel variant over this core's rows of the step."""
    return fp8_decode._build_jax_op(
        _OPS,
        mesh,
        statics,
        op_prefix="pallas::moe_tp_decode_nvfp4",
        make_body=_op_body,
        split=split,
        split_prefill=_split_prefill if split else None,
    )


def arm_token_split_op(layer: Any, slot: Any) -> tuple[Any, int, torch.Tensor] | None:
    """TPU_PREFILL_SEQ_PARALLEL on an armed NVFP4 layer: with
    TPU_PREFILL_SEQ_PARALLEL_EP an expert-parallel layer gets its op's split
    variant and the decoder layer's `slot`, as ``fp8_decode.arm_token_split_op``
    does for an FP8 one. Returns the op's mesh, the token count above which the
    split serves the layer (the decode kernel's largest bucket) and this rank's
    mesh index operand, or None: the layer is not armed, is tensor-parallel (no
    split variant), or the switch is off."""
    op = getattr(layer.quant_method, _OP_ATTR, None)
    if op is None:
        return None
    entry = next(((k, v) for k, v in _OPS.items() if v is op), None)
    if entry is None:
        return None
    (mesh, statics, _, _), _ = entry
    if not statics.use_ep or not envs.TPU_PREFILL_SEQ_PARALLEL_EP:
        return None
    setattr(layer.quant_method, _OP_SPLIT_ATTR, _get_op(mesh, statics, split=True))
    setattr(layer, fp8_decode.TOKEN_SPLIT_MOE_ATTR, slot)
    return mesh, max(kernel.ROW_BUCKETS), getattr(layer, RANK_BUFFER)


def should_arm() -> bool:
    """Whether ``load_model`` should call ``arm`` for NVFP4 MoE layers."""
    return envs.USE_MOE_TP_DECODE_NVFP4_KERNEL


def arm(model: torch.nn.Module, draft_model: torch.nn.Module | None = None) -> int:
    """Arm every admitted NVFP4 MoE layer of ``model`` and ``draft_model``."""
    return fp8_decode._arm_layers(
        model,
        draft_model,
        is_already_armed=lambda qm: (
            moe_tp_decode_nvfp4_supported(qm) or fp8_decode.moe_tp_decode_supported(qm)
        ),
        admit_fn=_admit,
        get_op_fn=lambda mesh, statics: _get_op(mesh, statics),
        op_attr=_OP_ATTR,
        buffers=_BUFFERS,
        env_flag=_ENV_FLAG,
        log_tag="moe_tp_decode_nvfp4",
        log_obj=logger,
    )


def moe_tp_decode_nvfp4_forward(
    quant_method: Any, layer: Any, x: torch.Tensor, router_logits: torch.Tensor
) -> torch.Tensor:
    """Forward of an armed NVFP4 layer: reduced ``shared + scale * routed``."""
    return fp8_decode._forward_armed(
        quant_method,
        layer,
        x,
        router_logits,
        op_attr=_OP_ATTR,
        buffers=_BUFFERS,
        scale_attrs=("w13_weight_scale", "w2_weight_scale"),
        log_tag="moe_tp_decode_nvfp4",
        op_split_attrs=(_OP_SPLIT_ATTR, _OP_SPLIT_ATTR),
    )
