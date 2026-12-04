# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Torch bridge for kernels/experimental/moe_tp_decode_nvfp4.

Mirrors ``layers/adapter/moe_tp_decode.py`` for ``VllmNvfp4MoEMethod`` layers
and ``VllmFp8MoEMethodTPU`` layers requantized to unpacked K-major FP4
(``MOE_REQUANTIZE_WEIGHT_DTYPE=fp4``) behind ``USE_MOE_TP_DECODE_NVFP4_KERNEL``
(default off):
  - At ``n < 16`` (and between two row counts with
    ``TPU_MOE_TP_DECODE_PAD_ROWS=1``), pads ``x`` and ``scores`` to the next
    ``m in ROW_BUCKETS``, runs
    ``moe_tp_decode_nvfp4`` (W4A8 grouped FP4 decode kernel + in-kernel
    all-reduce, with ``moe_tp_decode``'s chip-pair and piece settings), and
    slices ``[:n]``.
  - At ``n in (16, 32, 48, 64, 80, 96)``, runs ``moe_tp_decode_nvfp4``
    directly; from ``TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS`` rows, on
    layers with one expert per ring slot, its compact schedule.
  - At ``n > 96`` (mixed / prefill buckets), runs
    ``fused_moe_prefill_nvfp4_stage_a`` (W4A16 default, Stage-A whole-expert
    ring + fused online-FP8 shared expert + chunked RS/AG combine) when
    ``FUSED_MOE_PREFILL_NVFP4_KERNEL`` is enabled, the layer and traced
    activations admit it, and ``n`` meets the mode cutoff (``n >= 2048`` for
    ``"w4a16"``, ``n >= 512`` for ``"w4a8"``);
    otherwise runs ``moe_tp_decode._tp_chain`` (``fused_moe_func`` ->
    ``gmm_v2`` W4A16 + online-FP8 shared expert) plus ``lax.psum`` on the same
    K-major FP4 weights and 4D block scales, with zero weight duplication.

Supports both EP x TP MoE (e.g. ``EP2xTP4`` via ``ENABLE_EXPERT_PARALLEL=true``
and ``TPU_MOE_EP_TP_SIZE=4``, where ``ep_size * tp_size == n_ranks`` with
linear expert placement) and plain TP MoE (``tp_size == n_ranks``).
"""

import dataclasses
import functools
import types
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as kernel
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
    "_moe_tp_decode_nvfp4_rank",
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
    # TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS: the kernel's compact schedule
    # from this many rows where it is admitted (0: never). Same output bits.
    compact_min_rows: int = 0
    # TPU_MOE_TP_DECODE_RS_PAIRS: the all-reduce paths that exchange at least
    # this many rows reduce-scatter and all-gather by chip pairs (0: none).
    rs_pairs: int = 0
    # TPU_MOE_TP_DECODE_AR_FLAT_OPT: the flat all-reduce sums its own chunk in
    # place, in arrival order.
    flat_opt: bool = False
    # TPU_MOE_TP_DECODE_AR_SMALL_FOLD: the all-reduce's in-place third and
    # half fold paths.
    small_fold: bool = False
    # TPU_MOE_TP_DECODE_AR_FP_PIECES: column pieces per chunk on the
    # all-reduce's chip-paired paths (0: whole chunks).
    fp_pieces: int = 0
    # TPU_MOE_TP_DECODE_NVFP4_OPT: the kernel's optimized schedule, with a
    # 1024-column w2 tile at 16 rows and one expert per ring slot.
    opt: bool = False


def moe_tp_decode_nvfp4_supported(quant_method: Any) -> bool:
    """Whether arming gave this layer's quant method the fused TP op."""
    return getattr(quant_method, _OP_ATTR, None) is not None


def _scale_attrs(quant_method: Any) -> tuple[str, str]:
    """Names of the routed-expert block scales: FP8 layers requantized to FP4
    keep the checkpoint's ``*_weight_scale_inv`` names."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

    if type(quant_method) is VllmFp8MoEMethodTPU:
        return ("w13_weight_scale_inv", "w2_weight_scale_inv")
    return ("w13_weight_scale", "w2_weight_scale")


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
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
    from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod

    def _accept_fp4_requantized_fp8(qm: Any, layer: Any) -> str | None:
        if type(qm) is not VllmFp8MoEMethodTPU:
            return (
                f"quant method {type(qm).__name__} is not VllmNvfp4MoEMethod "
                "or VllmFp8MoEMethodTPU"
            )
        # Refuses FP8 or packed layers, such as the MTP drafter under
        # VLLM_TPU_MOE_REQUANT_MTP=0, with a clearer reason than the kernel's.
        # Before requantization the layer still holds FP8: judge the proposal.
        w13 = layer.w13_weight if proposed_routed is None else proposed_routed[0]
        if fp8_decode._sds(w13).dtype != jnp.float4_e2m1fn:
            return (
                f"the routed experts are {w13.dtype}, not unpacked FP4 "
                "(MOE_REQUANTIZE_WEIGHT_DTYPE=fp4)"
            )
        return None

    def _pre_check() -> str | None:
        if enable_pipelined_collective_and_compute():
            return "the MoE path owns its collectives (TPU_MOE_COLLECTION_CHUNK_SIZE)"
        return None

    def _get_scales(layer: Any) -> tuple[torch.Tensor, torch.Tensor] | str:
        s13_attr, s2_attr = _scale_attrs(layer.quant_method)
        w13_scale = getattr(layer, s13_attr, None)
        w2_scale = getattr(layer, s2_attr, None)
        if w13_scale is None or w2_scale is None:
            return f"missing {s13_attr} / {s2_attr}"
        return (w13_scale, w2_scale)

    ag_pairs = int(envs.TPU_MOE_TP_DECODE_AG_PAIRS)
    exchange_pieces = int(envs.TPU_MOE_TP_DECODE_EXCHANGE_PIECES)
    rs_pairs = int(envs.TPU_MOE_TP_DECODE_RS_PAIRS)
    flat_opt = bool(envs.TPU_MOE_TP_DECODE_AR_FLAT_OPT)
    small_fold = bool(envs.TPU_MOE_TP_DECODE_AR_SMALL_FOLD)
    fp_pieces = int(envs.TPU_MOE_TP_DECODE_AR_FP_PIECES)
    opt = bool(envs.TPU_MOE_TP_DECODE_NVFP4_OPT)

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
            ag_pairs=ag_pairs,
            exchange_pieces=exchange_pieces,
            pad_rows=bool(envs.TPU_MOE_TP_DECODE_PAD_ROWS),
            compact_min_rows=int(envs.TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS),
            rs_pairs=rs_pairs,
            flat_opt=flat_opt,
            small_fold=small_fold,
            fp_pieces=fp_pieces,
            opt=opt,
        )

    return fp8_decode._admit_common(
        runner,
        n_ranks,
        quant_cls=VllmNvfp4MoEMethod,
        pre_check=_pre_check,
        get_scales=_get_scales,
        row_buckets=kernel.ROW_BUCKETS,
        can_use_fn=functools.partial(
            kernel.can_use_moe_tp_decode_nvfp4,
            ag_pairs=ag_pairs,
            exchange_pieces=exchange_pieces,
            rs_pairs=rs_pairs,
            ar_flat_opt=flat_opt,
            ar_small_fold=small_fold,
            ar_fp_pieces=fp_pieces,
            opt=opt,
        ),
        no_rows_msg=lambda w13, scales, shared: (
            f"the kernel admits no token count (w13 {list(w13.shape)} "
            f"{w13.dtype}, s13 {list(scales[0].shape)}, "
            f"s2 {list(scales[1].shape)}, shared w13 {list(shared[0].shape)})"
        ),
        build_statics=_build_statics,
        proposed_routed=proposed_routed,
        pre_load=pre_load,
        accept_qm=_accept_fp4_requantized_fp8,
    )


def precheck_admission(
    layer: Any,
    *,
    requant_block: int,
    clamp_per_matrix: bool = True,
) -> str | None:
    """Return ``None`` if ``layer`` will arm after load-time requantization,
    else a human-readable refusal reason."""
    proposed = _proposed_routed_sds(
        layer,
        requant_block=requant_block,
        clamp_per_matrix=clamp_per_matrix,
    )
    if isinstance(proposed, str):
        return proposed
    return precheck_proposed_admission(layer, proposed)


def precheck_proposed_admission(
    layer: Any, proposed_routed: tuple[Any, Any, tuple[Any, Any]]
) -> str | None:
    """``precheck_admission`` for routed experts that will become
    ``proposed_routed`` (w13, w2, (s13, s2) shape/dtype structs)."""
    runner = fp8_decode.routed_experts_runner(layer)
    if runner is None:
        return "routed experts layer has no MoERunner"
    qm = layer.quant_method
    if moe_tp_decode_nvfp4_supported(qm):
        return None
    if fp8_decode.moe_tp_decode_supported(qm):
        return "moe_tp_decode already serves this layer"
    topo = fp8_decode._topology()
    res = fp8_decode._admit_runner(
        runner,
        topo,
        lambda r, n: _admit(r, n, proposed_routed=proposed_routed, pre_load=True),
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

    def _w2_n_chunk(m: int, w2) -> int:
        # opt: a narrower w2 tile where the down projection has the fewest
        # rows and one expert per slot (16 rows at EP2xTP4).
        if (
            not statics.opt
            or m >= 32
            or kernel.group_size(w2.shape[1], w2.shape[0]) >= 2
        ):
            return statics.w2_n_chunk
        return 1024

    def _can_use(x, scores, bias, *weights, compact: bool = False) -> bool:
        return kernel.can_use_moe_tp_decode_nvfp4(
            x,
            scores,
            bias,
            *weights,
            topk=statics.topk,
            n_ranks=n_ranks,
            w2_n_chunk=_w2_n_chunk(x.shape[0], weights[1]),
            ag_pairs=statics.ag_pairs,
            exchange_pieces=statics.exchange_pieces,
            compact=compact,
            rs_pairs=statics.rs_pairs,
            ar_flat_opt=statics.flat_opt,
            ar_hop_xor=statics.hop_xor,
            ar_small_fold=statics.small_fold,
            ar_fp_pieces=statics.fp_pieces,
            opt=statics.opt,
        )

    def _decode(x, scores, bias, n_valid, rank, *weights_and_e0):
        # The compact schedule is a static choice per traced row count; the
        # dense one where it is off at this row count or not admitted.
        compact = 0 < statics.compact_min_rows <= x.shape[0] and _can_use(
            x, scores, bias, *weights_and_e0[:-1], compact=True
        )
        return kernel.moe_tp_decode_nvfp4(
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
            w2_n_chunk=_w2_n_chunk(x.shape[0], weights_and_e0[1]),
            ag_pairs=statics.ag_pairs,
            exchange_pieces=statics.exchange_pieces,
            compact=compact,
            rs_pairs=statics.rs_pairs,
            ar_flat_opt=statics.flat_opt,
            ar_hop_xor=statics.hop_xor,
            ar_small_fold=statics.small_fold,
            ar_fp_pieces=statics.fp_pieces,
            opt=statics.opt,
        )

    return fp8_decode._make_op_body(
        statics,
        n_ranks,
        axis,
        row_buckets=kernel.ROW_BUCKETS,
        can_use_fn=_can_use,
        decode_fn=_decode,
        above_fn=_above,
    )


def _get_op(mesh: Any, statics: _OpStatics):
    """One ``pallas.jax_op`` per distinct closure, built at arming."""
    return fp8_decode._build_jax_op(
        _OPS,
        mesh,
        statics,
        op_prefix="pallas::moe_tp_decode_nvfp4",
        make_body=_op_body,
    )


def should_arm() -> bool:
    """Whether ``load_model`` should call ``arm`` for NVFP4 or FP4-requantized
    FP8 MoE layers."""
    return envs.USE_MOE_TP_DECODE_NVFP4_KERNEL


def arm(model: torch.nn.Module, draft_model: torch.nn.Module | None = None) -> int:
    """Arm every admitted MoE layer of ``model`` and ``draft_model``."""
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
        ag_pairs=int(envs.TPU_MOE_TP_DECODE_AG_PAIRS),
        pieces=int(envs.TPU_MOE_TP_DECODE_EXCHANGE_PIECES),
        hop=bool(envs.TPU_MOE_TP_DECODE_AR_HOP_OPT),
        rs_pair_rows=int(envs.TPU_MOE_TP_DECODE_RS_PAIRS),
        flat_opt=int(envs.TPU_MOE_TP_DECODE_AR_FLAT_OPT),
        small_fold=int(envs.TPU_MOE_TP_DECODE_AR_SMALL_FOLD),
        fp_pieces=int(envs.TPU_MOE_TP_DECODE_AR_FP_PIECES),
    )


def moe_tp_decode_nvfp4_forward(
    quant_method: Any, layer: Any, x: torch.Tensor, router_logits: torch.Tensor
) -> torch.Tensor:
    """Forward of an armed layer: reduced ``shared + scale * routed``."""
    return fp8_decode._forward_armed(
        quant_method,
        layer,
        x,
        router_logits,
        op_attr=_OP_ATTR,
        buffers=_BUFFERS,
        scale_attrs=_scale_attrs(quant_method),
        log_tag="moe_tp_decode_nvfp4",
    )
