# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Torch bridge for kernels/experimental/moe_tp_decode_nvfp4.

Mirrors ``layers/adapter/moe_tp_decode.py`` for ``VllmNvfp4MoEMethod`` layers
and ``VllmFp8MoEMethodTPU`` layers requantized to unpacked K-major
``float4_e2m1fn_x2`` behind ``USE_MOE_TP_DECODE_NVFP4_KERNEL`` (default off):
  - At ``n < 16`` (and between buckets when ``TPU_MOE_TP_DECODE_PAD_ROWS=1``),
    pads ``x`` and ``scores`` to the next ``m in ROW_BUCKETS``, runs
    ``moe_tp_decode_nvfp4`` (W4A8 grouped FP4 decode kernel + in-kernel
    all-reduce), and slices ``[:n]``.
  - At ``n in (16, 32, 48, 64, 80, 96)``, runs ``moe_tp_decode_nvfp4`` directly.
  - At ``n > 96`` (mixed / prefill buckets), runs
    ``fused_moe_prefill_nvfp4_stage_a`` (``FUSED_MOE_PREFILL_NVFP4_ACT_MODE``:
    W4A16 default or W4A8, Stage-A whole-expert ring + fused online-FP8 shared
    expert + chunked RS/AG combine) when ``FUSED_MOE_PREFILL_NVFP4_KERNEL`` is
    enabled, the layer and traced activations admit it, and ``n`` meets the mode
    cutoff (``n >= 2048`` for ``"w4a16"``, ``n >= 512`` for ``"w4a8"``);
    otherwise runs ``moe_tp_decode._tp_chain`` (``fused_moe_func`` -> ``gmm_v2``
    W4A16 + online-FP8 shared expert) plus ``lax.psum`` on the same K-major FP4
    weights and 4D block scales, with zero weight duplication.
  - With ``TPU_PREFILL_SEQ_PARALLEL=1`` and ``FUSED_MOE_PREFILL_NVFP4_KERNEL=1``,
    ``arm_token_split_op`` builds the ``own_rows`` split variant (``_split_body``),
    routing and quantizing each core's rows locally (``w4a8``), all-gathering
    activations + routes, and returning each core's scattered ``own_rows`` from
    ``fused_moe_prefill_nvfp4_stage_a(..., scatter=True)``. Only ``"w4a8"`` arms
    it (and the ``TPU_FUSED_ADD_RMSNORM_QUANT_MOE`` prequant variant); under
    ``"w4a16"`` those layers keep the unsplit op.

Supports both EP x TP MoE (e.g. ``EP2xTP4`` or ``EP4xTP2`` via
``ENABLE_EXPERT_PARALLEL=true`` and ``TPU_MOE_EP_TP_SIZE``, where
``ep_size * tp_size == n_ranks`` with linear expert placement) and plain TP MoE
(``tp_size == n_ranks``).

An FP8 MoE layer whose weights stay FP8 (the MTP drafter, which
``quantization/fp8.py`` keeps FP8 while the target's routed experts are
requantized to FP4) is refused here; ``moe_tp_decode`` or the unarmed FP8 path
serves it.
"""

import dataclasses
import types
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as kernel
from vllm_torchtpu.kernels.experimental.fused_moe_prefill.fused_moe_prefill_kernel_v2 import (  # noqa: E501
    _as_words,
    _from_words,
)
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
_OP_PREQUANT_ATTR = "_moe_tp_decode_nvfp4_op_prequant"
_OP_SPLIT_ATTR = "_moe_tp_decode_nvfp4_op_split"
_OP_SPLIT_PREQUANT_ATTR = "_moe_tp_decode_nvfp4_op_split_prequant"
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
# TPU_GLMMK_S5A_PREFETCH_QKVA: layer L's MoE kernel DMAs the first S5A_SLABS
# K-slabs of layer L+1's fused qkv_a weight into VMEM, and the same op runs layer
# L+1's fused_norm_qkva on them. That op lives under its own attribute and cache,
# so the plain op's names and keys are unchanged. The prefetch runs at kernel
# row counts up to S5A_MAX_KERNEL_M (above it, the op runs the plain kernel and
# fused_norm_qkva on HBM weights).
_OP_NEXT_QKVA_ATTR = "_moe_tp_decode_nvfp4_op_next_qkva"
_OPS_NEXT_QKVA: dict[tuple, Any] = {}
S5A_MAX_KERNEL_M = 16
S5A_SLABS = 3
_S5A_LOGGED: set = set()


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
    rows_above_64: bool = False
    # TPU_MOE_TP_DECODE_NVFP4_COMPACT(_MIN_ROWS, _ROWS): the kernel's compact
    # schedule at row counts from compact_min_rows where it is admitted (one
    # expert per ring slot, VMEM). Same output bits.
    compact: bool = False
    compact_min_rows: int = 64
    compact_rows: int = 32
    # TPU_MOE_TP_DECODE_NVFP4_OPT: the kernel's optimized decode schedule and
    # its per-bucket auto choices (read via os.getenv, default off).
    nvfp4_opt: bool = False


def _w2_group_size(w2: Any) -> int:
    shape = getattr(w2, "shape", ())
    if len(shape) == 3 and int(shape[0]) > 0 and int(shape[1]) > 0:
        return kernel.group_size(int(shape[1]), int(shape[0]))
    return 1


def _bucket_w2_n_chunk(m: int, w2: Any, decode_w2_n_chunk: int, use_auto: bool) -> int:
    if not use_auto or m <= 0 or m > kernel.EXTENDED_ROW_BUCKETS[-1]:
        return decode_w2_n_chunk
    return 2048 if (m >= 32 or _w2_group_size(w2) >= 2) else 1024


def _nvfp4_opt_kwargs(
    *,
    nvfp4_opt: bool,
    compact: bool,
    compact_rows: int,
    ar_fast_pairs: bool,
    rs_pairs: int,
    for_decode: bool,
    m: int = 0,
) -> dict[str, Any]:
    """Non-default NVFP4 decode optimization kwargs (empty when off)."""
    out: dict[str, Any] = {}
    if not nvfp4_opt:
        return out
    out["local_wtab"] = True
    out["vpu_opt"] = True
    out["hoist_wtab"] = True
    if for_decode:
        out["early_prime"] = True
        out["fast_route_prime"] = True
    if compact:
        out["compact_tab_rows"] = compact_rows
        out["wslot_opt"] = True
    elif ar_fast_pairs and rs_pairs > 0:
        out["dense_staged"] = True
    if compact and m >= rs_pairs and ar_fast_pairs and rs_pairs > 0:
        out["ar_s1_pieces"] = True
    if ar_fast_pairs and rs_pairs > 0 and m >= max(24, rs_pairs):
        out["ar_fp_pieces"] = 3
    if compact:
        out["fast_tail"] = True
    if compact or (0 < m <= kernel.EXTENDED_ROW_BUCKETS[-1]):
        out["fused_x_quant"] = True
    if compact:
        out["compact_xq_u32"] = True
    return out


def _row_buckets(rows_above_64: bool) -> tuple[int, ...]:
    """Decode row buckets enabled for ``moe_tp_decode_nvfp4``."""
    return kernel.EXTENDED_ROW_BUCKETS if rows_above_64 else kernel.ROW_BUCKETS


def moe_tp_decode_nvfp4_supported(quant_method: Any) -> bool:
    """Whether arming gave this layer's quant method the fused FP4 TP op."""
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
    """Admission check for one ``MoERunner``, or a human-readable refusal.

    ``proposed_routed`` / ``pre_load``: ``precheck_admission`` runs this before
    the NVFP4 checkpoint's load-time requantization, with the routed weights it
    will produce in place of the layer's packed ``uint8`` tensors."""
    from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
        enable_pipelined_collective_and_compute,
    )
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
    from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod

    def _accept_qm(qm: Any, layer: Any) -> str | None:
        if type(qm) is VllmNvfp4MoEMethod:
            return None
        if type(qm) is VllmFp8MoEMethodTPU:
            # The FP8 checkpoint's routed experts arrive here only when
            # requantized to unpacked FP4. Layers that stay FP8 (the MTP
            # drafter, see fp8._mtp_moe_keeps_fp8) keep moe_tp_decode or the
            # unarmed FP8 path.
            w13 = getattr(layer, "w13_weight", None)
            if (
                hasattr(torch, "float4_e2m1fn_x2")
                and w13 is not None
                and w13.dtype == torch.float4_e2m1fn_x2
            ):
                return None
            dtype = None if w13 is None else w13.dtype
            return f"VllmFp8MoEMethodTPU routed experts are {dtype}, not FP4"
        return f"quant method {type(qm).__name__} is not VllmNvfp4MoEMethod"

    def _pre_check() -> str | None:
        if enable_pipelined_collective_and_compute():
            return "the MoE path owns its collectives (TPU_MOE_COLLECTION_CHUNK_SIZE)"
        return None

    def _get_scales(layer: Any) -> tuple[torch.Tensor, torch.Tensor] | str:
        w13_scale = getattr(layer, "w13_weight_scale", None)
        if w13_scale is None:
            w13_scale = getattr(layer, "w13_weight_scale_inv", None)
        w2_scale = getattr(layer, "w2_weight_scale", None)
        if w2_scale is None:
            w2_scale = getattr(layer, "w2_weight_scale_inv", None)
        if w13_scale is None or w2_scale is None:
            return "missing w13_weight_scale / w2_weight_scale"
        return (w13_scale, w2_scale)

    ag_pairs = int(envs.TPU_MOE_TP_DECODE_AG_PAIRS)
    exchange_pieces = int(envs.TPU_MOE_TP_DECODE_EXCHANGE_PIECES)
    rs_pairs = fp8_decode._resolve_rs_pairs()
    ar_fast_pairs = bool(envs.TPU_MOE_TP_DECODE_AR_FAST_PAIRS) and rs_pairs > 0
    _, ar_fp_pieces, ar_flat_opt, ar_small_fold = fp8_decode._resolve_ar_opts(
        rs_pairs, ar_fast_pairs
    )
    nvfp4_opt = bool(envs.TPU_MOE_TP_DECODE_NVFP4_OPT)
    rows_above_64 = bool(envs.TPU_MOE_TP_DECODE_NVFP4_ROWS_ABOVE_64)
    compact = bool(envs.TPU_MOE_TP_DECODE_NVFP4_COMPACT)
    compact_min_rows = int(envs.TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS)
    compact_rows = int(envs.TPU_MOE_TP_DECODE_NVFP4_COMPACT_ROWS)
    row_buckets = _row_buckets(rows_above_64)
    extra_ar: dict[str, Any] = {"rs_pairs": rs_pairs} if rs_pairs else {}
    if ar_fast_pairs:
        extra_ar["ar_fast_pairs"] = True
    extra_ar.update(
        fp8_decode._ar_opt_kwargs(0, ar_fp_pieces, ar_flat_opt, ar_small_fold)
    )

    def _can_use_admit(*args, topk: int, n_ranks: int) -> bool:
        m = args[0].shape[0]
        w2_sds = args[4]

        def can_use(**schedule) -> bool:
            is_compact = bool(schedule.get("compact"))
            w2_nc = _bucket_w2_n_chunk(m, w2_sds, 2048, nvfp4_opt)
            opt_kw = _nvfp4_opt_kwargs(
                nvfp4_opt=nvfp4_opt,
                compact=is_compact,
                compact_rows=compact_rows,
                ar_fast_pairs=ar_fast_pairs,
                rs_pairs=rs_pairs,
                for_decode=False,
                m=m,
            )
            kw: dict[str, Any] = dict(extra_ar)
            kw.update(opt_kw)
            kw.update(schedule)
            return kernel.can_use_moe_tp_decode_nvfp4(
                *args,
                topk=topk,
                n_ranks=n_ranks,
                w2_n_chunk=w2_nc,
                ag_pairs=ag_pairs,
                exchange_pieces=exchange_pieces,
                row_buckets=row_buckets,
                **kw,
            )

        compact_kw = (
            {"compact": True, "compact_rows": compact_rows}
            if compact_rows != 32
            else {"compact": True}
        )
        return can_use() or (
            compact and m >= compact_min_rows and can_use(**compact_kw)
        )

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
                prefill_above = max(row_buckets[-1], envs.bucket_gate_edge(min_tokens))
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
            rows_above_64=rows_above_64,
            compact=compact,
            compact_min_rows=compact_min_rows,
            compact_rows=compact_rows,
            nvfp4_opt=nvfp4_opt,
        )

    return fp8_decode._admit_common(
        runner,
        n_ranks,
        quant_cls=VllmNvfp4MoEMethod,
        accept_qm=_accept_qm,
        pre_check=_pre_check,
        get_scales=_get_scales,
        row_buckets=row_buckets,
        can_use_fn=_can_use_admit,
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
    x_q=None,
    x_scale=None,
):
    """Reduced layer output via ``fused_moe_prefill_nvfp4_stage_a``."""
    logger.info(
        "moe_tp_decode_nvfp4: fused MoE prefill kernel (%s) traced for %d tokens",
        st.prefill_act_mode,
        x.shape[0],
    )
    w, ids = fp8_decode._route(x, scores, bias, is_pad, st)
    prequant_kw = (
        {"x_q": x_q, "x_scale": x_scale}
        if x_q is not None and st.prefill_act_mode == "w4a8"
        else {}
    )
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
        **prequant_kw,
    )


def _op_body(
    statics: _OpStatics,
    n_ranks: int,
    axis: str,
    qkva_statics: dict[str, Any] | None = None,
):
    """Per-rank body under ``shard_map`` over ``axis``."""
    row_buckets = _row_buckets(statics.rows_above_64)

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
            *prequant,
        )

    decode_w2_n_chunk = statics.w2_n_chunk
    extra_ar: dict[str, Any] = (
        {"rs_pairs": statics.rs_pairs} if statics.rs_pairs else {}
    )
    if statics.ar_fast_pairs and statics.rs_pairs:
        extra_ar["ar_fast_pairs"] = True
    extra_ar.update(
        fp8_decode._ar_opt_kwargs(
            statics.ar_hop_xor,
            statics.ar_fp_pieces,
            statics.ar_flat_opt,
            statics.ar_small_fold,
        )
    )

    def _can_use(x, scores, bias, *weights, compact: bool = False) -> bool:
        m = x.shape[0]
        w2_nc = _bucket_w2_n_chunk(m, weights[1], decode_w2_n_chunk, statics.nvfp4_opt)
        extra: dict[str, Any] = dict(extra_ar)
        extra.update(
            _nvfp4_opt_kwargs(
                nvfp4_opt=statics.nvfp4_opt,
                compact=compact,
                compact_rows=statics.compact_rows,
                ar_fast_pairs=statics.ar_fast_pairs,
                rs_pairs=statics.rs_pairs,
                for_decode=False,
                m=m,
            )
        )
        if compact:
            extra["compact"] = True
            if statics.compact_rows != 32:
                extra["compact_rows"] = statics.compact_rows
        return m in row_buckets and kernel.can_use_moe_tp_decode_nvfp4(
            x,
            scores,
            bias,
            *weights,
            topk=statics.topk,
            n_ranks=n_ranks,
            w2_n_chunk=w2_nc,
            ag_pairs=statics.ag_pairs,
            exchange_pieces=statics.exchange_pieces,
            row_buckets=row_buckets,
            **extra,
        )

    def _compact_ok(x, scores, bias, *weights) -> bool:
        return (
            statics.compact
            and x.shape[0] >= statics.compact_min_rows
            and _can_use(x, scores, bias, *weights, compact=True)
        )

    def _admissible(x, scores, bias, *weights) -> bool:
        """Some schedule of the kernel runs this call."""
        return _can_use(x, scores, bias, *weights) or _compact_ok(
            x, scores, bias, *weights
        )

    def _decode(
        x, scores, bias, n_valid, rank, *weights_and_e0, qkva_next=None, pf_slabs=0
    ):
        # TPU_GLMMK_S5A_PREFETCH_QKVA: with `qkva_next` (layer L+1's canonical
        # [hidden, n_out] qkv_a weight) the return is (y, w_res | None, why):
        # the dense schedule up to S5A_MAX_KERNEL_M kernel rows also prefetches
        # the weight's first `pf_slabs` K-slabs into VMEM; every other call is
        # the plain kernel call with w_res None. Without it, today's array.
        # TPU_MOE_TP_DECODE_NVFP4_COMPACT: a static choice per traced row count;
        # the dense schedule where it is not enabled at this row count or not
        # admitted (one expert per slot, VMEM).
        weights = weights_and_e0[:-1]
        m = x.shape[0]
        compact = _compact_ok(x, scores, bias, *weights)
        w2_nc = _bucket_w2_n_chunk(m, weights[1], decode_w2_n_chunk, statics.nvfp4_opt)
        schedule: dict[str, Any] = dict(extra_ar)
        schedule.update(
            _nvfp4_opt_kwargs(
                nvfp4_opt=statics.nvfp4_opt,
                compact=compact,
                compact_rows=statics.compact_rows,
                ar_fast_pairs=statics.ar_fast_pairs,
                rs_pairs=statics.rs_pairs,
                for_decode=True,
                m=m,
            )
        )
        if compact:
            schedule["compact"] = True
            if statics.compact_rows != 32:
                schedule["compact_rows"] = statics.compact_rows
        if qkva_next is not None:
            call_kw = dict(
                routed_scale=statics.routed_scale,
                topk=statics.topk,
                n_ranks=n_ranks,
                fast=statics.fast,
                hbm_operands=statics.hbm_operands,
                split_meta=statics.split_meta,
                w2_n_chunk=w2_nc,
                ag_pairs=statics.ag_pairs,
                exchange_pieces=statics.exchange_pieces,
                **schedule,
            )
            if compact:
                why = "compact"
            elif m > S5A_MAX_KERNEL_M:
                why = f"kernel_m > {S5A_MAX_KERNEL_M}"
            else:
                outs = kernel.moe_tp_decode_nvfp4(
                    x,
                    scores,
                    bias,
                    n_valid,
                    rank,
                    *weights_and_e0,
                    **call_kw,
                    qkva_next=qkva_next,
                    pf_qkva_slabs=int(pf_slabs),
                )
                if isinstance(outs, tuple):
                    y, w_res = outs
                    return y, w_res, f"prefetching {int(w_res.shape[0])} slabs"
                info = kernel.kernel.last_pfq_plan_info.get("tag", "pfq_off=?")
                return outs, None, f"0 slabs fit ({info})"
            return (
                kernel.moe_tp_decode_nvfp4(
                    x, scores, bias, n_valid, rank, *weights_and_e0, **call_kw
                ),
                None,
                why,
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
            w2_n_chunk=w2_nc,
            ag_pairs=statics.ag_pairs,
            exchange_pieces=statics.exchange_pieces,
            **schedule,
        )

    if qkva_statics is not None:
        # TPU_GLMMK_S5A_PREFETCH_QKVA: built only by arm_next_qkva_op.
        return _make_op_body_next_qkva(
            statics,
            n_ranks,
            axis,
            row_buckets=row_buckets,
            can_use_fn=_admissible,
            decode_fn=_decode,
            above_fn=_above,
            qkva_statics=qkva_statics,
        )
    return fp8_decode._make_op_body(
        statics,
        n_ranks,
        axis,
        row_buckets=row_buckets,
        can_use_fn=_admissible,
        decode_fn=_decode,
        above_fn=_above,
    )


def _gather_x_and_routes(x_q, w, ids, x_scale, rank, rotated, axis: str, n_ranks: int):
    """Gather core-major `(x_q, w, ids, x_scale)` across `axis`, fusing routes
    into `row_all_gather.all_gather_with_meta` when supported."""
    k = ids.shape[1]
    meta_cols = 2 * k + 1
    lanes = fp8_decode.row_all_gather.rc.LANES
    if (
        rotated is not None
        and meta_cols <= lanes
        and fp8_decode.row_all_gather.supports_with_meta(
            x_q.shape, x_q.dtype, (x_q.shape[0], lanes), jnp.int32, cores=n_ranks
        )
    ):
        meta_raw = jnp.concatenate(
            [
                ids.astype(jnp.int32),
                _as_words(w),
                _as_words(x_scale.reshape(-1, 1)),
            ],
            axis=1,
        )
        meta_pad = jnp.pad(meta_raw, ((0, 0), (0, lanes - meta_cols)))
        x_q_all, meta_all = fp8_decode.row_all_gather.all_gather_with_meta(
            x_q,
            meta_pad,
            rank.reshape(1),
            jnp.asarray(rotated[0]),
            axis=axis,
        )
        ids_all = meta_all[:, :k]
        w_all = _from_words(meta_all[:, k : 2 * k], w.dtype)
        x_scale_all = _from_words(meta_all[:, 2 * k], x_scale.dtype)
        return x_q_all, w_all, ids_all, x_scale_all

    w, ids, x_scale = fp8_decode.gather_routes(w, ids, x_scale, axis)
    if rotated is not None and fp8_decode.row_all_gather.supports(
        x_q.shape, x_q.dtype, cores=n_ranks
    ):
        x_q = fp8_decode.row_all_gather.all_gather(
            x_q,
            rank.reshape(1),
            jnp.asarray(rotated[0]),
            axis=axis,
        )
    else:
        x_q = jax.lax.all_gather(x_q, axis, axis=0, tiled=True)
    return x_q, w, ids, x_scale


def _split_body(statics: _OpStatics, n_ranks: int, axis: str, rotated=None):
    """Per-rank body for ``TPU_PREFILL_SEQ_PARALLEL`` over ``own_rows``.

    Each core receives its ``own_rows`` slice ``[T // n_ranks, H]`` of ``x`` and
    ``scores``, routes locally, quantizes locally to ``FP8`` (``w4a8``; the
    only mode ``arm_token_split_op`` arms), all-gathers activations + routes
    across ``axis``, and runs ``fused_moe_prefill_nvfp4_stage_a(...,
    scatter=True)`` (dropping the trailing ``all-gather`` after
    ``reduce-scatter``) on both ``EP x TP`` (via ``e0``) and plain ``TP`` layers.
    """

    def body(
        x,
        scores,
        bias,
        pad_mask,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        rank,
        e0,
        *prequant,
    ):
        n = x.shape[0] * n_ranks
        if statics.prefill_above is None or n <= statics.prefill_above:
            raise ValueError(
                "the split NVFP4 MoE op serves only the prefill kernel's token "
                f"counts, not {n}"
            )
        if not _prefill_kernel().can_use_fused_moe_prefill_nvfp4(
            jax.ShapeDtypeStruct((n, x.shape[1]), x.dtype),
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
            raise ValueError(
                "the split NVFP4 MoE op requires an admitted "
                f"fused_moe_prefill_nvfp4 shape (tokens={n}, "
                f"act_mode={statics.prefill_act_mode})"
            )
        logger.info(
            "moe_tp_decode_nvfp4: split fused MoE prefill kernel (%s) traced "
            "for %d tokens",
            statics.prefill_act_mode,
            n,
        )
        # Read mesh index from `rank` data operand (never `lax.axis_index`,
        # whose `partition-id` is refused by XLA's SPMD partitioner).
        is_pad = fp8_decode.own_rows(pad_mask[:n], rank.reshape(()), n_ranks)
        w, ids = fp8_decode._route(x, scores, bias, is_pad, statics)
        core_major = bool(envs.TPU_MOE_PREFILL_GATHER_ONCE)
        expert_start = e0.reshape(()).astype(jnp.int32) if statics.use_ep else None
        rot_rank = rank.reshape(1) if rotated is not None and core_major else None
        rs_table = rotated[1] if rotated is not None and core_major else None
        cs_table = rotated[2] if rotated is not None and core_major else None

        x_q, x_scale = (
            prequant if prequant else fp8_decode._quantize_rows(x, jnp.float8_e4m3fn)
        )
        if core_major:
            x_q, w, ids, x_scale = _gather_x_and_routes(
                x_q, w, ids, x_scale, rank, rotated, axis, n_ranks
            )
        else:
            x_q, x_scale, w, ids = (
                fp8_decode.gather_rows(a, axis)
                for a in (x_q, x_scale, w, ids.astype(jnp.int32))
            )
        out = _prefill_kernel().fused_moe_prefill_nvfp4_stage_a(
            None,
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
            expert_start=expert_start,
            routed_scale=statics.routed_scale,
            act_mode="w4a8",
            w2_n_chunk=statics.w2_n_chunk,
            x_q=x_q,
            x_scale=x_scale,
            scatter=True,
            core_major=core_major,
            rank=rot_rank,
            rs_table=rs_table,
            cs_table=cs_table,
        )
        return out.astype(x.dtype)

    return body


def _get_op(
    mesh: Any,
    statics: _OpStatics,
    prequant: bool = False,
    split: bool = False,
):
    """One ``pallas.jax_op`` per distinct closure, built at arming."""
    if split:
        rotated = fp8_decode._rotated_tables(mesh)
        extra_key = (
            bool(envs.TPU_MOE_PREFILL_GATHER_ONCE),
            rotated is not None,
            bool(rotated is not None and envs.TPU_MOE_PREFILL_COMBINE_SCATTER),
        )
        make_body = lambda st, n_ranks, axis: _split_body(  # noqa: E731
            st, n_ranks, axis, rotated
        )
    else:
        extra_key = ()
        make_body = _op_body
    return fp8_decode._build_jax_op(
        _OPS,
        mesh,
        statics,
        op_prefix="pallas::moe_tp_decode_nvfp4",
        make_body=make_body,
        prequant=prequant,
        split=split,
        extra_key=extra_key,
    )


def should_arm() -> bool:
    """Whether ``load_model`` should call ``arm`` for NVFP4 MoE layers."""
    return envs.USE_MOE_TP_DECODE_NVFP4_KERNEL


def arm(model: torch.nn.Module, draft_model: torch.nn.Module | None = None) -> int:
    """Arm every admitted NVFP4 MoE layer of ``model`` and ``draft_model``."""
    n = fp8_decode._arm_layers(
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
    # TPU_GLMMK_S5A_PREFETCH_QKVA: target model only; returns 0 at once unless
    # the flag is set. Runs after arm_norm_qkva (tpu_runner arms it earlier)
    # and the arm above.
    from vllm_torchtpu.layers.adapter.rmsnorm import arm_next_qkva

    arm_next_qkva(model)
    return n


def _make_op_body_next_qkva(
    statics: Any,
    n_ranks: int,
    axis: str,
    *,
    row_buckets: tuple[int, ...],
    can_use_fn: Any,
    decode_fn: Any,
    above_fn: Any,
    qkva_statics: dict[str, Any],
):
    """``fp8_decode._make_op_body`` plus layer L+1's fused_norm_qkva on the MoE
    output. Returns ``(moe_out, new_residual, [y], q_c, kv_c_normed, k_pe)``
    at n rows. When ``decode_fn`` returns a VMEM ``w_res`` (the prefetch ran),
    fused_norm_qkva reads its first slabs from it inside this same jax
    function; every other branch runs the same call on HBM weights."""
    from vllm_torchtpu.kernels import fused_norm_qkva as _fnq

    emit_y = bool(qkva_statics["emit_y"])
    eps, q_eps, kv_eps = qkva_statics["eps"]
    q_rank, kv_rank, _rope = qkva_statics["ranks"]
    pf_slabs = int(qkva_statics["slabs"])

    def tail(y, res, lnw, wq, ws, qa, kva, w_res=None):
        rw_kw = {} if w_res is None else {"w_resident": w_res}
        outs = _fnq.fused_norm_qkva(
            y, res, lnw, wq, ws, qa, kva,
            eps=float(eps), q_eps=float(q_eps), kv_eps=float(kv_eps),
            q_rank=q_rank, kv_rank=kv_rank,
            emit_q8=False, emit_y=emit_y, emit_qc=True,
            **rw_kw,
        )  # fmt: skip
        # fused_norm_qkva order (y | None, new_res, q_c, kv_c, k_pe) -> the
        # op's (new_res, [y], q_c, kv_c, k_pe).
        head = (outs[1], outs[0]) if emit_y else (outs[1],)
        return (y, *head, *outs[2:5])

    def log_once(n, m, w_res, why):
        # Once per traced bucket (trace time only).
        if (n, m, why) not in _S5A_LOGGED:
            _S5A_LOGGED.add((n, m, why))
            logger.info(
                "TPU_GLMMK_S5A_PREFETCH_QKVA %s at m=%d (kernel_m=%d): %s",
                "on" if w_res is not None else "off", n, m, why,
            )  # fmt: skip

    def body(x, scores, bias, pad_mask, w13, w2, s13, s2, sw13, ss13, sw2, ss2,
             rank, e0, res, lnw, wq, ws, qa, kva):  # fmt: skip
        n = x.shape[0]
        is_pad = pad_mask[:n]
        n_valid = n - jnp.sum(is_pad.astype(jnp.int32))
        weights = (w13, w2, s13, s2, sw13, ss13, sw2, ss2)
        nq = (lnw, wq, ws, qa, kva)
        m = fp8_decode._kernel_rows(n, statics.pad_rows, row_buckets)
        if m != n:
            xp = jnp.pad(x, ((0, m - n), (0, 0)))
            sp = jnp.pad(scores, ((0, m - n), (0, 0)))
            if can_use_fn(xp, sp, bias, *weights):
                out, w_res, why = decode_fn(
                    xp, sp, bias, n_valid, rank.reshape(()), *weights,
                    e0.reshape(()), qkva_next=wq, pf_slabs=pf_slabs,
                )  # fmt: skip
                log_once(n, m, w_res, why)
                return tail(out[:n], res, *nq, w_res=w_res)
        if can_use_fn(x, scores, bias, *weights):
            out, w_res, why = decode_fn(
                x, scores, bias, n_valid, rank.reshape(()), *weights,
                e0.reshape(()), qkva_next=wq, pf_slabs=pf_slabs,
            )  # fmt: skip
            log_once(n, n, w_res, why)
            return tail(out, res, *nq, w_res=w_res)
        log_once(n, m, None, "no kernel schedule")
        if (
            above_fn is not None
            and statics.prefill_above is not None
            and n > statics.prefill_above
        ):
            out = above_fn(
                x, scores, bias, is_pad, *weights, statics=statics, axis=axis,
                e0=e0, prequant=(),
            ).astype(x.dtype)  # fmt: skip
            return tail(out, res, *nq)
        partial = fp8_decode._tp_chain(
            x, scores, bias, is_pad, *weights, statics, e0.reshape(())
        )
        return tail(jax.lax.psum(partial, axis), res, *nq)

    return body


def arm_next_qkva_op(layer: Any, qkva_statics: dict[str, Any]) -> bool:
    """TPU_GLMMK_S5A_PREFETCH_QKVA: build (at load, outside Dynamo) the op that
    runs an armed layer's MoE with the next layer's qkv_a K-slab prefetch and
    then that layer's fused_norm_qkva, under ``_OP_NEXT_QKVA_ATTR``. Refuses
    the prequant / split variants."""
    if not envs.TPU_GLMMK_S5A_PREFETCH_QKVA or not qkva_statics.get("slabs"):
        return False
    op = getattr(layer.quant_method, _OP_ATTR, None)
    if op is None:
        return False
    entry = next(((k, v) for k, v in _OPS.items() if v is op), None)
    if entry is None:
        return False
    (mesh, statics, prequant, split, *_), _ = entry
    if prequant or split:
        return False
    op_nq = fp8_decode._build_jax_op_next_qkva(
        _OPS_NEXT_QKVA,
        mesh,
        statics,
        op_prefix="pallas::moe_tp_decode_nvfp4_pfq",
        make_body=lambda st, n_ranks, axis: _op_body(st, n_ranks, axis, qkva_statics),
        qkva_statics=qkva_statics,
    )
    setattr(layer.quant_method, _OP_NEXT_QKVA_ATTR, op_nq)
    return True


def arm_prequant_op(layer: Any) -> int | None:
    """``TPU_FUSED_ADD_RMSNORM_QUANT_MOE``: build (at load, outside Dynamo) the
    prequant variant of an armed NVFP4/FP4 layer's op when
    ``FUSED_MOE_PREFILL_NVFP4_KERNEL`` uses ``w4a8`` activations. Returns
    ``statics.prefill_above`` or ``None``."""
    if not envs.FUSED_MOE_PREFILL_NVFP4_KERNEL:
        return None
    op = getattr(layer.quant_method, _OP_ATTR, None)
    if op is None:
        return None
    entry = next(((k, v) for k, v in _OPS.items() if v is op), None)
    if entry is None:
        return None
    (mesh, statics, prequant, split, *_), _ = entry
    if prequant or split or statics.prefill_above is None:
        return None
    if statics.prefill_act_mode != "w4a8":
        # The prequant op hands the kernel FP8 rows; "w4a16" gathers BF16 rows.
        logger.warning_once(
            "moe_tp_decode_nvfp4: TPU_FUSED_ADD_RMSNORM_QUANT_MOE needs "
            "FUSED_MOE_PREFILL_NVFP4_ACT_MODE=w4a8 (got %s); the MoE layers "
            "keep their BF16 input",
            statics.prefill_act_mode,
        )
        return None
    setattr(layer.quant_method, _OP_PREQUANT_ATTR, _get_op(mesh, statics, True))
    return statics.prefill_above


def arm_token_split_op(layer: Any, slot: Any) -> tuple[Any, int, torch.Tensor] | None:
    """``TPU_PREFILL_SEQ_PARALLEL``: build (at load, outside Dynamo) the split
    variant of an armed NVFP4/FP4 layer's op when ``FUSED_MOE_PREFILL_NVFP4_KERNEL``
    is active and admitted on ``layer``. Returns ``(mesh, prefill_above, rank)``
    or ``None``."""
    if not envs.FUSED_MOE_PREFILL_NVFP4_KERNEL:
        return None
    op = getattr(layer.quant_method, _OP_ATTR, None)
    if op is None:
        return None
    entry = next(((k, v) for k, v in _OPS.items() if v is op), None)
    if entry is None:
        return None
    (mesh, statics, prequant, split, *_), _ = entry
    if prequant or split or statics.prefill_above is None:
        return None
    if statics.prefill_act_mode != "w4a8":
        # The split body quantizes each core's rows to FP8 before the gather.
        logger.warning_once(
            "moe_tp_decode_nvfp4: TPU_PREFILL_SEQ_PARALLEL needs "
            "FUSED_MOE_PREFILL_NVFP4_ACT_MODE=w4a8 (got %s); keeping the "
            "unsplit op",
            statics.prefill_act_mode,
        )
        return None
    method = layer.quant_method
    setattr(method, _OP_SPLIT_ATTR, _get_op(mesh, statics, split=True))
    if getattr(method, _OP_PREQUANT_ATTR, None) is not None:
        setattr(method, _OP_SPLIT_PREQUANT_ATTR, _get_op(mesh, statics, True, True))
    setattr(layer, fp8_decode.TOKEN_SPLIT_MOE_ATTR, slot)
    return mesh, statics.prefill_above, layer._moe_tp_decode_nvfp4_rank


def moe_tp_decode_nvfp4_forward(
    quant_method: Any, layer: Any, x: torch.Tensor, router_logits: torch.Tensor
) -> torch.Tensor:
    """Forward of an armed NVFP4/FP4 layer: reduced ``shared + scale * routed``
    (or scattered ``own_rows`` when ``TPU_PREFILL_SEQ_PARALLEL`` sets the slot)."""
    scale_attrs = (
        ("w13_weight_scale", "w2_weight_scale")
        if hasattr(layer, "w13_weight_scale")
        else ("w13_weight_scale_inv", "w2_weight_scale_inv")
    )
    return fp8_decode._forward_armed(
        quant_method,
        layer,
        x,
        router_logits,
        op_attr=_OP_ATTR,
        buffers=_BUFFERS,
        scale_attrs=scale_attrs,
        log_tag="moe_tp_decode_nvfp4",
        op_prequant_attr=_OP_PREQUANT_ATTR,
        op_split_attr=_OP_SPLIT_ATTR,
        op_split_prequant_attr=_OP_SPLIT_PREQUANT_ATTR,
        op_next_qkva_attr=_OP_NEXT_QKVA_ATTR,
    )
