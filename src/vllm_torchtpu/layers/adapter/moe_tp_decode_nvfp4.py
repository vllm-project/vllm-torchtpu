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
    ``fused_moe_prefill_nvfp4_stage_a`` when ``FUSED_MOE_PREFILL_NVFP4_KERNEL``
    is enabled and admitted above the mode cutoff, else ``moe_tp_decode._tp_chain``
    plus ``lax.psum`` on the same K-major FP4 weights and 4D block scales.
  - ``TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS`` (0 = off) caps the kernel's row
    counts: calls above it (or padded above it) take the ``n > 96`` path.
  - ``TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER=1`` runs the kernel's row-gathered
    schedule (each expert's matmuls on the 8-row groups routed to it; same
    output bits) at row counts from ``TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER_MIN_ROWS``
    (default 48) whose VMEM plan fits, the dense schedule elsewhere.
  - With ``TPU_PREFILL_SEQ_PARALLEL=1`` and ``FUSED_MOE_PREFILL_NVFP4_KERNEL=1``,
    ``arm_token_split_op`` builds the ``own_rows`` split variant (``_split_body``),
    routing and quantizing each core's rows locally, all-gathering activations +
    routes, and returning each core's scattered ``own_rows`` from
    ``fused_moe_prefill_nvfp4_stage_a(..., scatter=True)``.

Supports both EP x TP MoE (e.g. ``EP2xTP4`` or ``EP4xTP2`` via
``ENABLE_EXPERT_PARALLEL=true`` and ``TPU_MOE_EP_TP_SIZE``, where
``ep_size * tp_size == n_ranks`` with linear expert placement) and plain TP MoE
(``tp_size == n_ranks``).
"""

import dataclasses
import os
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental import (
    fused_moe_prefill_nvfp4 as prefill_nvfp4,
)
from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as kernel
from vllm_torchtpu.layers.adapter import moe_tp_decode as fp8_decode
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import align_to

logger = init_logger(__name__)

_ENV_FLAG = "USE_MOE_TP_DECODE_NVFP4_KERNEL"
_OP_ATTR = "_moe_tp_decode_nvfp4_op"
_OP_PREQUANT_ATTR = "_moe_tp_decode_nvfp4_op_prequant"
_OP_SPLIT_ATTR = "_moe_tp_decode_nvfp4_op_split"
_OP_SPLIT_PREQUANT_ATTR = "_moe_tp_decode_nvfp4_op_split_prequant"
# (the op built with ``carry``, the next layer's input norm) on a FusedMoE layer
# whose output feeds a fused_norm_qkva with a VMEM weight head.
_HEAD_CARRY_ATTR = "_moe_tp_decode_nvfp4_head_carry"
_DP_OWNED_ATTR = "_moe_tp_decode_nvfp4_owns_dp"
_DP_PACK_ALIGN = 128
_PREFILL_PROBE_ROWS = 128
_PREFILL_MIN_TOKENS: dict[prefill_nvfp4.ActMode, int] = {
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


@dataclasses.dataclass(frozen=True)
class _OpStatics(fp8_decode._OpStatics):
    prefill_act_mode: prefill_nvfp4.ActMode = "w4a16"
    split_meta: bool = True
    w2_n_chunk: int = 2048
    # TPU_MOE_TP_DECODE_NVFP4_W2_N_CHUNK: optional override of w2_n_chunk for
    # the decode kernel only (None: inherit w2_n_chunk; prefill stays on
    # w2_n_chunk).
    decode_w2_n_chunk: int | None = None
    rows_above_64: bool = False
    # TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS: the kernel runs only at row counts up
    # to this (0: every row bucket); larger calls take the GMM path and a psum.
    max_rows: int = 0
    # TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER(_MIN_ROWS): the kernel's row-gathered
    # schedule at row counts from row_gather_min_rows where it fits VMEM.
    # Same output bits.
    row_gather: bool = False
    row_gather_min_rows: int = 48
    # TPU_MOE_TP_DECODE_NVFP4_COMPACT(_MIN_ROWS, _ROWS): the kernel's compact
    # schedule at row counts from compact_min_rows where it is admitted (one
    # expert per ring slot, VMEM); takes precedence over row_gather. Same
    # output bits.
    compact: bool = False
    compact_min_rows: int = 64
    compact_rows: int = 32
    # TPU_MOE_TP_DECODE_NVFP4_DP: number of DP replicas whose tokens and
    # routed/shared partials are fused over the 1-D EP mesh (1 = plain TP/EPxTP).
    dp_size: int = 1
    # Opt-in NVFP4 decode schedule knobs (read via os.getenv, default off).
    nvfp4_opt: bool = False
    auto_bucket: bool = False
    fuse_shared_owner: bool = False
    compact_tab_rows: int = 0
    ar_s1_pieces: bool = False
    fast_tail: bool = False
    fused_x_quant: bool = False
    compact_xq_u32: bool = False
    extra_rows: tuple[int, ...] = ()


def _env_int(name: str, default: int = 0) -> int:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


def _env_bool_default(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _w2_group_size(w2: Any) -> int:
    shape = getattr(w2, "shape", ())
    if len(shape) == 3 and int(shape[0]) > 0 and int(shape[1]) > 0:
        return kernel.group_size(int(shape[1]), int(shape[0]))
    return 1


def _bucket_w2_n_chunk(
    m: int, w2: Any, decode_w2_n_chunk: int, use_auto: bool
) -> int:
    if not use_auto or m <= 0 or m > kernel.EXTENDED_ROW_BUCKETS[-1]:
        return decode_w2_n_chunk
    return 2048 if (m >= 32 or _w2_group_size(w2) >= 2) else 1024


def _nvfp4_opt_kwargs(
    *,
    nvfp4_opt: bool,
    auto_bucket: bool = False,
    fuse_shared_owner: bool,
    compact: bool,
    row_gather: bool,
    compact_rows: int,
    compact_tab_rows: int = 0,
    ar_fast_pairs: bool,
    rs_pairs: int,
    for_decode: bool,
    ar_s1_pieces: bool = False,
    fast_tail: bool = False,
    fused_x_quant: bool = False,
    compact_xq_u32: bool = False,
    m: int = 0,
) -> dict[str, Any]:
    """Non-default NVFP4 decode optimization kwargs (empty when off)."""
    out: dict[str, Any] = {}
    use_auto = nvfp4_opt and auto_bucket and not row_gather
    if nvfp4_opt and not row_gather:
        out["local_wtab"] = True
        out["vpu_opt"] = True
        out["hoist_wtab"] = True
        if for_decode:
            out["early_prime"] = True
            out["fast_route_prime"] = True
        if compact:
            out["compact_tab_rows"] = (
                compact_tab_rows if compact_tab_rows > 0 else compact_rows
            )
            out["wslot_opt"] = True
        elif ar_fast_pairs and rs_pairs > 0:
            out["dense_staged"] = True
    elif compact and compact_tab_rows > 0:
        out["compact_tab_rows"] = compact_tab_rows
    if fuse_shared_owner and not row_gather:
        out["fuse_shared_owner"] = True
    if (ar_s1_pieces or (use_auto and compact and m >= rs_pairs)) and (
        ar_fast_pairs and rs_pairs > 0
    ):
        out["ar_s1_pieces"] = True
    if use_auto and ar_fast_pairs and rs_pairs > 0 and m >= max(24, rs_pairs):
        out["ar_fp_pieces"] = 3
    if (fast_tail or use_auto) and compact:
        out["fast_tail"] = True
    if (
        fused_x_quant
        or (use_auto and (compact or (0 < m <= kernel.EXTENDED_ROW_BUCKETS[-1])))
    ) and not row_gather:
        out["fused_x_quant"] = True
    if (compact_xq_u32 or use_auto) and compact:
        out["compact_xq_u32"] = True
    return out


def _parse_extra_rows(extra_raw: Any = None) -> tuple[int, ...]:
    if extra_raw is None:
        extra_raw = getattr(envs, "TPU_MOE_TP_DECODE_EXTRA_ROWS", None)
        if extra_raw is None:
            extra_raw = os.getenv("TPU_MOE_TP_DECODE_EXTRA_ROWS", "")
    if not extra_raw:
        return ()
    items = (
        [s.strip() for s in extra_raw.split(",") if s.strip()]
        if isinstance(extra_raw, str)
        else list(extra_raw)
    )
    extra: set[int] = set()
    for item in items:
        try:
            r = int(item)
        except (TypeError, ValueError):
            continue
        if r >= 16 and r % getattr(kernel, "_GROUP", 8) == 0:
            extra.add(r)
    return tuple(sorted(extra))


def _row_buckets(
    rows_above_64: bool,
    dp_size: int = 1,
    compact: bool = False,
    extra_rows: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Decode row buckets enabled for ``moe_tp_decode_nvfp4`` (DP with the
    compact schedule: up to 256 combined rows; non-DP merges optional
    ``TPU_MOE_TP_DECODE_EXTRA_ROWS`` multiples of 8 >= 16, e.g. ``m = 24``)."""
    if dp_size > 1:
        return kernel.DP_COMPACT_ROW_BUCKETS if compact else kernel.DP_ROW_BUCKETS
    base = kernel.EXTENDED_ROW_BUCKETS if rows_above_64 else kernel.ROW_BUCKETS
    parsed = _parse_extra_rows() if extra_rows is None else extra_rows
    return tuple(sorted(set(base) | set(parsed))) if parsed else base


def _row_cap_ok(m: int, max_rows: int) -> bool:
    """Whether ``TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS`` (``max_rows``, 0 = no cap)
    lets the kernel run an ``m``-row call."""
    return max_rows <= 0 or m <= max_rows


def moe_tp_decode_nvfp4_supported(quant_method: Any) -> bool:
    """Whether arming gave this layer's quant method the fused FP4 TP op."""
    return getattr(quant_method, _OP_ATTR, None) is not None


def moe_tp_decode_nvfp4_owns_dp_collectives(quant_method: Any) -> bool:
    """Whether an armed NVFP4 layer owns its DP dispatch and combine."""
    return bool(getattr(quant_method, _DP_OWNED_ATTR, False)) and (
        moe_tp_decode_nvfp4_supported(quant_method)
    )


def _dp_topology() -> fp8_decode._Topology | str:
    """Resolve the 1-D EP mesh spanning ``dp_size * tp_size`` ranks when
    ``TPU_MOE_TP_DECODE_NVFP4_DP`` is enabled, verifying that mesh indices
    ``d * tp_size + t`` match ``(dp_rank=d, tp_rank=t)``."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.ep_mesh import (
        build_ep_mesh,
        ep_mesh_index,
        get_ep_group,
    )
    from vllm_torchtpu.distributed.pcp import get_pcp_world_size

    try:
        dp = parallel_state.get_dp_group()
        tp = parallel_state.get_tp_group()
    except (AssertionError, AttributeError, RuntimeError):
        return "the DP / TP group is not initialized"
    if get_pcp_world_size() != 1:
        return "DP decode MoE needs pcp 1"
    ep = get_ep_group()
    if ep is None:
        return "no EP group"
    dp_ranks = tuple(int(r) for r in dp.ranks)
    tp_ranks = tuple(int(r) for r in tp.ranks)
    ep_ranks = tuple(int(r) for r in ep.ranks)
    dp_size, tp_size = len(dp_ranks), len(tp_ranks)
    if dp_size <= 1 or tp_size < 1 or len(ep_ranks) != dp_size * tp_size:
        return f"EP group {ep_ranks} does not span dp {dp_size} x tp {tp_size}"
    try:
        world = torch.distributed.get_world_size()
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        return "torch.distributed is not initialized"
    if len(ep_ranks) != world:
        return f"the EP group has {len(ep_ranks)} of {world} ranks"
    mesh = build_ep_mesh()
    mesh_index = ep_mesh_index()
    assert mesh is not None and mesh_index is not None
    if getattr(ep, "cpu_group", None) is not None and int(ep.world_size) > 1:
        my_rank = int(tp_ranks[int(tp.rank_in_group)])
        seen_raw: list[Any] = [None] * int(ep.world_size)
        torch.distributed.all_gather_object(
            seen_raw,
            dict(
                mesh_index=mesh_index,
                rank=my_rank,
                dp_ranks=dp_ranks,
                tp_ranks=tp_ranks,
            ),
            group=ep.cpu_group,
        )
        seen = sorted(seen_raw, key=lambda s: s["mesh_index"])
        if [s["mesh_index"] for s in seen] != list(range(dp_size * tp_size)):
            return "EP mesh indices are not 0..dp*tp-1"
        for d in range(dp_size):
            row = seen[d * tp_size : (d + 1) * tp_size]
            want_tp = ep_ranks[d * tp_size : (d + 1) * tp_size]
            if any(s["tp_ranks"] != want_tp for s in row):
                return (
                    f"DP replica {d} TP ranks {row[0]['tp_ranks']} != "
                    f"contiguous EP slice {want_tp}"
                )
        for t in range(tp_size):
            col_ranks = tuple(seen[d * tp_size + t]["rank"] for d in range(dp_size))
            if any(
                seen[d * tp_size + t]["dp_ranks"] != col_ranks for d in range(dp_size)
            ):
                return (
                    f"TP lane {t} DP ranks do not match strided EP column {col_ranks}"
                )
    return fp8_decode._Topology(mesh=mesh, mesh_index=mesh_index, dp_size=dp_size)


def _topology() -> fp8_decode._Topology | str:
    topo = fp8_decode._topology()
    if (
        isinstance(topo, str)
        and envs.TPU_MOE_TP_DECODE_NVFP4_DP
        and topo.startswith("TP ranks ")
    ):
        return _dp_topology()
    return topo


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
    dp_size: int = 1,
    proposed_routed: tuple[Any, Any, tuple[Any, Any]] | None = None,
    pre_load: bool = False,
) -> fp8_decode._Admitted | str:
    """Admission check for one ``MoERunner``, or a human-readable refusal."""
    from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
        enable_pipelined_collective_and_compute,
    )
    from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod

    try:
        from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
    except ImportError:
        VllmFp8MoEMethodTPU = None  # type: ignore[assignment,misc]

    allow_dp = bool(envs.TPU_MOE_TP_DECODE_NVFP4_DP) and dp_size > 1
    par_dp = int(runner.moe_config.moe_parallel_config.dp_size)
    if allow_dp and par_dp != dp_size:
        return f"runner dp {par_dp} != topology dp {dp_size}"
    if allow_dp and n_ranks % dp_size != 0:
        return f"mesh size {n_ranks} is not divisible by dp {dp_size}"

    def _accept_qm(qm: Any, layer: Any) -> str | None:
        if type(qm) is VllmNvfp4MoEMethod:
            return None
        if (
            VllmFp8MoEMethodTPU is not None
            and type(qm) is VllmFp8MoEMethodTPU
            and hasattr(torch, "float4_e2m1fn_x2")
            and getattr(layer, "w13_weight", None) is not None
            and layer.w13_weight.dtype == torch.float4_e2m1fn_x2
        ):
            return None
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
    rs_pairs, ar_wire = fp8_decode._resolve_ar_rs_pairs(ag_pairs)
    ar_fast_pairs = bool(envs.TPU_MOE_TP_DECODE_AR_FAST_PAIRS) and rs_pairs > 0
    _, ar_fp_pieces, ar_flat_opt, ar_small_fold = fp8_decode._resolve_ar_opts(
        rs_pairs, ar_fast_pairs
    )
    nvfp4_opt = fp8_decode._env_bool("TPU_MOE_TP_DECODE_NVFP4_OPT")
    auto_bucket = nvfp4_opt and _env_bool_default(
        "TPU_MOE_TP_DECODE_NVFP4_AUTO_BUCKET", True
    )
    fuse_shared_owner = fp8_decode._env_bool(
        "TPU_MOE_TP_DECODE_NVFP4_FUSE_SHARED_OWNER"
    )
    compact_tab_rows = _env_int("TPU_MOE_TP_DECODE_NVFP4_COMPACT_TAB_ROWS", 0)
    ar_s1_pieces = fp8_decode._env_bool("TPU_MOE_TP_DECODE_AR_S1_PIECES")
    fast_tail = fp8_decode._env_bool("TPU_MOE_TP_DECODE_NVFP4_FAST_TAIL")
    fused_x_quant = fp8_decode._env_bool("TPU_MOE_TP_DECODE_NVFP4_FUSED_X_QUANT")
    compact_xq_u32 = fp8_decode._env_bool("TPU_MOE_TP_DECODE_NVFP4_COMPACT_XQ_U32")
    rows_above_64 = bool(envs.TPU_MOE_TP_DECODE_NVFP4_ROWS_ABOVE_64)
    eff_dp = dp_size if allow_dp else 1
    compact = bool(envs.TPU_MOE_TP_DECODE_NVFP4_COMPACT)
    compact_min_rows = int(envs.TPU_MOE_TP_DECODE_NVFP4_COMPACT_MIN_ROWS)
    compact_rows = int(envs.TPU_MOE_TP_DECODE_NVFP4_COMPACT_ROWS)
    decode_w2_n_chunk = int(envs.TPU_MOE_TP_DECODE_NVFP4_W2_N_CHUNK) or 2048
    extra_rows = _parse_extra_rows()
    row_buckets = _row_buckets(
        rows_above_64, dp_size=eff_dp, compact=compact, extra_rows=extra_rows
    )
    max_rows = int(envs.TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS)
    extra_ar: dict[str, Any] = (
        {"rs_pairs": rs_pairs, "ar_wire": ar_wire} if rs_pairs else {}
    )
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
            is_rg = bool(schedule.get("row_gather"))
            use_auto = nvfp4_opt and auto_bucket and not is_rg
            w2_nc = _bucket_w2_n_chunk(m, w2_sds, decode_w2_n_chunk, use_auto)
            opt_kw = _nvfp4_opt_kwargs(
                nvfp4_opt=nvfp4_opt,
                auto_bucket=auto_bucket,
                fuse_shared_owner=fuse_shared_owner,
                compact=is_compact,
                row_gather=is_rg,
                compact_rows=compact_rows,
                compact_tab_rows=compact_tab_rows,
                ar_fast_pairs=ar_fast_pairs,
                rs_pairs=rs_pairs,
                for_decode=False,
                ar_s1_pieces=ar_s1_pieces,
                fast_tail=fast_tail,
                fused_x_quant=fused_x_quant,
                compact_xq_u32=compact_xq_u32,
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
        return _row_cap_ok(m, max_rows) and (
            can_use() or (compact and m >= compact_min_rows and can_use(**compact_kw))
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
        prefill_above: int | None = None
        prefill_act_mode: prefill_nvfp4.ActMode = "w4a16"
        if envs.FUSED_MOE_PREFILL_NVFP4_KERNEL:
            cand_act_mode = cast(
                prefill_nvfp4.ActMode, envs.FUSED_MOE_PREFILL_NVFP4_ACT_MODE
            )
            reason = prefill_nvfp4.fused_moe_prefill_nvfp4_unsupported_reason(
                jax.ShapeDtypeStruct((_PREFILL_PROBE_ROWS, hidden), jnp.bfloat16),
                fp8_decode._sds(layer.w13_weight),
                fp8_decode._sds(layer.w2_weight),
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
                    tuple(layer.w13_weight.shape),
                    str(layer.w13_weight.dtype),
                    tuple(layer.w2_weight.shape),
                    tuple(w13_scale.shape),
                    tuple(w2_scale.shape),
                    tuple(sw13_t.shape),
                    reason,
                )
        base_kw = dict(base)
        if eff_dp > 1 and not envs.is_set("TPU_MOE_TP_DECODE_PAD_ROWS"):
            base_kw["pad_rows"] = True
        return _OpStatics(
            **base_kw,
            prefill_above=prefill_above,
            prefill_act_mode=prefill_act_mode,
            split_meta=bool(envs.TPU_MOE_TP_DECODE_SPLIT_META),
            decode_w2_n_chunk=(
                decode_w2_n_chunk if decode_w2_n_chunk != 2048 else None
            ),
            rows_above_64=rows_above_64,
            max_rows=max_rows,
            row_gather=bool(envs.TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER),
            row_gather_min_rows=int(envs.TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER_MIN_ROWS),
            compact=compact,
            compact_min_rows=compact_min_rows,
            compact_rows=compact_rows,
            dp_size=eff_dp,
            nvfp4_opt=nvfp4_opt,
            auto_bucket=auto_bucket,
            fuse_shared_owner=fuse_shared_owner,
            compact_tab_rows=compact_tab_rows,
            ar_s1_pieces=ar_s1_pieces,
            fast_tail=fast_tail,
            fused_x_quant=fused_x_quant,
            compact_xq_u32=compact_xq_u32,
            extra_rows=extra_rows,
        )

    adm = fp8_decode._admit_common(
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
        allow_dp=allow_dp,
    )
    if not isinstance(adm, str) and eff_dp > 1 and not pre_load:
        # Shared-expert weights are TP-sharded within each DP replica and
        # replicated across the dp_size DP replicas. Summing partials across
        # all dp_size * tp_size ranks would multiply the shared expert by
        # dp_size unless down_proj's output scale is divided by dp_size.
        sw13_t, ss13_t, sw2_t, ss2_t = adm.shared
        ss2_scaled = (
            ss2_t.detach().to(torch.float32) * (1.0 / float(eff_dp))
        ).contiguous()
        adm = dataclasses.replace(adm, shared=(sw13_t, ss13_t, sw2_t, ss2_scaled))
    return adm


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
    topo = _topology()
    dp_size = 1 if isinstance(topo, str) else getattr(topo, "dp_size", 1)
    res = fp8_decode._admit_runner(
        runner,
        topo,
        lambda r, n: _admit(
            r,
            n,
            dp_size=dp_size,
            proposed_routed=proposed,
            pre_load=True,
        ),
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
    return prefill_nvfp4.fused_moe_prefill_nvfp4_stage_a(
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


def _dp_gather_inputs(
    x: jax.Array,
    scores: jax.Array,
    is_pad_loc: jax.Array,
    *,
    axis: str,
    dp_groups: list[list[int]],
    dp_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Gather ``(x, scores, is_pad)`` across ``dp_size`` peers in one fused
    ``uint16`` ``all_gather`` per TP lane, sanitizing local padded rows first."""
    n_loc, h = x.shape
    e_tot = scores.shape[1]
    n_tot = dp_size * n_loc
    x_clean = jnp.where(is_pad_loc[:, None], jnp.zeros_like(x), x)
    sc_clean = jnp.where(is_pad_loc[:, None], jnp.zeros_like(scores), scores)
    x_u16 = jax.lax.bitcast_convert_type(x_clean, jnp.uint16)
    sc_u16 = jax.lax.bitcast_convert_type(sc_clean, jnp.uint16).reshape(
        n_loc, 2 * e_tot
    )
    pad_u16 = is_pad_loc[:, None].astype(jnp.uint16)
    meta_cols = 2 * e_tot + 1
    pad_cols = (-meta_cols) % _DP_PACK_ALIGN
    parts = [x_u16, sc_u16, pad_u16]
    if pad_cols:
        parts.append(jnp.zeros((n_loc, pad_cols), dtype=jnp.uint16))
    packed = jnp.concatenate(parts, axis=1)
    gathered = jax.lax.all_gather(
        packed, axis, axis_index_groups=dp_groups, axis=0, tiled=True
    )
    x_all = jax.lax.bitcast_convert_type(gathered[:, :h], jnp.bfloat16)
    sc_all = jax.lax.bitcast_convert_type(
        gathered[:, h : h + 2 * e_tot].reshape(n_tot, e_tot, 2), jnp.float32
    )
    is_pad_all = gathered[:, h + 2 * e_tot] != 0
    row_idx = jnp.arange(n_tot, dtype=jnp.int32)
    nv_tot = jnp.max(jnp.where(is_pad_all, jnp.int32(0), row_idx + 1))
    return x_all, sc_all, is_pad_all, nv_tot


def _op_body(statics: _OpStatics, n_ranks: int, axis: str, carry: bool = False):
    """Per-rank body under ``shard_map`` over ``axis``. ``carry``: the decode
    kernel also copies one more operand into VMEM (fp8_decode._make_op_body)."""
    row_buckets = _row_buckets(
        statics.rows_above_64,
        dp_size=statics.dp_size,
        compact=statics.compact,
        extra_rows=statics.extra_rows,
    )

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
        if not prefill_nvfp4.can_use_fused_moe_prefill_nvfp4(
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

    decode_w2_n_chunk = statics.decode_w2_n_chunk or statics.w2_n_chunk
    extra_ar: dict[str, Any] = (
        {"rs_pairs": statics.rs_pairs, "ar_wire": statics.ar_wire}
        if statics.rs_pairs
        else {}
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

    def _can_use(
        x, scores, bias, *weights, row_gather: bool = False, compact: bool = False
    ) -> bool:
        m = x.shape[0]
        use_auto = statics.nvfp4_opt and statics.auto_bucket and not row_gather
        w2_nc = _bucket_w2_n_chunk(m, weights[1], decode_w2_n_chunk, use_auto)
        extra: dict[str, Any] = dict(extra_ar)
        extra.update(
            _nvfp4_opt_kwargs(
                nvfp4_opt=statics.nvfp4_opt,
                auto_bucket=statics.auto_bucket,
                fuse_shared_owner=statics.fuse_shared_owner,
                compact=compact,
                row_gather=row_gather,
                compact_rows=statics.compact_rows,
                compact_tab_rows=statics.compact_tab_rows,
                ar_fast_pairs=statics.ar_fast_pairs,
                rs_pairs=statics.rs_pairs,
                for_decode=False,
                ar_s1_pieces=statics.ar_s1_pieces,
                fast_tail=statics.fast_tail,
                fused_x_quant=statics.fused_x_quant,
                compact_xq_u32=statics.compact_xq_u32,
                m=m,
            )
        )
        if compact:
            extra["compact"] = True
            if statics.compact_rows != 32:
                extra["compact_rows"] = statics.compact_rows
        return (
            m in row_buckets
            and _row_cap_ok(m, statics.max_rows)
            and kernel.can_use_moe_tp_decode_nvfp4(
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
                row_gather=row_gather,
                **extra,
            )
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

    def _decode(x, scores, bias, n_valid, rank, *weights_and_e0, carry=None):
        # TPU_MOE_TP_DECODE_NVFP4_COMPACT / _ROW_GATHER: a static choice per
        # traced row count (compact first); the dense schedule where neither is
        # enabled at this row count or admitted (one expert per slot, VMEM).
        weights = weights_and_e0[:-1]
        m = x.shape[0]
        compact = _compact_ok(x, scores, bias, *weights)
        row_gather = (
            not compact
            and statics.row_gather
            and m >= statics.row_gather_min_rows
            and _can_use(x, scores, bias, *weights, row_gather=True)
        )
        use_auto = statics.nvfp4_opt and statics.auto_bucket and not row_gather
        w2_nc = _bucket_w2_n_chunk(m, weights[1], decode_w2_n_chunk, use_auto)
        schedule: dict[str, Any] = dict(extra_ar)
        schedule.update(
            _nvfp4_opt_kwargs(
                nvfp4_opt=statics.nvfp4_opt,
                auto_bucket=statics.auto_bucket,
                fuse_shared_owner=statics.fuse_shared_owner,
                compact=compact,
                row_gather=row_gather,
                compact_rows=statics.compact_rows,
                compact_tab_rows=statics.compact_tab_rows,
                ar_fast_pairs=statics.ar_fast_pairs,
                rs_pairs=statics.rs_pairs,
                for_decode=True,
                ar_s1_pieces=statics.ar_s1_pieces,
                fast_tail=statics.fast_tail,
                fused_x_quant=statics.fused_x_quant,
                compact_xq_u32=statics.compact_xq_u32,
                m=m,
            )
        )
        if compact:
            schedule["compact"] = True
            if statics.compact_rows != 32:
                schedule["compact_rows"] = statics.compact_rows
        elif row_gather:
            schedule["row_gather"] = True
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
            carry=carry,
            **schedule,
        )

    if statics.dp_size <= 1:
        return fp8_decode._make_op_body(
            statics,
            n_ranks,
            axis,
            row_buckets=row_buckets,
            can_use_fn=_admissible,
            decode_fn=_decode,
            above_fn=_above,
            carry=carry,
        )
    if carry:
        raise ValueError("carry is not built for the DP > 1 op")

    dp_size = statics.dp_size
    tp_size = n_ranks // dp_size
    dp_groups = [[d * tp_size + t for d in range(dp_size)] for t in range(tp_size)]

    def dp_body(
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
        del prequant
        n_loc = x.shape[0]
        is_pad_loc = pad_mask[:n_loc]
        x_all, sc_all, is_pad_all, nv_tot = _dp_gather_inputs(
            x,
            scores,
            is_pad_loc,
            axis=axis,
            dp_groups=dp_groups,
            dp_size=dp_size,
        )
        n_tot = x_all.shape[0]
        weights = (w13, w2, s13, s2, sw13, ss13, sw2, ss2)
        m = fp8_decode._kernel_rows_for(n_tot, statics.pad_rows, row_buckets)
        out_all = None
        if m != n_tot:
            xp = jnp.pad(x_all, ((0, m - n_tot), (0, 0)))
            sp = jnp.pad(sc_all, ((0, m - n_tot), (0, 0)))
            if fp8_decode._kernel_row_ok(m) and _admissible(xp, sp, bias, *weights):
                out_all = _decode(
                    xp, sp, bias, nv_tot, rank.reshape(()), *weights, e0.reshape(())
                )[:n_tot]
        if (
            out_all is None
            and fp8_decode._kernel_row_ok(n_tot)
            and _admissible(x_all, sc_all, bias, *weights)
        ):
            out_all = _decode(
                x_all, sc_all, bias, nv_tot, rank.reshape(()), *weights, e0.reshape(())
            )
        if out_all is None:
            if statics.prefill_above is not None and n_tot > statics.prefill_above:
                out_all = _above(
                    x_all,
                    sc_all,
                    bias,
                    is_pad_all,
                    *weights,
                    statics=statics,
                    axis=axis,
                    e0=e0,
                    prequant=(),
                ).astype(x.dtype)
            else:
                partial = fp8_decode._tp_chain(
                    x_all,
                    sc_all,
                    bias,
                    is_pad_all,
                    *weights,
                    statics,
                    e0.reshape(()),
                )
                out_all = jax.lax.psum(partial, axis)
        dp_rk = jax.lax.div(rank.reshape(()), tp_size)
        out_loc = jax.lax.dynamic_slice_in_dim(out_all, dp_rk * n_loc, n_loc, axis=0)
        return jnp.where(is_pad_loc[:, None], jnp.zeros_like(out_loc), out_loc)

    return dp_body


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
                fp8_decode._as_words(w),
                fp8_decode._as_words(x_scale.reshape(-1, 1)),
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
        w_all = fp8_decode._from_words(meta_all[:, k : 2 * k], w.dtype)
        x_scale_all = fp8_decode._from_words(meta_all[:, 2 * k], x_scale.dtype)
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
            vmem=bool(envs.TPU_PREFILL_ROTATED_AG_VMEM),
        )
    else:
        x_q = jax.lax.all_gather(x_q, axis, axis=0, tiled=True)
    return x_q, w, ids, x_scale


def _split_body(statics: _OpStatics, n_ranks: int, axis: str, rotated=None):
    """Per-rank body for ``TPU_PREFILL_SEQ_PARALLEL`` over ``own_rows``.

    Each core receives its ``own_rows`` slice ``[T // n_ranks, H]`` of ``x`` and
    ``scores``, routes locally, quantizes locally to ``FP8`` when
    ``prefill_act_mode == "w4a8"``, all-gathers activations + routes across
    ``axis``, and runs ``fused_moe_prefill_nvfp4_stage_a(..., scatter=True)``
    (dropping the trailing ``all-gather`` after ``reduce-scatter``) on both
    ``EP x TP`` (via ``e0``) and plain ``TP`` layers.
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
        if not prefill_nvfp4.can_use_fused_moe_prefill_nvfp4(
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

        if statics.prefill_act_mode == "w4a8":
            x_q, x_scale = (
                prequant
                if prequant
                else fp8_decode._quantize_rows(x, jnp.float8_e4m3fn)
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
            return prefill_nvfp4.fused_moe_prefill_nvfp4_stage_a(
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
            ).astype(x.dtype)

        topk = ids.shape[1]
        raw_routes = jnp.concatenate(
            [ids.astype(jnp.int32), fp8_decode._as_words(w)], axis=1
        )
        if core_major:
            packed = jax.lax.all_gather(raw_routes, axis, axis=0, tiled=True)
            if rotated is not None and fp8_decode.row_all_gather.supports(
                x.shape, x.dtype, cores=n_ranks
            ):
                gx = fp8_decode.row_all_gather.all_gather(
                    x,
                    rank.reshape(1),
                    jnp.asarray(rotated[0]),
                    axis=axis,
                    vmem=bool(envs.TPU_PREFILL_ROTATED_AG_VMEM),
                )
            else:
                gx = jax.lax.all_gather(x, axis, axis=0, tiled=True)
        else:
            packed = fp8_decode.gather_rows(raw_routes, axis)
            gx = fp8_decode.gather_rows(x, axis)
        ids_full = packed[:, :topk]
        w_full = fp8_decode._from_words(packed[:, topk:], w.dtype)
        return prefill_nvfp4.fused_moe_prefill_nvfp4_stage_a(
            gx,
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            None,
            w_full,
            ids_full,
            axis_name=axis,
            expert_start=expert_start,
            routed_scale=statics.routed_scale,
            act_mode="w4a16",
            w2_n_chunk=statics.w2_n_chunk,
            scatter=True,
            core_major=core_major,
            rank=rot_rank,
            rs_table=rs_table,
            cs_table=cs_table,
        ).astype(x.dtype)

    return body


def _get_op(
    mesh: Any,
    statics: _OpStatics,
    prequant: bool = False,
    split: bool = False,
    carry: bool = False,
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
        carry=carry,
    )


def should_arm() -> bool:
    """Whether ``load_model`` should call ``arm`` for NVFP4 MoE layers."""
    return envs.USE_MOE_TP_DECODE_NVFP4_KERNEL


def _on_arm(runner: Any, adm: fp8_decode._Admitted, topo: fp8_decode._Topology) -> None:
    del adm
    setattr(
        runner.routed_experts.quant_method,
        _DP_OWNED_ATTR,
        bool(getattr(topo, "dp_size", 1) > 1),
    )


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
        topology_fn=_topology,
        on_arm_fn=_on_arm,
    )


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
    if (
        prequant
        or split
        or statics.prefill_above is None
        or statics.dp_size > 1
        or statics.prefill_act_mode != "w4a8"
    ):
        return None
    setattr(layer.quant_method, _OP_PREQUANT_ATTR, _get_op(mesh, statics, True))
    return statics.prefill_above


def arm_qkva_head_carry(model: torch.nn.Module) -> int:
    """``TPU_MOE_CARRY_QKVA_HEAD``: where an armed MoE layer's output feeds the
    next decoder layer's fused_norm_qkva and that norm keeps a VMEM weight head
    (``_nq_w_head``), the MoE decode kernel copies the head into VMEM while it
    runs and hands it to the norm, instead of XLA prefetching it after the MoE
    call. Call after ``arm`` and ``rmsnorm.arm_norm_qkva``. Returns the number
    of layers armed."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_torchtpu.layers.adapter.linear_common import PrequantSlot

    decoders = [
        m
        for m in model.modules()
        if hasattr(m, "input_layernorm") and hasattr(m, "mlp")
    ]
    n = 0
    for prev, nxt in zip(decoders, decoders[1:]):
        norm = nxt.input_layernorm
        if not getattr(norm, "_nq_head", ()):
            continue
        runners = [m for m in prev.mlp.modules() if isinstance(m, MoERunner)]
        if len(runners) != 1:
            continue
        layer = runners[0].routed_experts
        op = getattr(layer.quant_method, _OP_ATTR, None)
        entry = next(((k, v) for k, v in _OPS.items() if v is op), None)
        if entry is None:
            continue
        (mesh, statics, prequant, split, *_), _ = entry
        if prequant or split or statics.dp_size > 1:
            continue
        norm._nq_head_carry = PrequantSlot()
        setattr(layer, _HEAD_CARRY_ATTR, (_get_op(mesh, statics, carry=True), norm))
        n += 1
    return n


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
    if prequant or split or statics.prefill_above is None or statics.dp_size > 1:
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
    head_carry = getattr(layer, _HEAD_CARRY_ATTR, None)
    carry = None
    if head_carry is not None:
        op, norm = head_carry
        carry = (op, *norm.nq_head_carry_args())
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
        carry=carry,
    )
