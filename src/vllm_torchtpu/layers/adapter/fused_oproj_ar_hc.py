# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Adapter & arming for VLLM_TPU_FUSED_OPROJ_AR_HC: fuses attention output
projection (GDN out_proj / QSA o_proj) + TP8 hierarchical all-reduce +
hyper-connection combine-mix into one Pallas call per decode layer.

Flag off (default): arm() is a no-op returning 0 and decoder layers run their
stock OProj + all-reduce + HC combine_mix path untouched.

Flag on: arm_fused_oproj_ar_hc(runner) validates TP8/EP mesh agreement across
all ranks (fail-closed) and arms eligible Qwen4ExpDecoderLayer modules. Inside
each armed op, the token bucket M is static: decode buckets (M <= 384 and
M % 16 == 0) run the fused Pallas kernel while larger/odd buckets run the
exact JAX fallback inside the same op so Torch/Dynamo graph inputs stay
invariant across compile ranges.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

FUSED_OPROJ_AR_HC_ATTR = "_fused_oproj_ar_hc"

# Cached (mesh, pairs, branches, hidden, eps, is_fp8, w_transposed, wire) -> jax_op
_OPS: dict[tuple, Any] = {}


def _check_same_on_every_rank(signature: tuple, group) -> None:
    gathered: list = [None] * int(group.world_size)
    torch.distributed.all_gather_object(gathered, signature, group=group.cpu_group)
    if any(g != gathered[0] for g in gathered):
        raise RuntimeError(
            "VLLM_TPU_FUSED_OPROJ_AR_HC: TP ranks disagree on armed layers; "
            f"refusing to serve collective kernel asymmetrically: {sorted(set(map(str, gathered)))}"
        )


def _extract_oproj_spec(layer) -> tuple[str, torch.Tensor, torch.Tensor | None, bool, bool] | None:
    """Inspect a Qwen4ExpDecoderLayer's attention output projection.

    Returns ``(kind, w_o, w_o_scale_or_none, w_transposed, is_fp8)`` or None
    if the layer's projection is unsupported (safe fallback to stock path).
    """
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    layer_type = getattr(layer, "layer_type", None)
    if layer_type == "linear_attention":
        attn = getattr(layer, "linear_attn", None)
        proj = getattr(attn, "out_proj", None)
        if proj is None or getattr(proj, "bias", None) is not None:
            return None
        w = getattr(proj, "weight", None)
        if w is None or w.dim() != 2:
            return None
        flipped = bool(getattr(proj, WEIGHT_FLIPPED_ATTR, False))
        w_scale = getattr(proj, "weight_scale", None)
        if w.dtype == torch.bfloat16 and w_scale is None:
            return ("gdn", w.data, None, not flipped, False)
        if (
            w.dtype == torch.float8_e4m3fn
            and flipped
            and w_scale is not None
            and w_scale.dim() == 1
            and w_scale.shape[0] == w.shape[1]
            and w_scale.dtype == torch.float32
        ):
            return ("gdn", w.data, w_scale.data, False, True)
        return None

    # QSA layer
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        return None
    if getattr(attn, "_proj_merge", False):
        w = getattr(attn, "o_proj_group_weight", None)
        if w is None or w.dim() != 2 or w.dtype != torch.bfloat16:
            return None
        # o_proj_group_weight is N-major [hidden, dcp * heads * head_dim]
        return ("qsa", w.data, None, True, False)
    proj = getattr(attn, "o_proj", None)
    if proj is None or getattr(proj, "bias", None) is not None:
        return None
    w = getattr(proj, "weight", None)
    if w is None or w.dim() != 2 or w.dtype != torch.bfloat16:
        return None
    flipped = bool(getattr(proj, WEIGHT_FLIPPED_ATTR, False))
    return ("qsa", w.data, None, not flipped, False)


def _hc_eligible_with_reason(layer, hidden: int) -> tuple[tuple[int, int, float] | None, str | None]:
    """Return ``((branches, lowrank, eps), None)`` if eligible, else ``(None, reason)``."""
    attn_hc = getattr(layer, "attn_hyper_connection", None)
    mlp_hc = getattr(layer, "mlp_hyper_connection", None)
    if attn_hc is None or mlp_hc is None:
        return None, "hc_missing_attr"
    if not hasattr(attn_hc, "block_inject_weight") or not hasattr(mlp_hc, "block_inject_weight"):
        return None, "hc_no_inject_weight"
    cfg = getattr(mlp_hc, "config", None)
    if cfg is None or not getattr(cfg, "hc_per_branch_norm", False):
        return None, "hc_no_per_branch_norm"
    branches = int(getattr(mlp_hc, "hc_count", 0))
    hc_hidden = int(getattr(mlp_hc, "hidden_size", 0))
    if branches <= 0 or hc_hidden != hidden:
        return None, f"hc_shape_mismatch_b{branches}_h{hc_hidden}_vs_{hidden}"
    weights = mlp_hc._decode_weights()
    if len(weights) != 4 or any(w.dtype != torch.bfloat16 for w in weights):
        return None, f"hc_weights_len{len(weights)}_dtypes_{[str(w.dtype) for w in weights]}"
    lowrank = int(weights[1].shape[0])
    # Real Qwen3.8 uses hc_lowrank=192 (multiple of 16, not 128); hc_decode &
    # fused_oproj_ar_hc keep gate in VREGs so any multiple of 16 works cleanly.
    if lowrank <= 0 or lowrank % 16 != 0:
        return None, f"hc_lowrank_{lowrank}_unaligned"
    eps = float(mlp_hc.hc_norm.variance_epsilon)
    return (branches, lowrank, eps), None


def _hc_eligible(layer, hidden: int) -> tuple[int, int, float] | None:
    """Return ``(branches, lowrank, eps)`` if the layer's attn/mlp hyper-connections
    support the fused combine-mix prologue, else None."""
    res, _ = _hc_eligible_with_reason(layer, hidden)
    return res


def _build_op(
    mesh,
    axis: str,
    pairs: tuple[tuple[int, int], ...],
    *,
    branches: int,
    hidden: int,
    eps: float,
    is_fp8: bool,
    w_transposed: bool,
    wire: str = "bf16",
):
    from torch_tpu._internal.pallas import jax_op

    from vllm_torchtpu.kernels.closure_op_name import closure_op_name
    from vllm_torchtpu.kernels.qwen4_exp.fused_oproj_ar_hc import global_fn

    key = (id(mesh), axis, pairs, branches, hidden, eps, is_fp8, w_transposed, wire)
    op = _OPS.get(key)
    if op is not None:
        return op

    fn, in_specs, out_specs = global_fn(
        mesh,
        axis=axis,
        branches=branches,
        hidden=hidden,
        eps=eps,
        is_fp8=is_fp8,
        w_transposed=w_transposed,
        pairs=pairs,
        wire=wire,
    )
    name = closure_op_name(
        "pallas::q38_fused_oproj_ar_hc",
        (mesh, pairs, branches, hidden, eps, is_fp8, w_transposed, wire),
    )
    # pyrefly: ignore[no-matching-overload]
    op = jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_specs,
    )

    if is_fp8:
        def _fake_fp8(x_attn, w_o, w_o_scale, hyper_input, prev_inj, nw, dw, uw, iw):
            del w_o, w_o_scale, nw, dw, uw, iw
            m = x_attn.shape[0]
            return (
                x_attn.new_empty((m, hidden), dtype=torch.bfloat16),
                prev_inj.new_empty((m, branches), dtype=torch.float32),
                hyper_input.new_empty((m, branches * hidden), dtype=torch.bfloat16),
            )

        op.register_fake(_fake_fp8)
    else:
        def _fake_bf16(x_attn, w_o, hyper_input, prev_inj, nw, dw, uw, iw):
            del w_o, nw, dw, uw, iw
            m = x_attn.shape[0]
            return (
                x_attn.new_empty((m, hidden), dtype=torch.bfloat16),
                prev_inj.new_empty((m, branches), dtype=torch.float32),
                hyper_input.new_empty((m, branches * hidden), dtype=torch.bfloat16),
            )

        op.register_fake(_fake_bf16)

    _OPS[key] = op
    return op


def arm_fused_oproj_ar_hc(model_runner: Any) -> int:
    """Arm eligible Qwen4ExpDecoderLayer modules on the target model.

    No-op returning 0 when VLLM_TPU_FUSED_OPROJ_AR_HC is OFF. Fail-closed on
    mesh/rank mismatch when ON.
    """
    if not envs.VLLM_TPU_FUSED_OPROJ_AR_HC:
        return 0

    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        _ep_mesh_order,
        build_ep_mesh,
        ep_device_ids,
        get_ep_group,
    )
    from vllm_torchtpu.kernels.collectives.tp8_ar_decode_fn import (
        N_MEMBERS,
        pairs_from_device_ids,
    )
    from vllm_torchtpu.kernels.collectives.tp8_hier_all_reduce import shard_table
    from vllm_torchtpu.kernels.qwen4_exp.fused_oproj_ar_hc import (
        MAX_ROWS,
        _oproj_n_tile,
        vmem_bytes,
    )

    tp = get_tp_group()
    ep = get_ep_group()
    if int(tp.world_size) != N_MEMBERS or ep is None:
        logger.warning(
            "VLLM_TPU_FUSED_OPROJ_AR_HC=1 skipped: requires TP8 with EP mesh (tp=%d, ep=%s)",
            int(tp.world_size),
            ep is not None,
        )
        return 0
    if sorted(int(r) for r in ep.ranks) != sorted(int(r) for r in tp.ranks):
        logger.warning("VLLM_TPU_FUSED_OPROJ_AR_HC=1 skipped: EP ranks != TP ranks")
        return 0

    mesh = build_ep_mesh()
    if mesh is None or mesh.shape[EP_AXIS_NAME] != N_MEMBERS:
        logger.warning("VLLM_TPU_FUSED_OPROJ_AR_HC=1 skipped: EP mesh unavailable")
        return 0

    unordered = ep_device_ids()
    device_ids = tuple(int(unordered[e]) for e in _ep_mesh_order(unordered))
    pairs = pairs_from_device_ids(device_ids)

    model = getattr(model_runner, "model", None)
    if model is None:
        return 0

    plan = []
    declined: dict[str, int] = {}
    for name, mod in model.named_modules():
        if type(mod).__name__ != "Qwen4ExpDecoderLayer":
            continue
        spec = _extract_oproj_spec(mod)
        if spec is None:
            declined["unsupported_oproj"] = declined.get("unsupported_oproj", 0) + 1
            continue
        kind, w_o, w_o_scale, w_transposed, is_fp8 = spec
        hidden = int(w_o.shape[0] if w_transposed else w_o.shape[1])
        k_in = int(w_o.shape[1] if w_transposed else w_o.shape[0])
        if k_in % 128 != 0:
            declined[f"k_in_{k_in}_unaligned"] = declined.get(f"k_in_{k_in}_unaligned", 0) + 1
            continue
        try:
            shard_table(hidden)
            _oproj_n_tile(hidden)
        except ValueError:
            declined[f"hidden_{hidden}_unsupported"] = (
                declined.get(f"hidden_{hidden}_unsupported", 0) + 1
            )
            continue
        hc, hc_reason = _hc_eligible_with_reason(mod, hidden)
        if hc is None:
            key = hc_reason or "hc_ineligible"
            declined[key] = declined.get(key, 0) + 1
            continue
        branches, lowrank, eps = hc
        plan.append((name, mod, kind, w_o, w_o_scale, w_transposed, is_fp8, k_in, hidden, branches, lowrank, eps))

    signature = (
        pairs,
        device_ids,
        tuple((n, k, wt, fp8, ki, h, br, lr) for n, _, k, _, _, wt, fp8, ki, h, br, lr, _ in plan),
    )
    _check_same_on_every_rank(signature, tp)

    n_gdn = 0
    n_qsa = 0
    for name, mod, kind, w_o, w_o_scale, w_transposed, is_fp8, k_in, hidden, branches, lowrank, eps in plan:
        op = _build_op(
            mesh,
            EP_AXIS_NAME,
            pairs,
            branches=branches,
            hidden=hidden,
            eps=eps,
            is_fp8=is_fp8,
            w_transposed=w_transposed,
        )
        use_group_weight = (
            kind == "qsa" and bool(getattr(getattr(mod, "self_attn", None), "_proj_merge", False))
        )
        setattr(
            mod,
            FUSED_OPROJ_AR_HC_ATTR,
            (op, kind, is_fp8, use_group_weight, branches),
        )
        if kind == "gdn":
            n_gdn += 1
        else:
            n_qsa += 1

    if plan:
        import jax.numpy as jnp

        max_vmem = max(
            vmem_bytes(
                MAX_ROWS,
                ki,
                h,
                br,
                lr,
                jnp.float8_e4m3fn if fp8 else jnp.bfloat16,
            )
            for _, _, _, _, _, _, fp8, ki, h, br, lr, _ in plan
        )
        logger.info(
            "VLLM_TPU_FUSED_OPROJ_AR_HC ARMED: %d layers (%d GDN, %d QSA), "
            "max VMEM at M=%d: %.2f MiB / 64.0 MiB, pairs=%s, declined=%s",
            len(plan),
            n_gdn,
            n_qsa,
            MAX_ROWS,
            max_vmem / (1 << 20),
            pairs,
            declined or "none",
        )
    elif declined:
        logger.info("VLLM_TPU_FUSED_OPROJ_AR_HC armed 0 layers; declined=%s", declined)
    return len(plan)


def can_run_fused(layer, residual, *, sequence_parallel: bool, sp_pad: int, digests) -> bool:
    """True when this decoder layer forward call should run the armed fused
    OProj + AR + HC Combine-Mix op."""
    if not envs.VLLM_TPU_FUSED_OPROJ_AR_HC:
        return False
    armed = getattr(layer, FUSED_OPROJ_AR_HC_ATTR, None)
    if armed is None or sequence_parallel or sp_pad or digests is not None:
        return False
    hyper_input, gate = residual
    branches = armed[4]
    return (
        gate is not None
        and gate.shape[-1] == branches
        and gate.dtype == torch.float32
        and hyper_input.dtype == torch.bfloat16
    )


def run_fused(layer, attn_out: torch.Tensor, residual):
    """Execute the armed fused OProj + AR + HC Combine-Mix op.

    Parameters are read directly from the module attribute chain so Dynamo
    traces them as registered nn.Module parameters/buffers."""
    op, kind, is_fp8, use_group_weight, _branches = getattr(layer, FUSED_OPROJ_AR_HC_ATTR)
    hyper_input, prev_injection = residual
    hc_weights = layer.mlp_hyper_connection._decode_weights()
    if kind == "gdn":
        proj = layer.linear_attn.out_proj
        w_o = proj.weight
        if is_fp8:
            mixed, next_inj, combined = op(
                attn_out, w_o, proj.weight_scale, hyper_input, prev_injection, *hc_weights
            )
            return mixed, (combined, next_inj)
        mixed, next_inj, combined = op(
            attn_out, w_o, hyper_input, prev_injection, *hc_weights
        )
        return mixed, (combined, next_inj)
    w_o = (
        layer.self_attn.o_proj_group_weight
        if use_group_weight
        else layer.self_attn.o_proj.weight
    )
    mixed, next_inj, combined = op(
        attn_out, w_o, hyper_input, prev_injection, *hc_weights
    )
    return mixed, (combined, next_inj)
