# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Self-contained Qwen4Exp bridge for ``VLLM_TPU_ROUTER_TOPK_FAST``.

When ``VLLM_TPU_ROUTER_TOPK_FAST=1`` and standard ungrouped softmax+renormalize
rowmax routing applies, selects top-k directly on BF16/FP32 logits via
``kernels.router_topk.router_softmax_topk`` and computes softmax only over the
``k`` winners instead of all experts. Falls back transparently to
``moe_routing.route`` whenever default-off or any non-standard routing hook
(simulation, custom routing fn, hash routing, grouped top-k, score correction
bias, or ``TPU_MOE_ROUTER_TOPK != "rowmax"``) is active.
"""

from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import torch

from vllm_torchtpu.kernels.router_topk import MAX_BLOCK_ROWS, router_softmax_topk

from .. import envs as exp_envs

_ROWMAX_NEG = -3.0e38


def _cpu_rowmax_topk(
    scores: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact plain-torch twin of ``layers.core.rowmax_topk`` without importing
    ``vllm_torchtpu.layers`` (which pulls in ``torch_tpu`` on CPU tests)."""
    work = torch.where(scores > _ROWMAX_NEG, scores, _ROWMAX_NEG)
    cols = torch.arange(work.shape[-1], device=work.device, dtype=torch.int32)
    fmin = torch.finfo(work.dtype).min
    col_max = torch.iinfo(torch.int32).max
    chosen_w = []
    chosen_i = []
    for _ in range(k):
        best = work.max(dim=-1, keepdim=True).values
        at_max = work == best
        winner = torch.where(at_max, cols, col_max).min(dim=-1, keepdim=True).values
        chosen_w.append(best)
        chosen_i.append(winner)
        work = torch.where(cols == winner, fmin, work)
    weights = torch.cat(chosen_w, dim=-1)
    ids = torch.cat(chosen_i, dim=-1)
    weights = torch.where(weights[..., :1] <= _ROWMAX_NEG, torch.nan, weights)
    return weights, ids


def _jax_softmax_rowmax_fallback(
    logits: jax.Array, topk: int
) -> tuple[jax.Array, jax.Array]:
    """Exact JAX twin of ``rowmax_topk.softmax_rowmax_topk`` for buckets above
    ``MAX_BLOCK_ROWS`` inside auxiliary single-trace compiles."""
    n = logits.shape[-1]
    if topk > n:
        raise ValueError(f"topk k={topk} exceeds the expert count {n}")
    scores = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    iota = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 1)
    masked = jnp.finfo(scores.dtype).min
    cur = jnp.where(scores > _ROWMAX_NEG, scores, _ROWMAX_NEG)
    values = []
    indices = []
    for _ in range(topk):
        m = jnp.max(cur, axis=-1, keepdims=True)
        idx = jnp.min(jnp.where(cur == m, iota, n - 1), axis=-1, keepdims=True)
        values.append(m)
        indices.append(idx)
        cur = jnp.where(iota == idx, masked, cur)
    weights = jnp.concatenate(values, axis=-1)
    ids = jnp.concatenate(indices, axis=-1).astype(jnp.int32)
    weights = jnp.where(weights[..., :1] <= _ROWMAX_NEG, jnp.nan, weights)
    return weights / jnp.sum(weights, axis=-1, keepdims=True), ids


def _router_softmax_topk_capped(
    logits: jax.Array, topk: int
) -> tuple[jax.Array, jax.Array]:
    """Pallas ``router_softmax_topk`` up to ``MAX_BLOCK_ROWS``, pure-JAX
    ``rowmax_topk`` above, without a Python token-count ShapeEnv guard."""
    if logits.shape[0] <= MAX_BLOCK_ROWS:
        return router_softmax_topk(logits, topk)
    return _jax_softmax_rowmax_fallback(logits, topk)


def _fake_router_softmax_topk(scores: torch.Tensor, topk: int):
    shape = (*scores.shape[:-1], topk)
    return (
        scores.new_empty(shape, dtype=torch.float32),
        scores.new_empty(shape, dtype=torch.int32),
    )


try:
    from vllm_torchtpu.compilation import shape_variants as _shape_variants
except Exception:  # pragma: no cover - standalone CPU tests without vllm
    _shape_variants = None

try:
    from vllm_torchtpu.layers.adapter import moe_routing as _moe_routing
except ModuleNotFoundError:  # CPU-only test environments without torch_tpu
    _moe_routing = None

try:
    from torch_tpu._internal import pallas as _tpu_pallas
except ModuleNotFoundError:  # CPU-only test environments without torch_tpu
    _softmax_op = None
    _capped_softmax_op = None
else:
    # Registered at import time so TorchDynamo never traces op registration.
    _softmax_op = _tpu_pallas.jax_op(
        "pallas::qwen4_exp_moe_router_softmax_topk", router_softmax_topk
    )
    _softmax_op.register_fake(_fake_router_softmax_topk)
    _capped_softmax_op = _tpu_pallas.jax_op(
        "pallas::qwen4_exp_moe_router_softmax_topk_capped",
        _router_softmax_topk_capped,
    )
    _capped_softmax_op.register_fake(_fake_router_softmax_topk)


def softmax_rowmax_select(
    logits: torch.Tensor, topk: int, *, capped: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """``rowmax_select`` of ``logits.softmax(-1)``, renormalized: f32 weights
    summing to 1 per row and int32 ids, from ``[rows, experts]`` logits."""
    if logits.device.type != "tpu":
        weights, ids = _cpu_rowmax_topk(logits.float().softmax(dim=-1), topk)
        return weights / weights.sum(dim=-1, keepdim=True), ids
    if logits.dim() != 2:
        raise ValueError(
            f"router top-k kernel expects [rows, experts], got {logits.shape}"
        )
    op = _capped_softmax_op if capped else _softmax_op
    if op is None:
        raise RuntimeError("torch_tpu is required for TPU router_softmax_topk")
    return op(logits, topk)


def _invoke_fallback(
    fallback_route,
    layer,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    input_ids: torch.Tensor | None,
    topk_weights_float32: bool | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if input_ids is None and topk_weights_float32 is None:
        return fallback_route(layer, hidden_states, router_logits)
    if input_ids is None:
        return fallback_route(
            layer,
            hidden_states,
            router_logits,
            topk_weights_float32=bool(topk_weights_float32),
        )
    return fallback_route(
        layer,
        hidden_states,
        router_logits,
        input_ids,
        topk_weights_float32=bool(topk_weights_float32),
    )


def _in_shape_variants_session() -> bool:
    sv = _shape_variants
    if sv is None:
        sv = sys.modules.get("vllm_torchtpu.compilation.shape_variants")
    return sv is not None and sv._session is not None


def route_with_fast_topk(
    layer,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    input_ids: torch.Tensor | None = None,
    *,
    topk_weights_float32: bool | None = None,
    fallback_route_fn=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in replacement for ``moe_routing.route`` supporting
    ``VLLM_TPU_ROUTER_TOPK_FAST=1`` within Qwen4Exp."""
    if fallback_route_fn is None:
        if _moe_routing is None:
            raise RuntimeError(
                "moe_routing requires torch_tpu when fallback_route_fn is None"
            )
        fallback_route = _moe_routing.route
    else:
        fallback_route = fallback_route_fn

    if not exp_envs.VLLM_TPU_ROUTER_TOPK_FAST:
        return _invoke_fallback(
            fallback_route,
            layer,
            hidden_states,
            router_logits,
            input_ids,
            topk_weights_float32,
        )

    sim_strategy = (
        getattr(_moe_routing, "_SIMULATION_STRATEGY", None)
        if _moe_routing is not None
        else None
    )
    router_topk_mode = (
        getattr(_moe_routing, "_ROUTER_TOPK", exp_envs.TPU_MOE_ROUTER_TOPK)
        if _moe_routing is not None
        else exp_envs.TPU_MOE_ROUTER_TOPK
    )

    use_grouped = (
        layer is not None
        and getattr(layer, "use_grouped_topk", False)
        and getattr(layer, "num_expert_group", 1) > 1
        and getattr(layer, "topk_group", 1) < getattr(layer, "num_expert_group", 1)
    )
    # Outside backbone shape_variants.warmup() (_session is None), auxiliary
    # compiles (e.g. mtp_step0_decode_rows_k3 / mtp_fused_loop_k3 across buckets
    # up to 8192) trace once and forbid token-count ShapeEnv guards; inside
    # TorchDynamo bytecode tracing SymNodeVariable.python_type() is int
    # (isinstance(..., SymInt) folds to False), so require _session is not None
    # or eager non-SymInt before comparing shape[0] in Python. When
    # VLLM_TPU_MTP_FAST_STEP=1, single-trace compiles defer the MAX_BLOCK_ROWS
    # cap into JAX (_capped_softmax_op) without reading shape[0] in Python.
    # Half-open < MAX_BLOCK_ROWS + 16 (< 528) under Dynamo avoids pinching
    # T=512 (mnbt=512) into Eq(s0, 512) with hyperconnection._full_tile.
    is_2d = router_logits.dim() == 2
    in_sv = _in_shape_variants_session()
    is_compiling = torch.compiler.is_compiling()
    can_branch_rows = in_sv or (
        is_2d
        and not is_compiling
        and not isinstance(router_logits.shape[0], torch.SymInt)
    )
    cap_in_jax = bool(exp_envs.VLLM_TPU_MTP_FAST_STEP) and not can_branch_rows
    if cap_in_jax:
        rows_within_cap = is_2d
    elif is_2d and can_branch_rows:
        n_rows = router_logits.shape[0]
        rows_within_cap = (
            n_rows < MAX_BLOCK_ROWS + 16
            if is_compiling
            else n_rows <= MAX_BLOCK_ROWS
        )
    else:
        rows_within_cap = False
    can_fast = (
        layer is not None
        and rows_within_cap
        and sim_strategy is None
        and router_topk_mode == "rowmax"
        and getattr(layer, "custom_routing_function", None) is None
        and getattr(layer, "hash_indices_table", None) is None
        and not use_grouped
        and getattr(layer, "scoring_func", "") == "softmax"
        and bool(getattr(layer, "renormalize", False))
        and getattr(layer, "e_score_correction_bias", None) is None
    )
    if not can_fast:
        return _invoke_fallback(
            fallback_route,
            layer,
            hidden_states,
            router_logits,
            input_ids,
            topk_weights_float32,
        )

    topk = int(layer.moe_config.experts_per_token)
    topk_weights, topk_ids = softmax_rowmax_select(
        router_logits, topk, capped=cap_in_jax
    )
    routed_scaling_factor = getattr(layer, "routed_scaling_factor", 1.0)
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * routed_scaling_factor
    weights_dtype = (
        torch.float32 if bool(topk_weights_float32) else hidden_states.dtype
    )
    topk_weights = topk_weights.to(weights_dtype)
    topk_ids = topk_ids.to(torch.int32)
    if getattr(layer, "capture_fn", None) is not None:
        layer.capture_fn(topk_ids)
    return topk_weights, topk_ids
