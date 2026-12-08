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
"""PyTorch-to-JAX bridge of the Qwen4Exp MoE block to tokamax's routing MoE."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import torch
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import config, modular, plan
from torch.tpu import pallas

from vllm_torchtpu.models.qwen4_exp.adapter.cache_key import hashed_op_name

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.sharding import Mesh


_W4_ITEMSIZE_BITS = 4
_WARNED_LEGACY_W_DTYPES: set[jnp.dtype] = set()


def _parse_jax_dtype(
    value: str | jnp.dtype | type | None, *, arg_name: str
) -> jnp.dtype | None:
    """Resolves an optional numeric dtype or dtype name to a JAX dtype."""
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"Unsupported {arg_name} {value!r}.")
        scalar_type = getattr(jnp, value, None)
        raw: object = scalar_type if scalar_type is not None else value
    else:
        raw = value
    try:
        dtype = jnp.dtype(raw)
        jax.dtypes.itemsize_bits(dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported {arg_name} {value!r}.") from exc
    if not (
        jnp.issubdtype(dtype, jnp.floating) or jnp.issubdtype(dtype, jnp.integer)
    ):
        raise ValueError(
            f"Unsupported {arg_name} {value!r}; expected a numeric dtype."
        )
    return dtype


def _parse_acc_dtype(value: str | jnp.dtype | type | None) -> jnp.dtype | None:
    """Resolves an optional floating-point accumulator dtype."""
    dtype = _parse_jax_dtype(value, arg_name="acc_dtype")
    if dtype is not None and not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError(
            f"Unsupported acc_dtype {value!r}; expected a floating dtype."
        )
    return dtype


def _validate_same_bitwidth(
    storage_w_dtype: jnp.dtype, w_dtype: jnp.dtype
) -> None:
    """Raises ValueError if logical `w_dtype` bitwidth differs from storage."""
    if jax.dtypes.itemsize_bits(storage_w_dtype) != jax.dtypes.itemsize_bits(w_dtype):
        raise ValueError(
            f"Weight dtype {storage_w_dtype} must have the same bitwidth as"
            f" w_dtype {w_dtype}."
        )


def _maybe_bitcast_weight(
    weight: jnp.ndarray, target_dtype: jnp.dtype | None
) -> jnp.ndarray:
    """Bitcasts weight tensor when in-kernel VREG bitcast is unavailable."""
    if target_dtype is None or weight.dtype == target_dtype:
        return weight
    _validate_same_bitwidth(weight.dtype, target_dtype)
    return jax.lax.bitcast_convert_type(weight, target_dtype)


def _routing_moe_supports_kwarg(name: str) -> bool:
    """Returns whether installed Tokamax `modular.routing_moe` accepts `name`."""
    try:
        return name in inspect.signature(modular.routing_moe).parameters
    except (TypeError, ValueError):
        return False


def _resolve_gmm_plan(
    *,
    base_gmm_plan: gmm_plan_lib.RoutingGmmPlan | None,
    acc_dtype: jnp.dtype | None,
    is_4bit: bool,
) -> gmm_plan_lib.RoutingGmmPlan | None:
    """Builds a RoutingGmmPlan for performance/accumulation overrides only."""
    resolved_acc = acc_dtype
    if resolved_acc is None and base_gmm_plan is not None:
        resolved_acc = base_gmm_plan.acc_dtype
    if resolved_acc is None and is_4bit:
        resolved_acc = jnp.dtype(jnp.float32)
    if resolved_acc is None:
        return base_gmm_plan
    if base_gmm_plan is None:
        return gmm_plan_lib.RoutingGmmPlan(acc_dtype=resolved_acc)
    return dataclasses.replace(base_gmm_plan, acc_dtype=resolved_acc)


def _warn_legacy_w_dtype_once(w_dtype: jnp.dtype) -> None:
    """Logs once when installed Tokamax lacks `modular.routing_moe(..., w_dtype=)`."""
    if w_dtype in _WARNED_LEGACY_W_DTYPES:
        return
    _WARNED_LEGACY_W_DTYPES.add(w_dtype)
    logging.getLogger(f"vllm.{__name__}").warning(
        "Installed tokamax modular.routing_moe lacks `w_dtype`; "
        "falling back to XLA bitcast_convert_type for %s weights.",
        w_dtype,
    )


def _resolve_routing_moe_kwargs(
    *,
    moe_plan: plan.RoutingMoEPlan | None,
    w_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype | None,
    storage_w_dtype: jnp.dtype,
) -> tuple[dict[str, object], jnp.dtype | None]:
    """Resolves Tokamax `modular.routing_moe` plan/dtype kwargs and fallback."""
    if w_dtype is not None:
        _validate_same_bitwidth(storage_w_dtype, w_dtype)
    effective_w_dtype = storage_w_dtype if w_dtype is None else w_dtype
    is_4bit = jax.dtypes.itemsize_bits(effective_w_dtype) == _W4_ITEMSIZE_BITS
    base_gmm_plan = None if moe_plan is None else moe_plan.gmm_plan
    gmm_plan = _resolve_gmm_plan(
        base_gmm_plan=base_gmm_plan, acc_dtype=acc_dtype, is_4bit=is_4bit
    )

    token_plan = moe_plan
    if gmm_plan is not base_gmm_plan:
        token_plan = (
            plan.RoutingMoEPlan(gmm_plan=gmm_plan)
            if token_plan is None
            else dataclasses.replace(token_plan, gmm_plan=gmm_plan)
        )

    plan_kwarg = "plan" if _routing_moe_supports_kwarg("plan") else "moe_plan"
    call_kwargs: dict[str, object] = {plan_kwarg: token_plan}

    if w_dtype is None or w_dtype == storage_w_dtype:
        return call_kwargs, None
    if _routing_moe_supports_kwarg("w_dtype"):
        call_kwargs["w_dtype"] = w_dtype
        return call_kwargs, None
    _warn_legacy_w_dtype_once(w_dtype)
    return call_kwargs, w_dtype


def _scale_shapes(
    scale_ndim: int | None, *, has_tp: bool
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """Returns representative scale shapes for PartitionSpec resolution."""
    match scale_ndim:
        case None:
            return None, None
        case 3:
            return (1, 1, 1), (1, 1, 1)
        case 4:
            # Under TP, each rank quantizes its local w2 slice independently, so
            # w2_scale is sharded along tp_axis on dim 1 even when local blocks == 1.
            return (1, 1, 1, 1), (1, 2 if has_tp else 1, 1, 1)
        case _:
            raise ValueError(
                f"Unsupported scale_ndim={scale_ndim}; expected None, 3, or 4."
            )


def build_moe(
    *,
    mesh: Mesh,
    ep_axis: str | None,
    tp_axis: str | None,
    activation: str,
    sequence_parallel: bool,
    scale_ndim: int | None,
    moe_plan: plan.RoutingMoEPlan | None = None,
    remote_scatter: bool = False,
    w_dtype: str | None = None,
    acc_dtype: str | None = None,
) -> tuple[Callable[..., torch.Tensor], bool]:
    """Builds the routed experts of a model as a function of torch tensors.

    Args:
      mesh: One-axis mesh over the serving ranks.
      ep_axis: Mesh axis for expert parallelism, or None when not EP-sharded.
      tp_axis: Mesh axis for tensor parallelism, or None when not TP-sharded.
      activation: Activation of the experts.
      sequence_parallel: Whether the inputs and outputs are token sharded.
      scale_ndim: Scale tensor rank (3 for block-scaled, 4 for subchannel), or
        None for unquantized weights.
      moe_plan: Routing MoE's plan. None fields, or None, use its defaults.
      remote_scatter: Opt-in token-owner scatter
        (`RoutingMoEPlan(remote_scatter=True)`). Mutually exclusive with
        passing a non-None moe_plan.
      w_dtype: Optional logical weight dtype name (e.g. ``"int4"``) for
        zero-copy in-kernel VREG bitcast from a same-bitwidth carrier tensor.
      acc_dtype: Optional floating GMM accumulator dtype name (e.g.
        ``"float32"`` or ``"bfloat16"``); defaults to ``"float32"`` for 4-bit
        weights.

    Returns:
      A ``(moe, reduce_output)`` pair where ``reduce_output`` reports whether
      the MoE op already reduces partial sums across ranks and ``moe`` accepts
      keyword-only arguments:
        hidden_states: [tokens, hidden].
        topk_weights: [tokens, topk].
        topk_ids: [tokens, topk], global expert ids.
        w1: [local_experts, hidden, 2 * local_intermediate].
        w2: [local_experts, local_intermediate, hidden].
        w1_scale: Optional scale, [local_experts, num_blocks, 1, 2 * inter] or
          [local_experts, scale_rows, 2 * inter].
        w2_scale: Optional scale, [local_experts, num_blocks, 1, hidden] or
          [local_experts, scale_rows, hidden].
        ep_shard_idx: Optional 1-element int32 EP shard index when ep_axis is
          set.
      Returns [tokens, hidden].
    """
    resolved_w_dtype = _parse_jax_dtype(w_dtype, arg_name="w_dtype")
    resolved_acc_dtype = _parse_acc_dtype(acc_dtype)
    if remote_scatter:
        if moe_plan is not None:
            raise ValueError("Pass moe_plan or remote_scatter, not both.")
        moe_plan = plan.RoutingMoEPlan(remote_scatter=True)
    return _build_moe_cached(
        mesh=mesh,
        ep_axis=ep_axis,
        tp_axis=tp_axis,
        activation=activation,
        sequence_parallel=sequence_parallel,
        scale_ndim=scale_ndim,
        moe_plan=moe_plan,
        w_dtype=resolved_w_dtype,
        acc_dtype=resolved_acc_dtype,
    )


@functools.cache
def _build_moe_cached(
    *,
    mesh: Mesh,
    ep_axis: str | None,
    tp_axis: str | None,
    activation: str,
    sequence_parallel: bool,
    scale_ndim: int | None,
    moe_plan: plan.RoutingMoEPlan | None,
    w_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype | None,
) -> tuple[Callable[..., torch.Tensor], bool]:
    """Caches op registration per resolved routing-MoE plan."""
    # A bit of workaround to fetch sharding information.
    resolved_plan = plan.ResolvedMoEPlan.create(moe_plan, x_dtype=jnp.bfloat16)
    has_reduction = ep_axis is not None or tp_axis is not None
    reduce_output = (
        not has_reduction or sequence_parallel or resolved_plan.remote_scatter
    )
    w1_scale_shape, w2_scale_shape = _scale_shapes(
        scale_ndim, has_tp=tp_axis is not None
    )
    cfg = config.RoutingMoEConfig.create(
        tp_axis=tp_axis,
        ep_axis=ep_axis,
        use_sp=sequence_parallel,
        reduce_output=reduce_output,
        activation=activation,
        plan=resolved_plan,
        mesh=mesh,
        w1_scale_shape=w1_scale_shape,
        w2_scale_shape=w2_scale_shape,
    )

    # pallas.jax_op passes all tensor inputs positionally.
    def routing_moe(  # noqa: PLR0917
        hidden_states: jnp.ndarray,
        topk_weights: jnp.ndarray,
        topk_indices: jnp.ndarray,
        w1: jnp.ndarray,
        w2: jnp.ndarray,
        w1_scale: jnp.ndarray | None,
        w2_scale: jnp.ndarray | None,
        ep_shard_idx: jnp.ndarray | None,
    ) -> jnp.ndarray:
        call_kwargs, fallback_bitcast = _resolve_routing_moe_kwargs(
            moe_plan=moe_plan,
            w_dtype=w_dtype,
            acc_dtype=acc_dtype,
            storage_w_dtype=w1.dtype,
        )
        logging.getLogger(f"vllm.{__name__}").info(
            "routing_moe traced for %s: mesh=%s, kwargs=%s",
            hidden_states.shape,
            mesh,
            call_kwargs,
        )
        return modular.routing_moe(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_indices=topk_indices,
            w1=_maybe_bitcast_weight(w1, fallback_bitcast),
            w2=_maybe_bitcast_weight(w2, fallback_bitcast),
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=None,
            w2_bias=None,
            mesh=mesh,
            activation=cfg.activation,
            tp_axis=cfg.tp_axis,
            ep_axis=cfg.ep_axis,
            use_sp=cfg.use_sp,
            reduce_output=cfg.reduce_output,
            ep_shard_idx=ep_shard_idx,
            **call_kwargs,
        )

    # Include the plan hash and sharding/scale tags so distinct ops get unique
    # registrations and compile-cache entries.
    plan_key = (moe_plan, w_dtype, acc_dtype)
    plan_hash = hashlib.sha256(repr(plan_key).encode()).hexdigest()[:8]
    tokens = "sp" if sequence_parallel else "replicated"
    sharding = f"ep_{ep_axis or 'none'}_tp_{tp_axis or 'none'}"
    scales = f"scale{scale_ndim}d" if scale_ndim is not None else "unquant"
    name = hashed_op_name("pallas::qwen4_exp_moe", Path(modular.__file__).parents[1])
    name = f"{name}_{activation}_{tokens}_{sharding}_{scales}_{plan_hash}"
    op = pallas.jax_op(
        name,
        routing_moe,
        mesh=mesh,
        input_partition_specs=(
            cfg.act_pspec,  # hidden_states
            cfg.act_pspec,  # topk_weights
            cfg.act_pspec,  # topk_indices
            cfg.w1_pspec,
            cfg.w2_pspec,
            cfg.w1_scale_pspec,
            cfg.w2_scale_pspec,
            cfg.ep_shard_idx_pspec,
        ),
        output_partition_specs=(cfg.out_pspec,),
    )

    def fake(
        hidden_states: torch.Tensor, *_inputs: torch.Tensor | None
    ) -> torch.Tensor:
        return torch.empty_like(hidden_states)

    op.register_fake(fake)

    def moe(
        *,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor | None = None,
        w2_scale: torch.Tensor | None = None,
        ep_shard_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return op(
            hidden_states,
            topk_weights,
            topk_ids.to(torch.int32),
            w1,
            w2,
            w1_scale,
            w2_scale,
            None if ep_shard_idx is None else ep_shard_idx.reshape(1),
        )

    return moe, reduce_output
