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
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import torch
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import modular, plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as moe_spec
from torch.tpu import pallas

from vllm_torchtpu.models.qwen4_exp.adapter.cache_key import hashed_op_name

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.sharding import Mesh


_ACC_DTYPES = frozenset({jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})


def _resolve_weight_quant_dtype(name: str | None) -> jnp.dtype | None:
    """Resolves an optional logical weight dtype name to a numeric JAX dtype."""
    if name is None:
        return None
    if not name.strip():
        raise ValueError(f"Unsupported weight_quant_dtype {name!r}.")
    dtype = jnp.dtype(name)
    if not (jnp.issubdtype(dtype, jnp.floating) or jnp.issubdtype(dtype, jnp.integer)):
        raise ValueError(
            f"Unsupported weight_quant_dtype {name!r}; expected a numeric dtype."
        )
    return dtype


def _resolve_acc_dtype(name: str | None) -> jnp.dtype | None:
    """Resolves an optional GMM accumulator dtype name (bfloat16 or float32)."""
    if name is None:
        return None
    if not name.strip():
        raise ValueError(f"Unsupported acc_dtype {name!r}.")
    dtype = jnp.dtype(name)
    if dtype not in _ACC_DTYPES:
        raise ValueError(
            f"Unsupported acc_dtype {name!r}; expected bfloat16 or float32."
        )
    return dtype


def _merge_acc_dtype(
    moe_plan: plan.RoutingMoEPlan | None,
    acc_dtype: jnp.dtype | None,
) -> plan.RoutingMoEPlan | None:
    """Applies ``acc_dtype`` to ``moe_plan.gmm_plan`` when unset."""
    if acc_dtype is None:
        return moe_plan
    base_gmm = None if moe_plan is None else moe_plan.gmm_plan
    if base_gmm is not None and base_gmm.acc_dtype is not None:
        return moe_plan
    gmm_plan = (
        gmm_plan_lib.RoutingGmmPlan(acc_dtype=acc_dtype)
        if base_gmm is None
        else dataclasses.replace(base_gmm, acc_dtype=acc_dtype)
    )
    if moe_plan is None:
        return plan.RoutingMoEPlan(gmm_plan=gmm_plan)
    return dataclasses.replace(moe_plan, gmm_plan=gmm_plan)


def _bitcast_weight(weight: jnp.ndarray, quant_dtype: jnp.dtype | None) -> jnp.ndarray:
    """Bitcasts a same-bitwidth carrier weight to its logical ``quant_dtype``."""
    if quant_dtype is None or weight.dtype == quant_dtype:
        return weight
    if jax.dtypes.itemsize_bits(weight.dtype) != jax.dtypes.itemsize_bits(quant_dtype):
        raise ValueError(
            f"Weight dtype {weight.dtype} and weight_quant_dtype {quant_dtype} "
            "must have the same bitwidth."
        )
    return jax.lax.bitcast_convert_type(weight, quant_dtype)


def _representative_spec(
    *,
    mesh: Mesh,
    ep_axis: str | None,
    tp_axis: str | None,
    activation: str,
    sequence_parallel: bool,
    scale_ndim: int | None,
    reduce_output: bool,
) -> moe_spec.RoutingMoESpec:
    """Returns a representative layer spec for PartitionSpec resolution."""
    # The sizes here exist only to pass tokamax's spec checks. Remove this once
    # tokamax registers routing MoE as a torch_tpu op that builds the pspecs.
    ep_size = 1 if ep_axis is None else mesh.shape[ep_axis]
    tp_size = 1 if tp_axis is None else mesh.shape[tp_axis]
    block = 128
    # Under TP, each rank quantizes its local w2 slice independently, so the
    # subchannel w2_scale is sharded along tp_axis even when local blocks == 1.
    w2_blocks = 2 * tp_size if tp_axis is not None else 1
    match scale_ndim:
        case None:
            dtype = jnp.dtype(jnp.bfloat16)
            w1_quant = w2_quant = None
        case 3:
            dtype = jnp.dtype(jnp.float8_e4m3fn)
            w1_quant = w2_quant = tensor_spec.BlockScaledQuantSpec(scale_rows=tp_size)
        case 4:
            dtype = jnp.dtype(jnp.float8_e4m3fn)
            w1_quant = w2_quant = tensor_spec.SubchannelQuantSpec(
                block_size=block, is_replicated_scale=False
            )
        case _:
            raise ValueError(
                f"Unsupported scale_ndim={scale_ndim}; expected None, 3, or 4."
            )
    intermediate = block * w2_blocks

    def weight(
        in_size: int,
        out_size: int,
        quant: tensor_spec.WeightQuantSpec | None,
        *,
        fused_gate_up: bool,
    ) -> tensor_spec.WeightSpec:
        return tensor_spec.WeightSpec(
            group_size=ep_size,
            in_size=in_size,
            out_size=out_size,
            dtype=dtype,
            quant=quant,
            has_bias=False,
            fused_gate_up=fused_gate_up,
        )

    return moe_spec.RoutingMoESpec.create(
        x=tensor_spec.ActivationSpec(
            row_size=ep_size * tp_size,
            col_size=block,
            dtype=jnp.dtype(jnp.bfloat16),
            quant=None,
        ),
        topk=1,
        w1=weight(block, 2 * intermediate, w1_quant, fused_gate_up=True),
        w2=weight(intermediate, block, w2_quant, fused_gate_up=False),
        activation=activation,
        mesh=mesh,
        ep_axis=ep_axis,
        tp_axis=tp_axis,
        use_sp=sequence_parallel,
        reduce_output=reduce_output,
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
    weight_quant_dtype: str | None = None,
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
      weight_quant_dtype: Optional logical weight dtype name when weights use a
        same-bitwidth carrier dtype.
      acc_dtype: Optional GMM accumulator dtype name (``"bfloat16"`` or
        ``"float32"``).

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
    if remote_scatter:
        if moe_plan is not None:
            raise ValueError("Pass moe_plan or remote_scatter, not both.")
        moe_plan = plan.RoutingMoEPlan(remote_scatter=True)
    resolved_w_dtype = _resolve_weight_quant_dtype(weight_quant_dtype)
    resolved_acc_dtype = _resolve_acc_dtype(acc_dtype)
    effective_plan = _merge_acc_dtype(moe_plan, resolved_acc_dtype)
    return _build_moe_cached(
        mesh=mesh,
        ep_axis=ep_axis,
        tp_axis=tp_axis,
        activation=activation,
        sequence_parallel=sequence_parallel,
        scale_ndim=scale_ndim,
        moe_plan=effective_plan,
        weight_quant_dtype=resolved_w_dtype,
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
    weight_quant_dtype: jnp.dtype | None = None,
) -> tuple[Callable[..., torch.Tensor], bool]:
    """Caches op registration per routing-MoE plan."""
    remote_scatter = moe_plan is not None and bool(moe_plan.remote_scatter)
    has_reduction = ep_axis is not None or tp_axis is not None
    reduce_output = not has_reduction or sequence_parallel or remote_scatter
    spec = _representative_spec(
        mesh=mesh,
        ep_axis=ep_axis,
        tp_axis=tp_axis,
        activation=activation,
        sequence_parallel=sequence_parallel,
        scale_ndim=scale_ndim,
        reduce_output=reduce_output,
    )

    def routing_moe(
        hidden_states: jnp.ndarray,
        topk_weights: jnp.ndarray,
        topk_indices: jnp.ndarray,
        w1: jnp.ndarray,
        w2: jnp.ndarray,
        w1_scale: jnp.ndarray | None,
        w2_scale: jnp.ndarray | None,
        ep_shard_idx: jnp.ndarray | None,
    ) -> jnp.ndarray:
        logging.getLogger(f"vllm.{__name__}").info(
            "routing_moe traced for %s: mesh=%s", hidden_states.shape, mesh
        )
        return modular.routing_moe(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_indices=topk_indices,
            w1=_bitcast_weight(w1, weight_quant_dtype),
            w2=_bitcast_weight(w2, weight_quant_dtype),
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=None,
            w2_bias=None,
            mesh=mesh,
            activation=spec.activation,
            tp_axis=spec.tp_axis,
            ep_axis=spec.ep_axis,
            use_sp=spec.use_sp,
            reduce_output=spec.reduce_output,
            plan=moe_plan,
            ep_shard_idx=ep_shard_idx,
        )

    # Include the plan hash and sharding/scale tags so distinct ops get unique
    # registrations and compile-cache entries.
    plan_key = (moe_plan, weight_quant_dtype)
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
            spec.act_pspec,  # hidden_states
            spec.act_pspec,  # topk_weights
            spec.act_pspec,  # topk_indices
            spec.w1_pspec,
            spec.w2_pspec,
            spec.w1_scale_pspec,
            spec.w2_scale_pspec,
            spec.ep_shard_idx_pspec,
        ),
        output_partition_specs=(spec.out_pspec,),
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
