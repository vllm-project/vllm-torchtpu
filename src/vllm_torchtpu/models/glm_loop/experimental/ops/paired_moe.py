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
"""Pure stateless JAX op for EP4 prefill with packed FP8 dispatch and paired RS.

Provenance: moved from ``src/vllm_torchtpu/layers/core/paired_moe.py``
(commit ``b9816568b5``). Preserves packed LHS, SparseCore raw f32 combine,
shared-expert ``optimization_barrier`` overlap, and
``paired_reduce_scatter_f32_masked`` bit-for-bit.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.collectives.paired_reduce_scatter import (
    paired_reduce_scatter_f32_masked,
)
from vllm_torchtpu.kernels.megablox import packed_lhs
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.kernels.router_topk import select as router_topk_select
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    fused_moe_func_raw_sc_f32,
)


def _shared_mlp(
    x: jax.Array,
    sw13: jax.Array,
    ss13: jax.Array,
    sw2: jax.Array,
    ss2: jax.Array,
) -> jax.Array:
    """Compute ungated SiLU FP8 shared expert matching DeepseekV2MLP."""
    gate_up = xla_quantized_matmul(x, sw13, ss13)
    fs = sw2.shape[0]
    act = jax.nn.silu(gate_up[:, :fs].astype(jnp.float32)).astype(x.dtype)
    return xla_quantized_matmul(act * gate_up[:, fs:], sw2, ss2)


def _route_local(
    x: jax.Array,
    gate_weight: jax.Array,
    score_bias: jax.Array | None,
    *,
    scoring_fn: str,
    renormalize: bool,
    weight_scale: float,
    truncate_logits_bf16: bool,
    gate_weight_transposed: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Compute rank-local top-8 expert weights and ids matching GateLinear+route.

    Supports three ``gate_weight`` layouts:
    - ``[3, E, H]`` bf16 split from ``TpuGateLinear`` (bf16x3 fp32-accurate GEMM)
    - ``[H, E]`` when ``gate_weight_transposed=True`` (TPU-flipped unquantized)
    - ``[E, H]`` when ``gate_weight_transposed=False`` (stock vLLM layout)
    """
    if gate_weight.ndim == 3:
        num_experts = gate_weight.shape[1]
        stacked = lax.dot_general(
            x.astype(jnp.float32),
            gate_weight.reshape(3 * num_experts, gate_weight.shape[2]).astype(
                jnp.float32
            ),
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        logits = (
            stacked[:, :num_experts]
            + stacked[:, num_experts : 2 * num_experts]
            + stacked[:, 2 * num_experts :]
        )
    else:
        x_in = x.astype(gate_weight.dtype) if x.dtype != gate_weight.dtype else x
        rhs_contract = 0 if gate_weight_transposed else 1
        logits = lax.dot_general(
            x_in,
            gate_weight,
            dimension_numbers=(((1,), (rhs_contract,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    # Preserve the exact standalone GateLinear -> all_gather boundary so XLA
    # cannot cancel `.astype(bf16).astype(f32)` or fuse dot_general into
    # sigmoid/softmax differently and perturb near-tied top-k scores.
    logits = lax.optimization_barrier(
        logits.astype(jnp.bfloat16) if truncate_logits_bf16 else logits
    )
    logits_f32 = logits.astype(jnp.float32)
    if scoring_fn == "sigmoid":
        scores = jax.nn.sigmoid(logits_f32)
    elif scoring_fn == "softmax":
        scores = jax.nn.softmax(logits_f32, axis=-1)
    else:
        raise ValueError(f"Unsupported _route_local scoring_fn: {scoring_fn!r}")

    if score_bias is not None:
        scores_for_choice = scores + score_bias.astype(jnp.float32)[None, :]
        _, topk_ids = router_topk_select(scores_for_choice, 8)
        topk_weights = jnp.take_along_axis(scores, topk_ids, axis=-1)
    else:
        topk_weights, topk_ids = router_topk_select(scores, 8)

    if renormalize:
        denom = jnp.maximum(
            jnp.sum(topk_weights, axis=-1, keepdims=True), jnp.float32(1e-20)
        )
        topk_weights = topk_weights / denom
    if weight_scale != 1.0:
        topk_weights = topk_weights * jnp.float32(weight_scale)
    return topk_weights.astype(x.dtype), topk_ids.astype(jnp.int32)


def _gather_routing(
    local_weights: jax.Array,
    local_ids: jax.Array,
    *,
    axis_name: str,
) -> tuple[jax.Array, jax.Array]:
    """All-gather local top-8 routing decisions across EP4 in one small collective."""
    if local_weights.dtype == jnp.bfloat16 and local_weights.shape[-1] == 8:
        w_u32 = lax.bitcast_convert_type(
            local_weights.reshape(local_weights.shape[0], 4, 2), jnp.uint32
        )
        packed_route = jnp.concatenate([local_ids.astype(jnp.uint32), w_u32], axis=-1)
        all_route = lax.all_gather(packed_route, axis_name, axis=0, tiled=True)
        ids = all_route[:, :8].astype(jnp.int32)
        weights = lax.bitcast_convert_type(all_route[:, 8:], jnp.bfloat16).reshape(
            all_route.shape[0], 8
        )
        return weights, ids
    weights = lax.all_gather(local_weights, axis_name, axis=0, tiled=True)
    ids = lax.all_gather(local_ids, axis_name, axis=0, tiled=True)
    return weights, ids


def _run_paired_moe_core(
    x: jax.Array,
    gathered: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    s1: jax.Array,
    s2: jax.Array,
    weights: jax.Array,
    ids: jax.Array,
    experts_start: jax.Array,
    sw13: jax.Array | None,
    ss13: jax.Array | None,
    sw2: jax.Array | None,
    ss2: jax.Array | None,
    *,
    axis_name: str,
    onehot_threshold: int,
    use_paired_rs: bool,
    packed: bool,
    routed_scale: float,
) -> jax.Array:
    """Shared GMM + shared-expert overlap + paired/standard RS body."""
    has_shared = sw13 is not None
    use_fused_rs = packed and use_paired_rs
    if use_fused_rs:
        raw_f32, mask = fused_moe_func_raw_sc_f32(
            gathered,
            w1,
            w2,
            s1,
            s2,
            None,
            None,
            weights,
            ids,
            # An axis_index outside Pallas becomes a partition-id that the
            # TorchTPU bridge cannot recompile. Consume the same rank-local
            # expert offset as the stock op.
            experts_start=experts_start.reshape(()),
            topk=8,
            activation="silu",
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=onehot_threshold,
            lhs_prepacked=True,
        )
        shared = (
            _shared_mlp(x, sw13, ss13, sw2, ss2)
            if has_shared and ss13 is not None and sw2 is not None and ss2 is not None
            else None
        )
        if shared is not None:
            # Anchor shared expert completion before paired_reduce_scatter so
            # XLA schedules gate_up + silu + down_proj inside the SparseCore
            # combine wait instead of sinking down_proj after the RS barrier.
            raw_f32, mask, shared = lax.optimization_barrier((raw_f32, mask, shared))
        routed = paired_reduce_scatter_f32_masked(raw_f32, mask, axis_name=axis_name)
    else:
        result = fused_moe_func(
            gathered,
            w1,
            w2,
            s1,
            s2,
            None,
            None,
            weights,
            ids,
            experts_start=experts_start.reshape(()),
            topk=8,
            activation="silu",
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=onehot_threshold,
            lhs_prepacked=packed,
        )
        shared = (
            _shared_mlp(x, sw13, ss13, sw2, ss2)
            if has_shared and ss13 is not None and sw2 is not None and ss2 is not None
            else None
        )
        routed = lax.psum_scatter(result, axis_name, scatter_dimension=0, tiled=True)

    if routed_scale != 1.0:
        routed = (routed.astype(jnp.float32) * jnp.float32(routed_scale)).astype(
            x.dtype
        )
    if shared is not None:
        return routed + shared
    return routed


def paired_ep_moe(
    x: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    s1: jax.Array,
    s2: jax.Array,
    weights: jax.Array,
    ids: jax.Array,
    experts_start: jax.Array,
    sw13: jax.Array | None = None,
    ss13: jax.Array | None = None,
    sw2: jax.Array | None = None,
    ss2: jax.Array | None = None,
    *,
    axis_name: str,
    onehot_threshold: int,
    use_paired_rs: bool,
    routed_scale: float = 1.0,
) -> jax.Array:
    """Per-rank shard with local hidden states and globally routed tokens.

    When shared-expert weights are provided, the shared MLP runs inside the
    same lowering scope before ``paired_reduce_scatter_f32_masked`` so XLA
    overlaps all three shared-expert matmuls with the SparseCore combine wait.
    """
    packed = x.shape == (1024, packed_lhs.HIDDEN) and x.dtype == jnp.bfloat16
    gathered = lax.all_gather(
        packed_lhs.pack(x) if packed else x, axis_name, axis=0, tiled=True
    )
    return _run_paired_moe_core(
        x,
        gathered,
        w1,
        w2,
        s1,
        s2,
        weights,
        ids,
        experts_start,
        sw13,
        ss13,
        sw2,
        ss2,
        axis_name=axis_name,
        onehot_threshold=onehot_threshold,
        use_paired_rs=use_paired_rs,
        packed=packed,
        routed_scale=routed_scale,
    )


def paired_ep_moe_routed(
    x: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    s1: jax.Array,
    s2: jax.Array,
    experts_start: jax.Array,
    sw13: jax.Array,
    ss13: jax.Array,
    sw2: jax.Array,
    ss2: jax.Array,
    gate_weight: jax.Array,
    score_bias: jax.Array | None = None,
    *,
    axis_name: str,
    onehot_threshold: int,
    use_paired_rs: bool,
    routed_scale: float = 1.0,
    scoring_fn: str = "sigmoid",
    renormalize: bool = True,
    weight_scale: float = 1.0,
    truncate_logits_bf16: bool = True,
    gate_weight_transposed: bool = True,
) -> jax.Array:
    """Monolithic EP4 MoE overlapping activation ``all_gather`` with routing.

    Issues the packed-hidden ``all_gather`` alongside rank-local ``gate(x)``,
    top-8 selection, and a single packed ``T * 12 * 4``-byte ``(ids, weights)``
    ``all_gather`` on the canonical EP4 stage mesh, avoiding a separate logits
    ``all_gather`` and serial host-graph routing before dispatch.
    """
    packed = x.shape == (1024, packed_lhs.HIDDEN) and x.dtype == jnp.bfloat16
    gathered = lax.all_gather(
        packed_lhs.pack(x) if packed else x, axis_name, axis=0, tiled=True
    )
    local_weights, local_ids = _route_local(
        x,
        gate_weight,
        score_bias,
        scoring_fn=scoring_fn,
        renormalize=renormalize,
        weight_scale=weight_scale,
        truncate_logits_bf16=truncate_logits_bf16,
        gate_weight_transposed=gate_weight_transposed,
    )
    weights, ids = _gather_routing(local_weights, local_ids, axis_name=axis_name)
    return _run_paired_moe_core(
        x,
        gathered,
        w1,
        w2,
        s1,
        s2,
        weights,
        ids,
        experts_start,
        sw13,
        ss13,
        sw2,
        ss2,
        axis_name=axis_name,
        onehot_threshold=onehot_threshold,
        use_paired_rs=use_paired_rs,
        packed=packed,
        routed_scale=routed_scale,
    )
