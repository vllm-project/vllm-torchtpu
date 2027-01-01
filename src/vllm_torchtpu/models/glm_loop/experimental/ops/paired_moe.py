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
    has_shared = sw13 is not None
    packed = x.shape == (1024, packed_lhs.HIDDEN) and x.dtype == jnp.bfloat16
    use_fused_rs = packed and use_paired_rs
    gathered = lax.all_gather(
        packed_lhs.pack(x) if packed else x, axis_name, axis=0, tiled=True
    )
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
