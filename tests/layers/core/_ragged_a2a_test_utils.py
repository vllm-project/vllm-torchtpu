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
"""Shared sharded fixture builders and reference helpers for Ragged A2A tests."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    quantize_to_native_fp4_kmajor,
)
from vllm_torchtpu.layers.core.ragged_a2a import (
    DP_AXIS,
    TP_AXIS,
    RaggedA2AConfig,
    RaggedA2AInputs,
    RaggedA2AWeights,
)
from vllm_torchtpu.layers.core.ragged_a2a.owner_routes import owner_tp_sum

DEFAULT_HIDDEN = 2048
DEFAULT_INTER = 512


def clear_jax_caches_and_trim() -> None:
    """Release cached XLA executables and return freed heap memory to the OS."""
    jax.clear_caches()
    gc.collect()
    with contextlib.suppress(OSError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@dataclasses.dataclass(frozen=True, slots=True)
class ShardedFixtureSpec:
    """Geometry and PRNG settings for synthetic sharded FP4 test fixtures.

    Attributes:
        dp_size: Data-parallel mesh axis size.
        tp_size: Tensor-parallel mesh axis size.
        num_tokens: Tokens per DP engine.
        num_experts: Total global experts across the mesh.
        topk: Active experts per token.
        skew: Whether to bias routing logits toward DP member 0.
        use_shared: Whether to populate per-rank shared-expert partials.
        seed: PRNG seed offset.
    """

    dp_size: int
    tp_size: int
    num_tokens: int
    num_experts: int
    topk: int
    skew: bool = False
    use_shared: bool = False
    seed: int = 0


def require_tpu_devices(count: int) -> list[jax.Device]:
    """Fail if fewer than ``count`` TPU devices are attached.

    Args:
        count: Required minimum number of TPU devices.

    Returns:
        First ``count`` TPU devices ordered by device ID.
    """
    devices = sorted(jax.devices(), key=lambda dev: dev.id)
    if devices[0].platform != "tpu" or len(devices) < count:
        pytest.fail(
            f"Expected at least {count} TPU devices, got {len(devices)} on "
            f"{devices[0].platform}."
        )
    return devices[:count]


def make_fp4_sharded_inputs(
    spec: ShardedFixtureSpec,
) -> tuple[RaggedA2AInputs, RaggedA2AWeights]:
    """Generate deterministic sharded FP4 inputs and weights for multichip tests.

    Args:
        spec: Mesh, batch, expert count, top-k, skew, shared, and seed settings.

    Returns:
        Tuple ``(RaggedA2AInputs, RaggedA2AWeights)`` stacked on ``[dp, tp, ...]``.
    """
    dp_size, tp_size = spec.dp_size, spec.tp_size
    num_tokens, num_experts = spec.num_tokens, spec.num_experts
    num_ranks = dp_size * tp_size
    local_experts = num_experts // num_ranks
    key = jax.random.key(
        spec.seed * 1000 + num_ranks * 100 + num_tokens + spec.topk + int(spec.skew)
    )
    kx, kl, k1, k2, ks = jax.random.split(key, 5)
    hidden = (
        jax.random.normal(kx, (dp_size, 1, num_tokens, DEFAULT_HIDDEN)) / 4
    ).astype(jnp.bfloat16)
    hidden = jnp.broadcast_to(hidden, (dp_size, tp_size, num_tokens, DEFAULT_HIDDEN))
    logits = jax.random.normal(kl, (dp_size, 1, num_tokens, num_experts))
    if spec.skew:
        owner_dp = (jnp.arange(num_experts) // local_experts) // tp_size
        logits = logits + jnp.where(owner_dp == 0, 4.0, 0.0)
    logits = jnp.broadcast_to(logits, (dp_size, tp_size, num_tokens, num_experts))
    weights, ids = jax.lax.top_k(jax.nn.softmax(logits, axis=-1), spec.topk)
    w1_f = jax.random.normal(k1, (num_experts, DEFAULT_HIDDEN, 2 * DEFAULT_INTER)) / 8
    w2_f = jax.random.normal(k2, (num_experts, DEFAULT_INTER, DEFAULT_HIDDEN)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1_f, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2_f, 256, pack=False)
    experts_start = (jnp.arange(num_ranks, dtype=jnp.int32) * local_experts).reshape(
        dp_size, tp_size, 1
    )
    shared = (
        (
            jax.random.normal(ks, (dp_size, tp_size, num_tokens, DEFAULT_HIDDEN)) / 8
        ).astype(jnp.bfloat16)
        if spec.use_shared
        else None
    )
    sharded_weights = RaggedA2AWeights(
        w1=w1.reshape(dp_size, tp_size, local_experts, *w1.shape[1:]),
        w2=w2.reshape(dp_size, tp_size, local_experts, *w2.shape[1:]),
        w1_scale=s1.reshape(dp_size, tp_size, local_experts, *s1.shape[1:]),
        w2_scale=s2.reshape(dp_size, tp_size, local_experts, *s2.shape[1:]),
    )
    sharded_inputs = RaggedA2AInputs(
        hidden_states=hidden,
        topk_weights=weights.astype(jnp.bfloat16),
        topk_ids=ids.astype(jnp.int32),
        experts_start=experts_start,
        shared=shared,
    )
    return sharded_inputs, sharded_weights


def tp_reduce_partials(
    partial: jax.Array, shared: jax.Array | None, mesh: Mesh
) -> np.ndarray:
    """Combine non-owner DP partials and optional shared partials with ``owner_tp_sum``.

    Args:
        partial: Per-rank routed partial ``[dp, tp, S, H]``.
        shared: Optional per-rank shared partial ``[dp, tp, S, H]``.
        mesh: Active 2-D ``(dp, tp)`` mesh.

    Returns:
        TP-reduced array ``[dp, tp, S, H]``.
    """
    tp_size = mesh.shape[TP_AXIS]

    def _body(loc_partial: jax.Array, loc_shared: jax.Array | None) -> jax.Array:
        """Add optional shared partial and run ``owner_tp_sum``."""
        out = loc_partial[0, 0]
        if loc_shared is not None:
            out = (
                out.astype(jnp.float32) + loc_shared[0, 0].astype(jnp.float32)
            ).astype(out.dtype)
        return owner_tp_sum(out, tp_size=tp_size)[None, None]

    spec = P(DP_AXIS, TP_AXIS)
    return np.asarray(
        jax.jit(
            jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=(spec, spec),
                out_specs=spec,
                check_vma=False,
            )
        )(partial, shared)
    )


def allgather_reference(
    inputs: RaggedA2AInputs,
    weights: RaggedA2AWeights,
    mesh: Mesh,
    config: RaggedA2AConfig,
) -> np.ndarray:
    """Compute DP all-gather + ``fused_moe_func`` + DP reduce-scatter reference.

    Args:
        inputs: Sharded inputs stacked on ``[dp, tp, ...]``.
        weights: Sharded weights stacked on ``[dp, tp, ...]``.
        mesh: Active 2-D ``(dp, tp)`` mesh.
        config: Static MoE configuration.

    Returns:
        Reference output array ``[dp, tp, S, H]`` (TP-reduced if ``owner_combine``).
    """
    tp_size = mesh.shape[TP_AXIS]

    def _local(loc_in: RaggedA2AInputs, loc_w: RaggedA2AWeights) -> jax.Array:
        """Run all-gather MoE and optional owner TP reduction."""
        local_in = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_in)
        local_weights = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_w)
        gathered_hidden = jax.lax.all_gather(
            local_in.hidden_states, DP_AXIS, tiled=True
        )
        gathered_weights = jax.lax.all_gather(
            local_in.topk_weights, DP_AXIS, tiled=True
        )
        gathered_ids = jax.lax.all_gather(local_in.topk_ids, DP_AXIS, tiled=True)
        out = fused_moe_func(
            gathered_hidden,
            local_weights.w1,
            local_weights.w2,
            local_weights.w1_scale,
            local_weights.w2_scale,
            None,
            None,
            gathered_weights,
            gathered_ids,
            experts_start=local_in.experts_start[0],
            topk=config.topk,
            activation=config.activation,
            use_ep=True,
            use_sparse_core=config.use_sparse_core,
            onehot_moe_permute_threshold=config.onehot_moe_permute_threshold,
            skip_padded_tokens=config.skip_padded_tokens,
            owner_output_mode_enabled=config.owner_output_mode_enabled,
        )
        partial = jax.lax.psum_scatter(out, DP_AXIS, scatter_dimension=0, tiled=True)
        if config.owner_combine:
            if local_in.shared is not None:
                partial = (
                    partial.astype(jnp.float32) + local_in.shared.astype(jnp.float32)
                ).astype(partial.dtype)
            partial = owner_tp_sum(partial, tp_size=tp_size)
        return partial[None, None]

    spec = P(DP_AXIS, TP_AXIS)
    out = jax.jit(
        jax.shard_map(
            _local,
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=spec,
            check_vma=False,
        )
    )(inputs, weights)
    return np.asarray(out)
