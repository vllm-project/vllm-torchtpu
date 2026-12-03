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
"""Unscaled bfloat16 expert fallback tests for Ragged A2A MoE."""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.core.fused_moe_gmm import (
    ScatterMoESupportConfig,
    ScatterMoEWeights,
    fused_moe_func,
    resolve_onehot_permute_threshold,
    scatter_moe_supported,
)
from vllm_torchtpu.layers.core.ragged_a2a_moe import (
    DP_AXIS,
    TP_AXIS,
    RaggedA2AConfig,
    RaggedA2AInputs,
    RaggedA2AMesh,
    RaggedA2AWeights,
    capacity_overflow,
    exchange_capacity,
    ragged_a2a_moe,
    ragged_a2a_moe_local,
)

_HIDDEN = 2048
_INTER = 512
_TOPK = 10
_CAPACITY_TOPK = 2
# Relative bf16 tolerance (2% of peak output magnitude) across reduction orders.
_BF16_REL_TOL = 2e-2


@dataclasses.dataclass(frozen=True, slots=True)
class _UnscaledCase:
    """Mesh and routing parameters for unscaled BF16 tests."""

    dp_size: int
    tp_size: int
    num_tokens: int
    topk: int
    skew: bool


def _require_tpu_devices(count: int) -> list[jax.Device]:
    """Fail if fewer than ``count`` TPU devices are attached.

    Args:
        count: Required minimum number of TPU devices.

    Returns:
        First ``count`` TPU devices sorted by ID.
    """
    devices = sorted(jax.devices(), key=lambda dev: dev.id)
    if devices[0].platform != "tpu" or len(devices) < count:
        pytest.fail(
            f"Expected at least {count} TPU devices, got {len(devices)} on "
            f"{devices[0].platform}."
        )
    return devices[:count]


def _make_unscaled_inputs(
    case: _UnscaledCase, *, num_experts: int = 64
) -> tuple[RaggedA2AInputs, RaggedA2AWeights]:
    """Build deterministic sharded BF16 inputs and unscaled BF16 expert weights.

    When ``case.skew`` is True, all tokens deterministically route to experts
    ``0..topk-1`` on rank 0 so capacity mode overflows unconditionally; when
    False, routes are distributed round-robin so capacity mode fits cleanly.

    Args:
        case: Mesh shape, token count, top-k, and skew flag.
        num_experts: Total global experts across the mesh.

    Returns:
        Pair ``(RaggedA2AInputs, RaggedA2AWeights)`` stacked on ``[dp, tp, ...]``.
    """
    ep_size = case.dp_size * case.tp_size
    local_experts = num_experts // ep_size
    key = jax.random.key(
        1000 + 10 * case.tp_size + case.num_tokens + int(case.skew) + case.topk
    )
    kx, kl, k1, k2, ks = jax.random.split(key, 5)
    hidden = (
        jax.random.normal(kx, (case.dp_size, 1, case.num_tokens, _HIDDEN)) / 4
    ).astype(jnp.bfloat16)
    hidden = jnp.broadcast_to(
        hidden, (case.dp_size, case.tp_size, case.num_tokens, _HIDDEN)
    )
    logits = jax.random.normal(kl, (case.dp_size, 1, case.num_tokens, num_experts))
    logits = jnp.broadcast_to(
        logits, (case.dp_size, case.tp_size, case.num_tokens, num_experts)
    )
    weights, _ = jax.lax.top_k(jax.nn.softmax(logits, axis=-1), case.topk)
    if case.skew:
        ids = jnp.broadcast_to(
            jnp.arange(case.topk, dtype=jnp.int32),
            (case.dp_size, case.tp_size, case.num_tokens, case.topk),
        )
    else:
        tok_grid = jnp.arange(case.dp_size * case.num_tokens, dtype=jnp.int32).reshape(
            case.dp_size, 1, case.num_tokens, 1
        )
        k_grid = jnp.arange(case.topk, dtype=jnp.int32).reshape(1, 1, 1, case.topk)
        ids = jnp.broadcast_to(
            (tok_grid * case.topk + k_grid) % num_experts,
            (case.dp_size, case.tp_size, case.num_tokens, case.topk),
        )
    w1 = (jax.random.normal(k1, (num_experts, _HIDDEN, 2 * _INTER)) / 32).astype(
        jnp.bfloat16
    )
    w2 = (jax.random.normal(k2, (num_experts, _INTER, _HIDDEN)) / 16).astype(
        jnp.bfloat16
    )
    experts_start = (jnp.arange(ep_size, dtype=jnp.int32) * local_experts).reshape(
        case.dp_size, case.tp_size, 1
    )
    shared = (
        jax.random.normal(ks, (case.dp_size, case.tp_size, case.num_tokens, _HIDDEN))
        / 8
    ).astype(jnp.bfloat16)
    sharded_in = RaggedA2AInputs(
        hidden_states=hidden,
        topk_weights=weights.astype(jnp.bfloat16),
        topk_ids=ids.astype(jnp.int32),
        experts_start=experts_start,
        shared=shared,
    )
    sharded_w = RaggedA2AWeights(
        w1=w1.reshape(case.dp_size, case.tp_size, local_experts, *w1.shape[1:]),
        w2=w2.reshape(case.dp_size, case.tp_size, local_experts, *w2.shape[1:]),
    )
    return sharded_in, sharded_w


def test_unscaled_bf16_declines_scatter_moe_supported_cpu() -> None:
    """Verify unscaled BF16 declines scatter admission and mismatched scales fail."""
    hidden_spec = jax.ShapeDtypeStruct((48, _HIDDEN), jnp.bfloat16)
    unscaled_w = ScatterMoEWeights(
        w1=jax.ShapeDtypeStruct((8, _HIDDEN, 2 * _INTER), jnp.bfloat16),
        w2=jax.ShapeDtypeStruct((8, _INTER, _HIDDEN), jnp.bfloat16),
    )
    cfg = ScatterMoESupportConfig(
        num_routes=48 * _TOPK,
        max_local_routes=48 * _TOPK,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=48 * _TOPK,
    )
    assert not scatter_moe_supported(hidden_spec, unscaled_w, cfg)

    # Mismatched scales (one present, one None) must raise ValueError immediately.
    bad_weights = RaggedA2AWeights(
        w1=jnp.zeros((4, 256, 256), dtype=jnp.bfloat16),
        w2=jnp.zeros((4, 128, 256), dtype=jnp.bfloat16),
        w1_scale=jnp.ones((4, 2, 1, 256), dtype=jnp.float32),
        w2_scale=None,
    )
    dummy_in = RaggedA2AInputs(
        hidden_states=jnp.zeros((4, 256), dtype=jnp.bfloat16),
        topk_weights=jnp.ones((4, 2), dtype=jnp.bfloat16),
        topk_ids=jnp.zeros((4, 2), dtype=jnp.int32),
        experts_start=jnp.zeros((1,), dtype=jnp.int32),
    )
    dummy_cfg = RaggedA2AConfig(
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=64,
    )
    with pytest.raises(ValueError, match="both scales or neither"):
        ragged_a2a_moe_local(
            dummy_in,
            bad_weights,
            mesh=RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=4),
            config=dummy_cfg,
        )


@pytest.mark.multichip
@pytest.mark.parametrize(
    "case",
    [
        _UnscaledCase(2, 4, 24, 10, skew=False),
        _UnscaledCase(2, 4, 24, 2, skew=True),
        _UnscaledCase(4, 2, 24, 2, skew=False),
        _UnscaledCase(8, 1, 24, 2, skew=False),
    ],
)
def test_unscaled_bf16_matches_allgather_and_capacity_fallback(
    case: _UnscaledCase,
) -> None:
    """Verify unscaled BF16 uses ``fused_moe_func`` fallback and matches references.

    Checks that:
    1. Lowered HLO contains no ``gmm_v2_mlp_scatter``.
    2. Capacity exchange exercises fit (``skew=False``) and overflow
       (``skew=True``) deterministically and matches full exchange bitwise.
    3. Non-owner output matches DP all-gather + reduce-scatter reference.
    4. Owner combine with ``shared`` matches TP-summed partials + shared partials.

    Args:
        case: Mesh shape, token count, top-k, and skew configuration.
    """
    ep_size = case.dp_size * case.tp_size
    devices = _require_tpu_devices(ep_size)
    mesh = Mesh(
        np.asarray(devices).reshape(case.dp_size, case.tp_size), (DP_AXIS, TP_AXIS)
    )
    inputs, weights = _make_unscaled_inputs(case, num_experts=ep_size * 8)
    threshold = resolve_onehot_permute_threshold(
        case.dp_size * case.num_tokens * case.topk
    )
    base_cfg = RaggedA2AConfig(
        topk=case.topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
    )
    cap_cfg = dataclasses.replace(base_cfg, capacity_factor=2.0, route_factor=2.0)
    mesh_dims = RaggedA2AMesh(case.dp_size, case.tp_size, 8)
    rows, routes = exchange_capacity(mesh_dims, case.num_tokens, cap_cfg)
    assert (rows < case.dp_size * case.num_tokens) == (case.topk == _CAPACITY_TOPK)
    if rows < case.dp_size * case.num_tokens:
        assert (
            bool(
                capacity_overflow(
                    inputs.topk_ids[:, 0], mesh_dims, rows=rows, routes=routes
                )
            )
            == case.skew
        )

    plain_in = dataclasses.replace(inputs, shared=None)
    full_run = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, config=base_cfg))
    cap_run = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, config=cap_cfg))
    assert "gmm_v2_mlp_scatter" not in cap_run.lower(plain_in, weights).as_text()

    full_out = np.asarray(full_run(plain_in, weights))
    cap_out = np.asarray(cap_run(plain_in, weights))
    assert np.isfinite(cap_out.astype(np.float32)).all()
    assert float(np.abs(full_out.astype(np.float32)).max()) > 0.0
    np.testing.assert_array_equal(cap_out.view(np.uint16), full_out.view(np.uint16))

    # Compare non-owner output against all-gather + fused_moe_func + reduce-scatter.
    def _allgather_local(loc_in: RaggedA2AInputs, loc_w: RaggedA2AWeights) -> jax.Array:
        """Run reference unscaled all-gather MoE."""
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
            None,
            None,
            None,
            None,
            gathered_weights,
            gathered_ids,
            experts_start=local_in.experts_start[0],
            topk=case.topk,
            activation="silu",
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=threshold,
        )
        return jax.lax.psum_scatter(out, DP_AXIS, scatter_dimension=0, tiled=True)[
            None, None
        ]

    spec = P(DP_AXIS, TP_AXIS)
    ref = np.asarray(
        jax.jit(
            jax.shard_map(
                _allgather_local,
                mesh=mesh,
                in_specs=(spec, spec),
                out_specs=spec,
                check_vma=False,
            )
        )(plain_in, weights),
        dtype=np.float32,
    )
    cap_f32 = cap_out.astype(np.float32)
    ref_scale = float(np.abs(ref).max())
    assert ref_scale > 0.0
    np.testing.assert_allclose(
        cap_f32, ref, rtol=_BF16_REL_TOL, atol=_BF16_REL_TOL * ref_scale
    )
    assert float(np.abs(cap_f32 - ref).max()) / ref_scale <= _BF16_REL_TOL

    # Owner combine with shared expert reduces partials + shared across TP ranks.
    owner_full = jax.jit(
        functools.partial(
            ragged_a2a_moe,
            mesh=mesh,
            config=dataclasses.replace(base_cfg, owner_combine=True),
        )
    )
    owner_cap = jax.jit(
        functools.partial(
            ragged_a2a_moe,
            mesh=mesh,
            config=dataclasses.replace(cap_cfg, owner_combine=True),
        )
    )
    assert "gmm_v2_mlp_scatter" not in owner_cap.lower(inputs, weights).as_text()
    owner_f_out = np.asarray(owner_full(inputs, weights))
    owner_c_out = np.asarray(owner_cap(inputs, weights))
    np.testing.assert_array_equal(
        owner_c_out.view(np.uint16), owner_f_out.view(np.uint16)
    )
    shared_np = np.asarray(inputs.shared, dtype=np.float32)
    want_owner = (full_out.astype(np.float32) + shared_np).sum(axis=1)
    owner_scale = float(np.abs(want_owner).max())
    assert owner_scale > 0.0
    for rank in range(case.tp_size):
        owner_rank_f32 = owner_c_out[:, rank].astype(np.float32)
        np.testing.assert_allclose(
            owner_rank_f32,
            want_owner,
            rtol=_BF16_REL_TOL,
            atol=_BF16_REL_TOL * owner_scale,
        )
        assert (
            float(np.abs(owner_rank_f32 - want_owner).max()) / owner_scale
            <= _BF16_REL_TOL
        )
