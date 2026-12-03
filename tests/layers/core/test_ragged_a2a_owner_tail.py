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
"""Owner combine and fused owner-tail tests for Ragged A2A MoE."""

from __future__ import annotations

import dataclasses
import functools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    SCATTER_CAPACITY_COLLECTIVE_ID,
    SCATTER_FULL_COLLECTIVE_ID,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    quantize_to_native_fp4_kmajor,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.layers.core.ragged_a2a_moe import (
    DP_AXIS,
    TP_AXIS,
    OwnerRouteConfig,
    RaggedA2AConfig,
    RaggedA2AInputs,
    RaggedA2AMesh,
    RaggedA2AWeights,
    capacity_overflow,
    exchange_capacity,
    owner_dests,
    owner_order,
    owner_routes,
    owner_tp_sum,
    ragged_a2a_moe,
    ragged_a2a_moe_local,
)

_HIDDEN = 2048
_INTER = 512
_TAIL_KERNEL_RE = re.compile(r"gmm_v2_mlp_scatter-[A-Za-z0-9_\-]*-t\b")
# ~3 * 2^-8 bf16 rounding budget across fused vs non-owner reduction orders.
_BF16_TOL = 2e-2


@dataclasses.dataclass(frozen=True, slots=True)
class _OwnerCase:
    """Topology and shared-expert settings for owner-combine tests."""

    dp_size: int
    tp_size: int
    num_tokens: int
    topk: int
    capacity_factor: float
    route_factor: float
    use_shared: bool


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


def _make_inputs(
    case: _OwnerCase, *, num_experts: int = 64, seed: int = 0
) -> tuple[RaggedA2AInputs, RaggedA2AWeights]:
    """Build deterministic sharded inputs and block-256 FP4 weights.

    Args:
        case: Mesh, token, top-k, and shared-expert configuration.
        num_experts: Total global experts across the mesh.
        seed: PRNG seed offset.

    Returns:
        Pair ``(RaggedA2AInputs, RaggedA2AWeights)`` stacked on ``[dp, tp, ...]``.
    """
    ep_size = case.dp_size * case.tp_size
    local_experts = num_experts // ep_size
    key = jax.random.key(seed * 1000 + ep_size * 100 + case.num_tokens + case.topk)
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
    weights, ids = jax.lax.top_k(jax.nn.softmax(logits, axis=-1), case.topk)
    w1_f = jax.random.normal(k1, (num_experts, _HIDDEN, 2 * _INTER)) / 8
    w2_f = jax.random.normal(k2, (num_experts, _INTER, _HIDDEN)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1_f, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2_f, 256, pack=False)
    experts_start = (jnp.arange(ep_size, dtype=jnp.int32) * local_experts).reshape(
        case.dp_size, case.tp_size, 1
    )
    shared = (
        (
            jax.random.normal(
                ks, (case.dp_size, case.tp_size, case.num_tokens, _HIDDEN)
            )
            / 8
        ).astype(jnp.bfloat16)
        if case.use_shared
        else None
    )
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
        w1_scale=s1.reshape(case.dp_size, case.tp_size, local_experts, *s1.shape[1:]),
        w2_scale=s2.reshape(case.dp_size, case.tp_size, local_experts, *s2.shape[1:]),
    )
    return sharded_in, sharded_w


def _tp_reduce_partials(
    partial: jax.Array, shared: jax.Array | None, mesh: Mesh
) -> np.ndarray:
    """Combine non-owner DP partials and optional shared partials with ``owner_tp_sum``.

    Args:
        partial: Per-rank routed partial ``[dp, tp, S, H]``.
        shared: Optional per-rank shared partial ``[dp, tp, S, H]``.
        mesh: Active 2D ``(dp, tp)`` mesh.

    Returns:
        TP-reduced array ``[dp, tp, S, H]``.
    """
    tp_size = mesh.shape[TP_AXIS]

    def _body(loc_partial: jax.Array, loc_shared: jax.Array | None) -> jax.Array:
        """Add optional shared partial and run owner_tp_sum."""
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


def _owner_routes_numpy_ref(
    ids: np.ndarray,
    weights_f32: np.ndarray,
    mesh: RaggedA2AMesh,
    *,
    skip_padded_tokens: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute independent pure-NumPy owner-route tables without production code.

    Args:
        ids: Owned tokens' primary physical IDs ``[N, K]``.
        weights_f32: Owned tokens' routing weights ``[N, K]`` in float32.
        mesh: Static ``(dp, tp, local_num_experts)`` geometry.
        skip_padded_tokens: Whether to mark zero/non-finite weights as unsent.

    Returns:
        Tuple ``(tp_rank, dp_pos, sent, weight)`` each of shape ``[K, N]``.
    """
    num_tokens, topk = ids.shape
    total_slots = mesh.ep_size * mesh.local_num_experts
    tp_out = np.zeros((topk, num_tokens), dtype=np.int32)
    dp_out = np.zeros((topk, num_tokens), dtype=np.int32)
    sent_out = np.zeros((topk, num_tokens), dtype=np.int32)
    weight_out = np.zeros((topk, num_tokens), dtype=np.float32)
    for tok in range(num_tokens):
        entries: list[tuple[tuple[int, int, int, int, int], int, int, int, float]] = []
        for slot_pos in range(topk):
            expert = int(ids[tok, slot_pos])
            raw_w = float(weights_f32[tok, slot_pos])
            finite_w = raw_w if np.isfinite(raw_w) else 0.0
            bf16_w = float(
                np.asarray(jnp.asarray(finite_w, dtype=jnp.bfloat16), dtype=np.float32)
            )
            valid = 0 <= expert < total_slots
            if valid:
                rank = expert // mesh.local_num_experts
                tp_rank = rank % mesh.tp_size
                dp_pos = rank // mesh.tp_size
                local_idx = expert % mesh.local_num_experts
                sort_key = (0, tp_rank, dp_pos, local_idx, slot_pos)
                is_sent = int(finite_w != 0.0) if skip_padded_tokens else 1
                entries.append((sort_key, tp_rank, dp_pos, is_sent, bf16_w))
            else:
                sort_key = (1, slot_pos, 0, 0, slot_pos)
                rank = expert // mesh.local_num_experts
                dp_pos = rank // mesh.tp_size
                entries.append((sort_key, mesh.tp_size, dp_pos, 0, bf16_w))
        entries.sort(key=lambda item: item[0])
        for out_pos, (_, tp_rank, dp_pos, is_sent, bf16_w) in enumerate(entries):
            tp_out[out_pos, tok] = tp_rank
            dp_out[out_pos, tok] = dp_pos
            sent_out[out_pos, tok] = is_sent
            weight_out[out_pos, tok] = bf16_w
    return tp_out, dp_out, sent_out, weight_out


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("num_tokens", [1, 3, 7, 16])
@pytest.mark.parametrize("padding_mode", ["keep_zero", "skip_zero"])
def test_owner_routes_matches_independent_numpy_reference_cpu(
    tp_size: int, num_tokens: int, padding_mode: str
) -> None:
    """Verify ``owner_routes`` matches an independent pure-NumPy host implementation.

    Args:
        tp_size: TP group size.
        num_tokens: Owned tokens per rank.
        padding_mode: ``"skip_zero"`` to drop zero/NaN weights, else ``"keep_zero"``.
    """
    skip_padded = padding_mode == "skip_zero"
    topk = 4
    dp_size = 2
    local_experts = 4
    mesh = RaggedA2AMesh(
        dp_size=dp_size, tp_size=tp_size, local_num_experts=local_experts
    )
    rng = np.random.default_rng(tp_size * 100 + num_tokens + int(skip_padded))
    num_experts = mesh.ep_size * local_experts
    ids = np.stack(
        [rng.choice(num_experts, topk, replace=False) for _ in range(num_tokens)]
    ).astype(np.int32)
    ids[0, -1] = -1
    if num_tokens > 1:
        ids[1, 0] = num_experts + 3
    weights = rng.uniform(0.05, 1.0, size=(num_tokens, topk)).astype(np.float32)
    weights[0, 0] = np.nan
    if num_tokens > 1:
        weights[-1, :] = 0.0

    cfg = OwnerRouteConfig(
        mesh=mesh, dtype=jnp.bfloat16, skip_padded_tokens=skip_padded
    )
    got = owner_routes(jnp.asarray(ids), jnp.asarray(weights), cfg)
    ref_tp, ref_dp, ref_sent, ref_w = _owner_routes_numpy_ref(
        ids, weights, mesh, skip_padded_tokens=skip_padded
    )
    np.testing.assert_array_equal(np.asarray(got.tp_rank), ref_tp)
    np.testing.assert_array_equal(np.asarray(got.dp_pos), ref_dp)
    np.testing.assert_array_equal(np.asarray(got.sent), ref_sent)
    np.testing.assert_array_equal(np.asarray(got.weight), ref_w)


def test_owner_combine_duplicate_topk_expert_ids_no_collision() -> None:
    """Verify duplicate valid top-k IDs keep strict permutations and distinct dests."""
    mesh = RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=4)
    # Include all-duplicate, paired-duplicate, and duplicate+invalid rows.
    ids_np = np.array(
        [
            [7, 7, 7, 7],
            [3, 11, 3, 11],
            [5, -1, 5, -1],
            [0, 4, 8, 12],
            [9, 9, 2, 2],
            [15, 15, 15, 0],
        ],
        dtype=np.int32,
    )
    weights_np = np.array(
        [
            [0.1, 0.2, 0.3, 0.4],
            [0.25, 0.15, 0.35, 0.25],
            [0.4, 0.0, 0.6, 0.0],
            [0.25, 0.25, 0.25, 0.25],
            [0.3, 0.1, 0.4, 0.2],
            [0.1, 0.2, 0.3, 0.4],
        ],
        dtype=np.float32,
    )
    topk = ids_np.shape[1]
    order_2d = np.asarray(owner_order(jnp.asarray(ids_np), mesh))
    for tok in range(ids_np.shape[0]):
        assert sorted(order_2d[tok].tolist()) == list(range(topk))

    # Build [dp=2, S=3, K=4] and verify owner_dests produces strictly distinct
    # dest_row per k slot and matches owner_order bit-for-bit.
    ids_3d = ids_np.reshape(mesh.dp_size, 3, topk)
    order_3d = np.asarray(owner_order(jnp.asarray(ids_3d), mesh))
    _, dest_row, _, recv_rows = owner_dests(
        jnp.moveaxis(jnp.asarray(ids_3d), -1, 0), mesh
    )
    dest_row_np = np.asarray(dest_row)
    tokens_per_tp = -(-3 // mesh.tp_size)
    assert recv_rows == tokens_per_tp * topk
    for src in range(mesh.dp_size):
        for tok in range(3):
            token_dests = dest_row_np[:, src, tok].tolist()
            assert len(set(token_dests)) == topk
            expected_dests = (
                order_3d[src, tok] * tokens_per_tp + (tok % tokens_per_tp)
            ).tolist()
            assert token_dests == expected_dests

    # Verify owner_routes never double-sums duplicate slots into the same bin.
    cfg = OwnerRouteConfig(mesh=mesh, dtype=jnp.bfloat16, skip_padded_tokens=True)
    got = owner_routes(jnp.asarray(ids_np), jnp.asarray(weights_np), cfg)
    ref_tp, ref_dp, ref_sent, ref_w = _owner_routes_numpy_ref(
        ids_np, weights_np, mesh, skip_padded_tokens=True
    )
    np.testing.assert_array_equal(np.asarray(got.tp_rank), ref_tp)
    np.testing.assert_array_equal(np.asarray(got.dp_pos), ref_dp)
    np.testing.assert_array_equal(np.asarray(got.sent), ref_sent)
    np.testing.assert_array_equal(np.asarray(got.weight), ref_w)


@pytest.mark.multichip
@pytest.mark.parametrize(
    "case",
    [
        _OwnerCase(2, 1, 16, 4, 0.0, 0.0, use_shared=False),
        _OwnerCase(2, 1, 16, 4, 0.0, 0.0, use_shared=True),
        _OwnerCase(2, 2, 13, 4, 0.0, 0.0, use_shared=False),
        _OwnerCase(2, 2, 13, 4, 0.0, 0.0, use_shared=True),
        _OwnerCase(4, 2, 24, 2, 1.5, 2.0, use_shared=True),
        _OwnerCase(4, 2, 24, 10, 0.0, 0.0, use_shared=True),
        _OwnerCase(2, 4, 24, 10, 0.0, 0.0, use_shared=True),
        _OwnerCase(2, 4, 24, 10, 0.0, 0.0, use_shared=False),
    ],
)
def test_ragged_a2a_owner_combine_with_shared_expert(case: _OwnerCase) -> None:
    """Verify fused owner combine with and without shared expert across TP1/TP2/TP4.

    Checks lowered HLO contains the fused owner-tail scatter kernel with the
    reserved collective IDs and matches non-owner partials + ``owner_tp_sum``.

    Args:
        case: Mesh shape, token count, top-k, capacity, and shared-expert flag.
    """
    ep_size = case.dp_size * case.tp_size
    devices = _require_tpu_devices(ep_size)
    mesh = Mesh(
        np.asarray(devices).reshape(case.dp_size, case.tp_size), (DP_AXIS, TP_AXIS)
    )
    inputs, weights = _make_inputs(case, num_experts=ep_size * 8)
    threshold = resolve_onehot_permute_threshold(
        case.dp_size * case.num_tokens * case.topk
    )
    owner_cfg = RaggedA2AConfig(
        topk=case.topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        capacity_factor=case.capacity_factor,
        route_factor=case.route_factor,
        owner_combine=True,
    )
    partial_cfg = dataclasses.replace(owner_cfg, owner_combine=False)

    owner_run = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, config=owner_cfg))
    lowered_text = owner_run.lower(inputs, weights).as_text()
    assert _TAIL_KERNEL_RE.search(lowered_text) is not None
    assert f"-c{SCATTER_FULL_COLLECTIVE_ID}" in lowered_text
    if case.capacity_factor > 0:
        assert f"-c{SCATTER_CAPACITY_COLLECTIVE_ID}" in lowered_text

    got = np.asarray(owner_run(inputs, weights))
    partial_in = dataclasses.replace(inputs, shared=None)
    partial = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, config=partial_cfg))(
        partial_in, weights
    )
    ref = _tp_reduce_partials(partial, inputs.shared, mesh)
    assert np.isfinite(got.astype(np.float32)).all()
    assert float(np.abs(ref.astype(np.float32)).max()) > 0.0
    # Every TP rank within an engine receives identical combined outputs.
    for rank in range(1, case.tp_size):
        np.testing.assert_array_equal(
            got[:, rank].view(np.uint16), got[:, 0].view(np.uint16)
        )
    np.testing.assert_allclose(
        got.astype(np.float32), ref.astype(np.float32), rtol=_BF16_TOL, atol=_BF16_TOL
    )


@pytest.mark.multichip
def test_asymmetric_capacity_fused_and_full_unfused_parity() -> None:
    """Verify ``capacity_fused=True, full_fused=False`` across fit and overflow."""
    dp_size, tp_size, num_tokens, topk = 4, 2, 24, 4
    ep_size = dp_size * tp_size
    devices = _require_tpu_devices(ep_size)
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    case = _OwnerCase(dp_size, tp_size, num_tokens, topk, 1.5, 1.5, use_shared=True)
    inputs, weights = _make_inputs(case, num_experts=ep_size * 8, seed=13)
    mesh_dims = RaggedA2AMesh(dp_size, tp_size, 8)
    full_routes = dp_size * num_tokens * topk
    # Threshold admits capacity routes (<= 256) but declines full routes (384).
    threshold = full_routes - 64
    owner_cfg = RaggedA2AConfig(
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        capacity_factor=1.5,
        route_factor=1.5,
        owner_combine=True,
    )
    rows, routes = exchange_capacity(mesh_dims, num_tokens, owner_cfg)
    assert rows < dp_size * num_tokens
    assert routes <= threshold < full_routes

    owner_run = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, config=owner_cfg))
    lowered_text = owner_run.lower(inputs, weights).as_text()
    assert f"-c{SCATTER_CAPACITY_COLLECTIVE_ID}" in lowered_text
    assert f"-c{SCATTER_FULL_COLLECTIVE_ID}" not in lowered_text

    partial_cfg = dataclasses.replace(owner_cfg, owner_combine=False)
    partial_run = jax.jit(
        functools.partial(ragged_a2a_moe, mesh=mesh, config=partial_cfg)
    )
    for forced_overflow in (False, True):
        step_in = inputs
        if forced_overflow:
            hot = jnp.broadcast_to(
                jnp.arange(topk, dtype=jnp.int32), inputs.topk_ids.shape
            )
            step_in = dataclasses.replace(inputs, topk_ids=hot)
        assert (
            bool(
                capacity_overflow(
                    step_in.topk_ids[:, 0], mesh_dims, rows=rows, routes=routes
                )
            )
            == forced_overflow
        )
        got = np.asarray(owner_run(step_in, weights))
        partial = partial_run(dataclasses.replace(step_in, shared=None), weights)
        ref = _tp_reduce_partials(partial, step_in.shared, mesh)
        np.testing.assert_allclose(
            got.astype(np.float32),
            ref.astype(np.float32),
            rtol=_BF16_TOL,
            atol=_BF16_TOL,
        )


def _delay_scalar(value: jax.Array, nanos: jax.Array, dep: jax.Array) -> jax.Array:
    """Delay one core by ``nanos[0]`` nanoseconds before forwarding ``value``.

    Args:
        value: Single-element int32 array to forward.
        nanos: Single-element int32 delay duration in nanoseconds.
        dep: Data-dependency array ensuring the delay executes after ``dep``.

    Returns:
        Forwarded single-element int32 array.
    """

    def _kernel(
        val_ref: jax.Ref,
        nanos_ref: jax.Ref,
        _dep_ref: jax.Ref,
        out_ref: jax.Ref,
    ) -> None:
        """Sleep for ``nanos_ref[0]`` ns then copy ``val_ref[0]``."""
        pl.delay(nanos_ref[0])
        out_ref[0] = val_ref[0]

    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
    )(value, nanos, dep)


@pytest.mark.multichip
def test_owner_tail_back_to_back_and_all_routes_on_one_core() -> None:
    """Verify repeated owner-tail calls with a delayed peer and single-core routing."""
    dp_size, tp_size, num_tokens, topk = 4, 2, 24, 2
    ep_size = dp_size * tp_size
    devices = _require_tpu_devices(ep_size)
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    case = _OwnerCase(dp_size, tp_size, num_tokens, topk, 1.5, 2.0, use_shared=True)
    inputs, weights = _make_inputs(case, num_experts=ep_size * 8, seed=9)
    threshold = resolve_onehot_permute_threshold(dp_size * num_tokens * topk)
    cfg = RaggedA2AConfig(
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        capacity_factor=1.5,
        route_factor=2.0,
        owner_combine=True,
    )
    hot_ids = jnp.broadcast_to(jnp.arange(topk, dtype=jnp.int32), inputs.topk_ids.shape)
    variants_ids = [inputs.topk_ids, hot_ids]
    run_once = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, config=cfg))
    refs = jnp.stack(
        [
            run_once(dataclasses.replace(inputs, topk_ids=vid), weights)
            for vid in variants_ids
        ],
        axis=2,
    )
    stacked_ids = jnp.stack(variants_ids, axis=2)
    mesh_dims = RaggedA2AMesh(dp_size, tp_size, 8)
    calls = 32
    late_ns = 25_000

    def _loop_body(
        loc_in: RaggedA2AInputs,
        loc_w: RaggedA2AWeights,
        all_ids: jax.Array,
        all_refs: jax.Array,
    ) -> jax.Array:
        """Run 32 alternating fit/overflow steps with a rotating delayed peer."""
        local_in = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_in)
        local_weights = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_w)
        ids_v = all_ids[0, 0]
        ref_bits = lax.bitcast_convert_type(all_refs[0, 0], jnp.uint16)
        member_id = lax.axis_index(DP_AXIS) * tp_size + lax.axis_index(TP_AXIS)

        def _step(step_idx: jax.Array, wrong: jax.Array) -> jax.Array:
            """Execute one delayed layer and count mismatched rows."""
            variant = lax.rem(step_idx, 2)
            delay = jnp.where(
                lax.rem(step_idx, ep_size) == member_id, late_ns, 0
            ).astype(jnp.int32)
            delayed_experts_start = _delay_scalar(
                local_in.experts_start, delay[None], local_in.hidden_states
            )
            step_in = dataclasses.replace(
                local_in,
                topk_ids=lax.dynamic_index_in_dim(ids_v, variant, 0, keepdims=False),
                experts_start=delayed_experts_start,
            )
            out = ragged_a2a_moe_local(
                step_in, local_weights, mesh=mesh_dims, config=cfg
            )
            bits = lax.bitcast_convert_type(out, jnp.uint16)
            ref = lax.dynamic_index_in_dim(ref_bits, variant, 0, keepdims=False)
            return wrong + (bits != ref).any(axis=-1).sum(dtype=jnp.int32)

        return lax.fori_loop(0, calls, _step, jnp.int32(0))[None, None, None]

    spec = P(DP_AXIS, TP_AXIS)
    wrong = jax.jit(
        jax.shard_map(
            _loop_body,
            mesh=mesh,
            in_specs=(spec, spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )
    )(inputs, weights, stacked_ids, refs)
    assert int(np.asarray(wrong).sum()) == 0
