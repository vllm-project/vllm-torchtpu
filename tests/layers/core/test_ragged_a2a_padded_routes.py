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
"""Padded-route dropping and NaN isolation tests for Ragged A2A MoE."""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from tests.layers.core._ragged_a2a_test_utils import (
    DEFAULT_HIDDEN,
    DEFAULT_INTER,
    clear_jax_caches_and_trim,
    require_tpu_devices,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    quantize_to_native_fp4_kmajor,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.layers.core.ragged_a2a import (
    DP_AXIS,
    TP_AXIS,
    RaggedA2AConfig,
    RaggedA2AInputs,
    RaggedA2AMesh,
    RaggedA2AWeights,
    exchange_capacity,
    ragged_a2a_moe,
)
from vllm_torchtpu.layers.core.ragged_a2a.capacity import (
    capacity_overflow,
    exchange_need,
)
from vllm_torchtpu.layers.core.ragged_a2a.exchange import (
    _supports_owner_scatter,
    _validate_local_args,
)
from vllm_torchtpu.layers.core.ragged_a2a.owner_routes import owner_dests, route_plan
from vllm_torchtpu.layers.core.ragged_a2a.types import RoutePlanConfig, RoutePlanInputs

if TYPE_CHECKING:
    from collections.abc import Iterator

_NUM_EXPERTS = 64
_HALF_LOAD_REAL = 52
_FIT_FACTOR = 1.5
_OVERFLOW_FACTOR = 0.25


@pytest.fixture(scope="module", autouse=True)
def _clear_jax_caches_after_module() -> Iterator[None]:
    """Release cached XLA executables and return freed heap memory after module."""
    yield
    clear_jax_caches_and_trim()


@dataclasses.dataclass(frozen=True, slots=True)
class _PaddedNanCase:
    """Parameters for padded-token NaN isolation tests on TPU."""

    dp_size: int
    tp_size: int
    num_tokens: int
    topk: int
    owner_combine: bool
    use_unrouted_ids: bool


def _hot_padded_routing(
    rng: np.random.Generator,
    dims: tuple[int, int, int, int, int],
    *,
    drop: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate real routes plus either dropped or hot-spot padded rows.

    Args:
        rng: NumPy random generator.
        dims: Tuple ``(dp_size, num_tokens, num_padded, num_experts, topk)``.
        drop: True to mark padded rows with ``id=-1, weight=0``; False to route
            all padded rows onto experts ``0..topk-1``.

    Returns:
        Pair ``(ids_int32, weights_float32)`` of shape ``[dp, S, K]``.
    """
    dp_size, num_tokens, num_padded, num_experts, topk = dims
    logits = rng.standard_normal((dp_size, num_tokens, num_experts))
    order = np.argsort(-logits, axis=-1)[..., :topk]
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    ids = order.astype(np.int32)
    weights = np.take_along_axis(probs, order, axis=-1).astype(np.float32)
    pad = slice(num_tokens - num_padded, num_tokens)
    if drop:
        ids[:, pad] = -1
        weights[:, pad] = 0.0
    else:
        ids[:, pad] = np.arange(topk, dtype=np.int32)
        weights[:, pad] = np.linspace(0.3, 0.05, topk, dtype=np.float32)
    return ids, weights


def _tp_sum_bf16(shared: np.ndarray) -> np.ndarray:
    """Sum ``[dp, tp, S, H]`` bf16 shared partials across TP in float32.

    Args:
        shared: Per-rank shared-expert partials ``[dp, tp, S, H]``.

    Returns:
        TP-reduced bf16 array ``[dp, S, H]``.
    """
    acc = shared[:, 0].astype(np.float32)
    for rank in range(1, shared.shape[1]):
        acc = acc + shared[:, rank].astype(np.float32)
    return np.asarray(jnp.asarray(acc, dtype=jnp.bfloat16))


def test_validate_local_args_masks_padded_zero_and_nonfinite_weights_cpu() -> None:
    """Verify ``skip_padded_tokens=True`` masks zero/NaN/inf padded routes to ``-1``."""
    mesh = RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=4)
    weights = RaggedA2AWeights(
        w1=jnp.zeros((4, 256, 256), dtype=jnp.bfloat16),
        w2=jnp.zeros((4, 128, 256), dtype=jnp.bfloat16),
    )
    # 4 real tokens hitting spread experts + 20 hot padded tokens with zero/NaN/inf
    # weights pointing at expert 0/1.
    ids_np = np.zeros((24, 2), dtype=np.int32)
    ids_np[:4] = np.array([[0, 4], [8, 12], [1, 5], [9, 13]], dtype=np.int32)
    ids_np[4:] = np.array([0, 1], dtype=np.int32)
    w_np = np.zeros((24, 2), dtype=np.float32)
    w_np[:4] = 0.5
    w_np[4, 0] = np.nan
    w_np[5, 1] = np.inf
    w_np[6, 0] = -np.inf
    inputs = RaggedA2AInputs(
        hidden_states=jnp.zeros((24, 256), dtype=jnp.bfloat16),
        topk_weights=jnp.asarray(w_np, dtype=jnp.bfloat16),
        topk_ids=jnp.asarray(ids_np, dtype=jnp.int32),
        experts_start=jnp.zeros((1,), dtype=jnp.int32),
    )
    skip_cfg = RaggedA2AConfig(
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=64,
        skip_padded_tokens=True,
    )
    masked_ids, _ = _validate_local_args(inputs, weights, mesh, skip_cfg)
    masked_np = np.asarray(masked_ids)
    np.testing.assert_array_equal(masked_np[:4], ids_np[:4])
    assert bool((masked_np[4:] == -1).all())

    # Verify masking prevents hot zero-weight padded rows from overflowing capacity.
    gathered_masked = jnp.stack([masked_ids, masked_ids], axis=0)
    gathered_raw = jnp.stack([inputs.topk_ids, inputs.topk_ids], axis=0)
    assert bool(capacity_overflow(gathered_raw, mesh, rows=8, routes=8))
    assert not bool(capacity_overflow(gathered_masked, mesh, rows=8, routes=8))

    # With skip_padded_tokens=False, valid zero-weight routes remain unmasked.
    keep_cfg = dataclasses.replace(skip_cfg, skip_padded_tokens=False)
    kept_ids, _ = _validate_local_args(inputs, weights, mesh, keep_cfg)
    np.testing.assert_array_equal(np.asarray(kept_ids), ids_np)


@pytest.mark.parametrize("num_real", [52, 80, 104])
def test_dropped_padded_rows_keep_capacity_and_plan_empty_cpu(num_real: int) -> None:
    """Verify unrouted ``-1`` padded rows avoid overflow and produce zero local routes.

    Args:
        num_real: Number of active non-padded rows out of 104 tokens per engine.
    """
    dp_size, tp_size, num_tokens, local, topk = 8, 4, 104, 16, 10
    mesh = RaggedA2AMesh(dp_size=dp_size, tp_size=tp_size, local_num_experts=local)
    cfg = RaggedA2AConfig(
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=3840,
        capacity_factor=2.0,
        route_factor=2.0,
        capacity_row_tile=32,
    )
    rows, routes = exchange_capacity(mesh, num_tokens, cfg)
    assert (rows, routes) == (480, 640)

    overflow: dict[bool, bool] = {}
    for drop in (False, True):
        ids, _ = _hot_padded_routing(
            np.random.default_rng(3),
            (dp_size, num_tokens, num_tokens - num_real, mesh.ep_size * local, topk),
            drop=drop,
        )
        overflow[drop] = bool(
            capacity_overflow(jnp.asarray(ids), mesh, rows=rows, routes=routes)
        )
    assert not overflow[True]
    if num_real == _HALF_LOAD_REAL:
        assert overflow[False]
    if num_real == num_tokens:
        assert not overflow[False]

    # Verify dropped rows need no rank and plan identical local routes to weight-0 skip.
    small_mesh = RaggedA2AMesh(dp_size=4, tp_size=2, local_num_experts=8)
    s_tokens, s_padded = 24, 9
    hot_ids, hot_weights = _hot_padded_routing(
        np.random.default_rng(5), (4, s_tokens, s_padded, 64, 10), drop=False
    )
    drop_ids, _ = _hot_padded_routing(
        np.random.default_rng(5), (4, s_tokens, s_padded, 64, 10), drop=True
    )
    hot_weights[:, s_tokens - s_padded :] = 0.0
    slots = 4 * s_tokens
    in_row = jnp.arange(slots, dtype=jnp.int32).reshape(4, s_tokens)
    dests = functools.partial(owner_dests, mesh=small_mesh)
    for ep_rank in range(small_mesh.ep_size):
        need = np.asarray(
            exchange_need(jnp.asarray(drop_ids), jnp.int32(ep_rank), small_mesh)
        )
        assert not need[:, s_tokens - s_padded :].any()
        experts_start = jnp.asarray([ep_rank * 8], dtype=jnp.int32)
        plan_cfg = RoutePlanConfig(
            local_num_experts=8, rows=slots, routes=slots * 10, dests=dests
        )
        got = route_plan(
            RoutePlanInputs(
                gathered_ids=jnp.asarray(drop_ids),
                in_row=in_row,
                fits=jnp.bool_(1),
                experts_start=experts_start,
                gathered_weights=None,
            ),
            plan_cfg,
        )
        ref = route_plan(
            RoutePlanInputs(
                gathered_ids=jnp.asarray(hot_ids),
                in_row=in_row,
                fits=jnp.bool_(1),
                experts_start=experts_start,
                gathered_weights=jnp.asarray(hot_weights, dtype=jnp.bfloat16),
            ),
            plan_cfg,
        )
        active = int(np.asarray(got.group_sizes).sum())
        np.testing.assert_array_equal(
            np.asarray(got.group_sizes), np.asarray(ref.group_sizes)
        )
        np.testing.assert_array_equal(
            np.asarray(got.token_sorted)[:active], np.asarray(ref.token_sorted)[:active]
        )
        active_toks = np.asarray(got.token_sorted)[:active] % s_tokens
        assert bool((active_toks < s_tokens - s_padded).all())


def _build_padded_nan_fixture(
    case: _PaddedNanCase,
) -> tuple[RaggedA2AInputs, RaggedA2AInputs, RaggedA2AWeights, np.ndarray]:
    """Build clean and NaN-poisoned padded inputs, weights, and padded mask.

    For zero-weight padded rows (``use_unrouted_ids=False``), expert IDs are
    spread round-robin across all ranks so the capacity-fit branch genuinely
    fits (``not capacity_overflow``) while the tight-capacity branch overflows.

    Args:
        case: Mesh shape, token count, top-k, combine mode, and padding flavor.

    Returns:
        Tuple ``(clean_in, nan_in, weights, padded_mask)``.
    """
    ep_size = case.dp_size * case.tp_size
    local_experts = _NUM_EXPERTS // ep_size
    seed = case.dp_size * 100 + case.topk + int(case.owner_combine)
    rng = np.random.default_rng(seed)
    clean_hidden = (
        rng.standard_normal((case.dp_size, 1, case.num_tokens, DEFAULT_HIDDEN)) / 4
    )
    clean_hidden = np.broadcast_to(
        clean_hidden, (case.dp_size, case.tp_size, case.num_tokens, DEFAULT_HIDDEN)
    ).copy()
    nan_hidden = clean_hidden.copy()
    padded_mask = np.zeros(case.num_tokens, dtype=bool)
    padded_mask[0] = True
    padded_mask[case.num_tokens // 2 :] = True
    nan_hidden[:, :, padded_mask, :] = np.nan

    # Assign uniform deterministic distinct routes so capacity_factor=1.5 fits.
    tok_grid = np.arange(case.dp_size * case.num_tokens, dtype=np.int32).reshape(
        case.dp_size, case.num_tokens, 1
    )
    k_grid = np.arange(case.topk, dtype=np.int32).reshape(1, 1, case.topk)
    order = ((tok_grid * case.topk + k_grid) % _NUM_EXPERTS).astype(np.int32)
    weights_np = rng.uniform(0.1, 0.5, size=(case.dp_size, case.num_tokens, case.topk))
    weights_np = weights_np.astype(np.float32)

    weights_np[:, padded_mask, :] = 0.0
    if case.use_unrouted_ids:
        order[:, padded_mask, :] = -1

    ids_full = np.broadcast_to(
        order[:, None], (case.dp_size, case.tp_size, case.num_tokens, case.topk)
    )
    weights_full = np.broadcast_to(
        weights_np[:, None], (case.dp_size, case.tp_size, case.num_tokens, case.topk)
    )
    k1, k2 = jax.random.split(jax.random.key(17))
    w1_f = jax.random.normal(k1, (_NUM_EXPERTS, DEFAULT_HIDDEN, 2 * DEFAULT_INTER)) / 8
    w2_f = jax.random.normal(k2, (_NUM_EXPERTS, DEFAULT_INTER, DEFAULT_HIDDEN)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1_f, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2_f, 256, pack=False)
    experts_start = (jnp.arange(ep_size, dtype=jnp.int32) * local_experts).reshape(
        case.dp_size, case.tp_size, 1
    )
    shared = (
        jnp.asarray(
            rng.standard_normal(
                (case.dp_size, case.tp_size, case.num_tokens, DEFAULT_HIDDEN)
            )
            / 8,
            dtype=jnp.bfloat16,
        )
        if case.owner_combine
        else None
    )
    clean_in = RaggedA2AInputs(
        hidden_states=jnp.asarray(clean_hidden, dtype=jnp.bfloat16),
        topk_weights=jnp.asarray(weights_full, dtype=jnp.bfloat16),
        topk_ids=jnp.asarray(ids_full, dtype=jnp.int32),
        experts_start=experts_start,
        shared=shared,
    )
    nan_in = dataclasses.replace(
        clean_in, hidden_states=jnp.asarray(nan_hidden, dtype=jnp.bfloat16)
    )
    weights_obj = RaggedA2AWeights(
        w1=w1.reshape(case.dp_size, case.tp_size, local_experts, *w1.shape[1:]),
        w2=w2.reshape(case.dp_size, case.tp_size, local_experts, *w2.shape[1:]),
        w1_scale=s1.reshape(case.dp_size, case.tp_size, local_experts, *s1.shape[1:]),
        w2_scale=s2.reshape(case.dp_size, case.tp_size, local_experts, *s2.shape[1:]),
    )
    return clean_in, nan_in, weights_obj, padded_mask


@pytest.mark.multichip
@pytest.mark.parametrize(
    "case",
    [
        _PaddedNanCase(4, 2, 24, 2, owner_combine=True, use_unrouted_ids=True),
        _PaddedNanCase(4, 2, 24, 2, owner_combine=True, use_unrouted_ids=False),
        _PaddedNanCase(4, 2, 24, 2, owner_combine=False, use_unrouted_ids=True),
        _PaddedNanCase(2, 4, 24, 4, owner_combine=True, use_unrouted_ids=True),
        _PaddedNanCase(2, 4, 24, 4, owner_combine=False, use_unrouted_ids=False),
    ],
)
def test_ragged_a2a_padded_nan_isolation(case: _PaddedNanCase) -> None:
    """Verify padded ``NaN`` hidden states never leak into real or padded outputs.

    Exercises both ``topk_ids = -1`` (unrouted) and zero-weight padded rows
    (``skip_padded_tokens=True``) with ``NaN`` hidden states (including token 0
    when padded) across both fit (``not capacity_overflow``) and forced-overflow
    (``capacity_overflow``) capacity branches.

    Args:
        case: Mesh shape, token count, top-k, combine mode, and padding flavor.
    """
    ep_size = case.dp_size * case.tp_size
    devices = require_tpu_devices(ep_size)
    mesh = Mesh(
        np.asarray(devices).reshape(case.dp_size, case.tp_size), (DP_AXIS, TP_AXIS)
    )
    local_experts = _NUM_EXPERTS // ep_size
    mesh_dims = RaggedA2AMesh(case.dp_size, case.tp_size, local_experts)
    clean_in, nan_in, weights_obj, padded_mask = _build_padded_nan_fixture(case)
    threshold = resolve_onehot_permute_threshold(
        case.dp_size * case.num_tokens * case.topk
    )
    for factor, expect_overflow in ((_FIT_FACTOR, False), (_OVERFLOW_FACTOR, True)):
        step_clean = clean_in
        step_nan = nan_in
        if expect_overflow:
            hot = np.broadcast_to(
                np.arange(case.topk, dtype=np.int32), clean_in.topk_ids.shape
            ).copy()
            if case.use_unrouted_ids:
                hot[:, :, padded_mask, :] = -1
            hot_ids = jnp.asarray(hot, dtype=jnp.int32)
            step_clean = dataclasses.replace(clean_in, topk_ids=hot_ids)
            step_nan = dataclasses.replace(nan_in, topk_ids=hot_ids)
        cfg = RaggedA2AConfig(
            topk=case.topk,
            activation="silu",
            use_sparse_core=True,
            onehot_moe_permute_threshold=threshold,
            skip_padded_tokens=not case.use_unrouted_ids,
            capacity_factor=factor,
            route_factor=factor,
            owner_combine=case.owner_combine,
        )
        rows, routes = exchange_capacity(mesh_dims, case.num_tokens, cfg)
        assert rows < case.dp_size * case.num_tokens
        assert (
            bool(
                capacity_overflow(
                    step_clean.topk_ids[:, 0], mesh_dims, rows=rows, routes=routes
                )
            )
            == expect_overflow
        )
        run = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, config=cfg))
        if case.owner_combine:
            assert "gmm_v2_mlp_scatter" in run.lower(step_clean, weights_obj).as_text()
            local_in = jax.tree_util.tree_map(lambda arr: arr[0, 0], step_clean)
            local_w = jax.tree_util.tree_map(lambda arr: arr[0, 0], weights_obj)
            full_slots = case.dp_size * case.num_tokens
            assert _supports_owner_scatter(
                (rows, routes), local_in, local_w, mesh_dims, cfg
            )
            assert _supports_owner_scatter(
                (full_slots, full_slots * case.topk),
                local_in,
                local_w,
                mesh_dims,
                cfg,
            )
        base = np.asarray(run(step_clean, weights_obj))
        got = np.asarray(run(step_nan, weights_obj))
        assert np.isfinite(got.astype(np.float32)).all()
        real_mask = ~padded_mask
        assert float(np.abs(base[:, :, real_mask].astype(np.float32)).max()) > 0.0
        np.testing.assert_array_equal(
            got[:, :, real_mask].view(np.uint16), base[:, :, real_mask].view(np.uint16)
        )
        if case.owner_combine and clean_in.shared is not None:
            want_pad = _tp_sum_bf16(np.asarray(clean_in.shared))[:, None, padded_mask]
            want_pad = np.broadcast_to(want_pad, got[:, :, padded_mask].shape)
            np.testing.assert_array_equal(
                got[:, :, padded_mask].view(np.uint16), want_pad.view(np.uint16)
            )
        else:
            assert bool((got[:, :, padded_mask].astype(np.float32) == 0.0).all())
