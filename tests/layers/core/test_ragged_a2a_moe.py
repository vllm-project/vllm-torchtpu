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
"""Core tests for canonical Ragged A2A MoE routing, exchange, and replica balance."""

from __future__ import annotations

import dataclasses
import functools
import logging
import math
import multiprocessing
import os
import pathlib
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    Mesh,
    NamedSharding,
    use_abstract_mesh,
)
from jax.sharding import PartitionSpec as P

from tests.layers.core._ragged_a2a_test_utils import (
    DEFAULT_HIDDEN,
    DEFAULT_INTER,
    ShardedFixtureSpec,
    allgather_reference,
    clear_jax_caches_and_trim,
    make_fp4_sharded_inputs,
    require_tpu_devices,
)
from vllm_torchtpu.kernels.ragged_a2a.exchange_plan import (
    EMPTY_ROUTE_WORD,
    REPLICA_PLAN_SHAPE,
    REPLICA_PLAN_SLOTS,
    max_packed_slots,
    replica_plan_table,
)
from vllm_torchtpu.kernels.ragged_a2a.row_copy import ROW_LANES
from vllm_torchtpu.layers.core import ragged_a2a as ragged_a2a_pkg
from vllm_torchtpu.layers.core.fused_moe_gmm import resolve_onehot_permute_threshold
from vllm_torchtpu.layers.core.ragged_a2a import (
    DP_AXIS,
    MAX_PACKED_SLOTS,
    MAX_RAGGED_A2A_TOPK,
    ROUTE_ORDER_BITS,
    TP_AXIS,
    RaggedA2AConfig,
    RaggedA2AInputs,
    RaggedA2AMesh,
    RaggedA2AWeights,
    exchange_capacity,
    packed_slots_fit,
    ragged_a2a_moe,
    ragged_a2a_moe_local,
)
from vllm_torchtpu.layers.core.ragged_a2a.capacity import (
    capacity_overflow,
    exchange_need,
)
from vllm_torchtpu.layers.core.ragged_a2a.exchange import (
    _can_copy_send_rows,
    _execute_capacity_branch,
    _prepare_step,
    _supports_owner_scatter,
    _validate_local_args,
)
from vllm_torchtpu.layers.core.ragged_a2a.owner_routes import (
    owner_dests,
    owner_order,
    owner_remote_routes,
    owner_route_key,
    owner_tp_sum,
    route_plan,
)
from vllm_torchtpu.layers.core.ragged_a2a.slots import (
    gather_routing,
    pack_served_routes,
    primary_slots,
    primary_to_physical_slots,
    serving_slots,
    unpack_route_words,
    unpack_served_routes,
)
from vllm_torchtpu.layers.core.ragged_a2a.types import (
    OwnerRouteConfig,
    RoutePlanConfig,
    RoutePlanInputs,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from multiprocessing.pool import Pool

_TOPK = 10
_WORLD_SIZE = 8
_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_CHILD_TIMEOUT_S = 120
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_MIN_REPLICA_SHARE = 0.05
_GATHER_TOTAL_ROWS = 12
_EMPTY_PLAN_ROWS = 16
_TINY_WEIGHT_REMOTE_COUNT = 3
_SERVED_REMOTE_COUNT = 2
_INT32_MAX = (1 << 31) - 1
_EXPECTED_PUBLIC_EXPORTS = (
    "DP_AXIS",
    "MAX_PACKED_SLOTS",
    "MAX_RAGGED_A2A_TOPK",
    "ROUTE_ORDER_BITS",
    "TP_AXIS",
    "RaggedA2AConfig",
    "RaggedA2AInputs",
    "RaggedA2AMesh",
    "RaggedA2AWeights",
    "exchange_capacity",
    "packed_slots_fit",
    "ragged_a2a_moe",
    "ragged_a2a_moe_local",
)
# ~3 * 2^-8 bf16 rounding budget across fused vs all-gather reduction orders.
_BF16_TOL = 2e-2


@pytest.fixture(scope="module", autouse=True)
def _clear_jax_caches_after_module() -> Iterator[None]:
    """Release cached XLA executables and return freed heap memory after module."""
    yield
    clear_jax_caches_and_trim()


@dataclasses.dataclass(frozen=True, slots=True)
class _ParityLayout:
    """Topology and batch parameters for multi-chip parity tests."""

    dp_size: int
    tp_size: int
    num_tokens: int
    topk: int
    owner_combine: bool


@dataclasses.dataclass(frozen=True, slots=True)
class _ReplicaCase:
    """Parameters for replica-balance bitwise invariance tests."""

    dp_size: int
    tp_size: int
    num_tokens: int
    copies_per_rank: int
    use_shared: bool


@dataclasses.dataclass(frozen=True, slots=True)
class _RoutePlanCase:
    """Parameters for CPU ``route_plan`` vs host reference parity."""

    dp_size: int
    tp_size: int
    num_tokens: int
    local_num_experts: int
    topk: int
    skew: bool
    padded: bool
    capacity: bool


def _spawn_cpu_pool() -> Pool:
    """Spawn a single-worker pool configured with 8 host CPU devices.

    Preserves any existing ``PYTHONPATH`` entries ahead of repository roots so
    caller environment overrides are never clobbered.

    Returns:
        Active multiprocessing pool running with 8 simulated host devices.
    """
    flags = [
        flag
        for flag in os.environ.get("XLA_FLAGS", "").split()
        if not flag.startswith(_DEVICE_COUNT_FLAG)
    ]
    existing = os.environ.get("PYTHONPATH", "")
    py_paths = [p for p in existing.split(os.pathsep) if p]
    for candidate in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
        if candidate not in py_paths:
            py_paths.append(candidate)
    ctx = multiprocessing.get_context("spawn")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JAX_PLATFORMS", "cpu")
        mp.setenv(
            "XLA_FLAGS", " ".join([*flags, f"{_DEVICE_COUNT_FLAG}={_WORLD_SIZE}"])
        )
        mp.setenv("PYTHONPATH", os.pathsep.join(py_paths))
        return ctx.Pool(processes=1)


@pytest.fixture(scope="module")
def cpu_8dev_pool() -> Iterator[Pool | None]:
    """Provide an 8-device CPU worker pool only when the host exposes fewer.

    Yields:
        Active worker pool when spawning is required, or ``None`` for direct
        in-process execution on 8-device hosts.
    """
    if len(jax.devices("cpu")) >= _WORLD_SIZE:
        yield None
        return
    pool = _spawn_cpu_pool()
    try:
        yield pool
    finally:
        pool.terminate()
        pool.join()


def _build_mesh(dp_size: int, tp_size: int) -> Mesh:
    """Build a 2D ``(dp, tp)`` mesh over the first ``dp_size * tp_size`` devices.

    Args:
        dp_size: Data-parallel axis size.
        tp_size: Tensor-parallel axis size.

    Returns:
        Configured ``jax.sharding.Mesh``.
    """
    needed = dp_size * tp_size
    devices = sorted(jax.devices(), key=lambda dev: dev.id)[:needed]
    if len(devices) < needed:
        msg = f"Expected at least {needed} JAX devices, got {len(devices)}."
        raise RuntimeError(msg)
    return Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))


def _need_reference(ids: np.ndarray, ep_rank: int, mesh: RaggedA2AMesh) -> np.ndarray:
    """Compute brute-force host reference for ``exchange_need``.

    Args:
        ids: Gathered expert IDs ``[dp, S, K]``.
        ep_rank: Local EP rank index.
        mesh: Static mesh dimensions.

    Returns:
        Boolean reach matrix ``[dp, S, dp]``.
    """
    dp_size, num_tokens, _ = ids.shape
    need = np.zeros((dp_size, num_tokens, dp_size), dtype=bool)
    for src in range(dp_size):
        for tok in range(num_tokens):
            for expert in ids[src, tok]:
                owner = int(expert) // mesh.local_num_experts
                if (
                    expert >= 0
                    and owner < mesh.ep_size
                    and owner % mesh.tp_size == ep_rank % mesh.tp_size
                ):
                    need[src, tok, owner // mesh.tp_size] = True
    return need


def _overflow_reference(
    ids: np.ndarray, mesh: RaggedA2AMesh, rows: int, routes: int
) -> bool:
    """Compute brute-force host reference for ``capacity_overflow``.

    Args:
        ids: Gathered expert IDs ``[dp, S, K]``.
        mesh: Static mesh dimensions.
        rows: Capacity row bound per rank.
        routes: Capacity route bound per rank.

    Returns:
        True when any rank exceeds ``rows`` or ``routes``.
    """
    dp_size, num_tokens, _ = ids.shape
    num_ranks = mesh.ep_size
    hit = np.zeros((dp_size, num_tokens, num_ranks), dtype=bool)
    rank_routes = np.zeros(num_ranks, dtype=np.int64)
    for src in range(dp_size):
        for tok in range(num_tokens):
            for expert in ids[src, tok]:
                owner = int(expert) // mesh.local_num_experts
                if expert >= 0 and owner < num_ranks:
                    hit[src, tok, owner] = True
                    rank_routes[owner] += 1
    recv = hit.sum(axis=(0, 1))
    send = hit.reshape(dp_size, num_tokens, dp_size, mesh.tp_size).sum(axis=(1, 2))
    return bool(rank_routes.max() > routes or recv.max() > rows or send.max() > rows)


def _build_replica_fixture(
    ep_size: int, primary_per_rank: int, copies_per_rank: int
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a valid ``[3, ep_size * copies_per_rank]`` replica table.

    Each rank's copy slots hold replicas of hot primaries hosted on distinct
    other ranks, ensuring no rank hosts two instances of the same expert.

    Args:
        ep_size: Total number of EP ranks.
        primary_per_rank: Primary slots per rank.
        copies_per_rank: Trailing copy slots per rank.

    Returns:
        Pair ``(replica_table, slot_to_primary_expert)`` where
        ``replica_table`` has shape ``[3, ep_size * copies_per_rank]`` and
        ``slot_to_primary_expert`` maps each physical slot to its logical
        primary index in ``[0, ep_size * primary_per_rank)``.
    """
    slots_per_rank = primary_per_rank + copies_per_rank
    total_copies = ep_size * copies_per_rank
    own = np.zeros(total_copies, dtype=np.int32)
    primary = np.full(total_copies, -1, dtype=np.int32)
    replica_idx = np.zeros(total_copies, dtype=np.int32)
    slot_to_primary = np.full(ep_size * slots_per_rank, -1, dtype=np.int32)
    for rank in range(ep_size):
        for offset in range(primary_per_rank):
            phys = rank * slots_per_rank + offset
            slot_to_primary[phys] = rank * primary_per_rank + offset
    seen: dict[int, int] = {}
    for rank in range(ep_size):
        for copy_idx in range(copies_per_rank):
            col = rank * copies_per_rank + copy_idx
            own_slot = rank * slots_per_rank + primary_per_rank + copy_idx
            src_rank = (rank + 1 + copy_idx) % ep_size
            src_offset = copy_idx % primary_per_rank
            prim_phys = src_rank * slots_per_rank + src_offset
            prim_logical = src_rank * primary_per_rank + src_offset
            seen[prim_phys] = seen.get(prim_phys, 0) + 1
            own[col] = own_slot
            primary[col] = prim_phys
            replica_idx[col] = seen[prim_phys]
            slot_to_primary[own_slot] = prim_logical
    table = np.stack([own, primary, replica_idx], axis=0).astype(np.int32)
    return table, slot_to_primary


def _random_routing(
    rng: np.random.Generator,
    shape: tuple[int, int, int],
    num_experts: int,
    *,
    skew: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample distinct top-k expert IDs and positive routing weights.

    Args:
        rng: NumPy random generator.
        shape: Target ``(dp_size, num_tokens, topk)`` shape.
        num_experts: Total number of selectable experts.
        skew: Whether to skew probability mass toward the first expert block.

    Returns:
        Pair ``(ids_int32, weights_float32)`` of shape ``shape``.
    """
    dp_size, num_tokens, topk = shape
    probs = np.ones(num_experts, dtype=np.float64)
    if skew:
        probs[: max(1, num_experts // 8)] = 20.0
    probs /= probs.sum()
    ids = np.stack(
        [
            rng.choice(num_experts, topk, replace=False, p=probs)
            for _ in range(dp_size * num_tokens)
        ]
    ).reshape(dp_size, num_tokens, topk)
    weights = rng.uniform(0.05, 1.0, size=shape).astype(np.float32)
    return ids.astype(np.int32), weights


def _check_pack_bounds_and_overflow() -> None:
    """Verify route-packing bounds and int32 overflow protection."""
    # Out-of-range order bits are masked without corrupting serving, and serving
    # >= 2048 normalizes to -1 so 32-bit packing never wraps signed 16-bit.
    for raw_s, raw_o, want_s, want_o in [
        (0, 16, 0, 0),
        (5, -1, 5, 15),
        (5, 16, 5, 0),
        (2048, 0, -1, 0),
        (2047, 15, 2047, 15),
        (-1, 15, -1, 15),
    ]:
        packed_f = pack_served_routes(
            jnp.asarray([raw_s], dtype=jnp.int32),
            jnp.asarray([raw_o], dtype=jnp.int32),
        )
        word_fields, _ = unpack_route_words(jnp.left_shift(packed_f, 16))
        out_s, out_o = unpack_served_routes(word_fields)
        assert (int(out_s[0]), int(out_o[0])) == (want_s, want_o)

    # Overflowing primary IDs (e.g. 1 << 30 with p=1, c=3) map to -1 rather than
    # wrapping signed int32 back into valid expert 0.
    overflow_phys = primary_to_physical_slots(
        jnp.asarray([1 << 30, (1 << 30) + 7, -5, 0, 3], dtype=jnp.int32),
        primary_per_rank=1,
        copies_per_rank=3,
    )
    np.testing.assert_array_equal(
        np.asarray(overflow_phys), np.asarray([-1, -1, -1, 0, 12], dtype=np.int32)
    )


def test_ragged_a2a_slot_packing_and_p_phys_invariance() -> None:
    """Verify route bit packing, ``primary_to_physical_slots``, and order invariance."""
    rng = np.random.default_rng(0)
    serving = rng.integers(-1, 64 * 9, size=(96, _TOPK)).astype(np.int32)
    order = rng.integers(0, 1 << ROUTE_ORDER_BITS, size=(96, _TOPK)).astype(np.int32)
    raw_w = rng.uniform(0.0, 1.0, size=(96, _TOPK)).astype(np.float32)
    raw_w[0, 0] = -0.0
    weights = jnp.asarray(raw_w, dtype=jnp.bfloat16)

    fields = pack_served_routes(jnp.asarray(serving), jnp.asarray(order))
    bits = jax.lax.bitcast_convert_type(weights, jnp.uint16).astype(jnp.int32)
    unpacked_fields, unpacked_weights = unpack_route_words(
        jnp.left_shift(fields, 16) | bits
    )
    got_serving, got_order = unpack_served_routes(unpacked_fields)
    np.testing.assert_array_equal(np.asarray(got_serving), serving)
    np.testing.assert_array_equal(np.asarray(got_order), order)
    np.testing.assert_array_equal(
        np.asarray(unpacked_weights).view(np.uint16),
        np.asarray(weights).view(np.uint16),
    )
    empty_fields, empty_weights = unpack_route_words(
        jnp.asarray([EMPTY_ROUTE_WORD], dtype=jnp.int32)
    )
    assert int(unpack_served_routes(empty_fields)[0][0]) == -1
    assert int(np.asarray(empty_weights).view(np.uint16)[0]) == 0
    _check_pack_bounds_and_overflow()

    for dp_size, tp_size in [(2, 4), (4, 2), (8, 1)]:
        ep_size = dp_size * tp_size
        primary_per_rank = 8
        ids_np, _ = _random_routing(
            np.random.default_rng(dp_size + tp_size),
            (dp_size, 16, _TOPK),
            ep_size * primary_per_rank,
            skew=False,
        )
        ids_np[0, 0, -1] = -1
        ids_np[0, 1, 0] = -3
        ids_j = jnp.asarray(ids_np, dtype=jnp.int32)
        same = primary_to_physical_slots(
            ids_j, primary_per_rank=primary_per_rank, copies_per_rank=0
        )
        np.testing.assert_array_equal(
            np.asarray(same), np.where(ids_np >= 0, ids_np, -1)
        )

        base_mesh = RaggedA2AMesh(
            dp_size=dp_size, tp_size=tp_size, local_num_experts=primary_per_rank
        )
        base_order = np.asarray(owner_order(ids_j, base_mesh))
        for copies in (1, 2, 3):
            phys = primary_to_physical_slots(
                ids_j, primary_per_rank=primary_per_rank, copies_per_rank=copies
            )
            phys_np = np.asarray(phys)
            expected = np.where(
                ids_np >= 0,
                ids_np + (ids_np // primary_per_rank) * copies,
                -1,
            )
            np.testing.assert_array_equal(phys_np, expected)
            phys_mesh = RaggedA2AMesh(
                dp_size=dp_size,
                tp_size=tp_size,
                local_num_experts=primary_per_rank + copies,
            )
            np.testing.assert_array_equal(
                np.asarray(owner_order(phys, phys_mesh)), base_order
            )
            m_base, r_base, _, _ = owner_dests(jnp.moveaxis(ids_j, -1, 0), base_mesh)
            m_phys, r_phys, _, _ = owner_dests(jnp.moveaxis(phys, -1, 0), phys_mesh)
            np.testing.assert_array_equal(np.asarray(m_phys), np.asarray(m_base))
            np.testing.assert_array_equal(np.asarray(r_phys), np.asarray(r_base))
            v_base, _, tp_base, dp_base = owner_route_key(ids_j, base_mesh)
            v_phys, _, tp_phys, dp_phys = owner_route_key(phys, phys_mesh)
            np.testing.assert_array_equal(np.asarray(v_phys), np.asarray(v_base))
            np.testing.assert_array_equal(
                np.asarray(tp_phys)[np.asarray(v_base)],
                np.asarray(tp_base)[np.asarray(v_base)],
            )
            np.testing.assert_array_equal(
                np.asarray(dp_phys)[np.asarray(v_base)],
                np.asarray(dp_base)[np.asarray(v_base)],
            )

    oob_mesh = RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=4)
    oob_valid, _, _, _ = owner_route_key(
        jnp.asarray([-1, 0, 15, 16], dtype=jnp.int32), oob_mesh
    )
    np.testing.assert_array_equal(
        np.asarray(oob_valid), np.asarray([False, True, True, False])
    )
    with pytest.raises(ValueError, match="primary_per_rank"):
        primary_to_physical_slots(
            jnp.zeros((2, 2), dtype=jnp.int32), primary_per_rank=0, copies_per_rank=1
        )
    with pytest.raises(ValueError, match="copies_per_rank"):
        primary_to_physical_slots(
            jnp.zeros((2, 2), dtype=jnp.int32), primary_per_rank=4, copies_per_rank=-1
        )


def test_ragged_a2a_serving_slots_and_capacity() -> None:
    """Verify ``serving_slots``, ``primary_slots``, and ``exchange_capacity``."""
    ep_size, primary_per_rank, copies = 8, 8, 2
    table, slot_to_primary = _build_replica_fixture(ep_size, primary_per_rank, copies)
    ids_np, _ = _random_routing(
        np.random.default_rng(19),
        (1, 256, _TOPK),
        ep_size * primary_per_rank,
        skew=True,
    )
    ids_np[0, 3, -1] = -1
    phys = primary_to_physical_slots(
        jnp.asarray(ids_np[0]),
        primary_per_rank=primary_per_rank,
        copies_per_rank=copies,
    )
    table_j = jnp.asarray(table)
    served = np.asarray(serving_slots(phys, table_j))
    phys_np = np.asarray(phys)
    assert served.dtype == np.int32
    np.testing.assert_array_equal(served < 0, phys_np < 0)
    valid = phys_np >= 0
    np.testing.assert_array_equal(
        slot_to_primary[served[valid]], slot_to_primary[phys_np[valid]]
    )
    assert float((served != phys_np).mean()) > _MIN_REPLICA_SHARE
    np.testing.assert_array_equal(
        np.asarray(primary_slots(jnp.asarray(served), table_j)), phys_np
    )
    perm = np.random.default_rng(21).permutation(phys_np.shape[0])
    np.testing.assert_array_equal(
        np.asarray(serving_slots(jnp.asarray(phys_np[perm]), table_j)), served[perm]
    )
    np.testing.assert_array_equal(
        np.asarray(serving_slots(jnp.asarray(phys_np[7:8]), table_j))[0], served[7]
    )

    # Disabled replica_slot=-1 entries never rewrite unrouted -1 routes, duplicate
    # replica_slot entries select the first match rather than summing, and empty
    # tables leave slots unchanged.
    rep_disabled = jnp.array([[-1, 10], [3, 4], [1, 1]], dtype=jnp.int32)
    got_prim = np.asarray(
        primary_slots(jnp.array([[-1, 3, 4, 10]], dtype=jnp.int32), rep_disabled)
    )
    np.testing.assert_array_equal(got_prim, np.array([[-1, 3, 4, 4]], dtype=np.int32))
    rep_dup = jnp.array([[10, 10], [3, 7], [1, 2]], dtype=jnp.int32)
    got_dup = np.asarray(primary_slots(jnp.array([[10]], dtype=jnp.int32), rep_dup))
    np.testing.assert_array_equal(got_dup, np.array([[3]], dtype=np.int32))
    empty_rep = jnp.zeros((3, 0), dtype=jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(primary_slots(jnp.array([[-1, 5]], dtype=jnp.int32), empty_rep)),
        np.array([[-1, 5]], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        np.asarray(serving_slots(jnp.array([[-1, 5]], dtype=jnp.int32), empty_rep)),
        np.array([[-1, 5]], dtype=np.int32),
    )
    # Duplicate (primary_slot, replica_idx) rows select the first valid match
    # rather than summing slot IDs (for [2, -1], pick == ((2*1031+14)>>3)%3 == 1).
    dup_serving_rep = jnp.array([[10, 12], [2, 2], [1, 1]], dtype=jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(
            serving_slots(jnp.array([[2, -1]], dtype=jnp.int32), dup_serving_rep)
        ),
        np.array([[10, -1]], dtype=np.int32),
    )

    # Non-contiguous replica_idx (e.g. gap [2] with 1 entry) and out-of-range
    # replica_slot (< 0 or >= total_slots) fall back to primary, never slot 0.
    gapped_replicas = jnp.array([[15], [5], [2]], dtype=jnp.int32)
    probe_ids = jnp.array([[5, 6], [5, 7], [5, 8], [5, 9]], dtype=jnp.int32)
    gapped_served = np.asarray(serving_slots(probe_ids, gapped_replicas))
    np.testing.assert_array_equal(gapped_served, np.asarray(probe_ids))

    oob_replicas = jnp.array([[9999, -5], [5, 6], [1, 1]], dtype=jnp.int32)
    oob_served = np.asarray(serving_slots(probe_ids, oob_replicas, total_slots=16))
    np.testing.assert_array_equal(oob_served, np.asarray(probe_ids))

    # exchange_capacity exact geometry checks.
    cfg_proxy = RaggedA2AConfig(
        topk=10,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=960,
        capacity_factor=2.0,
    )
    assert exchange_capacity(RaggedA2AMesh(2, 4, 64), 48, cfg_proxy) == (96, 256)
    assert exchange_capacity(
        RaggedA2AMesh(2, 4, 64),
        48,
        dataclasses.replace(cfg_proxy, capacity_factor=0.0),
    ) == (96, 960)
    cfg_wide = RaggedA2AConfig(
        topk=10,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=3840,
        capacity_factor=2.0,
        capacity_row_tile=32,
    )
    assert exchange_capacity(RaggedA2AMesh(8, 4, 16), 96, cfg_wide) == (448, 512)
    assert exchange_capacity(
        RaggedA2AMesh(8, 4, 18), 96, dataclasses.replace(cfg_wide, copies_per_rank=2)
    ) == (448, 512)
    # Exact rational miss probability avoids float64 288.00000000000006 -> 320 drift.
    assert exchange_capacity(
        RaggedA2AMesh(4, 1, 6),
        80,
        RaggedA2AConfig(
            topk=2,
            activation="silu",
            use_sparse_core=True,
            onehot_moe_permute_threshold=0,
            capacity_factor=2.0,
            route_factor=2.0,
            capacity_row_tile=32,
            copies_per_rank=2,
        ),
    ) == (288, 576)
    cfg_route = RaggedA2AConfig(
        topk=10,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=3839,
        capacity_factor=2.5,
        route_factor=3.0,
    )
    assert exchange_capacity(RaggedA2AMesh(8, 4, 16), 48, cfg_route) == (272, 384)
    for bad_cf, bad_rf in [
        (-1.0, 0.0),
        (1.5, -0.5),
        (math.nan, 0.0),
        (1.5, math.inf),
    ]:
        with pytest.raises(ValueError, match="finite non-negative"):
            exchange_capacity(
                RaggedA2AMesh(2, 2, 8),
                16,
                dataclasses.replace(
                    cfg_proxy, capacity_factor=bad_cf, route_factor=bad_rf
                ),
            )
    for disabled_cf in (None, 0.0):
        with pytest.raises(ValueError, match="positive capacity_factor"):
            exchange_capacity(
                RaggedA2AMesh(2, 2, 8),
                16,
                dataclasses.replace(
                    cfg_proxy, capacity_factor=disabled_cf, route_factor=2.0
                ),
            )


def test_ragged_a2a_validation_and_remote_route_boundaries() -> None:
    """Verify fail-closed validation and ``owner_remote_routes`` serving boundaries."""
    dummy_mesh = RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=5)
    dummy_w = RaggedA2AWeights(
        w1=jnp.zeros((5, 256, 256), dtype=jnp.bfloat16),
        w2=jnp.zeros((5, 128, 256), dtype=jnp.bfloat16),
    )
    replicas, _ = _build_replica_fixture(4, 4, 1)
    base_in = RaggedA2AInputs(
        hidden_states=jnp.zeros((4, 256), dtype=jnp.bfloat16),
        topk_weights=jnp.ones((4, 2), dtype=jnp.bfloat16),
        topk_ids=jnp.zeros((4, 2), dtype=jnp.int32),
        experts_start=jnp.zeros((1,), dtype=jnp.int32),
        replicas=jnp.asarray(replicas),
    )
    base_cfg = RaggedA2AConfig(
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=64,
        owner_combine=True,
        copies_per_rank=1,
    )
    with pytest.raises(ValueError, match="topk <= 16"):
        ragged_a2a_moe_local(
            dataclasses.replace(
                base_in,
                topk_weights=jnp.ones((4, 17), dtype=jnp.bfloat16),
                topk_ids=jnp.zeros((4, 17), dtype=jnp.int32),
            ),
            dummy_w,
            mesh=dummy_mesh,
            config=dataclasses.replace(base_cfg, topk=17),
        )
    with pytest.raises(ValueError, match="bfloat16 routing weights"):
        ragged_a2a_moe_local(
            dataclasses.replace(
                base_in, topk_weights=jnp.ones((4, 2), dtype=jnp.float32)
            ),
            dummy_w,
            mesh=dummy_mesh,
            config=base_cfg,
        )
    for bad_copies in (0, 2):
        with pytest.raises(ValueError, match="copies_per_rank"):
            ragged_a2a_moe_local(
                base_in,
                dummy_w,
                mesh=dummy_mesh,
                config=dataclasses.replace(base_cfg, copies_per_rank=bad_copies),
            )
    with pytest.raises(ValueError, match="owner_combine"):
        ragged_a2a_moe_local(
            base_in,
            dummy_w,
            mesh=dummy_mesh,
            config=dataclasses.replace(base_cfg, owner_combine=False),
        )
    with pytest.raises(ValueError, match="replica_plan requires replicas"):
        ragged_a2a_moe_local(
            dataclasses.replace(
                base_in,
                replicas=None,
                replica_plan=jnp.zeros(REPLICA_PLAN_SHAPE, dtype=jnp.int32),
            ),
            dummy_w,
            mesh=dummy_mesh,
            config=base_cfg,
        )
    # Invalid replica_plan shape or dtype must raise up front even when balanced=False.
    with pytest.raises(ValueError, match="replica_plan must have shape"):
        ragged_a2a_moe_local(
            dataclasses.replace(
                base_in, replica_plan=jnp.zeros((5, 5), dtype=jnp.int32)
            ),
            dummy_w,
            mesh=dummy_mesh,
            config=base_cfg,
        )
    with pytest.raises(ValueError, match="replica_plan requires int32 dtype"):
        ragged_a2a_moe_local(
            dataclasses.replace(
                base_in,
                replica_plan=jnp.zeros(REPLICA_PLAN_SHAPE, dtype=jnp.float32),
            ),
            dummy_w,
            mesh=dummy_mesh,
            config=base_cfg,
        )
    # Pre-remap sanitization masks overflowing primary IDs (e.g. 1 << 30) to -1.
    oob_in = dataclasses.replace(
        base_in,
        topk_ids=jnp.array([[1 << 30, 0], [16, 1], [-2, 15], [3, 4]], dtype=jnp.int32),
    )
    sanitized_ids, _ = _validate_local_args(oob_in, dummy_w, dummy_mesh, base_cfg)
    np.testing.assert_array_equal(
        np.asarray(sanitized_ids),
        np.array([[-1, 0], [-1, 1], [-1, 18], [3, 5]], dtype=np.int32),
    )

    with pytest.raises(ValueError, match="shared output requires owner_combine"):
        ragged_a2a_moe_local(
            dataclasses.replace(
                base_in,
                replicas=None,
                shared=jnp.zeros((4, 256), dtype=jnp.bfloat16),
            ),
            dummy_w,
            mesh=dummy_mesh,
            config=dataclasses.replace(base_cfg, owner_combine=False),
        )
    with pytest.raises(ValueError, match="shared"):
        ragged_a2a_moe_local(
            dataclasses.replace(
                base_in,
                replicas=None,
                shared=jnp.zeros((4, 128), dtype=jnp.bfloat16),
            ),
            dummy_w,
            mesh=dummy_mesh,
            config=base_cfg,
        )
    with pytest.raises(ValueError, match="shared"):
        ragged_a2a_moe_local(
            dataclasses.replace(
                base_in,
                replicas=None,
                shared=jnp.zeros((4, 256), dtype=jnp.float32),
            ),
            dummy_w,
            mesh=dummy_mesh,
            config=base_cfg,
        )
    with pytest.raises(ValueError, match="experts_start"):
        ragged_a2a_moe_local(
            dataclasses.replace(base_in, replicas=None, experts_start=jnp.int32(0)),
            dummy_w,
            mesh=dummy_mesh,
            config=base_cfg,
        )
    with pytest.raises(ValueError, match="local_num_experts"):
        ragged_a2a_moe_local(
            dataclasses.replace(base_in, replicas=None),
            dataclasses.replace(dummy_w, w2=jnp.zeros((4, 128, 256), jnp.bfloat16)),
            mesh=dummy_mesh,
            config=base_cfg,
        )
    with pytest.raises(ValueError, match="exceed packed bf16 route range"):
        ragged_a2a_moe_local(
            dataclasses.replace(base_in, replicas=None),
            dummy_w,
            mesh=RaggedA2AMesh(dp_size=1024, tp_size=8, local_num_experts=5),
            config=base_cfg,
        )
    with pytest.raises(ValueError, match="tp_size > 0"):
        owner_tp_sum(jnp.zeros((4, 16), dtype=jnp.bfloat16), tp_size=0)
    with pytest.raises(ValueError, match="2-D partial"):
        owner_tp_sum(jnp.zeros((2, 4, 16), dtype=jnp.bfloat16), tp_size=1)
    for bad_local in (0, -2):
        with pytest.raises(ValueError, match="local_num_experts > 0"):
            route_plan(
                RoutePlanInputs(
                    gathered_ids=jnp.zeros((2, 4, 2), dtype=jnp.int32),
                    in_row=jnp.zeros((2, 4), dtype=jnp.int32),
                    fits=jnp.bool_(1),
                    experts_start=jnp.zeros((1,), dtype=jnp.int32),
                ),
                RoutePlanConfig(
                    local_num_experts=bad_local,
                    rows=8,
                    routes=4,
                    dests=functools.partial(owner_dests, mesh=dummy_mesh),
                ),
            )
    with pytest.raises(ValueError, match="rows > 0"):
        route_plan(
            RoutePlanInputs(
                gathered_ids=jnp.zeros((2, 4, 2), dtype=jnp.int32),
                in_row=jnp.zeros((2, 4), dtype=jnp.int32),
                fits=jnp.bool_(1),
                experts_start=jnp.zeros((1,), dtype=jnp.int32),
            ),
            RoutePlanConfig(
                local_num_experts=4,
                rows=0,
                routes=4,
                dests=functools.partial(owner_dests, mesh=dummy_mesh),
            ),
        )
    with pytest.raises(ValueError, match="0 < routes"):
        route_plan(
            RoutePlanInputs(
                gathered_ids=jnp.zeros((2, 4, 2), dtype=jnp.int32),
                in_row=jnp.zeros((2, 4), dtype=jnp.int32),
                fits=jnp.bool_(1),
                experts_start=jnp.zeros((1,), dtype=jnp.int32),
            ),
            RoutePlanConfig(
                local_num_experts=4,
                rows=8,
                routes=17,
                dests=functools.partial(owner_dests, mesh=dummy_mesh),
            ),
        )

    # owner_remote_routes with distinct serving_ids != topk_ids and OOB serving_ids:
    # rank 0 owns slots 0..3; total slots = 16.
    rem_mesh = RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=4)
    primary_ids = jnp.array([[1, 8], [2, 9], [3, -1]], dtype=jnp.int32)
    served_ids = jnp.array([[12, 3], [16, -1], [7, 5]], dtype=jnp.int32)
    got_remote = owner_remote_routes(
        primary_ids,
        jnp.ones((3, 2), dtype=jnp.bfloat16),
        served_ids,
        jnp.int32(0),
        OwnerRouteConfig(mesh=rem_mesh, dtype=jnp.bfloat16, skip_padded_tokens=True),
    )
    assert int(got_remote) == _SERVED_REMOTE_COUNT


def test_ragged_a2a_mesh_and_replica_slot_limits() -> None:
    """Verify mesh axis validation, weight rank, and packed-slot replica limit."""
    dummy_w = RaggedA2AWeights(
        w1=jnp.zeros((5, 256, 256), dtype=jnp.bfloat16),
        w2=jnp.zeros((5, 128, 256), dtype=jnp.bfloat16),
    )
    replicas, _ = _build_replica_fixture(4, 4, 1)
    base_in = RaggedA2AInputs(
        hidden_states=jnp.zeros((4, 256), dtype=jnp.bfloat16),
        topk_weights=jnp.ones((4, 2), dtype=jnp.bfloat16),
        topk_ids=jnp.zeros((4, 2), dtype=jnp.int32),
        experts_start=jnp.zeros((1,), dtype=jnp.int32),
        replicas=jnp.asarray(replicas),
    )
    base_cfg = RaggedA2AConfig(
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=64,
        owner_combine=True,
        copies_per_rank=1,
    )
    bad_mesh = Mesh(np.asarray([jax.devices()[0]]), ("other",))
    with pytest.raises(ValueError, match="mesh axes"):
        ragged_a2a_moe(base_in, dummy_w, mesh=bad_mesh, config=base_cfg)
    good_1d_mesh = Mesh(
        np.asarray([jax.devices()[0]]).reshape(1, 1), (DP_AXIS, TP_AXIS)
    )
    with pytest.raises(ValueError, match="ndim >= 3"):
        ragged_a2a_moe(
            base_in,
            dataclasses.replace(dummy_w, w1=jnp.zeros((4, 4), dtype=jnp.bfloat16)),
            mesh=good_1d_mesh,
            config=base_cfg,
        )

    # Replica packed slot limit accepts total_slots == 2048 and rejects 2049.
    mesh_2049 = RaggedA2AMesh(dp_size=3, tp_size=1, local_num_experts=683)
    assert mesh_2049.ep_size * mesh_2049.local_num_experts == MAX_PACKED_SLOTS + 1
    rep_2049 = jnp.zeros((3, 3), dtype=jnp.int32)
    with pytest.raises(ValueError, match="do not fit in packed routing"):
        ragged_a2a_moe_local(
            dataclasses.replace(base_in, replicas=rep_2049),
            RaggedA2AWeights(
                w1=jnp.zeros((683, 16, 16), dtype=jnp.bfloat16),
                w2=jnp.zeros((683, 8, 16), dtype=jnp.bfloat16),
            ),
            mesh=mesh_2049,
            config=base_cfg,
        )
    rep_2048 = jnp.zeros((3, 128), dtype=jnp.int32)
    mesh_2048 = RaggedA2AMesh(dp_size=32, tp_size=4, local_num_experts=16)
    assert mesh_2048.ep_size * mesh_2048.local_num_experts == MAX_PACKED_SLOTS
    with pytest.raises(NameError, match=DP_AXIS):
        ragged_a2a_moe_local(
            dataclasses.replace(base_in, replicas=rep_2048),
            RaggedA2AWeights(
                w1=jnp.zeros((16, 16, 16), dtype=jnp.bfloat16),
                w2=jnp.zeros((16, 8, 16), dtype=jnp.bfloat16),
            ),
            mesh=mesh_2048,
            config=base_cfg,
        )


def test_primary_to_physical_slots_max_safe_id_boundary() -> None:
    """Verify ``primary_to_physical_slots`` accepts ``max_safe_id`` and drops ``+1``."""
    for primary_per_rank in (1, 2, 3, 7, 8, 9, 63):
        for copies_per_rank in (1, 2, 5):
            slots_per_rank = primary_per_rank + copies_per_rank
            max_safe_id = (_INT32_MAX // slots_per_rank) * primary_per_rank + min(
                primary_per_rank - 1, _INT32_MAX % slots_per_rank
            )
            got = np.asarray(
                primary_to_physical_slots(
                    jnp.asarray([max_safe_id, max_safe_id + 1], dtype=jnp.int32),
                    primary_per_rank=primary_per_rank,
                    copies_per_rank=copies_per_rank,
                )
            )
            expected_safe = (
                max_safe_id + (max_safe_id // primary_per_rank) * copies_per_rank
            )
            assert int(got[0]) == expected_safe
            assert int(got[1]) == -1


def test_canonical_packed_bounds_and_exports_cpu() -> None:
    """Verify canonical top-k/packed-slot bounds and trimmed package ``__all__``."""
    assert MAX_RAGGED_A2A_TOPK == (1 << ROUTE_ORDER_BITS)
    assert max_packed_slots(ROUTE_ORDER_BITS) == MAX_PACKED_SLOTS
    assert not packed_slots_fit(-1)
    assert not packed_slots_fit(0)
    assert packed_slots_fit(1)
    assert packed_slots_fit(MAX_PACKED_SLOTS)
    assert not packed_slots_fit(MAX_PACKED_SLOTS + 1)
    assert tuple(ragged_a2a_pkg.__all__) == _EXPECTED_PUBLIC_EXPORTS
    assert not hasattr(ragged_a2a_pkg, "GatheredRouting")


def test_can_copy_send_rows_checks_layout_before_tpu_probe_and_warns_cpu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify ``_can_copy_send_rows`` checks layout first, warns on CPU, checks VMEM."""
    bad_width = jnp.zeros((8, 256), dtype=jnp.bfloat16)
    bad_dtype = jnp.zeros((8, DEFAULT_HIDDEN), dtype=jnp.float32)
    valid_hidden = jnp.zeros((8, DEFAULT_HIDDEN), dtype=jnp.bfloat16)

    with caplog.at_level(logging.WARNING):
        assert not _can_copy_send_rows(bad_width, 64)
        assert not _can_copy_send_rows(bad_dtype, 64)
        pre_probe_warnings = [
            rec.message
            for rec in caplog.records
            if "copy_send_rows" in rec.message and "get_tpu_info" in rec.message
        ]
        assert not pre_probe_warnings

        assert not _can_copy_send_rows(valid_hidden, 64)
        assert not _can_copy_send_rows(valid_hidden, 64)
        cpu_warnings = [
            rec.message
            for rec in caplog.records
            if "copy_send_rows" in rec.message and "get_tpu_info" in rec.message
        ]
        assert len(cpu_warnings) == 1

    tpu_mesh = AbstractMesh(
        (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
    )
    with use_abstract_mesh(tpu_mesh):
        assert not _can_copy_send_rows(bad_width, 64)
        assert not _can_copy_send_rows(bad_dtype, 64)
        assert _can_copy_send_rows(valid_hidden, 64)
        assert not _can_copy_send_rows(valid_hidden, 20_000)


def test_validate_local_args_rejects_nonpositive_mesh_and_topk_cpu() -> None:
    """Verify non-positive mesh/topk with replicas raise ValueError."""
    dummy_w = RaggedA2AWeights(
        w1=jnp.zeros((5, 256, 256), dtype=jnp.bfloat16),
        w2=jnp.zeros((5, 128, 256), dtype=jnp.bfloat16),
    )
    replicas, _ = _build_replica_fixture(4, 4, 1)
    base_in = RaggedA2AInputs(
        hidden_states=jnp.zeros((4, 256), dtype=jnp.bfloat16),
        topk_weights=jnp.ones((4, 2), dtype=jnp.bfloat16),
        topk_ids=jnp.zeros((4, 2), dtype=jnp.int32),
        experts_start=jnp.zeros((1,), dtype=jnp.int32),
        replicas=jnp.asarray(replicas),
    )
    base_cfg = RaggedA2AConfig(
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=64,
        owner_combine=True,
        copies_per_rank=1,
    )
    for bad_mesh in (
        RaggedA2AMesh(dp_size=0, tp_size=2, local_num_experts=5),
        RaggedA2AMesh(dp_size=2, tp_size=0, local_num_experts=5),
        RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=0),
    ):
        with pytest.raises(ValueError, match="requires positive dp_size"):
            _validate_local_args(base_in, dummy_w, bad_mesh, base_cfg)
    with pytest.raises(ValueError, match="requires positive dp_size"):
        _validate_local_args(
            dataclasses.replace(
                base_in,
                topk_weights=jnp.ones((4, 0), dtype=jnp.bfloat16),
                topk_ids=jnp.zeros((4, 0), dtype=jnp.int32),
            ),
            dummy_w,
            RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=5),
            dataclasses.replace(base_cfg, topk=0),
        )


def test_supports_owner_scatter_static_gates_before_tpu_probe_cpu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify ineligible ``_supports_owner_scatter`` calls skip TPU probe on CPU."""
    mesh = RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=4)
    num_tokens = 8
    topk = 2
    block = 256
    base_in = RaggedA2AInputs(
        hidden_states=jnp.zeros((num_tokens, DEFAULT_HIDDEN), dtype=jnp.bfloat16),
        topk_weights=jnp.ones((num_tokens, topk), dtype=jnp.bfloat16),
        topk_ids=jnp.zeros((num_tokens, topk), dtype=jnp.int32),
        experts_start=jnp.zeros((1,), dtype=jnp.int32),
    )
    weights = RaggedA2AWeights(
        w1=jnp.zeros((4, DEFAULT_HIDDEN, 2 * DEFAULT_INTER), dtype=jnp.float4_e2m1fn),
        w2=jnp.zeros((4, DEFAULT_INTER, DEFAULT_HIDDEN), dtype=jnp.float4_e2m1fn),
        w1_scale=jnp.ones(
            (4, DEFAULT_HIDDEN // block, 1, 2 * DEFAULT_INTER), dtype=jnp.float32
        ),
        w2_scale=jnp.ones(
            (4, DEFAULT_INTER // block, 1, DEFAULT_HIDDEN), dtype=jnp.float32
        ),
    )
    eligible_cfg = RaggedA2AConfig(
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=64,
        owner_combine=True,
    )
    bounds = (16, 32)
    with caplog.at_level(logging.WARNING):
        assert not _supports_owner_scatter(
            bounds,
            base_in,
            weights,
            mesh,
            dataclasses.replace(eligible_cfg, use_sparse_core=False),
        )
        assert not _supports_owner_scatter(
            bounds,
            base_in,
            weights,
            mesh,
            dataclasses.replace(eligible_cfg, owner_output_mode_enabled=True),
        )
        assert not _supports_owner_scatter(
            (16, 65), base_in, weights, mesh, eligible_cfg
        )
        assert not _supports_owner_scatter(
            (16, 0), base_in, weights, mesh, eligible_cfg
        )
        assert not _supports_owner_scatter(
            bounds,
            dataclasses.replace(
                base_in,
                hidden_states=jnp.zeros((num_tokens, 256), dtype=jnp.bfloat16),
            ),
            weights,
            mesh,
            eligible_cfg,
        )
        assert not _supports_owner_scatter(
            bounds,
            dataclasses.replace(
                base_in,
                hidden_states=jnp.zeros(
                    (num_tokens, DEFAULT_HIDDEN), dtype=jnp.float32
                ),
            ),
            weights,
            mesh,
            eligible_cfg,
        )
        pre_probe_warnings = [
            rec.message
            for rec in caplog.records
            if "owner_scatter unavailable" in rec.message
        ]
        assert not pre_probe_warnings

        assert not _supports_owner_scatter(bounds, base_in, weights, mesh, eligible_cfg)
        assert not _supports_owner_scatter(bounds, base_in, weights, mesh, eligible_cfg)
        cpu_warnings = [
            rec.message
            for rec in caplog.records
            if "owner_scatter unavailable" in rec.message
        ]
        assert len(cpu_warnings) == 1


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _PrepareStepCase:
    """Decision-grid specification for ``_prepare_step`` on abstract TPU7x."""

    case_id: str
    dp_size: int = 8
    tp_size: int = 4
    local_num_experts: int = 16
    copies_per_rank: int = 2
    num_tokens: int = 48
    topk: int = 4
    capacity_factor: float | None = 1.5
    route_factor: float | None = 2.0
    owner_combine: bool = True
    threshold: int = 3840
    unscaled: bool = False
    weight_dtype: jnp.dtype = jnp.bfloat16
    has_replicas: bool = True
    has_replica_plan: bool = True
    want_capacity_fused: bool
    want_replica_fields: bool
    want_use_plan_kernel: bool
    want_balanced: bool


_PREPARE_STEP_CASES: tuple[_PrepareStepCase, ...] = (
    # Capacity disabled (rows == slots) disables all capacity/replica/plan flags.
    _PrepareStepCase(
        case_id="capacity_disabled",
        capacity_factor=None,
        route_factor=None,
        want_capacity_fused=False,
        want_replica_fields=False,
        want_use_plan_kernel=False,
        want_balanced=False,
    ),
    # owner_combine=False disables fused owner scatter and plan kernel.
    _PrepareStepCase(
        case_id="owner_combine_off",
        copies_per_rank=0,
        owner_combine=False,
        has_replicas=False,
        has_replica_plan=False,
        want_capacity_fused=False,
        want_replica_fields=False,
        want_use_plan_kernel=False,
        want_balanced=False,
    ),
    # Unscaled BF16 declines scatter -> capacity_fused=False, ignoring replicas.
    _PrepareStepCase(
        case_id="scatter_declined_unscaled",
        unscaled=True,
        has_replica_plan=False,
        want_capacity_fused=False,
        want_replica_fields=False,
        want_use_plan_kernel=False,
        want_balanced=False,
    ),
    # Tight one-hot threshold declines scatter -> capacity_fused=False.
    _PrepareStepCase(
        case_id="scatter_declined_threshold",
        threshold=64,
        want_capacity_fused=False,
        want_replica_fields=False,
        want_use_plan_kernel=False,
        want_balanced=False,
    ),
    # Float32 routing weights keep capacity_fused=True but disable plan kernel.
    _PrepareStepCase(
        case_id="float32_weights_no_plan_kernel",
        copies_per_rank=0,
        weight_dtype=jnp.float32,
        has_replicas=False,
        has_replica_plan=False,
        want_capacity_fused=True,
        want_replica_fields=False,
        want_use_plan_kernel=False,
        want_balanced=False,
    ),
    # topk=16 fits MAX_RAGGED_A2A_TOPK but exceeds exchange_plan _MAX_TOPK=15.
    _PrepareStepCase(
        case_id="topk_16_declines_plan_kernel",
        topk=MAX_RAGGED_A2A_TOPK,
        want_capacity_fused=True,
        want_replica_fields=True,
        want_use_plan_kernel=False,
        want_balanced=False,
    ),
    # Non-power-of-two TP declines exchange_plan while keeping static replicas.
    _PrepareStepCase(
        case_id="non_pow2_tp_declines_plan_kernel",
        dp_size=4,
        tp_size=3,
        want_capacity_fused=True,
        want_replica_fields=True,
        want_use_plan_kernel=False,
        want_balanced=False,
    ),
    # num_tokens=129 > 128 declines exchange_plan while keeping static replicas.
    _PrepareStepCase(
        case_id="tokens_above_128_declines_plan_kernel",
        dp_size=8,
        tp_size=2,
        num_tokens=129,
        want_capacity_fused=True,
        want_replica_fields=True,
        want_use_plan_kernel=False,
        want_balanced=False,
    ),
    # No replicas -> replica_fields=False, use_plan_kernel=True, balanced=False.
    _PrepareStepCase(
        case_id="no_replicas_plan_kernel_active",
        copies_per_rank=0,
        has_replicas=False,
        has_replica_plan=False,
        want_capacity_fused=True,
        want_replica_fields=False,
        want_use_plan_kernel=True,
        want_balanced=False,
    ),
    # Replicas without replica_plan -> static serving_slots + plan kernel.
    _PrepareStepCase(
        case_id="replicas_without_replica_plan",
        has_replica_plan=False,
        want_capacity_fused=True,
        want_replica_fields=True,
        want_use_plan_kernel=True,
        want_balanced=False,
    ),
    # Exact replica_plan_supported boundary: ep * slots_per_rank == 1024 -> balanced.
    _PrepareStepCase(
        case_id="exact_1024_slots_balanced",
        dp_size=16,
        tp_size=4,
        local_num_experts=16,
        want_capacity_fused=True,
        want_replica_fields=True,
        want_use_plan_kernel=True,
        want_balanced=True,
    ),
    # Exact replica_plan_supported boundary + 1: 5 * 205 == 1025 -> not balanced.
    _PrepareStepCase(
        case_id="exact_1025_slots_declines_balanced",
        dp_size=5,
        tp_size=1,
        local_num_experts=205,
        want_capacity_fused=True,
        want_replica_fields=True,
        want_use_plan_kernel=True,
        want_balanced=False,
    ),
)


@pytest.mark.parametrize(
    "case", _PREPARE_STEP_CASES, ids=[c.case_id for c in _PREPARE_STEP_CASES]
)
def test_prepare_step_decision_truth_table_cpu(case: _PrepareStepCase) -> None:
    """Verify all 6 ``_prepare_step`` decision inputs including 1024/1025 boundary."""
    mesh_dims = RaggedA2AMesh(case.dp_size, case.tp_size, case.local_num_experts)
    if case.case_id == "exact_1024_slots_balanced":
        assert mesh_dims.ep_size * case.local_num_experts == REPLICA_PLAN_SLOTS
    elif case.case_id == "exact_1025_slots_declines_balanced":
        assert mesh_dims.ep_size * case.local_num_experts == REPLICA_PLAN_SLOTS + 1

    tpu_mesh = AbstractMesh(
        (case.dp_size, case.tp_size),
        (DP_AXIS, TP_AXIS),
        abstract_device=AbstractDevice("TPU7x", 1, "tpu"),
    )
    spec = P(DP_AXIS, TP_AXIS)
    sharding = NamedSharding(tpu_mesh, spec)
    cfg = RaggedA2AConfig(
        topk=case.topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=case.threshold,
        capacity_factor=case.capacity_factor,
        route_factor=case.route_factor,
        owner_combine=case.owner_combine,
        copies_per_rank=case.copies_per_rank,
    )
    block = 256
    inputs_spec = RaggedA2AInputs(
        hidden_states=jax.ShapeDtypeStruct(
            (case.dp_size, case.tp_size, case.num_tokens, DEFAULT_HIDDEN),
            jnp.bfloat16,
            sharding=sharding,
        ),
        topk_weights=jax.ShapeDtypeStruct(
            (case.dp_size, case.tp_size, case.num_tokens, case.topk),
            case.weight_dtype,
            sharding=sharding,
        ),
        topk_ids=jax.ShapeDtypeStruct(
            (case.dp_size, case.tp_size, case.num_tokens, case.topk),
            jnp.int32,
            sharding=sharding,
        ),
        experts_start=jax.ShapeDtypeStruct(
            (case.dp_size, case.tp_size, 1), jnp.int32, sharding=sharding
        ),
        replicas=(
            jax.ShapeDtypeStruct(
                (
                    case.dp_size,
                    case.tp_size,
                    3,
                    mesh_dims.ep_size * case.copies_per_rank,
                ),
                jnp.int32,
                sharding=sharding,
            )
            if case.has_replicas
            else None
        ),
        replica_plan=(
            jax.ShapeDtypeStruct(
                (case.dp_size, case.tp_size, *REPLICA_PLAN_SHAPE),
                jnp.int32,
                sharding=sharding,
            )
            if case.has_replica_plan
            else None
        ),
    )
    w_dtype = jnp.bfloat16 if case.unscaled else jnp.float4_e2m1fn
    weights_spec = RaggedA2AWeights(
        w1=jax.ShapeDtypeStruct(
            (
                case.dp_size,
                case.tp_size,
                case.local_num_experts,
                DEFAULT_HIDDEN,
                2 * DEFAULT_INTER,
            ),
            w_dtype,
            sharding=sharding,
        ),
        w2=jax.ShapeDtypeStruct(
            (
                case.dp_size,
                case.tp_size,
                case.local_num_experts,
                DEFAULT_INTER,
                DEFAULT_HIDDEN,
            ),
            w_dtype,
            sharding=sharding,
        ),
        w1_scale=(
            None
            if case.unscaled
            else jax.ShapeDtypeStruct(
                (
                    case.dp_size,
                    case.tp_size,
                    case.local_num_experts,
                    DEFAULT_HIDDEN // block,
                    1,
                    2 * DEFAULT_INTER,
                ),
                jnp.float32,
                sharding=sharding,
            )
        ),
        w2_scale=(
            None
            if case.unscaled
            else jax.ShapeDtypeStruct(
                (
                    case.dp_size,
                    case.tp_size,
                    case.local_num_experts,
                    DEFAULT_INTER // block,
                    1,
                    DEFAULT_HIDDEN,
                ),
                jnp.float32,
                sharding=sharding,
            )
        ),
    )
    observed: list[tuple[bool, bool, bool, bool]] = []

    def _trace_prepare(loc_in: RaggedA2AInputs, loc_w: RaggedA2AWeights) -> jax.Array:
        """Trace ``_prepare_step`` on abstract TPU7x and record resolved flags."""
        unstacked_in = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_in)
        unstacked_w = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_w)
        step = _prepare_step(unstacked_in, unstacked_w, mesh_dims, cfg)
        observed.append(
            (
                step.capacity_fused,
                step.replica_fields,
                step.use_plan_kernel,
                step.balanced,
            )
        )
        return step.gathered_ids[None, None]

    with use_abstract_mesh(tpu_mesh):
        mapped = jax.shard_map(
            _trace_prepare,
            mesh=tpu_mesh,
            in_specs=(spec, spec),
            out_specs=spec,
            check_vma=False,
        )
        jax.eval_shape(mapped, inputs_spec, weights_spec)

    assert observed == [
        (
            case.want_capacity_fused,
            case.want_replica_fields,
            case.want_use_plan_kernel,
            case.want_balanced,
        )
    ]


@pytest.mark.parametrize(
    ("mesh", "num_tokens", "topk", "row_tile", "copies_per_rank"),
    [
        (RaggedA2AMesh(8, 4, 16), 48, 10, 16, 0),
        (RaggedA2AMesh(8, 4, 18), 48, 10, 32, 2),
        (RaggedA2AMesh(4, 2, 16), 32, 4, 16, 0),
        (RaggedA2AMesh(4, 4, 16), 48, 4, 16, 0),
    ],
)
def test_exchange_capacity_onehot_fallback_cap_and_grid_invariants_cpu(
    mesh: RaggedA2AMesh,
    num_tokens: int,
    topk: int,
    row_tile: int,
    copies_per_rank: int,
) -> None:
    """Verify ``exchange_capacity`` one-hot 2x cap, bounds, alignment, monotonicity."""
    slots = mesh.dp_size * num_tokens
    full_routes = slots * topk

    # Compare threshold == full_routes (clamps capacity_factor=3.0 to 2.0) vs
    # threshold == full_routes - 1 (keeps uncapped capacity_factor=3.0).
    base_cfg = RaggedA2AConfig(
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=full_routes,
        capacity_factor=3.0,
        route_factor=3.0,
        capacity_row_tile=row_tile,
        copies_per_rank=copies_per_rank,
    )
    capped_rows, capped_routes = exchange_capacity(mesh, num_tokens, base_cfg)
    explicit_2x = exchange_capacity(
        mesh,
        num_tokens,
        dataclasses.replace(base_cfg, capacity_factor=2.0, route_factor=2.0),
    )
    assert (capped_rows, capped_routes) == explicit_2x

    uncapped_rows, uncapped_routes = exchange_capacity(
        mesh,
        num_tokens,
        dataclasses.replace(base_cfg, onehot_moe_permute_threshold=full_routes - 1),
    )
    assert capped_rows < uncapped_rows
    assert capped_routes < uncapped_routes

    # Monotonicity, bounds, and tile alignment across increasing factors.
    prev_rows, prev_routes = 0, 0
    for factor in (1.0, 1.5, 2.0, 2.5, 3.0):
        cfg = dataclasses.replace(
            base_cfg,
            onehot_moe_permute_threshold=full_routes - 1,
            capacity_factor=factor,
            route_factor=factor,
        )
        rows, routes = exchange_capacity(mesh, num_tokens, cfg)
        assert 0 < rows <= slots
        assert 0 < routes <= rows * topk
        assert rows == slots or rows % row_tile == 0
        assert routes == rows * topk or routes % ROW_LANES == 0
        assert rows >= prev_rows
        assert routes >= prev_routes
        prev_rows, prev_routes = rows, routes


def test_wide_ep_above_1024_slots_declines_balanced_plan_cleanly_cpu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify DP16xTP4 (1152 > 1024 slots) declines ``balanced`` without crashing."""
    dp_size, tp_size, local_experts = 16, 4, 18
    copies = 2
    num_tokens, topk = 48, 4
    block = 256
    mesh_dims = RaggedA2AMesh(dp_size, tp_size, local_experts)
    assert mesh_dims.ep_size * local_experts > REPLICA_PLAN_SLOTS

    tpu_mesh = AbstractMesh(
        (dp_size, tp_size),
        (DP_AXIS, TP_AXIS),
        abstract_device=AbstractDevice("TPU7x", 1, "tpu"),
    )
    spec = P(DP_AXIS, TP_AXIS)
    sharding = NamedSharding(tpu_mesh, spec)
    cfg = RaggedA2AConfig(
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=3840,
        capacity_factor=1.5,
        route_factor=2.0,
        owner_combine=True,
        copies_per_rank=copies,
    )
    inputs_spec = RaggedA2AInputs(
        hidden_states=jax.ShapeDtypeStruct(
            (dp_size, tp_size, num_tokens, DEFAULT_HIDDEN),
            jnp.bfloat16,
            sharding=sharding,
        ),
        topk_weights=jax.ShapeDtypeStruct(
            (dp_size, tp_size, num_tokens, topk), jnp.bfloat16, sharding=sharding
        ),
        topk_ids=jax.ShapeDtypeStruct(
            (dp_size, tp_size, num_tokens, topk), jnp.int32, sharding=sharding
        ),
        experts_start=jax.ShapeDtypeStruct(
            (dp_size, tp_size, 1), jnp.int32, sharding=sharding
        ),
        replicas=jax.ShapeDtypeStruct(
            (dp_size, tp_size, 3, mesh_dims.ep_size * copies),
            jnp.int32,
            sharding=sharding,
        ),
        replica_plan=jax.ShapeDtypeStruct(
            (dp_size, tp_size, *REPLICA_PLAN_SHAPE), jnp.int32, sharding=sharding
        ),
    )
    weights_spec = RaggedA2AWeights(
        w1=jax.ShapeDtypeStruct(
            (dp_size, tp_size, local_experts, DEFAULT_HIDDEN, 2 * DEFAULT_INTER),
            jnp.float4_e2m1fn,
            sharding=sharding,
        ),
        w2=jax.ShapeDtypeStruct(
            (dp_size, tp_size, local_experts, DEFAULT_INTER, DEFAULT_HIDDEN),
            jnp.float4_e2m1fn,
            sharding=sharding,
        ),
        w1_scale=jax.ShapeDtypeStruct(
            (
                dp_size,
                tp_size,
                local_experts,
                DEFAULT_HIDDEN // block,
                1,
                2 * DEFAULT_INTER,
            ),
            jnp.float32,
            sharding=sharding,
        ),
        w2_scale=jax.ShapeDtypeStruct(
            (
                dp_size,
                tp_size,
                local_experts,
                DEFAULT_INTER // block,
                1,
                DEFAULT_HIDDEN,
            ),
            jnp.float32,
            sharding=sharding,
        ),
    )
    observed_flags: list[tuple[bool, bool, bool]] = []

    def _trace_body(
        loc_in: RaggedA2AInputs, loc_w: RaggedA2AWeights
    ) -> tuple[jax.Array, jax.Array]:
        """Trace ``_prepare_step`` and ``_execute_capacity_branch`` on abstract TPU."""
        unstacked_in = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_in)
        unstacked_w = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_w)
        step = _prepare_step(unstacked_in, unstacked_w, mesh_dims, cfg)
        observed_flags.append(
            (step.replica_fields, step.use_plan_kernel, step.balanced)
        )
        overflow, out = _execute_capacity_branch(step)
        return overflow[None, None], out[None, None]

    with caplog.at_level(logging.WARNING), use_abstract_mesh(tpu_mesh):
        mapped = jax.shard_map(
            _trace_body,
            mesh=tpu_mesh,
            in_specs=(spec, spec),
            out_specs=(spec, spec),
            check_vma=False,
        )
        ovf_spec, out_spec = jax.eval_shape(mapped, inputs_spec, weights_spec)

    assert ovf_spec.shape == (dp_size, tp_size)
    assert out_spec.shape == (dp_size, tp_size, num_tokens, DEFAULT_HIDDEN)
    assert observed_flags == [(True, True, False)]
    warnings = [
        rec.message for rec in caplog.records if "Ignoring replica_plan" in rec.message
    ]
    assert len(warnings) == 1


def test_capacity_overflow_isolates_send_recv_and_routes_cpu() -> None:
    """Verify ``capacity_overflow`` detects send_rows, recv_rows, and rank_routes."""
    mesh = RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=4)
    # 1. send_rows > rows ONLY.
    send_ids = jnp.array([[[0, 8], [-1, -1]], [[-1, -1], [-1, -1]]], dtype=jnp.int32)
    assert bool(capacity_overflow(send_ids, mesh, rows=1, routes=4))
    assert not bool(capacity_overflow(send_ids, mesh, rows=2, routes=4))

    # 2. recv_rows > rows ONLY.
    recv_ids = jnp.array([[[0, -1], [-1, -1]], [[1, -1], [-1, -1]]], dtype=jnp.int32)
    assert bool(capacity_overflow(recv_ids, mesh, rows=1, routes=4))
    assert not bool(capacity_overflow(recv_ids, mesh, rows=2, routes=4))

    # 3. rank_routes > routes ONLY.
    route_ids = jnp.array([[[0, 1], [-1, -1]], [[-1, -1], [-1, -1]]], dtype=jnp.int32)
    assert bool(capacity_overflow(route_ids, mesh, rows=2, routes=1))
    assert not bool(capacity_overflow(route_ids, mesh, rows=2, routes=2))


def _run_exchange_need_and_overflow_worker(
    dp_size: int, tp_size: int, topk: int
) -> None:
    """Run 8-device CPU checks for ``exchange_need`` and ``capacity_overflow``.

    Args:
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.
        topk: Active experts per token.
    """
    local = 8
    mesh_dims = RaggedA2AMesh(dp_size=dp_size, tp_size=tp_size, local_num_experts=local)
    ids, _ = _random_routing(
        np.random.default_rng(dp_size * 10 + topk),
        (dp_size, 12, topk),
        mesh_dims.ep_size * local,
        skew=False,
    )
    ids[0, -1, :] = -1
    for ep_rank in range(mesh_dims.ep_size):
        got_need = exchange_need(jnp.asarray(ids), jnp.int32(ep_rank), mesh_dims)
        np.testing.assert_array_equal(
            np.asarray(got_need), _need_reference(ids, ep_rank, mesh_dims)
        )
    mesh = _build_mesh(dp_size, tp_size)
    for rows, routes in [(4, 1000), (12, 1000), (24, 10), (24, 1000)]:

        def _body(
            gathered: jax.Array,
            *,
            row_cap: int = rows,
            route_cap: int = routes,
        ) -> jax.Array:
            """Check overflow uniformly on every mesh rank."""
            flag = capacity_overflow(
                gathered[0, 0], mesh_dims, rows=row_cap, routes=route_cap
            )
            return flag[None, None]

        got = jax.jit(
            jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=P(DP_AXIS, TP_AXIS),
                out_specs=P(DP_AXIS, TP_AXIS),
                check_vma=False,
            )
        )(
            jnp.broadcast_to(
                jnp.asarray(ids)[None, None], (dp_size, tp_size, *ids.shape)
            )
        )
        want = _overflow_reference(ids, mesh_dims, rows, routes)
        assert bool((np.asarray(got) == want).all())


@pytest.mark.parametrize(("dp_size", "tp_size"), [(2, 4), (4, 2), (8, 1)])
@pytest.mark.parametrize("topk", [2, 10])
def test_exchange_need_and_capacity_overflow_cpu(
    dp_size: int, tp_size: int, topk: int, cpu_8dev_pool: Pool | None
) -> None:
    """Verify ``exchange_need`` and ``capacity_overflow`` against NumPy references.

    Args:
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.
        topk: Active experts per token.
        cpu_8dev_pool: Optional 8-device CPU child pool.
    """
    if cpu_8dev_pool is None:
        _run_exchange_need_and_overflow_worker(dp_size, tp_size, topk)
    else:
        cpu_8dev_pool.apply_async(
            _run_exchange_need_and_overflow_worker, (dp_size, tp_size, topk)
        ).get(timeout=_CHILD_TIMEOUT_S)


def _run_gather_routing_worker(weight_dtype_name: str) -> None:
    """Verify ``gather_routing`` bitwise on CPU including OOB ID sanitization.

    Args:
        weight_dtype_name: ``"bfloat16"`` for packed DMA gather or ``"float32"``.
    """
    weight_dtype = jnp.bfloat16 if weight_dtype_name == "bfloat16" else jnp.float32
    mesh = _build_mesh(2, 1)
    rng = np.random.default_rng(7)
    ids = rng.integers(-1, 512, size=(2, 1, 6, _TOPK)).astype(np.int32)
    ids[0, 0, 1, 0] = 65536
    ids[1, 0, 2, 1] = 40000
    ids[1, 0, 3, 2] = -50000
    weights = rng.standard_normal((2, 1, 6, _TOPK)).astype(np.float32)
    weights[0, 0, 0, 0] = -0.0
    weights_j = jnp.asarray(weights, dtype=weight_dtype)
    rows = jnp.asarray([[[11, 0, 12, 5, 6, 13]]] * 2, dtype=jnp.int32)

    def _body(
        local_ids: jax.Array, local_w: jax.Array, row_sel: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Gather routing across DP and read selected rows."""
        routing = gather_routing(local_ids[0, 0], local_w[0, 0], interpret=True)
        got_ids, got_w = routing.read_routes(row_sel[0, 0])
        return routing.ids[None, None], got_ids[None, None], got_w[None, None]

    spec = P(DP_AXIS, TP_AXIS)
    gathered, got_ids, got_weights = jax.jit(
        jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=(spec, spec, spec),
            check_vma=False,
        )
    )(jnp.asarray(ids), weights_j, rows)
    gathered_np = np.asarray(gathered)
    got_ids_np = np.asarray(got_ids)
    got_bits = np.asarray(got_weights).view(np.uint8)
    expected_ids = ids[:, 0].copy()
    if weight_dtype == jnp.bfloat16:
        oob = (expected_ids < -(1 << ROUTE_ORDER_BITS)) | (expected_ids >= (1 << 15))
        expected_ids = np.where(oob, -1, expected_ids)
    flat_ids = expected_ids.reshape(_GATHER_TOTAL_ROWS, _TOPK)
    flat_bits = (
        np.asarray(weights_j)[:, 0].reshape(_GATHER_TOTAL_ROWS, _TOPK).view(np.uint8)
    )
    for rank in range(2):
        np.testing.assert_array_equal(gathered_np[rank, 0], expected_ids)
        for out_pos, row_idx in enumerate(np.asarray(rows[rank, 0])):
            if row_idx < _GATHER_TOTAL_ROWS:
                np.testing.assert_array_equal(
                    got_ids_np[rank, 0, out_pos], flat_ids[row_idx]
                )
                np.testing.assert_array_equal(
                    got_bits[rank, 0, out_pos], flat_bits[row_idx]
                )
            else:
                assert bool((got_ids_np[rank, 0, out_pos] == -1).all())
                assert bool((got_bits[rank, 0, out_pos] == 0).all())


@pytest.mark.parametrize("weight_dtype_name", ["bfloat16", "float32"])
def test_gather_routing_reads_rows_and_empty_slots_cpu(
    weight_dtype_name: str, cpu_8dev_pool: Pool | None
) -> None:
    """Verify ``gather_routing`` preserves weights, sanitizes OOB IDs, and fills slots.

    Args:
        weight_dtype_name: ``"bfloat16"`` for packed DMA or ``"float32"`` fallback.
        cpu_8dev_pool: Optional 8-device CPU child pool.
    """
    if cpu_8dev_pool is None:
        _run_gather_routing_worker(weight_dtype_name)
    else:
        cpu_8dev_pool.apply_async(_run_gather_routing_worker, (weight_dtype_name,)).get(
            timeout=_CHILD_TIMEOUT_S
        )


def _run_owner_tp_sum_worker(tp_size: int, num_tokens: int) -> None:
    """Verify ``owner_tp_sum`` matches host float32 rank-order reduction.

    Args:
        tp_size: TP axis size (1, 2, or 4).
        num_tokens: Tokens per engine (including non-multiples of ``tp_size``).
    """
    dp_size = 2
    mesh = _build_mesh(dp_size, tp_size)
    rng = np.random.default_rng(tp_size * 100 + num_tokens)
    partial_np = (rng.standard_normal((dp_size, tp_size, num_tokens, 64)) / 4).astype(
        np.float32
    )
    partial_bf16 = jnp.asarray(partial_np, dtype=jnp.bfloat16)

    def _body(local_partial: jax.Array) -> jax.Array:
        """Reduce partial across TP ranks."""
        return owner_tp_sum(local_partial[0, 0], tp_size=tp_size)[None, None]

    spec = P(DP_AXIS, TP_AXIS)
    got = np.asarray(
        jax.jit(
            jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=spec,
                out_specs=spec,
                check_vma=False,
            )
        )(partial_bf16)
    )
    partial_host = np.asarray(partial_bf16)
    acc = partial_host[:, 0].astype(np.float32)
    for rank in range(1, tp_size):
        acc = acc + partial_host[:, rank].astype(np.float32)
    want = np.asarray(jnp.asarray(acc, dtype=jnp.bfloat16))
    for rank in range(tp_size):
        np.testing.assert_array_equal(
            got[:, rank].view(np.uint16), want.view(np.uint16)
        )

    if tp_size > 1:

        def _bad_tp_body(local_partial: jax.Array) -> jax.Array:
            """Call owner_tp_sum with mismatched tp_size."""
            return owner_tp_sum(local_partial[0, 0], tp_size=tp_size + 1)[None, None]

        with pytest.raises(ValueError, match="disagrees with TP axis"):
            jax.jit(
                jax.shard_map(
                    _bad_tp_body,
                    mesh=mesh,
                    in_specs=spec,
                    out_specs=spec,
                    check_vma=False,
                )
            )(partial_bf16)


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("num_tokens", [1, 7, 13, 24])
def test_owner_tp_sum_matches_host_reference_cpu(
    tp_size: int, num_tokens: int, cpu_8dev_pool: Pool | None
) -> None:
    """Verify ``owner_tp_sum`` handles TP1, TP2, TP4, and odd token counts bitwise.

    Args:
        tp_size: TP group size.
        num_tokens: Engine token count.
        cpu_8dev_pool: Optional 8-device CPU child pool.
    """
    if cpu_8dev_pool is None:
        _run_owner_tp_sum_worker(tp_size, num_tokens)
    else:
        cpu_8dev_pool.apply_async(_run_owner_tp_sum_worker, (tp_size, num_tokens)).get(
            timeout=_CHILD_TIMEOUT_S
        )


def _route_plan_numpy_ref(
    ids: np.ndarray,
    in_row: np.ndarray,
    dest_member: np.ndarray,
    dest_row: np.ndarray,
    spec: tuple[int, int, int, int, np.ndarray | None, bool],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute independent pure-NumPy host reference for ``route_plan``.

    Args:
        ids: Gathered expert IDs ``[dp, S, K]``.
        in_row: Receive row indices ``[dp, S]``.
        dest_member: Destination EP member per token ``[dp, S]``.
        dest_row: Destination receive row per route ``[K, dp, S]``.
        spec: Tuple ``(experts_start, local_num_experts, rows, routes,
            gathered_weights_or_none, wide_stable_order)``.

    Returns:
        Tuple ``(token_sorted, group_sizes, dest_member_sorted, dest_row_sorted)``.
    """
    experts_start, local_experts, rows, route_cap, weights_f32, wide_order = spec
    dp_size, num_tokens, topk = ids.shape
    entries: list[tuple[tuple[int, ...], int, int, int, int]] = []
    for src in range(dp_size):
        for tok in range(num_tokens):
            for k_idx in range(topk):
                local_e = int(ids[src, tok, k_idx]) - experts_start
                if not (0 <= local_e < local_experts):
                    continue
                if weights_f32 is not None:
                    raw_w = float(weights_f32[src, tok, k_idx])
                    if not np.isfinite(raw_w) or raw_w == 0.0:
                        continue
                row_val = int(in_row[src, tok])
                mem_val = int(dest_member[src, tok])
                drow_val = int(dest_row[k_idx, src, tok])
                if wide_order:
                    sort_key: tuple[int, ...] = (
                        local_e,
                        (src * num_tokens + tok) * topk + k_idx,
                    )
                else:
                    sort_key = (local_e, row_val, mem_val, drow_val)
                entries.append((sort_key, local_e, row_val, mem_val, drow_val))
    entries.sort(key=lambda item: item[0])
    kept = entries[:route_cap]
    group_sizes = np.zeros((local_experts,), dtype=np.int32)
    token_sorted = np.full((route_cap,), rows, dtype=np.int32)
    member_sorted = np.zeros((route_cap,), dtype=np.int32)
    drow_sorted = np.zeros((route_cap,), dtype=np.int32)
    for out_idx, (_, local_e, row_val, mem_val, drow_val) in enumerate(kept):
        group_sizes[local_e] += 1
        token_sorted[out_idx] = row_val
        member_sorted[out_idx] = mem_val
        drow_sorted[out_idx] = drow_val
    return token_sorted, group_sizes, member_sorted, drow_sorted


def _check_rank_route_plan(
    ep_rank: int,
    ids: np.ndarray,
    w_bf16: jax.Array,
    mesh: RaggedA2AMesh,
    case: _RoutePlanCase,
) -> None:
    """Compare ``route_plan`` against the pure-NumPy host reference on one EP rank.

    Args:
        ep_rank: Target EP rank index.
        ids: Gathered expert IDs ``[dp, S, K]``.
        w_bf16: Gathered bf16 routing weights ``[dp, S, K]``.
        mesh: Static mesh dimensions.
        case: Route plan case parameters.
    """
    gathered = jnp.asarray(ids)
    dests = functools.partial(owner_dests, mesh=mesh)
    dp_pos = ep_rank // case.tp_size
    need = np.asarray(exchange_need(gathered, jnp.int32(ep_rank), mesh))
    need_in = need[:, :, dp_pos]
    in_row = np.zeros((case.dp_size, case.num_tokens), dtype=np.int32)
    if case.capacity:
        got_rows = [
            (src, tok)
            for src in range(case.dp_size)
            for tok in range(case.num_tokens)
            if need_in[src, tok]
        ]
        rows = max(len(got_rows) + 4, 1)
        for pos, (src, tok) in enumerate(got_rows):
            in_row[src, tok] = pos
    else:
        rows = case.dp_size * case.num_tokens
        for src in range(case.dp_size):
            prefix = np.cumsum(need_in[src]) - 1
            for tok in range(case.num_tokens):
                in_row[src, tok] = src * case.num_tokens + prefix[tok]

    local_lo = ep_rank * case.local_num_experts
    local_hi = local_lo + case.local_num_experts
    num_local = int(((ids >= local_lo) & (ids < local_hi)).sum())
    route_cap = min(
        max(rows * case.topk if not case.capacity else num_local + 8, 1),
        gathered.size,
    )
    experts_start = jnp.asarray([local_lo], dtype=jnp.int32)
    dest_member, dest_row, _, _ = owner_dests(jnp.moveaxis(gathered, -1, 0), mesh)
    want_tok, want_gs, want_mem, want_drow = _route_plan_numpy_ref(
        ids,
        in_row,
        np.asarray(dest_member),
        np.asarray(dest_row),
        (
            local_lo,
            case.local_num_experts,
            rows,
            route_cap,
            np.asarray(w_bf16.astype(jnp.float32)) if case.padded else None,
            False,
        ),
    )
    got = route_plan(
        RoutePlanInputs(
            gathered_ids=gathered,
            in_row=jnp.asarray(in_row),
            fits=jnp.bool_(1),
            experts_start=experts_start,
            gathered_weights=w_bf16 if case.padded else None,
        ),
        RoutePlanConfig(
            local_num_experts=case.local_num_experts,
            rows=rows,
            routes=route_cap,
            dests=dests,
        ),
    )
    np.testing.assert_array_equal(np.asarray(got.group_sizes), want_gs)
    active = int(want_gs.sum())
    np.testing.assert_array_equal(
        np.asarray(got.token_sorted)[:active], want_tok[:active]
    )
    np.testing.assert_array_equal(
        np.asarray(got.dest_member)[:active], want_mem[:active]
    )
    np.testing.assert_array_equal(np.asarray(got.dest_row)[:active], want_drow[:active])
    assert bool((np.asarray(got.token_sorted)[active:] == rows).all())


@pytest.mark.parametrize(
    "case",
    [
        _RoutePlanCase(4, 2, 24, 8, 2, skew=True, padded=True, capacity=True),
        _RoutePlanCase(8, 1, 13, 8, 10, skew=False, padded=True, capacity=True),
        _RoutePlanCase(2, 4, 32, 16, 10, skew=False, padded=False, capacity=False),
    ],
)
def test_route_plan_matches_host_reference_cpu(case: _RoutePlanCase) -> None:
    """Verify ``route_plan`` agrees with the host reference and caps routes cleanly.

    Args:
        case: Mesh, batch, skew, padding, and capacity configuration.
    """
    rng = np.random.default_rng(case.dp_size * 100 + case.num_tokens + int(case.skew))
    mesh = RaggedA2AMesh(
        dp_size=case.dp_size,
        tp_size=case.tp_size,
        local_num_experts=case.local_num_experts,
    )
    ids, weights = _random_routing(
        rng,
        (case.dp_size, case.num_tokens, case.topk),
        mesh.ep_size * case.local_num_experts,
        skew=case.skew,
    )
    ids[0, 1, case.topk - 1] = -1
    if case.padded:
        weights[:, -2:] = 0.0
        weights[1, 0, case.topk - 1] = np.nan
    w_bf16 = jnp.asarray(weights, dtype=jnp.bfloat16)
    gathered = jnp.asarray(ids)
    dests = functools.partial(owner_dests, mesh=mesh)

    for ep_rank in range(mesh.ep_size):
        _check_rank_route_plan(ep_rank, ids, w_bf16, mesh, case)

    empty_plan = route_plan(
        RoutePlanInputs(
            gathered_ids=gathered,
            in_row=jnp.zeros((case.dp_size, case.num_tokens), dtype=jnp.int32),
            fits=jnp.bool_(0),
            experts_start=jnp.asarray([0], dtype=jnp.int32),
        ),
        RoutePlanConfig(
            local_num_experts=case.local_num_experts,
            rows=_EMPTY_PLAN_ROWS,
            routes=32,
            dests=dests,
        ),
    )
    assert int(np.asarray(empty_plan.group_sizes).sum()) == 0
    assert bool((np.asarray(empty_plan.token_sorted) == _EMPTY_PLAN_ROWS).all())

    # Normal fp32 weight (1e-8) underflows float16 to 0, yet must stay nonzero
    # in owner_remote_routes to match route_plan's pre-cast check; NaN and 0.0
    # must be dropped.
    tiny_w = jnp.array(
        [[1e-8, 1e-8], [0.5, 1e-8], [0.5, 0.0], [1e-8, np.nan]],
        dtype=jnp.float32,
    )
    tiny_ids = jnp.array([[8, 9], [0, 8], [1, 8], [-1, 8]], dtype=jnp.int32)
    tiny_mesh = RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=4)
    got_remote = owner_remote_routes(
        tiny_ids,
        tiny_w,
        tiny_ids,
        jnp.int32(0),
        OwnerRouteConfig(mesh=tiny_mesh, dtype=jnp.float16, skip_padded_tokens=True),
    )
    assert int(got_remote) == _TINY_WEIGHT_REMOTE_COUNT


@pytest.mark.parametrize(
    ("rows", "total_members", "recv_rows"),
    [
        # expert_bits=5 + token_bits=12 + member_bits=8 + row_bits=9 = 34 > 31
        # payload_bits = 13 + 8 + 9 = 30 <= 31 (payload-packed branch)
        (1 << 12, 1 << 8, 1 << 9),
        # expert_bits=5 + token_bits=16 + member_bits=8 + row_bits=10 = 39 > 31
        # payload_bits = 17 + 8 + 10 = 35 > 31 (4-tuple sort branch)
        (1 << 16, 1 << 8, 1 << 10),
    ],
)
def test_route_plan_wide_payload_and_tuple_sort_cpu(
    rows: int, total_members: int, recv_rows: int
) -> None:
    """Verify both ``_route_plan_wide`` sort branches match the host reference.

    Args:
        rows: Nominal row capacity controlling ``token_bits``.
        total_members: Nominal member capacity controlling ``member_bits``.
        recv_rows: Nominal receive row capacity controlling ``row_bits``.
    """
    dp_size, num_tokens, topk, local_experts = 2, 4, 2, 16
    rng = np.random.default_rng(rows + recv_rows)
    ids = rng.integers(0, local_experts * 2, size=(dp_size, num_tokens, topk)).astype(
        np.int32
    )
    ids[0, 0, 1] = -1
    in_row = jnp.arange(dp_size * num_tokens, dtype=jnp.int32).reshape(
        dp_size, num_tokens
    )
    member_table = jnp.asarray([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=jnp.int32)
    row_table = jnp.arange(topk * dp_size * num_tokens, dtype=jnp.int32).reshape(
        topk, dp_size, num_tokens
    )

    def _wide_dests(
        _ids_k: jax.Array,
    ) -> tuple[jax.Array, jax.Array, int, int]:
        """Return wide nominal destination bounds to trigger ``_route_plan_wide``."""
        return member_table, row_table, total_members, recv_rows

    got = route_plan(
        RoutePlanInputs(
            gathered_ids=jnp.asarray(ids),
            in_row=in_row,
            fits=jnp.bool_(1),
            experts_start=jnp.asarray([0], dtype=jnp.int32),
        ),
        RoutePlanConfig(
            local_num_experts=local_experts,
            rows=rows,
            routes=dp_size * num_tokens * topk,
            dests=_wide_dests,
        ),
    )
    want_tok, want_gs, want_mem, want_drow = _route_plan_numpy_ref(
        ids,
        np.asarray(in_row),
        np.asarray(member_table),
        np.asarray(row_table),
        (0, local_experts, rows, dp_size * num_tokens * topk, None, True),
    )
    active = int(want_gs.sum())
    np.testing.assert_array_equal(np.asarray(got.group_sizes), want_gs)
    np.testing.assert_array_equal(
        np.asarray(got.token_sorted)[:active], want_tok[:active]
    )
    np.testing.assert_array_equal(
        np.asarray(got.dest_member)[:active], want_mem[:active]
    )
    np.testing.assert_array_equal(np.asarray(got.dest_row)[:active], want_drow[:active])
    assert bool((np.asarray(got.token_sorted)[active:] == rows).all())


def test_replica_fallback_warning_logged_once_cpu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify supplying ``replicas`` when capacity scatter is inactive warns once.

    Args:
        caplog: Pytest log capture fixture.
    """
    # Use a distinct (mesh, hidden_shape) tuple isolated from other tests so
    # warning_once deduplication has zero cross-test ordering dependence.
    mesh = RaggedA2AMesh(dp_size=2, tp_size=2, local_num_experts=7)
    replicas, _ = _build_replica_fixture(4, 6, 1)
    weights = RaggedA2AWeights(
        w1=jnp.zeros((7, 384, 256), dtype=jnp.bfloat16),
        w2=jnp.zeros((7, 128, 384), dtype=jnp.bfloat16),
    )
    inputs = RaggedA2AInputs(
        hidden_states=jnp.zeros((5, 384), dtype=jnp.bfloat16),
        topk_weights=jnp.ones((5, 2), dtype=jnp.bfloat16),
        topk_ids=jnp.zeros((5, 2), dtype=jnp.int32),
        experts_start=jnp.zeros((1,), dtype=jnp.int32),
        replicas=jnp.asarray(replicas),
    )
    cfg = RaggedA2AConfig(
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=64,
        owner_combine=True,
        copies_per_rank=1,
    )
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            with pytest.raises(NameError, match=DP_AXIS):
                ragged_a2a_moe_local(inputs, weights, mesh=mesh, config=cfg)
    warnings = [
        rec.message for rec in caplog.records if "Ignoring replicas" in rec.message
    ]
    assert len(warnings) == 1


@pytest.mark.multichip
@pytest.mark.parametrize(
    "layout",
    [
        _ParityLayout(2, 1, 64, 1, owner_combine=False),
        _ParityLayout(2, 2, 24, 2, owner_combine=True),
        _ParityLayout(4, 2, 24, 2, owner_combine=True),
        _ParityLayout(4, 2, 24, 2, owner_combine=False),
    ],
)
def test_ragged_a2a_moe_fit_and_overflow_fallback_parity(
    layout: _ParityLayout,
) -> None:
    """Verify fit and forced-overflow capacity steps match full exchange bitwise.

    Tests ``DP2 x TP1``, ``DP2 x TP2``, and ``DP4 x TP2`` through one compiled
    program on TPU, verifying fit and forced-overflow equality against both the
    full-size exchange and the all-gather reference.

    Args:
        layout: Mesh shape, token count, top-k, and combine mode.
    """
    needed = layout.dp_size * layout.tp_size
    devices = require_tpu_devices(needed)
    mesh = Mesh(
        np.asarray(devices).reshape(layout.dp_size, layout.tp_size), (DP_AXIS, TP_AXIS)
    )
    num_experts = needed * 8
    inputs, weights = make_fp4_sharded_inputs(
        ShardedFixtureSpec(
            dp_size=layout.dp_size,
            tp_size=layout.tp_size,
            num_tokens=layout.num_tokens,
            num_experts=num_experts,
            topk=layout.topk,
        )
    )
    threshold = resolve_onehot_permute_threshold(
        layout.dp_size * layout.num_tokens * layout.topk
    )
    full_cfg = RaggedA2AConfig(
        topk=layout.topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        owner_combine=layout.owner_combine,
    )
    cap_cfg = dataclasses.replace(full_cfg, capacity_factor=1.5, route_factor=2.0)
    mesh_dims = RaggedA2AMesh(layout.dp_size, layout.tp_size, 8)
    rows, routes = exchange_capacity(mesh_dims, layout.num_tokens, cap_cfg)
    assert rows < layout.dp_size * layout.num_tokens

    full_run = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, config=full_cfg))
    cap_run = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, config=cap_cfg))
    if layout.owner_combine:
        assert "gmm_v2_mlp_scatter" in cap_run.lower(inputs, weights).as_text()

    def _capacity_overflow_device(
        loc_in: RaggedA2AInputs, loc_w: RaggedA2AWeights
    ) -> jax.Array:
        """Return per-rank device overflow flag from the capacity branch."""
        local_in = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_in)
        local_w = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_w)
        step = _prepare_step(local_in, local_w, mesh_dims, cap_cfg)
        overflow_flag, _ = _execute_capacity_branch(step)
        return jnp.asarray(overflow_flag, dtype=jnp.bool_)[None, None]

    spec = P(DP_AXIS, TP_AXIS)
    dev_overflow_run = jax.jit(
        jax.shard_map(
            _capacity_overflow_device,
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=spec,
            check_vma=False,
        )
    )
    for forced_overflow in (False, True):
        step_inputs = inputs
        if forced_overflow:
            hot_ids = jnp.broadcast_to(
                jnp.arange(layout.topk, dtype=jnp.int32), inputs.topk_ids.shape
            )
            step_inputs = dataclasses.replace(inputs, topk_ids=hot_ids)
        gathered = np.asarray(step_inputs.topk_ids[:, 0])
        assert _overflow_reference(gathered, mesh_dims, rows, routes) == forced_overflow
        dev_overflow = np.asarray(dev_overflow_run(step_inputs, weights))
        assert bool(dev_overflow.any()) == forced_overflow
        assert bool(dev_overflow.all()) == forced_overflow
        full_out = np.asarray(full_run(step_inputs, weights))
        cap_out = np.asarray(cap_run(step_inputs, weights))
        ref_out = allgather_reference(step_inputs, weights, mesh, full_cfg)
        assert np.isfinite(cap_out.astype(np.float32)).all()
        assert float(np.abs(full_out.astype(np.float32)).max()) > 0.0
        np.testing.assert_array_equal(cap_out.view(np.uint16), full_out.view(np.uint16))
        np.testing.assert_allclose(
            cap_out.astype(np.float32),
            ref_out.astype(np.float32),
            rtol=_BF16_TOL,
            atol=_BF16_TOL,
        )


def _expand_weights_with_replicas(
    weights: RaggedA2AWeights,
    slot_to_primary: np.ndarray,
    dp_size: int,
    tp_size: int,
) -> RaggedA2AWeights:
    """Gather global primary weights into physical slots including copy slots.

    Args:
        weights: Primary-only sharded weights ``[dp, tp, primary_per_rank, ...]``.
        slot_to_primary: Mapping ``[ep_size * slots_per_rank] -> primary_id``.
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.

    Returns:
        Expanded sharded weights ``[dp, tp, slots_per_rank, ...]``.
    """
    ep_size = dp_size * tp_size
    slots_per_rank = slot_to_primary.shape[0] // ep_size
    idx = jnp.asarray(slot_to_primary, dtype=jnp.int32)

    def _gather(arr: jax.Array) -> jax.Array:
        """Flatten primary experts, index by physical slot map, and re-shard."""
        flat = arr.reshape(-1, *arr.shape[3:])
        return flat[idx].reshape(dp_size, tp_size, slots_per_rank, *arr.shape[3:])

    return RaggedA2AWeights(
        w1=_gather(weights.w1),
        w2=_gather(weights.w2),
        w1_scale=None if weights.w1_scale is None else _gather(weights.w1_scale),
        w2_scale=None if weights.w2_scale is None else _gather(weights.w2_scale),
    )


@pytest.mark.multichip
@pytest.mark.parametrize(
    "case",
    [
        _ReplicaCase(4, 2, 24, 1, use_shared=True),
        _ReplicaCase(4, 2, 24, 2, use_shared=False),
        _ReplicaCase(2, 4, 24, 1, use_shared=True),
    ],
)
def test_ragged_a2a_replica_balance_bitwise_invariance(case: _ReplicaCase) -> None:
    """Verify replica-balanced outputs are bitwise identical to primary-only outputs.

    Tests primary-space router IDs remapped via ``copies_per_rank`` with
    ``replica_plan_table`` per-step bisection balancing across fit and
    forced-overflow steps, asserting lowered HLO retains ``exchange_plan``,
    ``-balanced``, and ``gmm_v2_mlp_scatter``.

    Args:
        case: Mesh shape, token count, copy count, and shared-expert flag.
    """
    ep_size = case.dp_size * case.tp_size
    devices = require_tpu_devices(ep_size)
    mesh = Mesh(
        np.asarray(devices).reshape(case.dp_size, case.tp_size), (DP_AXIS, TP_AXIS)
    )
    primary_per_rank = 8
    slots_per_rank = primary_per_rank + case.copies_per_rank
    base_inputs, base_weights = make_fp4_sharded_inputs(
        ShardedFixtureSpec(
            dp_size=case.dp_size,
            tp_size=case.tp_size,
            num_tokens=case.num_tokens,
            num_experts=ep_size * primary_per_rank,
            topk=2,
            skew=False,
            use_shared=case.use_shared,
            seed=5,
        )
    )

    threshold = resolve_onehot_permute_threshold(case.dp_size * case.num_tokens * 2)
    base_cfg = RaggedA2AConfig(
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        capacity_factor=1.5,
        route_factor=2.0,
        owner_combine=True,
    )
    rep_cfg = dataclasses.replace(base_cfg, copies_per_rank=case.copies_per_rank)
    rep_mesh = RaggedA2AMesh(case.dp_size, case.tp_size, slots_per_rank)
    rows, routes = exchange_capacity(rep_mesh, case.num_tokens, rep_cfg)
    assert rows < case.dp_size * case.num_tokens

    table_np, slot_to_primary = _build_replica_fixture(
        ep_size, primary_per_rank, case.copies_per_rank
    )
    plan_np = replica_plan_table(
        table_np, slots_per_rank=slots_per_rank, ep_size=ep_size
    )
    rep_weights = _expand_weights_with_replicas(
        base_weights, slot_to_primary, case.dp_size, case.tp_size
    )
    rep_table = jnp.broadcast_to(
        jnp.asarray(table_np)[None, None], (case.dp_size, case.tp_size, *table_np.shape)
    )
    rep_plan = jnp.broadcast_to(
        jnp.asarray(plan_np)[None, None], (case.dp_size, case.tp_size, *plan_np.shape)
    )
    rep_experts_start = (jnp.arange(ep_size, dtype=jnp.int32) * slots_per_rank).reshape(
        case.dp_size, case.tp_size, 1
    )

    base_run = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, config=base_cfg))
    prim_space_run = jax.jit(
        functools.partial(ragged_a2a_moe, mesh=mesh, config=rep_cfg)
    )

    rep_in_fit = dataclasses.replace(
        base_inputs,
        experts_start=rep_experts_start,
        replicas=rep_table,
        replica_plan=rep_plan,
    )
    lowered_text = prim_space_run.lower(rep_in_fit, rep_weights).as_text()
    assert "exchange_plan" in lowered_text
    assert "-balanced" in lowered_text
    assert "gmm_v2_mlp_scatter" in lowered_text

    for forced_overflow in (False, True):
        step_base = base_inputs
        if forced_overflow:
            hot = jnp.broadcast_to(
                jnp.asarray([0, 1], dtype=jnp.int32), base_inputs.topk_ids.shape
            )
            step_base = dataclasses.replace(base_inputs, topk_ids=hot)
        phys_ids = primary_to_physical_slots(
            step_base.topk_ids[:, 0],
            primary_per_rank=primary_per_rank,
            copies_per_rank=case.copies_per_rank,
        )
        assert (
            bool(capacity_overflow(phys_ids, rep_mesh, rows=rows, routes=routes))
            == forced_overflow
        )
        want = np.asarray(base_run(step_base, base_weights))
        assert float(np.abs(want.astype(np.float32)).max()) > 0.0

        rep_in_prim = dataclasses.replace(
            step_base,
            experts_start=rep_experts_start,
            replicas=rep_table,
            replica_plan=rep_plan,
        )
        got_prim = np.asarray(prim_space_run(rep_in_prim, rep_weights))
        np.testing.assert_array_equal(got_prim.view(np.uint16), want.view(np.uint16))
        if not forced_overflow:
            assert rep_weights.w2_scale is not None
            perturbed_weights = dataclasses.replace(
                rep_weights,
                w2_scale=rep_weights.w2_scale.at[:, :, primary_per_rank:].mul(-2.0),
            )
            perturbed = np.asarray(prim_space_run(rep_in_prim, perturbed_weights))
            assert not np.array_equal(perturbed.view(np.uint16), want.view(np.uint16))


@pytest.mark.multichip
def test_ragged_a2a_static_replicas_without_replica_plan() -> None:
    """Verify static ``serving_slots`` replica path (``replica_plan=None``) parity."""
    dp_size, tp_size, num_tokens, primary_per_rank, copies = 4, 2, 24, 8, 1
    ep_size = dp_size * tp_size
    slots_per_rank = primary_per_rank + copies
    devices = require_tpu_devices(ep_size)
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    base_inputs, base_weights = make_fp4_sharded_inputs(
        ShardedFixtureSpec(
            dp_size=dp_size,
            tp_size=tp_size,
            num_tokens=num_tokens,
            num_experts=ep_size * primary_per_rank,
            topk=2,
            skew=False,
            seed=11,
        )
    )
    threshold = resolve_onehot_permute_threshold(dp_size * num_tokens * 2)
    base_cfg = RaggedA2AConfig(
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        capacity_factor=1.5,
        route_factor=2.0,
        owner_combine=True,
    )
    rep_cfg = dataclasses.replace(base_cfg, copies_per_rank=copies)
    rep_mesh = RaggedA2AMesh(dp_size, tp_size, slots_per_rank)
    rows, routes = exchange_capacity(rep_mesh, num_tokens, rep_cfg)
    assert rows < dp_size * num_tokens

    table_np, slot_to_primary = _build_replica_fixture(
        ep_size, primary_per_rank, copies
    )
    rep_weights = _expand_weights_with_replicas(
        base_weights, slot_to_primary, dp_size, tp_size
    )
    rep_table = jnp.broadcast_to(
        jnp.asarray(table_np)[None, None], (dp_size, tp_size, *table_np.shape)
    )
    rep_experts_start = (jnp.arange(ep_size, dtype=jnp.int32) * slots_per_rank).reshape(
        dp_size, tp_size, 1
    )

    base_run = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, config=base_cfg))
    static_rep_run = jax.jit(
        functools.partial(ragged_a2a_moe, mesh=mesh, config=rep_cfg)
    )
    rep_in_probe = dataclasses.replace(
        base_inputs,
        experts_start=rep_experts_start,
        replicas=rep_table,
        replica_plan=None,
    )
    lowered_static = static_rep_run.lower(rep_in_probe, rep_weights).as_text()
    assert "exchange_plan" in lowered_static
    assert "-balanced" not in lowered_static
    assert "gmm_v2_mlp_scatter" in lowered_static
    for forced_overflow in (False, True):
        step_base = base_inputs
        if forced_overflow:
            hot = jnp.broadcast_to(
                jnp.asarray([0, 1], dtype=jnp.int32), base_inputs.topk_ids.shape
            )
            step_base = dataclasses.replace(base_inputs, topk_ids=hot)
        phys_ids = primary_to_physical_slots(
            step_base.topk_ids[:, 0],
            primary_per_rank=primary_per_rank,
            copies_per_rank=copies,
        )
        served = serving_slots(phys_ids, jnp.asarray(table_np))
        assert (
            bool(capacity_overflow(served, rep_mesh, rows=rows, routes=routes))
            == forced_overflow
        )
        want = np.asarray(base_run(step_base, base_weights))
        rep_in = dataclasses.replace(
            step_base,
            experts_start=rep_experts_start,
            replicas=rep_table,
            replica_plan=None,
        )
        got = np.asarray(static_rep_run(rep_in, rep_weights))
        np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
        if not forced_overflow:
            assert rep_weights.w2_scale is not None
            perturbed_weights = dataclasses.replace(
                rep_weights,
                w2_scale=rep_weights.w2_scale.at[:, :, primary_per_rank:].mul(-2.0),
            )
            perturbed = np.asarray(static_rep_run(rep_in, perturbed_weights))
            assert not np.array_equal(perturbed.view(np.uint16), want.view(np.uint16))
