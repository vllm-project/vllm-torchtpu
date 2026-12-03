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
"""Standalone tests for exchange_plan and per-step replica balancing."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.megablox.exchange_plan import (
    _BISECT_STEPS,
    _GROUP_ROW_OFFSET,
    _HELD_ROW_OFFSET,
    _INST_SLOT_ROW_OFFSET,
    _KEY_BITS,
    _KEY_PRIMARY_MUL,
    _KEY_SHIFT_PRE,
    _KEY_TOTAL_MUL,
    _PLAN_SLOTS,
    _RANK_INSTANCES,
    _SPLIT_ROUNDS,
    REPLICA_GROUPS,
    REPLICA_INSTANCES,
    REPLICA_PLAN_SHAPE,
    ExchangePlan,
    ExchangePlanConfig,
    ExchangePlanGeometry,
    exchange_plan,
    exchange_plan_supported,
    max_packed_slots,
    replica_plan_table,
)

_TOPK = 10
_ORDER_BITS = 4
_KEY_MASK = (1 << _KEY_BITS) - 1


def _require_tpu() -> None:
    """Fail if the active JAX backend is not TPU."""
    backend = jax.default_backend()
    if backend != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {backend}.")


class _PlanReference(NamedTuple):
    """Pure-NumPy expected values for every ``ExchangePlan`` output."""

    overflow: bool
    send_start: np.ndarray
    send_sizes: np.ndarray
    send_landing: np.ndarray
    recv_sizes: np.ndarray
    need_in: np.ndarray
    in_row: np.ndarray
    send_index: np.ndarray
    count: int
    src_rows: int


def _max_send_rows(target_rank: np.ndarray, num_members: int, tp_size: int) -> int:
    """Compute maximum rows sent by any DP member to any TP column.

    Args:
        target_rank: Target EP rank per ``[D, S, K]`` route (-1 for unrouted).
        num_members: DP group size.
        tp_size: Tensor-parallel size per DP member.

    Returns:
        Maximum send buffer rows required across all members and TP columns.
    """
    worst = 0
    for member in range(num_members):
        for col_idx in range(tp_size):
            sent = sum(
                int((target_rank[member] == dst * tp_size + col_idx).any(axis=1).sum())
                for dst in range(num_members)
            )
            worst = max(worst, sent)
    return worst


def _numpy_exchange_plan_reference(
    words: np.ndarray,
    ep_rank: int,
    config: ExchangePlanConfig,
) -> _PlanReference:
    """Compute independent pure-NumPy reference for exchange_plan outputs.

    Args:
        words: Gathered routing words ``[D, K, S]`` int32.
        ep_rank: Target EP rank index.
        config: Static exchange geometry and capacity parameters.

    Returns:
        ``_PlanReference`` with expected plan arrays and scalars.
    """
    num_members, _topk, num_tokens = words.shape
    raw_ids = np.swapaxes(words, 1, 2).astype(np.int64) >> 16
    ids = (
        np.where(raw_ids >= 0, raw_ids >> config.order_bits, -1)
        if config.order_bits
        else raw_ids
    )

    tp_size = config.tp_size
    slots_per_rank = config.slots_per_rank
    rows = config.rows
    routes = config.routes
    num_ranks = num_members * tp_size
    num_slots = num_ranks * slots_per_rank
    valid = (ids >= 0) & (ids < num_slots)
    target_rank = np.where(valid, ids // slots_per_rank, -1)

    # Check global capacity across every EP rank: sent rows per TP column,
    # received unique tokens, and received routes.
    max_send_rows = _max_send_rows(target_rank, num_members, tp_size)
    max_recv_rows = 0
    max_recv_routes = 0
    for rank in range(num_ranks):
        hits = target_rank == rank
        recv_routes_r = int(hits.sum())
        recv_rows_r = int(hits.any(axis=2).sum())
        max_recv_routes = max(max_recv_routes, recv_routes_r)
        max_recv_rows = max(max_recv_rows, recv_rows_r)
    overflow = (
        (max_send_rows > rows) or (max_recv_rows > rows) or (max_recv_routes > routes)
    )
    fits = not overflow

    # Target DP member for every route in this TP column.
    col = ep_rank % tp_size
    dp_pos = ep_rank // tp_size
    in_col = valid & ((target_rank % tp_size) == col)
    member_id = np.where(in_col, target_rank // tp_size, -1)

    need = np.zeros((num_members, num_tokens, num_members), dtype=bool)
    for dst in range(num_members):
        need[:, :, dst] = (member_id == dst).any(axis=2) & fits

    need_any = need[dp_pos]
    need_in = need[:, :, dp_pos]
    counts = need.sum(axis=1, dtype=np.int32)
    send_sizes = need_any.sum(axis=0, dtype=np.int32)
    send_start = np.concatenate([[0], np.cumsum(send_sizes)[:-1]]).astype(np.int32)
    send_landing = counts[:dp_pos].sum(axis=0, dtype=np.int32)
    recv_sizes = need_in.sum(axis=1, dtype=np.int32)
    recv_start = np.concatenate([[0], np.cumsum(recv_sizes)[:-1]]).astype(np.int32)
    in_row = recv_start[:, None] + np.cumsum(need_in, axis=1, dtype=np.int32) - 1

    # Local send index matches out_row regardless of overflow flag (unmasked need_any).
    need_any_raw = np.zeros((num_tokens, num_members), dtype=bool)
    for dst in range(num_members):
        need_any_raw[:, dst] = (member_id[dp_pos] == dst).any(axis=1)
    raw_sizes = need_any_raw.sum(axis=0, dtype=np.int32)
    raw_start = np.concatenate([[0], np.cumsum(raw_sizes)[:-1]]).astype(np.int32)
    out_row = np.where(
        need_any_raw,
        raw_start[None, :] + np.cumsum(need_any_raw, axis=0, dtype=np.int32) - 1,
        rows,
    )
    send_index = np.zeros(rows, dtype=np.int32)
    for tok_idx in range(num_tokens):
        for dst in range(num_members):
            pos = int(out_row[tok_idx, dst])
            if need_any_raw[tok_idx, dst] and pos < rows:
                send_index[pos] = tok_idx
    valid_pos = out_row[need_any_raw & (out_row < rows)]
    count = int(valid_pos.max()) + 1 if valid_pos.size > 0 else 0
    return _PlanReference(
        overflow=overflow,
        send_start=send_start,
        send_sizes=send_sizes,
        send_landing=send_landing,
        recv_sizes=recv_sizes,
        need_in=need_in,
        in_row=in_row,
        send_index=send_index,
        count=count,
        src_rows=int(recv_sizes.sum()),
    )


def _assert_plan_matches(got: ExchangePlan, want: _PlanReference) -> None:
    """Assert every ExchangePlan field matches the pure-NumPy reference.

    Args:
        got: Output ExchangePlan from kernel.
        want: Expected reference from ``_numpy_exchange_plan_reference``.
    """
    np.testing.assert_array_equal(
        np.asarray(got.send_start), want.send_start, "send_start"
    )
    np.testing.assert_array_equal(
        np.asarray(got.send_sizes), want.send_sizes, "send_sizes"
    )
    np.testing.assert_array_equal(
        np.asarray(got.send_landing), want.send_landing, "send_landing"
    )
    np.testing.assert_array_equal(
        np.asarray(got.recv_sizes), want.recv_sizes, "recv_sizes"
    )
    assert bool(got.overflow) == want.overflow
    assert int(got.count[0]) == want.count
    assert int(got.src_rows[0]) == want.src_rows
    np.testing.assert_array_equal(
        np.asarray(got.send_index)[: want.count], want.send_index[: want.count]
    )
    np.testing.assert_array_equal(
        np.where(want.need_in, np.asarray(got.in_row), 0),
        np.where(want.need_in, want.in_row, 0),
    )


def _pack_words(
    ids: np.ndarray,
    *,
    rng: np.random.Generator,
    order_bits: int = 0,
    order: np.ndarray | None = None,
) -> np.ndarray:
    """Pack ``[D, S, K]`` expert slot IDs into ``[D, K, S]`` int32 routing words.

    Args:
        ids: Slot IDs ``[D, S, K]`` (-1 for unrouted).
        rng: Random generator for lower 16-bit weight payload.
        order_bits: Number of owner-order bits appended below slot ID.
        order: Optional explicit owner-order array ``[D, S, K]``.

    Returns:
        Packed int32 array ``[D, K, S]``.
    """
    if order_bits:
        ord_arr = (
            order
            if order is not None
            else rng.integers(0, _TOPK, size=ids.shape, dtype=np.int64)
        )
        field = np.where(ids >= 0, (ids << order_bits) | ord_arr, -1)
    else:
        field = ids
    low = rng.integers(0, 1 << 16, size=ids.shape, dtype=np.int64)
    words = (field.astype(np.int64) << 16) | low
    return np.swapaxes(words, 1, 2).astype(np.int32)


def _balanced_numpy_reference(
    primaries: np.ndarray,
    plan_table: np.ndarray,
    *,
    slots_per_rank: int,
    num_slots: int,
) -> np.ndarray:
    """Pure-NumPy implementation of the 8-round bisection replica assignment.

    Args:
        primaries: Primary slot IDs ``[D, S, K]`` (-1 unrouted).
        plan_table: Replica plan table ``[40, 128]`` int32.
        slots_per_rank: Physical slots per rank.
        num_slots: Total physical slots across all ranks.

    Returns:
        Assigned serving physical slots ``[D, S, K]`` int64.
    """
    prim = np.where((primaries >= 0) & (primaries < num_slots), primaries, -1).astype(
        np.int64
    )
    table = plan_table.astype(np.int64)
    inst_rank = table[0:REPLICA_INSTANCES]
    inst_slot = table[_INST_SLOT_ROW_OFFSET:_HELD_ROW_OFFSET]
    held = table[_HELD_ROW_OFFSET:_GROUP_ROW_OFFSET]
    group_of = table[_GROUP_ROW_OFFSET : REPLICA_PLAN_SHAPE[0]].reshape(-1)
    routed = prim >= 0
    group = np.where(routed, group_of[np.maximum(prim, 0)], -1)
    total = np.maximum(prim, 0).sum(axis=-1, keepdims=True)
    key = (
        (total * _KEY_TOTAL_MUL + prim * _KEY_PRIMARY_MUL) >> _KEY_SHIFT_PRE
    ) & _KEY_MASK
    rank = np.where(routed, prim // slots_per_rank, -1)
    prim_load = np.bincount(rank[routed], minlength=128)[:128]
    n_g = np.bincount(group[group >= 0], minlength=128)[:128]
    valid = inst_rank >= 0
    sub = np.arange(REPLICA_INSTANCES)[:, None]

    def rank_share(alloc: np.ndarray) -> np.ndarray:
        """Sum allocated routes per rank from held instance entries."""
        out = np.zeros(128, dtype=np.int64)
        for entry in held:
            col = alloc[:, entry & 127]
            out += np.where((sub == (entry >> 7)) & (entry >= 0), col, 0).sum(axis=0)
        return out

    n_bcast = np.broadcast_to(n_g, (REPLICA_INSTANCES, 128))
    base = prim_load - rank_share(np.where(sub == 0, n_bcast, 0))
    num_inst = np.maximum(valid.sum(axis=0), 1)
    alloc = np.where(valid, n_bcast // num_inst, 0)
    alloc[0] += n_g - alloc.sum(axis=0)
    for _ in range(_SPLIT_ROUNDS):
        load = base + rank_share(alloc)
        others = np.where(valid, load[np.maximum(inst_rank, 0)] - alloc, 1 << 20)
        lo = np.broadcast_to(others.min(axis=0), (REPLICA_INSTANCES, 128)).copy()
        hi = lo + n_bcast
        for _ in range(_BISECT_STEPS):
            mid = (lo + hi + 1) >> 1
            fits = np.maximum(mid - others, 0).sum(axis=0) <= n_bcast
            lo = np.where(fits, mid, lo)
            hi = np.where(fits, hi, mid - 1)
        target = np.maximum(lo - others, 0)
        left = n_bcast - target.sum(axis=0)
        level = (others <= lo) & valid
        target = target + (level & (np.cumsum(level, axis=0) <= left))
        alloc = (alloc + target) >> 1
        alloc[0] += n_g - alloc.sum(axis=0)

    cum = np.cumsum(alloc, axis=0)
    g0 = np.maximum(group, 0)
    bucket = (key * n_g[g0]) >> _KEY_BITS
    inst_idx = sum(
        (cum[j][g0] <= bucket).astype(np.int64) for j in range(REPLICA_INSTANCES - 1)
    )
    chosen = np.where(
        inst_idx > 0,
        inst_slot[np.minimum(inst_idx, REPLICA_INSTANCES - 1), g0],
        prim,
    )
    return np.where(group >= 0, chosen, prim)


def _make_skewed_replica_layout(
    num_members: int,
    tp_size: int,
    primaries_per_rank: int,
    copies_per_rank: int,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct a standalone skewed multi-replica placement without layers/core.

    Args:
        num_members: DP size.
        tp_size: TP size.
        primaries_per_rank: Primary experts per rank.
        copies_per_rank: Redundant copy slots per rank.
        seed: Random seed.

    Returns:
        Tuple of ``(weights, primary_phys_slots, replica_table, plan_table)``.
    """
    num_ranks = num_members * tp_size
    num_experts = num_ranks * primaries_per_rank
    slots_per_rank = primaries_per_rank + copies_per_rank
    rng = np.random.default_rng(seed)
    probs = rng.zipf(1.6, size=num_experts).astype(np.float64)
    probs /= probs.sum()

    # Physical primary slots: rank r holds [r * slots_per_rank .. +primaries_per_rank).
    primary_phys = np.array(
        [
            (e // primaries_per_rank) * slots_per_rank + (e % primaries_per_rank)
            for e in range(num_experts)
        ],
        dtype=np.int32,
    )
    # Replicate hottest experts onto distinct non-primary ranks (up to 7 copies each).
    hot_experts = np.argsort(-probs)
    own_slots: list[int] = []
    prim_slots: list[int] = []
    rep_indices: list[int] = []
    next_copy_idx: dict[int, int] = {}
    rank_has: list[set[int]] = [
        set(range(r * primaries_per_rank, (r + 1) * primaries_per_rank))
        for r in range(num_ranks)
    ]
    hot_cursor = 0
    for rank in range(num_ranks):
        for copy_pos in range(copies_per_rank):
            chosen_expert = -1
            for _ in range(num_experts):
                cand = int(hot_experts[hot_cursor % min(num_experts, 16)])
                hot_cursor += 1
                if cand not in rank_has[rank] and next_copy_idx.get(cand, 0) < (
                    REPLICA_INSTANCES - 1
                ):
                    chosen_expert = cand
                    break
            own_slot = rank * slots_per_rank + primaries_per_rank + copy_pos
            own_slots.append(own_slot)
            if chosen_expert >= 0:
                rank_has[rank].add(chosen_expert)
                rep_idx = next_copy_idx.get(chosen_expert, 0) + 1
                next_copy_idx[chosen_expert] = rep_idx
                prim_slots.append(int(primary_phys[chosen_expert]))
                rep_indices.append(rep_idx)
            else:
                prim_slots.append(-1)
                rep_indices.append(0)

    replicas = np.stack([own_slots, prim_slots, rep_indices]).astype(np.int32)
    plan_table = replica_plan_table(
        replicas, slots_per_rank=slots_per_rank, ep_size=num_ranks
    )
    return probs, primary_phys, replicas, plan_table


@pytest.mark.parametrize(
    ("num_members", "tp_size", "slots_per_rank", "num_tokens", "order_bits"),
    [
        (2, 1, 8, 1, 0),
        (4, 2, 8, 7, 0),
        (8, 4, 16, 26, 0),
        (16, 4, 9, 32, _ORDER_BITS),
    ],
)
def test_exchange_plan_fit_boundary_and_padded_routes(
    num_members: int,
    tp_size: int,
    slots_per_rank: int,
    num_tokens: int,
    order_bits: int,
) -> None:
    """Verify exact fit vs +1 overflow boundary, bs=1, odd tokens, and padded -1 routes.

    Args:
        num_members: DP group size.
        tp_size: TP size.
        slots_per_rank: Physical expert slots per rank.
        num_tokens: Tokens per DP member.
        order_bits: Trailing owner-order bits.
    """
    assert exchange_plan_supported(
        ExchangePlanGeometry(
            num_members=num_members,
            tp_size=tp_size,
            num_tokens=num_tokens,
            topk=_TOPK,
            slots_per_rank=slots_per_rank,
            order_bits=order_bits,
        )
    )
    rng = np.random.default_rng(num_members * 100 + num_tokens)
    num_slots = num_members * tp_size * slots_per_rank
    ids = np.stack(
        [rng.permutation(num_slots)[:_TOPK] for _ in range(num_members * num_tokens)]
    ).reshape(num_members, num_tokens, _TOPK)
    # Mark last token on odd members as padded (-1) when num_tokens > 1.
    if num_tokens > 1:
        ids[1::2, -1, :] = -1
    words = _pack_words(ids, rng=rng, order_bits=order_bits)

    # Find exact max sent/received rows and received routes across all EP ranks.
    valid = ids >= 0
    ranks_hit = np.where(valid, ids // slots_per_rank, -1)
    max_recv_rows = max(
        int((ranks_hit == r).any(axis=2).sum()) for r in range(num_members * tp_size)
    )
    max_rows = max(max_recv_rows, _max_send_rows(ranks_hit, num_members, tp_size))
    max_routes = max(int((ranks_hit == r).sum()) for r in range(num_members * tp_size))

    # Exact fit at (rows=max_rows, routes=max_routes) vs overflow at -1.
    exact_rows = max(1, max_rows)
    exact_routes = max(1, max_routes)
    for rows_cap, routes_cap, expect_overflow in [
        (exact_rows, exact_routes, False),
        (max(1, exact_rows - 1), exact_routes, exact_rows > 1),
        (exact_rows, max(1, exact_routes - 1), exact_routes > 1),
    ]:
        cfg = ExchangePlanConfig(
            tp_size=tp_size,
            slots_per_rank=slots_per_rank,
            rows=rows_cap,
            routes=routes_cap,
            order_bits=order_bits,
            interpret=True,
        )
        for ep_rank in sorted({0, num_members * tp_size - 1}):
            got = exchange_plan(
                jnp.asarray(words),
                jnp.asarray([ep_rank], dtype=jnp.int32),
                cfg,
            )
            want = _numpy_exchange_plan_reference(words, ep_rank, cfg)
            _assert_plan_matches(got, want)
            assert bool(got.overflow) == expect_overflow

    # All-unrouted step must fit with zero sends and zero receives.
    empty_words = _pack_words(np.full_like(ids, -1), rng=rng, order_bits=order_bits)
    empty_cfg = ExchangePlanConfig(
        tp_size=tp_size,
        slots_per_rank=slots_per_rank,
        rows=exact_rows,
        routes=exact_routes,
        order_bits=order_bits,
        interpret=True,
    )
    empty_plan = exchange_plan(
        jnp.asarray(empty_words),
        jnp.asarray([0], dtype=jnp.int32),
        empty_cfg,
    )
    assert not bool(empty_plan.overflow)
    assert int(empty_plan.count[0]) == 0
    assert int(empty_plan.src_rows[0]) == 0


def test_exchange_plan_tp64_column_overflow_boundary() -> None:
    """Verify tp_size=64 separates columns across reach words 0 and 1."""
    num_members, tp_size, slots_per_rank, num_tokens = 1, 64, 2, 6
    rng = np.random.default_rng(64)
    # Route 3 tokens to rank 0 (col 0, word 0) and 4 tokens to rank 32 (col 32, word 1).
    ids = np.full((num_members, num_tokens, 2), -1, dtype=np.int64)
    ids[0, :3, 0] = 0 * slots_per_rank
    ids[0, 2:6, 1] = 32 * slots_per_rank
    words = _pack_words(ids, rng=rng)

    # Max sent/received rows in any column is 4 (col 32); rows=4 fits, rows=3 overflows.
    for rows_cap, expect_overflow in [(4, False), (3, True)]:
        cfg = ExchangePlanConfig(
            tp_size=tp_size,
            slots_per_rank=slots_per_rank,
            rows=rows_cap,
            routes=16,
            interpret=True,
        )
        for ep_rank in (0, 32):
            got = exchange_plan(
                jnp.asarray(words), jnp.asarray([ep_rank], dtype=jnp.int32), cfg
            )
            want = _numpy_exchange_plan_reference(words, ep_rank, cfg)
            _assert_plan_matches(got, want)
            assert bool(got.overflow) == expect_overflow


def test_exchange_plan_supported_refusal_caps() -> None:
    """Verify geometry caps and replica_plan > 1024 physical slots refusal."""
    assert not exchange_plan_supported(
        ExchangePlanGeometry(
            num_members=16, tp_size=4, num_tokens=256, topk=_TOPK, slots_per_rank=8
        )
    )
    assert not exchange_plan_supported(
        ExchangePlanGeometry(
            num_members=32, tp_size=4, num_tokens=128, topk=_TOPK, slots_per_rank=4
        )
    )

    # 16 * 4 * 17 = 1088 > _PLAN_SLOTS (1024): valid alone, refused with replica_plan.
    words = jnp.full((16, 2, 4), -1 << 16, dtype=jnp.int32)
    cfg = ExchangePlanConfig(
        tp_size=4, slots_per_rank=17, rows=32, routes=64, interpret=True
    )
    no_rep = exchange_plan(words, jnp.asarray([0], dtype=jnp.int32), cfg)
    assert not bool(no_rep.overflow)
    dummy_table = jnp.full(REPLICA_PLAN_SHAPE, -1, dtype=jnp.int32)
    with pytest.raises(ValueError, match="physical slots"):
        exchange_plan(
            words, jnp.asarray([0], dtype=jnp.int32), cfg, replica_plan=dummy_table
        )


def test_exchange_plan_rejects_packed_slot_overflow_with_order_bits() -> None:
    """Verify signed-16 packed slot range, order_bits bounds, and int32 words dtype."""
    limit_0, limit_4, limit_14 = 1 << 15, 1 << 11, 1 << 1
    assert max_packed_slots(0) == limit_0
    assert max_packed_slots(_ORDER_BITS) == limit_4
    assert max_packed_slots(14) == limit_14
    with pytest.raises(ValueError, match="order_bits"):
        max_packed_slots(-1)
    with pytest.raises(ValueError, match="order_bits"):
        max_packed_slots(15)

    # Exact fit at ranks * slots_per_rank == 2048 with order_bits=4 (max slot 2047).
    fit_geom = ExchangePlanGeometry(
        num_members=1,
        tp_size=1,
        num_tokens=2,
        topk=1,
        slots_per_rank=limit_4,
        order_bits=_ORDER_BITS,
    )
    assert exchange_plan_supported(fit_geom)
    rng = np.random.default_rng(2048)
    max_slot = limit_4 - 1
    max_order = (1 << _ORDER_BITS) - 1
    fit_ids = np.array([[[max_slot], [-1]]], dtype=np.int64)
    fit_order = np.array([[[max_order], [0]]], dtype=np.int64)
    fit_words = _pack_words(fit_ids, rng=rng, order_bits=_ORDER_BITS, order=fit_order)
    fit_cfg = ExchangePlanConfig(
        tp_size=1,
        slots_per_rank=limit_4,
        rows=2,
        routes=2,
        order_bits=_ORDER_BITS,
        interpret=True,
    )
    fit_plan = exchange_plan(
        jnp.asarray(fit_words), jnp.asarray([0], dtype=jnp.int32), fit_cfg
    )
    _assert_plan_matches(
        fit_plan, _numpy_exchange_plan_reference(fit_words, 0, fit_cfg)
    )
    assert int(fit_plan.src_rows[0]) == 1

    # Overflow at ranks * slots_per_rank == 2049 with replica_plan=None, order_bits=4.
    overflow_slots = limit_4 + 1
    overflow_geom = ExchangePlanGeometry(
        num_members=1,
        tp_size=1,
        num_tokens=2,
        topk=1,
        slots_per_rank=overflow_slots,
        order_bits=_ORDER_BITS,
    )
    assert not exchange_plan_supported(overflow_geom)
    overflow_cfg = ExchangePlanConfig(
        tp_size=1,
        slots_per_rank=overflow_slots,
        rows=2,
        routes=2,
        order_bits=_ORDER_BITS,
        interpret=True,
    )
    with pytest.raises(ValueError, match="max_packed_slots"):
        exchange_plan(
            jnp.asarray(fit_words),
            jnp.asarray([0], dtype=jnp.int32),
            overflow_cfg,
            replica_plan=None,
        )

    # Invalid order_bits=15 and -1 are rejected by both admission and launch.
    for bad_bits in (-1, 15):
        assert not exchange_plan_supported(
            ExchangePlanGeometry(
                num_members=1,
                tp_size=1,
                num_tokens=2,
                topk=1,
                slots_per_rank=2,
                order_bits=bad_bits,
            )
        )
        bad_bits_cfg = ExchangePlanConfig(
            tp_size=1,
            slots_per_rank=2,
            rows=2,
            routes=2,
            order_bits=bad_bits,
            interpret=True,
        )
        with pytest.raises(ValueError, match="order_bits"):
            exchange_plan(
                jnp.asarray(fit_words), jnp.asarray([0], dtype=jnp.int32), bad_bits_cfg
            )

    # Non-int32 words dtype is rejected before shifting/masking.
    bad_dtype_words = jnp.zeros((1, 1, 2), dtype=jnp.int16)
    with pytest.raises(ValueError, match="int32 words"):
        exchange_plan(bad_dtype_words, jnp.asarray([0], dtype=jnp.int32), fit_cfg)


def _assert_replica_table_refusal_caps() -> None:
    """Assert replica_plan_table rejects capacity, slot, index, and rank violations."""
    ranks_16, slots_9 = 16, 9
    own = np.arange(ranks_16) * slots_9 + 8
    primary_9 = np.full(ranks_16, -1)
    # Place 8 copies on ranks 1..8 (distinct from rank 0): replica_idx hits 8.
    primary_9[1 : REPLICA_INSTANCES + 1] = 0
    idx_9 = np.where(primary_9 >= 0, np.cumsum(primary_9 >= 0), 0)
    too_many_instances = np.stack([own, primary_9, idx_9]).astype(np.int32)
    with pytest.raises(ValueError, match="instances"):
        replica_plan_table(too_many_instances, slots_per_rank=slots_9, ep_size=ranks_16)

    prim_groups = np.arange(REPLICA_GROUPS + 1)
    own_groups = prim_groups + 256
    too_many_groups = np.stack(
        [own_groups, prim_groups, np.ones(REPLICA_GROUPS + 1)]
    ).astype(np.int32)
    with pytest.raises(ValueError, match="replicated experts"):
        replica_plan_table(too_many_groups, slots_per_rank=8, ep_size=128)

    empty_replicas = np.zeros((3, 0), dtype=np.int32)
    with pytest.raises(ValueError, match="slots"):
        replica_plan_table(
            empty_replicas, slots_per_rank=_PLAN_SLOTS // 8 + 1, ep_size=16
        )

    over_rank_count = _RANK_INSTANCES + 1
    over_rank_table = np.stack(
        [
            np.arange(over_rank_count),
            np.arange(1, over_rank_count + 1) * 32,
            np.ones(over_rank_count),
        ]
    ).astype(np.int32)
    with pytest.raises(ValueError, match="holds"):
        replica_plan_table(over_rank_table, slots_per_rank=32, ep_size=32)


def test_replica_plan_table_rejects_malformed_entries() -> None:
    """Verify replica_plan_table rejects bad shapes, OOB slots, indices, and ranks."""
    with pytest.raises(ValueError, match=r"\[3, C\]"):
        replica_plan_table(
            np.zeros((2, 4), dtype=np.int32), slots_per_rank=4, ep_size=4
        )
    # Out-of-range own_slot / prim_slot.
    oob_own = np.array([[16], [0], [1]], dtype=np.int32)
    with pytest.raises(ValueError, match="out-of-range slot"):
        replica_plan_table(oob_own, slots_per_rank=4, ep_size=4)
    oob_prim = np.array([[4], [16], [1]], dtype=np.int32)
    with pytest.raises(ValueError, match="out-of-range slot"):
        replica_plan_table(oob_prim, slots_per_rank=4, ep_size=4)
    # Invalid replica_idx (0 or negative) and duplicate replica_idx.
    zero_idx = np.array([[4], [0], [0]], dtype=np.int32)
    with pytest.raises(ValueError, match="replica_idx"):
        replica_plan_table(zero_idx, slots_per_rank=4, ep_size=4)
    dup_idx = np.array([[4, 8], [0, 0], [1, 1]], dtype=np.int32)
    with pytest.raises(ValueError, match="duplicate replica_idx"):
        replica_plan_table(dup_idx, slots_per_rank=4, ep_size=4)
    # Duplicate hosting rank: copy on primary's rank, and two copies on the same rank.
    same_as_primary = np.array([[1], [0], [1]], dtype=np.int32)
    with pytest.raises(ValueError, match="multiple instances on rank"):
        replica_plan_table(same_as_primary, slots_per_rank=4, ep_size=4)
    dup_copy_rank = np.array([[4, 5], [0, 0], [1, 2]], dtype=np.int32)
    with pytest.raises(ValueError, match="multiple instances on rank"):
        replica_plan_table(dup_copy_rank, slots_per_rank=4, ep_size=4)
    # Cross-group physical slot reuse and collision with another group's primary slot.
    cross_group_dup = np.array([[4, 4], [0, 8], [1, 1]], dtype=np.int32)
    with pytest.raises(ValueError, match="duplicate physical replica slot 4"):
        replica_plan_table(cross_group_dup, slots_per_rank=4, ep_size=4)
    collides_primary = np.array([[8, 4], [0, 8], [1, 1]], dtype=np.int32)
    with pytest.raises(ValueError, match="replica slot 8 collides with a primary slot"):
        replica_plan_table(collides_primary, slots_per_rank=4, ep_size=4)


def test_exchange_plan_replica_balance_conservation_and_load_skew() -> None:
    """Verify bisection agreement, send/recv conservation, load drop, and caps."""
    num_members, tp_size, primaries, copies = 4, 2, 8, 1
    slots_per_rank = primaries + copies
    num_ranks = num_members * tp_size
    num_slots = num_ranks * slots_per_rank
    num_tokens = 16
    probs, primary_phys, replicas, plan_table = _make_skewed_replica_layout(
        num_members, tp_size, primaries, copies, seed=5
    )

    rng = np.random.default_rng(11)
    expert_ids = np.stack(
        [
            rng.choice(len(probs), size=_TOPK, replace=False, p=probs)
            for _ in range(num_members * num_tokens)
        ]
    ).reshape(num_members, num_tokens, _TOPK)
    prim = primary_phys[expert_ids]
    prim[:, -2:, :] = -1
    order = np.argsort(np.argsort(prim, axis=-1), axis=-1)
    words = _pack_words(prim, rng=rng, order_bits=_ORDER_BITS, order=order)

    want_serving = _balanced_numpy_reference(
        prim, plan_table, slots_per_rank=slots_per_rank, num_slots=num_slots
    )
    # Conservation: every active route stays active on a valid replica of its primary.
    valid_mask = prim >= 0
    assert int((want_serving >= 0).sum()) == int(valid_mask.sum())
    slot_to_primary = dict(enumerate(range(num_slots)))
    for col in np.flatnonzero(replicas[1] >= 0):
        slot_to_primary[int(replicas[0][col])] = int(replicas[1][col])
    assert all(
        slot_to_primary[int(s)] == int(p)
        for s, p in zip(want_serving[valid_mask], prim[valid_mask], strict=True)
    )

    # Skew reduction: busiest rank load strictly drops under bisection vs primaries.
    busiest_primary = int(np.bincount(prim[valid_mask] // slots_per_rank).max())
    busiest_balanced = int(
        np.bincount(want_serving[valid_mask] // slots_per_rank).max()
    )
    assert busiest_balanced < busiest_primary

    # Fallback decided on chosen slots: mid-cap fits balanced, overflows primaries.
    mid_routes = (busiest_balanced + busiest_primary) // 2
    cfg = ExchangePlanConfig(
        tp_size=tp_size,
        slots_per_rank=slots_per_rank,
        rows=num_members * num_tokens,
        routes=mid_routes,
        order_bits=_ORDER_BITS,
        interpret=True,
    )
    balanced_plans: dict[int, ExchangePlan] = {}
    served_words = _pack_words(
        want_serving, rng=rng, order_bits=_ORDER_BITS, order=order
    )
    for ep_rank in range(num_ranks):
        got = exchange_plan(
            jnp.asarray(words),
            jnp.asarray([ep_rank], dtype=jnp.int32),
            cfg,
            replica_plan=jnp.asarray(plan_table),
        )
        assert not bool(got.overflow)
        np.testing.assert_array_equal(
            np.moveaxis(np.asarray(got.serving), 0, -1), want_serving
        )
        _assert_plan_matches(
            got, _numpy_exchange_plan_reference(served_words, ep_rank, cfg)
        )
        balanced_plans[ep_rank] = got

    # Cross-rank conservation: every sender's size to peer equals peer's recv size.
    for ep_rank, got in balanced_plans.items():
        col, dp_pos = ep_rank % tp_size, ep_rank // tp_size
        for dst in range(num_members):
            peer = balanced_plans[dst * tp_size + col]
            assert int(got.send_sizes[dst]) == int(peer.recv_sizes[dp_pos])

    primary_only = exchange_plan(
        jnp.asarray(words),
        jnp.asarray([0], dtype=jnp.int32),
        cfg,
    )
    assert bool(primary_only.overflow)
    _assert_replica_table_refusal_caps()


def test_exchange_plan_replica_balance_multi_sublane_members() -> None:
    """Verify balanced replica assignment across members // 8 > 1 (16 DP members)."""
    num_members, tp_size, primaries, copies = 16, 1, 4, 1
    slots_per_rank = primaries + copies
    num_ranks = num_members * tp_size
    num_slots = num_ranks * slots_per_rank
    num_tokens = 8
    probs, primary_phys, _replicas, plan_table = _make_skewed_replica_layout(
        num_members, tp_size, primaries, copies, seed=19
    )
    rng = np.random.default_rng(23)
    expert_ids = np.stack(
        [
            rng.choice(len(probs), size=_TOPK, replace=False, p=probs)
            for _ in range(num_members * num_tokens)
        ]
    ).reshape(num_members, num_tokens, _TOPK)
    prim = primary_phys[expert_ids]
    order = np.argsort(np.argsort(prim, axis=-1), axis=-1)
    words = _pack_words(prim, rng=rng, order_bits=_ORDER_BITS, order=order)
    want_serving = _balanced_numpy_reference(
        prim, plan_table, slots_per_rank=slots_per_rank, num_slots=num_slots
    )
    served_words = _pack_words(
        want_serving, rng=rng, order_bits=_ORDER_BITS, order=order
    )
    cfg = ExchangePlanConfig(
        tp_size=tp_size,
        slots_per_rank=slots_per_rank,
        rows=num_members * num_tokens,
        routes=num_members * num_tokens * _TOPK,
        order_bits=_ORDER_BITS,
        interpret=True,
    )
    for ep_rank in (0, 7, 8, num_ranks - 1):
        got = exchange_plan(
            jnp.asarray(words),
            jnp.asarray([ep_rank], dtype=jnp.int32),
            cfg,
            replica_plan=jnp.asarray(plan_table),
        )
        np.testing.assert_array_equal(
            np.moveaxis(np.asarray(got.serving), 0, -1), want_serving
        )
        _assert_plan_matches(
            got, _numpy_exchange_plan_reference(served_words, ep_rank, cfg)
        )


def test_exchange_plan_multi_tile_send_index() -> None:
    """Verify multi-tile send_index (rows > 1024 and count > 1024) matches reference."""
    num_members, tp_size, slots_per_rank, num_tokens, topk = 16, 1, 4, 128, 10
    rows = 1536
    tile_rows = 1024
    rng = np.random.default_rng(31)
    # Route every token on member 0 to 10 distinct members so count = 1280 > 1024.
    dst_members = np.broadcast_to(
        np.arange(topk, dtype=np.int64)[None, None, :],
        (num_members, num_tokens, topk),
    )
    slot_offsets = rng.integers(
        0, slots_per_rank, size=(num_members, num_tokens, topk), dtype=np.int64
    )
    prim = dst_members * slots_per_rank + slot_offsets
    order = np.argsort(np.argsort(prim, axis=-1), axis=-1)
    words = _pack_words(prim, rng=rng, order_bits=_ORDER_BITS, order=order)
    cfg = ExchangePlanConfig(
        tp_size=tp_size,
        slots_per_rank=slots_per_rank,
        rows=rows,
        routes=num_members * num_tokens * topk,
        order_bits=_ORDER_BITS,
        interpret=True,
    )
    got = exchange_plan(jnp.asarray(words), jnp.asarray([0], dtype=jnp.int32), cfg)
    want = _numpy_exchange_plan_reference(words, 0, cfg)
    assert want.count > tile_rows
    assert int(got.count[0]) > tile_rows
    _assert_plan_matches(got, want)


@pytest.mark.tpu_test
def test_exchange_plan_bisection_converges_above_4096_routes() -> None:
    """Verify compiled TPU bisection converges above 4096 routes to one expert."""
    _require_tpu()
    num_members, tp_size, slots_per_rank, num_tokens, topk = 8, 1, 32, 128, 7
    num_ranks = num_members * tp_size
    num_slots = num_ranks * slots_per_rank
    max_possible_routes = 64 * 128
    bisect_capacity = 1 << _BISECT_STEPS
    assert bisect_capacity > max_possible_routes
    # Replicate slot 0 (rank 0) onto slot 63 (rank 1, copy slot).
    replicas = np.array([[63], [0], [1]], dtype=np.int32)
    plan_table = replica_plan_table(
        replicas, slots_per_rank=slots_per_rank, ep_size=num_ranks
    )

    # Send 4,500 routes (> 4096) to primary slot 0, plus asymmetric base load:
    # 100 routes to unreplicated rank 0 slot 1, 500 routes to rank 1 slot 32.
    replicated_slots = 5
    rep_tokens, r0_tokens, r1_tokens = 900, 20, 100
    total_tokens = num_members * num_tokens
    rng = np.random.default_rng(4096)
    prim = np.full((total_tokens, topk), -1, dtype=np.int64)
    prim[:rep_tokens, :replicated_slots] = 0
    prim[rep_tokens : rep_tokens + r0_tokens, :replicated_slots] = 1
    prim[
        rep_tokens + r0_tokens : rep_tokens + r0_tokens + r1_tokens, :replicated_slots
    ] = slots_per_rank
    # Two filler routes across ranks 2..7 spread token totals across [128, 510].
    prim[:, replicated_slots:] = rng.integers(
        2 * slots_per_rank,
        num_slots,
        size=(total_tokens, topk - replicated_slots),
        dtype=np.int64,
    )
    prim = prim.reshape(num_members, num_tokens, topk)
    words = _pack_words(prim, rng=rng)

    cfg = ExchangePlanConfig(
        tp_size=tp_size,
        slots_per_rank=slots_per_rank,
        rows=total_tokens,
        routes=total_tokens * topk,
    )
    got = exchange_plan(
        jnp.asarray(words),
        jnp.asarray([0], dtype=jnp.int32),
        cfg,
        replica_plan=jnp.asarray(plan_table),
    )
    got_serving = np.moveaxis(np.asarray(got.serving), 0, -1)
    want_serving = _balanced_numpy_reference(
        prim, plan_table, slots_per_rank=slots_per_rank, num_slots=num_slots
    )
    np.testing.assert_array_equal(got_serving, want_serving)

    # Exact water-filling optimum splits 4,500 replicated routes across base
    # loads (100, 500) to (2550, 2550), bounded by 9-bit key quantization skew.
    expected_pair_total = (rep_tokens + r0_tokens + r1_tokens) * replicated_slots
    max_key_skew = 150
    served_prefix = got_serving[:, :, :replicated_slots]
    rank0_load = int((served_prefix // slots_per_rank == 0).sum())
    rank1_load = int((served_prefix // slots_per_rank == 1).sum())
    assert rank0_load + rank1_load == expected_pair_total
    assert abs(rank0_load - rank1_load) <= max_key_skew


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("num_members", "tp_size", "primaries"), [(4, 2, 8), (16, 1, 4)]
)
@pytest.mark.parametrize("num_tokens", [1, 7, 32])
@pytest.mark.parametrize("use_replica_plan", [False, True])
def test_exchange_plan_and_replica_balance_on_tpu(
    num_members: int,
    tp_size: int,
    primaries: int,
    num_tokens: int,
    *,
    use_replica_plan: bool,
) -> None:
    """Verify compiled TPU exchange_plan with/without replica_plan and on overflow.

    Args:
        num_members: DP member count including multi-sublane (> 8) layouts.
        tp_size: TP shard count per DP member.
        primaries: Primary experts hosted per EP rank.
        num_tokens: Tokens per DP member including bs=1 and odd counts.
        use_replica_plan: Whether to attach the balanced replica table.
    """
    _require_tpu()
    copies = 1
    slots_per_rank = primaries + copies
    num_ranks = num_members * tp_size
    num_slots = num_ranks * slots_per_rank
    probs, primary_phys, _replicas, plan_table = _make_skewed_replica_layout(
        num_members, tp_size, primaries, copies, seed=3
    )
    rng = np.random.default_rng(num_tokens)
    expert_ids = np.stack(
        [
            rng.choice(len(probs), size=_TOPK, replace=False, p=probs)
            for _ in range(num_members * num_tokens)
        ]
    ).reshape(num_members, num_tokens, _TOPK)
    prim = primary_phys[expert_ids]
    order = np.argsort(np.argsort(prim, axis=-1), axis=-1)
    words = _pack_words(prim, rng=rng, order_bits=_ORDER_BITS, order=order)
    want_serving = (
        _balanced_numpy_reference(
            prim, plan_table, slots_per_rank=slots_per_rank, num_slots=num_slots
        )
        if use_replica_plan
        else prim
    )
    served_words = _pack_words(
        want_serving, rng=rng, order_bits=_ORDER_BITS, order=order
    )
    rep_arg = jnp.asarray(plan_table) if use_replica_plan else None
    # Verify both fit and forced-overflow (routes=1) paths on TPU.
    for routes_cap in (num_members * num_tokens * _TOPK, 1):
        cfg = ExchangePlanConfig(
            tp_size=tp_size,
            slots_per_rank=slots_per_rank,
            rows=num_members * num_tokens,
            routes=routes_cap,
            order_bits=_ORDER_BITS,
        )
        for ep_rank in (0, num_ranks - 1):
            got = exchange_plan(
                jnp.asarray(words),
                jnp.asarray([ep_rank], dtype=jnp.int32),
                cfg,
                replica_plan=rep_arg,
            )
            if use_replica_plan:
                np.testing.assert_array_equal(
                    np.moveaxis(np.asarray(got.serving), 0, -1), want_serving
                )
            else:
                assert got.serving is None
            _assert_plan_matches(
                got, _numpy_exchange_plan_reference(served_words, ep_rank, cfg)
            )
