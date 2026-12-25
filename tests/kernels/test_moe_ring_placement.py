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
"""Placement of routes over ring-replicated experts, the kernel run on the host."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.moe_ring_placement import (
    MAX_TOKENS,
    ONEHOT_ROUTING_MAX_ROUTES,
    PREFILL_ROWS_PER_EXPERT_LOAD,
    ROWS_PER_EXPERT_LOAD,
    SPLIT_MIN_TOKENS,
    ring_replica_local_ids,
    ring_replica_onehot_combine,
    ring_replica_onehot_routing,
    ring_replica_onehot_routing_from_scores,
)
from vllm_torchtpu.kernels.router_topk import select_gather

GROUPS, PER_GROUP, REPLICAS, TOPK = 8, 48, 24, 8


def _place(ids, groups=GROUPS, per_group=PER_GROUP, replicas=REPLICAS, partner=0):
    """Every group's local ids for ``ids``, as [groups, *ids.shape]."""
    fn = jax.jit(
        lambda i, start: ring_replica_local_ids(
            i,
            start,
            num_groups=groups,
            experts_per_group=per_group,
            replicas=replicas,
            partner=partner,
            interpret=True,
        )
    )
    ids = jnp.asarray(ids, jnp.int32)
    return np.stack(
        [np.asarray(fn(ids, jnp.int32(g * per_group))) for g in range(groups)]
    )


def _global(local, groups=GROUPS, per_group=PER_GROUP, replicas=REPLICAS):
    """Local ids back to global ones: own experts, then the previous group's
    last ``replicas``, then the partner group's last expert."""
    g = np.arange(groups).reshape(-1, *([1] * (local.ndim - 1)))
    replica_base = (g - 1) % groups * per_group + per_group - replicas
    partner_last = (g + groups // 2) % groups * per_group + per_group - 1
    return np.where(
        local < per_group,
        g * per_group + local,
        np.where(
            local < per_group + replicas,
            replica_base + local - per_group,
            partner_last,
        ),
    )


def _routes(tokens, rng, probs=None):
    experts = GROUPS * PER_GROUP
    return np.stack(
        [rng.choice(experts, TOPK, replace=False, p=probs) for _ in range(tokens)]
    )


def _level_flow(load, movable, level_bits=7):
    """The flow of the lowest feasible level: mean + k / 2**level_bits of the
    way to the busiest load, or the busiest load itself (no flow)."""
    groups, mean, busiest = len(load), load.sum() // len(load), load.max()
    for k in range(2**level_bits):
        last = k == 2**level_bits - 1
        level = busiest if last else mean + (((busiest - mean) * k) >> level_bits)
        flow = np.zeros(groups, np.int64)
        for step in range(2 * groups):
            g = step % groups
            flow[g] = max(0, load[g] + flow[g - 1] - level)
        if last or (flow <= movable).all():
            return flow
    raise AssertionError("unreachable")


def _reference(ids, start, groups=GROUPS, per_group=PER_GROUP, replicas=REPLICAS):
    """The placement in int64 NumPy, step by step as the module docstring says."""
    ids = np.asarray(ids, np.int64)
    first = per_group - replicas
    counts = np.bincount(ids.ravel(), minlength=groups * per_group)
    work = counts + np.where(counts > 0, ROWS_PER_EXPERT_LOAD, 0)
    work = work.reshape(groups, per_group)
    load = work.sum(axis=1) * groups
    movable = work[:, first:]
    flow = _level_flow(load, movable.sum(axis=1) * groups)
    passed = np.cumsum(movable, axis=1) - movable
    moves = ((2 * passed + movable) * groups <= 2 * flow[:, None]).sum(axis=1)
    home, offset = ids // per_group, ids % per_group
    replica = offset - first
    moved = (replica >= 0) & (replica < moves[home])
    placed = np.where(moved, (home + 1) % groups, home)
    local = np.where(moved, per_group + replica, offset)
    return np.where(placed == start // per_group, local, -1)


@pytest.mark.parametrize("tokens", [1, 16, 32, 300, 512])
@pytest.mark.parametrize("alpha", [0.3, 50.0])
def test_matches_the_reference_exactly(tokens, alpha):
    """Uniform-ish and hot-expert routing; 300 tokens leaves a partial pass."""
    rng = np.random.default_rng(tokens)
    ids = _routes(tokens, rng, rng.dirichlet(np.full(GROUPS * PER_GROUP, alpha)))
    local = _place(ids)
    for g in range(GROUPS):
        np.testing.assert_array_equal(local[g], _reference(ids, g * PER_GROUP))


@pytest.mark.parametrize("tokens", [1, 16, 32, 512])
def test_every_route_runs_once_on_a_group_holding_its_expert(tokens):
    ids = _routes(tokens, np.random.default_rng(tokens))
    local = _place(ids)
    placed = local >= 0
    assert (placed.sum(axis=0) == 1).all()
    assert (local < PER_GROUP + REPLICAS).all()
    np.testing.assert_array_equal(
        _global(local)[placed], np.broadcast_to(ids, local.shape)[placed]
    )


def test_only_replicated_experts_move_and_only_to_the_next_group():
    ids = _routes(32, np.random.default_rng(1))
    local = _place(ids)
    owner = np.argmax(local >= 0, axis=0)
    home = ids // PER_GROUP
    moved = owner != home
    assert moved.any()
    assert (owner[moved] == (home[moved] + 1) % GROUPS).all()
    assert (ids[moved] % PER_GROUP >= PER_GROUP - REPLICAS).all()


def test_an_expert_runs_on_one_group_per_call():
    """All routes of an expert land together, so its weights load once."""
    ids = _routes(32, np.random.default_rng(2))
    owner = np.argmax(_place(ids) >= 0, axis=0)
    for expert in np.unique(ids):
        assert len(np.unique(owner[ids == expert])) == 1


def test_balanced_routes_stay_home():
    """One route per group's first expert: nothing to level."""
    ids = np.arange(GROUPS)[None, :] * PER_GROUP
    local = _place(ids)
    np.testing.assert_array_equal(
        np.argmax(local >= 0, axis=0), np.arange(GROUPS)[None]
    )


def test_a_hot_group_hands_its_replicated_experts_on():
    """Every route on group 0's replicated experts: the flow moves about half
    of them to group 1 (and none of the routes anywhere else)."""
    first = PER_GROUP - REPLICAS
    ids = (first + np.arange(16 * TOPK) % REPLICAS).reshape(16, TOPK)
    owner = np.argmax(_place(ids) >= 0, axis=0)
    assert set(np.unique(owner)) == {0, 1}
    moved = np.unique(ids[owner == 1])
    assert 0 < len(moved) < REPLICAS


def test_the_busiest_group_shrinks_at_decode():
    """Distinct experts per group, the decode work: the busiest group comes
    within one expert of the mean on average (uniform routing, 32 tokens)."""
    rng = np.random.default_rng(3)
    linear, placed, mean = [], [], []
    for _ in range(20):
        ids = _routes(32, rng)
        local = _place(ids)
        per_group = [len(np.unique(row[row >= 0])) for row in local]
        placed.append(max(per_group))
        linear.append(np.bincount(np.unique(ids) // PER_GROUP, minlength=GROUPS).max())
        mean.append(np.mean(per_group))
    assert np.mean(placed) < np.mean(mean) + 1.0 < np.mean(linear)


def test_refuses_no_replicas():
    with pytest.raises(ValueError, match="replicas"):
        _place(np.zeros((1, TOPK), np.int32), replicas=0)


def test_an_immovable_busiest_group_moves_nothing():
    """Group 0's work is on its own experts (nothing to hand on); group 1's,
    as large, on its replicated ones. Group 0 sets the busiest load whatever
    moves, so the lowest feasible level is that load and every route stays
    home (the previous running-excess flow moved group 1's experts anyway)."""
    first = PER_GROUP - REPLICAS
    own = np.arange(8 * TOPK).reshape(8, TOPK) % first
    replicated = PER_GROUP + first + np.arange(8 * TOPK).reshape(8, TOPK) % REPLICAS
    ids = np.concatenate([own, replicated])
    local = _place(ids)
    for g in range(GROUPS):
        np.testing.assert_array_equal(local[g], _reference(ids, g * PER_GROUP))
    np.testing.assert_array_equal(np.argmax(local >= 0, axis=0), ids // PER_GROUP)


def test_refuses_more_tokens_than_vmem_holds():
    with pytest.raises(ValueError, match="at most"):
        _place(np.zeros((MAX_TOKENS + 8, TOPK), np.int32))


def _split_reference(ids, start, groups=GROUPS, per_group=PER_GROUP, replicas=REPLICAS):
    """The prefill placement in int64 NumPy, as ``_place_split_rows`` says."""
    ids = np.asarray(ids, np.int64)
    first = per_group - replicas
    counts = np.bincount(ids.ravel(), minlength=groups * per_group)
    work = counts + np.where(counts > 0, PREFILL_ROWS_PER_EXPERT_LOAD, 0)
    work = work.reshape(groups, per_group)
    mean = work.sum()
    load = work.sum(axis=1) * groups
    busiest = load.max()
    levels = mean + ((busiest - mean) * np.arange(128)) // 128
    levels[-1] = busiest
    movable = work[:, first:]
    for level in levels:  # the lowest level no group must exceed its own share
        flow = np.zeros(groups, np.int64)
        for step in range(2 * groups):
            g = step % groups
            flow[g] = max(0, load[g] + flow[g - 1] - level)
        if (flow <= movable.sum(axis=1) * groups).all():
            break
    passed = np.cumsum(movable, axis=1) - movable
    moves = ((passed + movable) * groups <= flow[:, None]).sum(axis=1)
    split_rows = np.zeros(groups, np.int64)
    for g in range(groups):
        if moves[g] < replicas:
            left = (flow[g] - passed[g, moves[g]] * groups) // groups
            left -= PREFILL_ROWS_PER_EXPERT_LOAD
            split_rows[g] = np.clip(left, 0, counts[g * per_group + first + moves[g]])
    home, offset = ids // per_group, ids % per_group
    replica = offset - first
    moved = (replica >= 0) & (replica < moves[home])
    split = replica == moves[home]
    flat = ids.ravel()
    rank = np.zeros(flat.shape, np.int64)
    seen = {}
    for i, e in enumerate(flat):  # token-major: earlier tokens first
        rank[i] = seen.get(e, 0)
        seen[e] = rank[i] + 1
    moved |= split & (rank.reshape(ids.shape) < split_rows[home])
    placed = np.where(moved, (home + 1) % groups, home)
    local = np.where(moved, per_group + replica, offset)
    return np.where(placed == start // per_group, local, -1)


@pytest.mark.parametrize("tokens", [SPLIT_MIN_TOKENS, 1536, 4096])
@pytest.mark.parametrize("alpha", [0.1, 0.7, 50.0])
def test_prefill_matches_the_split_reference_exactly(tokens, alpha):
    rng = np.random.default_rng(tokens)
    ids = _routes(tokens, rng, rng.dirichlet(np.full(GROUPS * PER_GROUP, alpha)))
    local = _place(ids)
    for g in range(GROUPS):
        np.testing.assert_array_equal(local[g], _split_reference(ids, g * PER_GROUP))
    placed = local >= 0
    assert (placed.sum(axis=0) == 1).all()
    np.testing.assert_array_equal(
        _global(local)[placed], np.broadcast_to(ids, local.shape)[placed]
    )


def test_prefill_levels_skewed_routing_better_than_whole_experts():
    """Hot-expert routing: the busiest group's prefill work (routes plus a
    weight load per touched expert) falls below what whole-expert moves leave,
    and some expert runs on two groups."""
    rng = np.random.default_rng(5)
    probs = rng.dirichlet(np.full(GROUPS * PER_GROUP, 0.05))
    ids = _routes(SPLIT_MIN_TOKENS * 4, rng, probs)
    local = _place(ids)
    whole = np.stack([_reference(ids, g * PER_GROUP) for g in range(GROUPS)])

    def excess(local):
        work = [
            (row := local[g][local[g] >= 0]).size
            + PREFILL_ROWS_PER_EXPERT_LOAD * len(np.unique(row))
            for g in range(GROUPS)
        ]
        return max(work) - np.mean(work)

    owner = np.argmax(local >= 0, axis=0)
    assert any(len(np.unique(owner[ids == e])) == 2 for e in np.unique(ids))
    # Whole-expert moves already take the level search's flows.
    assert excess(local) < 0.9 * excess(whole)


def test_prefill_of_partial_chunks_keeps_whole_experts():
    """The split counts whole 256-token chunks: other sizes keep whole experts."""
    rng = np.random.default_rng(7)
    ids = _routes(1500, rng, rng.dirichlet(np.full(GROUPS * PER_GROUP, 0.1)))
    local = _place(ids)
    for g in range(GROUPS):
        np.testing.assert_array_equal(local[g], _reference(ids, g * PER_GROUP))


def _partner_reference(
    ids, start, groups=GROUPS, per_group=PER_GROUP, replicas=REPLICAS
):
    """The prefill placement with partner replicas in int64 NumPy: each pair
    ``g, g + groups / 2`` levels first with the busier one's last expert (its
    first tokens' routes), then the ring flow of ``_split_reference`` on what
    is left, its split of a last expert taking the later tokens."""
    ids = np.asarray(ids, np.int64)
    first, cost = per_group - replicas, PREFILL_ROWS_PER_EXPERT_LOAD
    counts = np.bincount(ids.ravel(), minlength=groups * per_group)
    counts = counts.reshape(groups, per_group)
    work = counts + np.where(counts > 0, cost, 0)
    paired = _partner_flows(counts, work, groups, first, replicas, pair=True)
    ring = _partner_flows(counts, work, groups, first, replicas, pair=False)
    # The pairs level first only where that brings the busiest group lower.
    flow, movable, ring_counts, handed, _ = paired if paired[-1] < ring[-1] else ring
    passed = np.cumsum(movable, axis=1) - movable
    moves = ((passed + movable) * groups <= flow[:, None]).sum(axis=1)
    split_end = np.zeros(groups, np.int64)
    for g in range(groups):
        if moves[g] < replicas:
            left = (flow[g] - passed[g, moves[g]] * groups) // groups - cost
            split_end[g] = np.clip(left, 0, ring_counts[g, first + moves[g]])
            if moves[g] == replicas - 1:
                split_end[g] += handed[g]
    home, offset = ids // per_group, ids % per_group
    replica = offset - first
    flat = ids.ravel()
    rank = np.zeros(flat.shape, np.int64)
    seen = {}
    for i, e in enumerate(flat):  # token-major: earlier tokens first
        rank[i] = seen.get(e, 0)
        seen[e] = rank[i] + 1
    rank = rank.reshape(ids.shape)
    moved = (replica >= 0) & (replica < moves[home])
    moved |= (replica == moves[home]) & (rank < split_end[home])
    half = groups // 2
    to_partner = (offset == per_group - 1) & (rank < handed[home])
    placed = np.where(moved, (home + 1) % groups, home)
    placed = np.where(to_partner, (home + half) % groups, placed)
    local = np.where(moved, per_group + replica, offset)
    local = np.where(to_partner, per_group + replicas, local)
    return np.where(placed == start // per_group, local, -1)


def _partner_flows(counts, work, groups, first, replicas, *, pair):
    """``_partner_reference``'s level search, after the pair step or not:
    ``(flow, movable, ring_counts, handed, level)``, scaled by ``groups``."""
    cost = PREFILL_ROWS_PER_EXPERT_LOAD
    load = work.sum(axis=1)
    handed = np.zeros(groups, np.int64)
    half = groups // 2
    for g in range(half if pair else 0):
        busy, idle = (g, g + half) if load[g] >= load[g + half] else (g + half, g)
        rows = counts[busy, -1]
        moved = int(np.clip((abs(load[g] - load[g + half]) - cost) // 2, 0, rows))
        load[busy] -= moved + (cost if 0 < moved == rows else 0)
        load[idle] += moved + (cost if moved else 0)
        handed[busy] = moved
    ring_counts = counts.copy()
    ring_counts[:, -1] -= handed
    movable = work[:, first:].copy()
    movable[:, -1] = ring_counts[:, -1] + np.where(ring_counts[:, -1] > 0, cost, 0)
    mean, load = load.sum(), load * groups
    busiest = load.max()
    levels = mean + ((busiest - mean) * np.arange(128)) // 128
    levels[-1] = busiest
    for level in levels:
        flow = np.zeros(groups, np.int64)
        for step in range(2 * groups):
            g = step % groups
            flow[g] = max(0, load[g] + flow[g - 1] - level)
        if (flow <= movable.sum(axis=1) * groups).all():
            break
    return flow, movable, ring_counts, handed, level


def _hot_last_routes(tokens, rng, alpha=0.1):
    """Skewed routing whose hottest expert of each group is its last (where
    the rebalancer keeps it)."""
    probs = rng.dirichlet(np.full(GROUPS * PER_GROUP, alpha)).reshape(GROUPS, -1)
    hottest = probs.argmax(axis=1)
    rows = np.arange(GROUPS)
    probs[rows, hottest], probs[rows, -1] = probs[rows, -1], probs[rows, hottest]
    return _routes(tokens, rng, probs.ravel())


@pytest.mark.parametrize("tokens", [SPLIT_MIN_TOKENS, 4096])
@pytest.mark.parametrize("alpha", [0.05, 0.3, 50.0])
def test_partner_prefill_matches_the_reference_exactly(tokens, alpha):
    rng = np.random.default_rng(tokens + int(alpha * 100))
    ids = _hot_last_routes(tokens, rng, alpha)
    local = _place(ids, partner=1)
    for g in range(GROUPS):
        np.testing.assert_array_equal(local[g], _partner_reference(ids, g * PER_GROUP))


def test_partner_runs_every_route_once_on_a_group_holding_its_expert():
    rng = np.random.default_rng(11)
    ids = _hot_last_routes(2048, rng, 0.05)
    local = _place(ids, partner=1)
    placed = local >= 0
    assert (placed.sum(axis=0) == 1).all()
    assert (local < PER_GROUP + REPLICAS + 1).all()
    np.testing.assert_array_equal(
        _global(local)[placed], np.broadcast_to(ids, local.shape)[placed]
    )
    # Some last expert runs on its partner, and only last experts go there.
    on_partner = local == PER_GROUP + REPLICAS
    assert on_partner.any()
    assert (
        np.broadcast_to(ids, local.shape)[on_partner] % PER_GROUP == PER_GROUP - 1
    ).all()


def test_partner_levels_hot_last_experts_better_than_the_ring():
    """The busiest group's prefill work, mean over draws, falls well below the
    ring's alone when each group's hottest expert is its last."""
    rng = np.random.default_rng(13)

    def excess(local):
        work = [
            (row := local[g][local[g] >= 0]).size
            + PREFILL_ROWS_PER_EXPERT_LOAD * len(np.unique(row))
            for g in range(GROUPS)
        ]
        return max(work) - np.mean(work)

    ring, paired = [], []
    for _ in range(6):
        ids = _hot_last_routes(4096, rng, 0.05)
        ring.append(excess(_place(ids)))
        paired.append(excess(_place(ids, partner=1)))
    assert np.mean(paired) < 0.7 * np.mean(ring)
    assert (np.array(paired) <= np.array(ring) + 2 * PREFILL_ROWS_PER_EXPERT_LOAD).all()


def test_partner_leaves_decode_calls_unchanged():
    """Whole-expert (decode) calls ignore the partner copy."""
    rng = np.random.default_rng(17)
    ids = _hot_last_routes(32, rng, 0.05)
    np.testing.assert_array_equal(_place(ids, partner=1), _place(ids))


def test_partner_refuses_an_odd_ring():
    with pytest.raises(ValueError, match="partner"):
        _place(np.zeros((1, TOPK), np.int32), groups=7, partner=1)


HIDDEN = 256


def _onehot_inputs(tokens, rng, alpha=0.3):
    ids = _routes(tokens, rng, rng.dirichlet(np.full(GROUPS * PER_GROUP, alpha)))
    weights = jnp.asarray(rng.random(ids.shape), jnp.bfloat16)
    hidden = jnp.asarray(rng.normal(size=(tokens, HIDDEN)), jnp.bfloat16)
    return ids, weights, hidden


def _onehot_routing(
    ids, weights, hidden, group, valid=None, ring=(GROUPS, PER_GROUP, REPLICAS)
):
    groups, per_group, replicas = ring
    fn = jax.jit(
        lambda i, w, x, start, v: ring_replica_onehot_routing(
            i,
            w,
            x,
            start,
            num_groups=groups,
            experts_per_group=per_group,
            replicas=replicas,
            valid_tokens=v,
            interpret=True,
        )
    )
    v = None if valid is None else jnp.array([valid], jnp.int32)
    out = fn(
        jnp.asarray(ids, jnp.int32), weights, hidden, jnp.int32(group * per_group), v
    )
    return [np.asarray(x) for x in out]


def _onehot_reference(
    ids,
    weights,
    hidden,
    group,
    row_order=1,
    valid=None,
    ring=(GROUPS, PER_GROUP, REPLICAS),
):
    """The kernel's outputs from the reference placement in NumPy: routes
    sorted stably by local expert, other groups' routes last. ``row_order=-1``
    takes an expert's rows backwards (a wrong sort). Tokens from ``valid`` on
    are padding: placed from the valid tokens' routes alone, run nowhere."""
    groups, per_group, replicas = ring
    tokens, topk = ids.shape
    valid = tokens if valid is None else valid
    local = np.full((tokens, topk), -1)
    if valid:
        local[:valid] = _reference(
            ids[:valid], group * per_group, groups, per_group, replicas
        )
    experts = per_group + replicas
    key = np.where(local >= 0, local, experts)
    flat = (np.arange(tokens)[::row_order, None] * topk + np.arange(topk)).ravel()
    order = np.lexsort((flat, key.ravel()))
    position = np.empty(order.size, np.int64)
    position[order] = np.arange(order.size)
    weights = np.where(local >= 0, np.asarray(weights.astype(jnp.float32)), 0)
    combine = np.zeros((tokens, order.size), np.float32)
    combine[np.repeat(np.arange(tokens), topk), position] = weights.ravel()
    sizes = np.bincount(key.ravel(), minlength=experts + 1)[:experts]
    computed = np.arange(order.size) < sizes.sum()
    sorted_rows = np.asarray(hidden.astype(jnp.float32))[order // topk]
    return sizes, sorted_rows, combine, computed


def _assert_onehot_matches(got, want):
    sizes, sorted_rows, combine, computed = got
    np.testing.assert_array_equal(sizes, want[0])
    # Bit for bit: bf16 rows of hidden, 0 and the bf16 weights. Rows past
    # this rank's routes are not computed (the grouped matmuls read none).
    valid = want[0].sum()
    np.testing.assert_array_equal(
        sorted_rows[:valid].astype(np.float32), want[1][:valid]
    )
    np.testing.assert_array_equal(combine.astype(np.float32), want[2])
    np.testing.assert_array_equal(computed != 0, want[3])


@pytest.mark.parametrize("ring", [(2, 192, 24), (4, 96, 32)])
@pytest.mark.parametrize("tokens, valid", [(16, 8), (32, 25), (32, None)])
def test_onehot_routing_matches_the_reference_at_other_rings(ring, tokens, valid):
    groups, per_group, _ = ring
    rng = np.random.default_rng(tokens + groups)
    probs = rng.dirichlet(np.full(groups * per_group, 0.3))
    ids = np.stack(
        [
            rng.choice(groups * per_group, TOPK, replace=False, p=probs)
            for _ in range(tokens)
        ]
    )
    weights = jnp.asarray(rng.random(ids.shape), jnp.bfloat16)
    hidden = jnp.asarray(rng.normal(size=(tokens, HIDDEN)), jnp.bfloat16)
    for g in range(groups):
        _assert_onehot_matches(
            _onehot_routing(ids, weights, hidden, g, valid, ring),
            _onehot_reference(ids, weights, hidden, g, valid=valid, ring=ring),
        )


@pytest.mark.parametrize("tokens", [1, 8, 16, 32, 63])
@pytest.mark.parametrize("alpha", [0.3, 50.0])
def test_onehot_routing_matches_the_reference_exactly(tokens, alpha):
    ids, weights, hidden = _onehot_inputs(
        tokens, np.random.default_rng(100 + tokens), alpha
    )
    for g in range(GROUPS):
        got = _onehot_routing(ids, weights, hidden, g)
        assert got[1].dtype == got[2].dtype == jnp.bfloat16
        _assert_onehot_matches(got, _onehot_reference(ids, weights, hidden, g))


@pytest.mark.parametrize("tokens,topk", [(129, 4), (200, 4), (250, 4)])
def test_onehot_routing_takes_more_than_a_lane_tile_of_tokens(tokens, topk):
    """Fewer slots per token admit more tokens than one 128-lane tile."""
    rng = np.random.default_rng(tokens)
    probs = rng.dirichlet(np.full(GROUPS * PER_GROUP, 0.3))
    ids = np.stack(
        [
            rng.choice(GROUPS * PER_GROUP, topk, replace=False, p=probs)
            for _ in range(tokens)
        ]
    )
    weights = jnp.asarray(rng.random(ids.shape), jnp.bfloat16)
    hidden = jnp.asarray(rng.normal(size=(tokens, HIDDEN)), jnp.bfloat16)
    for g in (0, 5):
        _assert_onehot_matches(
            _onehot_routing(ids, weights, hidden, g),
            _onehot_reference(ids, weights, hidden, g),
        )


def test_onehot_routing_writes_every_block_of_a_busy_rank():
    """Routes on two groups' experts only: a rank sorts most of the 504
    routes, so the row blocks cycle through both VMEM slots several times."""
    rng = np.random.default_rng(11)
    ids = np.stack([rng.choice(2 * PER_GROUP, TOPK, replace=False) for _ in range(63)])
    weights = jnp.asarray(rng.random(ids.shape), jnp.bfloat16)
    hidden = jnp.asarray(rng.normal(size=(63, HIDDEN)), jnp.bfloat16)
    busiest = 0
    for g in range(3):
        want = _onehot_reference(ids, weights, hidden, g)
        _assert_onehot_matches(_onehot_routing(ids, weights, hidden, g), want)
        busiest = max(busiest, want[0].sum())
    assert busiest > 4 * 32


@pytest.mark.parametrize(
    "tokens,valid", [(16, 8), (16, 1), (32, 25), (32, 0), (63, 40)]
)
def test_onehot_routing_leaves_padding_tokens_out(tokens, valid):
    """Padding tokens route to no group and do not move the placement: the
    valid tokens get what a call on them alone would give them."""
    ids, weights, hidden = _onehot_inputs(tokens, np.random.default_rng(tokens + valid))
    # Padding tokens share their routes, as identical padded rows would.
    ids[valid:] = ids[0]
    routed = 0
    for g in range(GROUPS):
        got = _onehot_routing(ids, weights, hidden, g, valid)
        _assert_onehot_matches(
            got, _onehot_reference(ids, weights, hidden, g, valid=valid)
        )
        assert not got[2][valid:].astype(np.float32).any()
        routed += got[0].sum()
    assert routed == valid * TOPK


def test_onehot_routing_with_every_token_valid_is_unchanged():
    ids, weights, hidden = _onehot_inputs(32, np.random.default_rng(5))
    for g in (0, 7):
        want = _onehot_routing(ids, weights, hidden, g)
        got = _onehot_routing(ids, weights, hidden, g, valid=32)
        n = want[0].sum()
        np.testing.assert_array_equal(got[1][:n], want[1][:n])
        for i in (0, 2, 3):
            np.testing.assert_array_equal(got[i], want[i])


def test_onehot_routing_check_rejects_a_wrong_sort():
    """The check above sees the order of an expert's rows (hot experts take
    several), as the grouped matmul's rows do."""
    ids, weights, hidden = _onehot_inputs(32, np.random.default_rng(9))
    got = _onehot_routing(ids, weights, hidden, 3)
    with pytest.raises(AssertionError):
        _assert_onehot_matches(
            got, _onehot_reference(ids, weights, hidden, 3, row_order=-1)
        )


def test_onehot_routing_refuses_more_routes_than_it_sorts():
    tokens = ONEHOT_ROUTING_MAX_ROUTES // TOPK + 1
    with pytest.raises(ValueError, match="at most"):
        _onehot_routing(
            np.zeros((tokens, TOPK), np.int32),
            jnp.zeros((tokens, TOPK), jnp.bfloat16),
            jnp.zeros((tokens, HIDDEN), jnp.bfloat16),
            0,
        )


SCALE = 2.5


def _router_scores(tokens, rng, poison=False):
    """A bias-corrected sigmoid router's (choice, scores) over the experts,
    with tied choices; ``poison`` makes one row NaN and one +inf."""
    experts = GROUPS * PER_GROUP
    logits = rng.normal(size=(tokens, experts)).astype(np.float32)
    logits[:, 7] = logits[:, 300]
    scores = 1 / (1 + np.exp(-logits))
    choice = scores + (rng.normal(size=experts) * 0.01).astype(np.float32)
    if poison:
        scores[0] = np.nan
        choice[0] = np.nan
        scores[-1, :] = np.inf
    return jnp.asarray(choice), jnp.asarray(scores)


def _routed_then_placed(choice, scores, hidden, group, valid=None, scale=SCALE):
    """The chain the scores path replaces: the router's top-k kernel, the
    cast of its weights to the rows' dtype and fused_moe_gmm's zeroing of
    non-finite ones, then the routing kernel."""

    def chain(c, s, x, start, v):
        w, ids = select_gather(c, s, TOPK, True, scale, interpret=True)
        w = w.astype(x.dtype)
        w = jnp.where(jnp.isfinite(w), w, 0)
        return ring_replica_onehot_routing(
            ids,
            w,
            x,
            start,
            num_groups=GROUPS,
            experts_per_group=PER_GROUP,
            replicas=REPLICAS,
            valid_tokens=v,
            interpret=True,
        )

    v = None if valid is None else jnp.array([valid], jnp.int32)
    out = jax.jit(chain)(choice, scores, hidden, jnp.int32(group * PER_GROUP), v)
    return [np.asarray(x) for x in out]


def _placed_from_scores(choice, scores, hidden, group, valid=None):
    fn = jax.jit(
        lambda c, s, x, start, v: ring_replica_onehot_routing_from_scores(
            c,
            s,
            x,
            start,
            topk=TOPK,
            scale=SCALE,
            weights_dtype=x.dtype,
            num_groups=GROUPS,
            experts_per_group=PER_GROUP,
            replicas=REPLICAS,
            valid_tokens=v,
            interpret=True,
        )
    )
    v = None if valid is None else jnp.array([valid], jnp.int32)
    out = fn(choice, scores, hidden, jnp.int32(group * PER_GROUP), v)
    return [np.asarray(x) for x in out]


def _assert_bitwise(got, want):
    sizes, sorted_rows, combine, computed = got
    np.testing.assert_array_equal(sizes, want[0])
    valid = want[0].sum()
    assert valid == np.count_nonzero(computed)
    np.testing.assert_array_equal(
        sorted_rows[:valid].view(np.uint16), want[1][:valid].view(np.uint16)
    )
    np.testing.assert_array_equal(combine.view(np.uint16), want[2].view(np.uint16))
    np.testing.assert_array_equal(computed, want[3])


@pytest.mark.parametrize(
    "tokens,valid",
    [(1, None), (8, None), (16, None), (32, None), (42, None), (127, None)]
    + [(16, 8), (16, 1), (32, 25), (32, 0), (32, 32)],
)
def test_onehot_routing_from_scores_is_the_routed_chain_bit_for_bit(tokens, valid):
    rng = np.random.default_rng(300 + tokens + (valid or 0))
    choice, scores = _router_scores(tokens, rng, poison=tokens > 1)
    if valid is not None:
        # Padded rows are identical, so they share their routes.
        choice = choice.at[valid:].set(choice[0])
        scores = scores.at[valid:].set(scores[0])
    hidden = jnp.asarray(rng.normal(size=(tokens, HIDDEN)), jnp.bfloat16)
    for g in range(GROUPS):
        got = _placed_from_scores(choice, scores, hidden, g, valid)
        assert got[2].dtype == jnp.bfloat16
        _assert_bitwise(got, _routed_then_placed(choice, scores, hidden, g, valid))


def test_onehot_routing_from_scores_check_sees_the_weights_scale():
    """The bitwise check above fails on routes whose weights are scaled
    otherwise (the ids and order alone would agree)."""
    rng = np.random.default_rng(7)
    choice, scores = _router_scores(32, rng)
    hidden = jnp.asarray(rng.normal(size=(32, HIDDEN)), jnp.bfloat16)
    got = _placed_from_scores(choice, scores, hidden, 2)
    want = _routed_then_placed(choice, scores, hidden, 2, scale=2.0)
    with pytest.raises(AssertionError):
        _assert_bitwise(got, want)


def test_onehot_routing_from_scores_check_sees_the_padding():
    """... and on a call that routes the padded rows too."""
    rng = np.random.default_rng(8)
    choice, scores = _router_scores(32, rng)
    hidden = jnp.asarray(rng.normal(size=(32, HIDDEN)), jnp.bfloat16)
    got = _placed_from_scores(choice, scores, hidden, 2, valid=20)
    with pytest.raises(AssertionError):
        _assert_bitwise(got, _routed_then_placed(choice, scores, hidden, 2))


def test_onehot_routing_from_scores_refuses_more_rows_than_lanes():
    choice, scores = _router_scores(129, np.random.default_rng(0))
    with pytest.raises(ValueError, match="at most 128 tokens"):
        _placed_from_scores(choice, scores, jnp.zeros((129, HIDDEN), jnp.bfloat16), 0)


def _combine_case(tokens, valid, rng, hidden=HIDDEN):
    """A sorted prefix of ``valid`` routes, each weighted into one token, and
    rows past it as the grouped matmuls leave them: stale, NaN among them."""
    routes = tokens * TOPK
    rows = rng.normal(size=(routes, hidden)).astype(np.float32)
    rows[valid:] = 1e4
    rows[valid : valid + 3] = np.nan
    combine = np.zeros((tokens, routes), np.float32)
    combine[rng.integers(0, tokens, valid), np.arange(valid)] = rng.random(valid)
    computed = (np.arange(routes) < valid).astype(np.int32)
    return (
        jnp.asarray(combine, jnp.bfloat16),
        jnp.asarray(computed),
        jnp.asarray(rows, jnp.bfloat16),
    )


def _xla_combine(combine, computed, rows):
    """The combine as fused_moe_gmm wrote it before the kernel."""
    return (combine @ jnp.where(computed[:, None] != 0, rows, 0)).astype(rows.dtype)


def _kernel_combine(combine, computed, rows):
    fn = jax.jit(
        lambda c, k, r: ring_replica_onehot_combine(
            c, k, r, num_groups=GROUPS, interpret=True
        )
    )
    return fn(combine, computed, rows)


@pytest.mark.parametrize(
    "tokens, valid",
    [
        (32, 0),
        (32, 1),
        (32, 16),
        (32, 17),
        (32, 35),
        (32, 47),
        (32, 71),
        (32, 256),
        (16, 15),
        (16, 23),
        (16, 41),
        (16, 128),
        (3, 7),
        (3, 24),
    ],
)
def test_onehot_combine_matches_the_masked_matmul_exactly(tokens, valid):
    """Only the prefix's row blocks are read; the rest of the last block is
    zeroed, so the stale NaN rows past the prefix reach no token. Prefixes
    past ``routes / GROUPS`` rows (35, 47, 71, 23, 41, 24) take the blocks
    copied on the prefix length."""
    args = _combine_case(tokens, valid, np.random.default_rng(tokens * 1000 + valid))
    got = np.asarray(_kernel_combine(*args))
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(
        got.view(np.uint16), np.asarray(_xla_combine(*args)).view(np.uint16)
    )


def test_onehot_combine_check_catches_an_unmasked_block():
    """The check above sees a combine that reads the prefix's whole last
    block without zeroing its rows past the prefix (their NaN reaches every
    token through the matmul)."""
    combine, computed, rows = _combine_case(32, 35, np.random.default_rng(5))
    end = 48  # the prefix rounded up to whole 16-row blocks
    unmasked = (combine[:, :end] @ rows[:end]).astype(rows.dtype)
    want = np.asarray(_kernel_combine(combine, computed, rows))
    assert not np.array_equal(
        np.asarray(unmasked).view(np.uint16), want.view(np.uint16)
    )
