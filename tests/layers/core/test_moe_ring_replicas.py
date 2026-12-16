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
"""Placement of routes over ring-replicated experts."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.layers.core.moe_ring_replicas import ring_replica_local_ids

GROUPS, PER_GROUP, REPLICAS, TOPK = 8, 48, 24, 8


def _place(ids, groups=GROUPS, per_group=PER_GROUP, replicas=REPLICAS):
    """Every group's local ids for ``ids``, as [groups, *ids.shape]."""
    fn = jax.jit(
        lambda i, start: ring_replica_local_ids(
            i,
            start,
            num_groups=groups,
            experts_per_group=per_group,
            replicas=replicas,
        )
    )
    ids = jnp.asarray(ids, jnp.int32)
    return np.stack(
        [np.asarray(fn(ids, jnp.int32(g * per_group))) for g in range(groups)]
    )


def _global(local, groups=GROUPS, per_group=PER_GROUP, replicas=REPLICAS):
    """Local ids back to global ones: own experts, then the previous group's
    last ``replicas``."""
    g = np.arange(groups).reshape(-1, *([1] * (local.ndim - 1)))
    replica_base = (g - 1) % groups * per_group + per_group - replicas
    return np.where(
        local < per_group, g * per_group + local, replica_base + local - per_group
    )


def _routes(tokens, rng, probs=None):
    experts = GROUPS * PER_GROUP
    return np.stack(
        [rng.choice(experts, TOPK, replace=False, p=probs) for _ in range(tokens)]
    )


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
