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
"""Tests for the GMM MoE path's replica routing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    gmm_replica_routing as rr,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    replica_holder_block,
    replica_source_block,
)

N, E, R = 8, 36, 18


def _skewed_ids(seed, tokens=1024, topk=8, sigma=1.2):
    rng = np.random.default_rng(seed)
    p = rng.lognormal(0.0, sigma, N * E)
    p /= p.sum()
    return np.stack(
        [rng.choice(N * E, size=topk, replace=False, p=p) for _ in range(tokens)]
    ).astype(np.int32)


def _cost(counts):
    c = np.asarray(counts).reshape(N, E)
    return np.where(c > 0, c + np.maximum(c, rr._WEIGHT_BOUND_ROWS), 0)


def _loads(counts, moved, r=R):
    cost = _cost(counts)
    loads = cost.sum(axis=1)
    words = -(-r // 31)
    for b in range(N):
        for j in range(r):
            if (int(moved[b * words + j // 31]) >> (j % 31)) & 1:
                loads[b] -= cost[b, j]
                loads[replica_holder_block(b, j, N)] += cost[b, j]
    return loads


def test_expert_counts_match_bincount():
    ids = _skewed_ids(0)
    valid = np.random.default_rng(1).random(ids.shape) < 0.9
    flat = jnp.asarray(ids.ravel())
    counts = rr.expert_counts(flat, jnp.asarray(valid.ravel()), n=N, e=E)
    expected = np.bincount(ids[valid], minlength=N * E)
    np.testing.assert_array_equal(np.asarray(counts), expected)
    counts = rr.expert_counts(flat, None, n=N, e=E)
    np.testing.assert_array_equal(np.asarray(counts), np.bincount(ids.ravel()))


@pytest.mark.parametrize("seed", range(4))
def test_balance_lowers_the_busiest_rank(seed):
    counts = np.bincount(_skewed_ids(seed).ravel(), minlength=N * E)
    moved = rr.balance_replicas(list(jnp.asarray(counts)), n=N, e=E, r=R)
    moved = [int(m) for m in moved]
    before = _loads(counts, [0] * N)
    after = _loads(counts, moved)
    assert after.sum() == before.sum()
    assert after.max() < before.max()
    assert all(0 <= m < 1 << R for m in moved)


def test_balance_packs_32_or_more_replicas_into_several_words():
    counts = np.bincount(_skewed_ids(5).ravel(), minlength=N * E)
    r = 35
    moved = [
        int(m) for m in rr.balance_replicas(list(jnp.asarray(counts)), n=N, e=E, r=r)
    ]
    assert len(moved) == 2 * N
    assert _loads(counts, moved, r).max() < _loads(counts, [0] * 2 * N, r).max()
    ids = _skewed_ids(6, tokens=256)
    slots = np.stack(
        [
            np.asarray(
                rr.local_slots(jnp.asarray(ids), jnp.asarray(moved), b, n=N, e=E, r=r)
            )
            for b in range(N)
        ]
    )
    assert ((slots >= 0).sum(axis=0) == 1).all()


def test_balance_leaves_a_balanced_step_alone():
    counts = np.full(N * E, 100, np.int32)
    moved = rr.balance_replicas(list(jnp.asarray(counts)), n=N, e=E, r=R)
    assert [int(m) for m in moved] == [0] * N


@pytest.mark.parametrize("seed", range(3))
def test_every_route_runs_on_one_rank_in_the_slot_holding_its_expert(seed):
    ids = _skewed_ids(seed, tokens=256)
    moved = jnp.asarray(
        np.random.default_rng(seed).integers(0, 1 << R, N), dtype=jnp.int32
    )
    slots = np.stack(
        [
            np.asarray(rr.local_slots(jnp.asarray(ids), moved, b, n=N, e=E, r=R))
            for b in range(N)
        ]
    )
    assert ((slots >= 0).sum(axis=0) == 1).all()
    holder = (slots >= 0).argmax(axis=0)
    slot = slots.max(axis=0)
    expert = np.where(
        slot < E,
        holder * E + slot,
        np.vectorize(replica_source_block)(holder, slot - E, N) * E + slot - E,
    )
    np.testing.assert_array_equal(expert, ids)
    away = slot >= E
    owner, j = ids // E, ids % E
    assert (j[away] < R).all()
    np.testing.assert_array_equal(
        (np.asarray(moved)[owner] >> np.minimum(j, R - 1)) & (j < R), away
    )
    # A negative id runs nowhere.
    neg = rr.local_slots(jnp.full((4,), -1, jnp.int32), moved, 0, n=N, e=E, r=R)
    assert (np.asarray(neg) == -1).all()


@pytest.mark.tpu_test
@pytest.mark.parametrize("seed", range(2))
def test_replica_moves_kernel_matches_balance(seed):
    assert jax.default_backend() == "tpu"
    counts = np.bincount(_skewed_ids(seed).ravel(), minlength=N * E)
    moved = jax.jit(lambda c: rr.replica_moves(c, n=N, e=E, r=R))(
        jnp.asarray(counts, jnp.int32)
    )
    expected = rr.balance_replicas(list(jnp.asarray(counts)), n=N, e=E, r=R)
    np.testing.assert_array_equal(np.asarray(moved), [int(m) for m in expected])
