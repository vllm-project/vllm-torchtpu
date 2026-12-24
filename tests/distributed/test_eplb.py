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
"""Online expert load balancing: placement planning, the exchange that
installs a placement, and routing through the slot table (CPU only)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed import eplb, eplb_plan

EP = 16
EXPERTS = 256
# tpu7x mesh order: the EP rank at each mesh index (ascending device id).
MESH_ORDER = (8, 9, 12, 13, 14, 15, 10, 11, 0, 1, 4, 5, 6, 7, 2, 3)


def _skewed_load(seed: int) -> np.ndarray:
    """Per-expert routed rows with one expert taking most tokens, as
    random-token prompts route GLM-5.2."""
    rng = np.random.default_rng(seed)
    load = rng.gamma(0.7, 400.0, EXPERTS)
    load[rng.integers(EXPERTS)] = 0.8 * load.sum()
    return load


@pytest.mark.parametrize("extra", [0, 1])
def test_plan_unloads_the_busiest_rank(extra):
    load = _skewed_load(0)
    old = eplb.initial_placement(EXPERTS, EP, extra)
    max_copies = EP if extra else 1
    new, before, after = eplb_plan.plan_layer(load, old, EP, max_copies, 0.05)
    assert new is not None
    assert new.shape == old.shape
    assert set(new.tolist()) == set(range(EXPERTS))
    assert after < before
    assert after == pytest.approx(
        eplb_plan.rank_loads(load, new, EP).max() / (load.sum() / EP)
    )
    if extra:
        # The hot expert alone outweighs a mean rank; only copies get under it.
        assert after < 1.2
    again, *_ = eplb_plan.plan_layer(load, old, EP, max_copies, 0.05)
    np.testing.assert_array_equal(new, again)


def test_balanced_layer_is_kept():
    load = np.full(EXPERTS, 100.0)
    old = eplb.initial_placement(EXPERTS, EP, 0)
    new, before, after = eplb_plan.plan_layer(load, old, EP, 1, 0.05)
    assert new is None
    assert before == after == pytest.approx(1.0)


@pytest.mark.parametrize("extra", [0, 1])
def test_exchange_installs_the_placement(extra):
    slots = EXPERTS // EP + extra
    old = eplb.initial_placement(EXPERTS, EP, extra)
    max_copies = EP if extra else 1
    for seed in range(5):
        new, *_ = eplb_plan.plan_layer(_skewed_load(seed), old, EP, max_copies, 0.0)
        x = eplb_plan.plan_exchange(old, new, EP, 2 * slots, MESH_ORDER)
        assert x is not None
        by_mesh = [old.reshape(EP, slots)[r].tolist() for r in MESH_ORDER]
        got = eplb_plan.simulate_exchange(by_mesh, x)
        assert got == [new.reshape(EP, slots)[r].tolist() for r in MESH_ORDER]
        np.testing.assert_array_equal(x.recv_sz, x.send_sz.T)
        assert x.moved == int(
            sum(
                e not in set(old.reshape(EP, slots)[r].tolist())
                for r in range(EP)
                for e in new.reshape(EP, slots)[r].tolist()
            )
        )
        old = new


def test_exchange_refuses_an_overfull_send_buffer():
    old = eplb.initial_placement(EXPERTS, EP, 1)
    # Expert 0, held once, copied to every rank.
    new = old.copy().reshape(EP, -1)
    new[:, -1] = 0
    new = new.reshape(-1)
    assert eplb_plan.plan_exchange(old, new, EP, 4, MESH_ORDER) is None
    assert eplb_plan.plan_exchange(old, new, EP, 34, MESH_ORDER) is not None


def test_replica_table():
    phys2log = np.array([2, 0, 1, 2])
    log2phys, copies = eplb_plan.replica_table(phys2log, 3, 2)
    np.testing.assert_array_equal(copies, [1, 1, 2])
    np.testing.assert_array_equal(log2phys, [[1, 1], [2, 2], [0, 3]])
    with pytest.raises(ValueError, match="hold no slot"):
        eplb_plan.replica_table(np.array([0, 0, 1, 1]), 3, 2)


def _layer(phys2log: np.ndarray, num_experts: int, max_copies: int):
    log2phys, copies = eplb_plan.replica_table(phys2log, num_experts, max_copies)
    table = torch.from_numpy(log2phys if max_copies > 1 else log2phys[:, 0])
    return SimpleNamespace(
        **{
            eplb.SLOTS_ATTR: table,
            eplb.COPIES_ATTR: torch.from_numpy(copies),
            eplb.LOAD_ATTR: torch.zeros(num_experts, dtype=torch.int32),
        }
    )


def test_route_to_slots_counts_and_spreads_copies():
    phys2log = np.array([3, 1, 0, 2, 3, 3])  # expert 3 in slots 0, 4 and 5
    layer = _layer(phys2log, 4, 3)
    ids = torch.tensor([[3, 1], [3, 0], [3, 2], [2, 3]], dtype=torch.int32)
    weights = torch.ones(ids.shape)
    weights[1, 1] = 0  # a padding route
    slots = eplb.route_to_slots(layer, ids, weights)
    np.testing.assert_array_equal(phys2log[slots.numpy()], ids.numpy())
    # Rows t pick copy t % 3 of expert 3.
    assert slots[:3, 0].tolist() == [0, 4, 5]
    assert slots[3, 1].item() == 0
    assert getattr(layer, eplb.LOAD_ATTR).tolist() == [0, 1, 2, 4]


def test_slot_weights_follow_the_table():
    """An MoE evaluated through the slot table and slot-ordered weights gives
    the logical MoE's output; a stale table (weights moved, map not) does
    not."""
    rng = np.random.default_rng(1)
    experts, ep, extra = 16, 4, 1
    slots = experts // ep + extra
    weights = rng.standard_normal((experts, 8))
    x = rng.standard_normal((32, 8))
    ids = torch.from_numpy(rng.integers(0, experts, (32, 2)).astype(np.int32))
    ref = np.stack([(x[t] * weights[ids[t].numpy()]).sum() for t in range(32)])
    old = eplb.initial_placement(experts, ep, extra)
    new, *_ = eplb_plan.plan_layer(
        np.bincount(ids.numpy().ravel(), minlength=experts).astype(float),
        old,
        ep,
        ep,
        0.0,
    )
    xchg = eplb_plan.plan_exchange(old, new, ep, 2 * slots, tuple(range(ep)))
    by_rank = [[weights[e] for e in old.reshape(ep, slots)[r]] for r in range(ep)]
    slot_weights = np.concatenate(eplb_plan.simulate_exchange(by_rank, xchg))

    def moe(phys2log):
        layer = _layer(phys2log, experts, ep)
        s = eplb.route_to_slots(layer, ids, torch.ones(ids.shape)).numpy()
        return np.stack([(x[t] * slot_weights[s[t]]).sum() for t in range(32)])

    np.testing.assert_allclose(moe(new), ref)
    assert not np.allclose(moe(old), ref)


def _schedule(first: int, steps: int, idle: set[int] = frozenset()) -> list[int]:
    """Steps at which a host-only Rebalancer stub rebalances."""
    rb = eplb.Rebalancer.__new__(eplb.Rebalancer)
    rb.layers = {
        3: SimpleNamespace(**{eplb.LOAD_ATTR: torch.ones(4, dtype=torch.int32)})
    }
    rb.steps = 0
    rb.next_at = rb.gap = max(1, first)
    fired = []
    rb.rebalance = lambda: fired.append(rb.steps)
    for step in range(1, steps + 1):
        rb.on_step(min_tokens_across_dp=0 if step in idle else 1)
    assert getattr(rb.layers[3], eplb.LOAD_ATTR).sum() == 0  # warmup counts dropped
    return fired


def test_rebalance_gaps_double_up_to_the_interval(monkeypatch):
    monkeypatch.setenv("TPU_EPLB_INTERVAL", "2000")
    assert _schedule(200, 9000) == [200, 600, 1400, 3000, 5000, 7000, 9000]
    assert _schedule(0, 8) == [1, 3, 7]
    # A due rebalance waits for a step where every rank has tokens.
    assert _schedule(200, 700, idle={200, 201}) == [202, 602]


def test_route_to_slots_permutation_table():
    rng = np.random.default_rng(2)
    phys2log = rng.permutation(EXPERTS)
    layer = _layer(phys2log, EXPERTS, 1)
    ids = torch.from_numpy(rng.integers(0, EXPERTS, (64, 8)).astype(np.int32))
    slots = eplb.route_to_slots(layer, ids, torch.ones(ids.shape))
    assert slots.dtype == torch.int32 and slots.shape == ids.shape
    np.testing.assert_array_equal(phys2log[slots.numpy()], ids.numpy())
    np.testing.assert_array_equal(
        getattr(layer, eplb.LOAD_ATTR).numpy(),
        np.bincount(ids.numpy().ravel(), minlength=EXPERTS),
    )


def test_route_to_slots_copies_beyond_256_slots():
    """Slot ids above 256 (rank 15's slots with an extra slot each) come out
    exact through the copies path."""
    old = eplb.initial_placement(EXPERTS, EP, 1)
    new, *_ = eplb_plan.plan_layer(_skewed_load(3), old, EP, EP, 0.0)
    assert new.shape[0] == 272
    layer = _layer(new, EXPERTS, EP)
    rng = np.random.default_rng(4)
    ids = torch.from_numpy(rng.integers(0, EXPERTS, (512, 8)).astype(np.int32))
    slots = eplb.route_to_slots(layer, ids, torch.ones(ids.shape)).numpy()
    np.testing.assert_array_equal(new[slots], ids.numpy())
    assert slots.max() > 256
