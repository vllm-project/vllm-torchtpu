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
"""CPU unit tests for layers.core.expert_placement."""

import numpy as np
import pytest

from vllm_torchtpu.layers.core import expert_placement as core


def test_balance_skewed_counts_ep8_and_ep16():
    rng = np.random.default_rng(0)
    num_experts = 128
    # Skewed counts concentrated on low expert IDs so linear placement is unbalanced.
    counts = np.zeros(num_experts, dtype=np.int64)
    counts[:16] = rng.integers(500, 1000, size=16)
    counts[16:] = rng.integers(1, 50, size=num_experts - 16)

    for ep_size in (8, 16):
        local = num_experts // ep_size
        slots = core.balance(counts, ep_size)
        assert slots.dtype == np.int32
        assert np.array_equal(np.sort(slots), np.arange(num_experts))

        linear_load = counts.reshape(ep_size, local).sum(axis=1)
        balanced_load = np.zeros(ep_size, dtype=np.int64)
        for e, s in enumerate(slots):
            balanced_load[s // local] += counts[e]
        assert balanced_load.max() < linear_load.max() * 0.5
        # Within each rank, logical order is preserved.
        for r in range(ep_size):
            members = np.flatnonzero((slots >= r * local) & (slots < (r + 1) * local))
            assert np.array_equal(slots[members], r * local + np.arange(local))


def test_balance_ties_go_to_lower_expert_and_rank():
    slots = core.balance(np.ones(8, dtype=np.int64), ep_size=4)
    # Experts 0,1,2,3 land on ranks 0,1,2,3 first; then 4,5,6,7.
    assert slots.tolist() == [0, 2, 4, 6, 1, 3, 5, 7]


def test_balance_rejects_bad_ep_size():
    with pytest.raises(ValueError, match="do not split"):
        core.balance(np.ones(10), ep_size=4)
    with pytest.raises(ValueError, match="do not split"):
        core.balance(np.ones(8), ep_size=0)


def test_validate_and_save_load_roundtrip(tmp_path):
    names = ["model.layers.0.mlp.experts", "model.layers.1.mlp.experts"]
    slots = np.stack(
        [
            core.balance(np.arange(16, dtype=np.int64), ep_size=4),
            np.arange(16, dtype=np.int32)[::-1],
        ]
    )
    path = str(tmp_path / "placement.npz")
    core.save(path, slots, names, ep_size=4)
    loaded, ep_size = core.load(path)
    assert ep_size == 4
    assert list(loaded) == names
    for name, expected in zip(names, slots):
        assert loaded[name].dtype == np.int32
        assert np.array_equal(loaded[name], expected)

    with pytest.raises(ValueError, match="permutation"):
        core.validate(np.zeros((1, 8), dtype=np.int32), ["l0"], ep_size=2)
    with pytest.raises(ValueError, match="repeat"):
        core.validate(np.stack([np.arange(8), np.arange(8)]), ["l0", "l0"], ep_size=2)
    with pytest.raises(ValueError, match="one name per layer"):
        core.validate(np.arange(8)[None, :], ["l0", "l1"], ep_size=2)


def test_balance_with_replicas_and_load_full_roundtrip(tmp_path):
    counts = np.array([1000, 100, 10, 10, 10, 10, 10, 10], dtype=np.float64)
    slot_table, rep_counts, num_slots = core.balance_with_replicas(
        counts, ep_size=4, extra_per_rank=1
    )
    assert num_slots == 12
    assert rep_counts[0] >= 3
    path = str(tmp_path / "replicas.npz")
    core.save_replicas(
        path, slot_table[None, :, :], rep_counts[None, :], ["l0"], 4, num_slots
    )
    slots_first, ep_size, replicas, loaded_num_slots = core.load_full(path)
    assert ep_size == 4
    assert loaded_num_slots == 12
    assert replicas is not None
    assert np.array_equal(slots_first["l0"], slot_table[:, 0])
    assert np.array_equal(replicas["l0"][0], slot_table)
    assert np.array_equal(replicas["l0"][1], rep_counts)


def test_validate_replicas_rejects_malformed():
    valid_tbl = np.array([[[0, 3], [1, 4], [2, -1], [5, -1]]])
    valid_rep = np.array([[2, 2, 1, 1]])
    core.validate_replicas(valid_tbl, valid_rep, ["l0"], ep_size=2, num_slots=6)

    dup_rank_tbl = np.array([[[0, 1], [2, 4], [3, -1], [5, -1]]])
    with pytest.raises(ValueError, match="duplicate rank"):
        core.validate_replicas(dup_rank_tbl, valid_rep, ["l0"], ep_size=2, num_slots=6)

    bad_pad_tbl = np.array([[[0, 3], [1, 4], [2, 0], [5, -1]]])
    with pytest.raises(ValueError, match="padding must be -1"):
        core.validate_replicas(bad_pad_tbl, valid_rep, ["l0"], ep_size=2, num_slots=6)


def test_save_and_load_counts_sums_by_layer_name(tmp_path):
    d = str(tmp_path / "counts")
    tmp_path.joinpath("counts").mkdir()
    names_a = ["l0", "l1"]
    names_b = ["l1", "l0"]
    c_a = np.array([[1, 2, 3, 4], [10, 20, 30, 40]], dtype=np.int64)
    c_b = np.array([[100, 200, 300, 400], [5, 6, 7, 8]], dtype=np.int64)
    core.save_counts(f"{d}/{core.COUNTS_PREFIX}dp0.npz", c_a, names_a)
    core.save_counts(f"{d}/{core.COUNTS_PREFIX}dp1.npz", c_b, names_b)

    total, names = core.load_counts([d])
    assert names == names_a
    assert np.array_equal(
        total,
        np.array([[6, 8, 10, 12], [110, 220, 330, 440]], dtype=np.int64),
    )


def test_cli_main_perm_and_replicas(tmp_path):
    counts_dir = tmp_path / "counts"
    counts_dir.mkdir()
    counts = np.array([[500, 50, 40, 30, 20, 10, 5, 5]], dtype=np.int64)
    core.save_counts(
        str(counts_dir / f"{core.COUNTS_PREFIX}dp0.npz"), counts, ["layers.0.experts"]
    )
    perm_out = tmp_path / "perm.npz"
    core.main([str(counts_dir), str(perm_out), "--ep-size", "2"])
    _, ep_perm, reps_perm, ns_perm = core.load_full(str(perm_out))
    assert ep_perm == 2 and reps_perm is None and ns_perm is None

    rep_out = tmp_path / "rep.npz"
    core.main(
        [str(counts_dir), str(rep_out), "--ep-size", "2", "--extra-per-rank", "1"]
    )
    _, ep_rep, reps_rep, ns_rep = core.load_full(str(rep_out))
    assert ep_rep == 2 and reps_rep is not None and ns_rep == 10
