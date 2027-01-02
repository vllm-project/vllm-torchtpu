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
"""Tests for the TPU_EXPERT_PLACEMENT table builder."""

import json
import re

import numpy as np
import pytest

from vllm_torchtpu.layers.adapter import expert_placement
from vllm_torchtpu.tools import build_expert_placement as builder

E, EP = 256, 16


def _skewed_counts(seed=0):
    rng = np.random.default_rng(seed)
    counts = rng.gamma(2.0, 100.0, size=E)
    counts[:16] *= 3  # hot experts on linear rank 0
    return counts


def _rank_loads(ranks, counts):
    return np.array([counts[held].sum() for held in ranks])


def _write_counts(path, layers, counts):
    builder.save_counts(
        path,
        np.asarray(layers, dtype=np.int64),
        np.asarray(counts, dtype=np.int64),
    )


def test_balance_is_a_full_placement():
    counts = np.stack([_skewed_counts(), _skewed_counts(1)])
    placed = builder.balance(counts, EP)
    assert len(placed) == 2
    for ranks in placed:
        assert len(ranks) == EP and all(len(held) == E // EP for held in ranks)
        assert sorted(e for held in ranks for e in held) == list(range(E))
        # Each rank holds its experts in ascending order.
        assert all(held == sorted(held) for held in ranks)
    assert builder.balance(counts, EP) == placed
    # Each layer is balanced on its own counts.
    assert builder.balance(counts[1:], EP) == placed[1:]


def test_balance_evens_the_busiest_rank():
    counts = _skewed_counts(1)
    linear = counts.reshape(EP, -1).sum(1)
    balanced = _rank_loads(builder.balance(counts[None], EP)[0], counts)
    assert linear.max() / linear.mean() > 2.0
    # The largest-first fill ends within one expert's count of the mean.
    assert balanced.max() - balanced.mean() <= counts.max()
    assert balanced.max() / balanced.mean() < 1.1
    np.testing.assert_allclose(balanced.sum(), counts.sum())


def test_balance_one_expert_per_rank_and_bad_split():
    counts = np.stack([_skewed_counts()[:EP], np.ones(EP)])
    # One expert per rank: every expert stays on its linear rank.
    assert builder.balance(counts, EP) == [[[e] for e in range(EP)]] * 2
    with pytest.raises(ValueError, match="do not split"):
        builder.balance(np.ones((1, 10)), 4)


def test_counts_files_sum_by_layer(tmp_path):
    rng = np.random.default_rng(0)
    first, second = rng.integers(0, 100, size=(2, 2, 64))
    engines = tmp_path / "counts"
    engines.mkdir()
    _write_counts(engines / "routing-counts-dp0-pp0-a.npz", [7, 3], first)
    _write_counts(engines / "routing-counts-dp1-pp0-a.npz", [7, 3], second)
    # Another file in the same directory is not read.
    (engines / "placement.json").write_text("{}")
    stage = tmp_path / "routing-counts-dp0-pp1-b.npz"
    _write_counts(stage, [12], np.ones((1, 64)))
    counts = builder.load_counts([str(engines), str(stage)])
    assert list(counts) == [3, 7, 12]
    assert all(row.dtype == np.int64 for row in counts.values())
    np.testing.assert_array_equal(counts[7], first[0] + second[0])
    np.testing.assert_array_equal(counts[3], first[1] + second[1])
    np.testing.assert_array_equal(counts[12], np.ones(64))


def test_load_counts_rejects_bad_inputs(tmp_path):
    _write_counts(tmp_path / "a.npz", [0], np.ones((1, 64)))
    _write_counts(tmp_path / "b.npz", [0], np.ones((1, 32)))
    with pytest.raises(ValueError, match="experts"):
        builder.load_counts([str(tmp_path / "a.npz"), str(tmp_path / "b.npz")])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="routing-counts"):
        builder.load_counts([str(tmp_path / "empty")])
    data = (tmp_path / "a.npz").read_bytes()
    for name, content in (("short.npz", data[: len(data) // 2]), ("zero.npz", b"")):
        (tmp_path / name).write_bytes(content)
        with pytest.raises(ValueError, match=name):
            builder.load_counts([str(tmp_path / name)])


@pytest.mark.parametrize(
    "layers, counts, bad",
    [
        pytest.param([[0], [1]], np.ones((2, 8), np.int64), "layers", id="2d_layers"),
        pytest.param([-1], np.ones((1, 8), np.int64), "layers", id="negative_layer"),
        pytest.param([0.5], np.ones((1, 8), np.int64), "layers", id="float_layer"),
        pytest.param([0, 1], np.ones((1, 8), np.int64), "counts", id="fewer_rows"),
        pytest.param([0], np.ones((2, 8), np.int64), "counts", id="more_rows"),
        pytest.param([0], np.ones(8, np.int64), "counts", id="1d_counts"),
        pytest.param([0], -np.ones((1, 8), np.int64), "counts", id="negative_count"),
        pytest.param([0], np.full((1, 8), 0.5), "counts", id="float_count"),
    ],
)
def test_load_counts_checks_layers_and_counts(tmp_path, layers, counts, bad):
    path = tmp_path / "routing-counts-bad.npz"
    np.savez(path, counts=counts, layers=np.asarray(layers))
    # The error names the file and the array that is wrong.
    with pytest.raises(ValueError, match=re.escape(f"{path}: {bad} must be")):
        builder.load_counts([str(path)])


def test_cli_writes_a_table_placement_accepts(tmp_path, capsys):
    rng = np.random.default_rng(1)
    files = tmp_path / "counts"
    files.mkdir()
    rows = rng.integers(1, 1000, size=(2, 3, 64))
    for engine, counts in enumerate(rows):
        _write_counts(files / f"routing-counts-dp{engine}-pp0-a.npz", [1, 4, 9], counts)
    out = tmp_path / "placement.json"
    builder.main([str(files), "-o", str(out), "--ep-size", "8"])
    placement = expert_placement.parse(json.loads(out.read_text()), str(out))
    assert placement.experts == 64 and placement.shards == 8
    assert sorted(placement.layers) == [1, 4, 9]
    for layer, ranks in zip((1, 4, 9), builder.balance(rows.sum(0), 8)):
        assert placement.ranks(layer) == tuple(tuple(held) for held in ranks)
    lines = capsys.readouterr().out.splitlines()
    assert sum("linear ->" in line for line in lines) == 3 and "wrote" in lines[-1]

    rows[:, 1] = 0
    for engine, counts in enumerate(rows):
        _write_counts(files / f"routing-counts-dp{engine}-pp0-a.npz", [1, 4, 9], counts)
    with pytest.raises(ValueError, match=r"no routes counted for 1 of 3 .*layer 4"):
        builder.main([str(files), "-o", str(out), "--ep-size", "8"])


def test_cli_refuses_mixed_expert_counts(tmp_path):
    _write_counts(tmp_path / "routing-counts-a.npz", [0], np.ones((1, 64)))
    _write_counts(tmp_path / "routing-counts-b.npz", [1], np.ones((1, 32)))
    with pytest.raises(ValueError, match="a table holds one"):
        builder.main(
            [str(tmp_path), "-o", str(tmp_path / "out.json"), "--ep-size", "8"]
        )


def test_cli_takes_the_table_path_only_as_an_option(tmp_path, capsys):
    files = [tmp_path / f"routing-counts-{engine}.npz" for engine in range(2)]
    for file in files:
        _write_counts(file, [0], np.ones((1, 64)))
    before = [file.read_bytes() for file in files]
    # Without -o, the last counts file is not taken as the table path.
    with pytest.raises(SystemExit):
        builder.main([*map(str, files), "--ep-size", "8"])
    assert "-o/--output" in capsys.readouterr().err
    assert [file.read_bytes() for file in files] == before


def test_balance_with_replicas_and_cli_extra_per_rank(tmp_path, capsys):
    counts = np.stack([_skewed_counts(3), _skewed_counts(4)])
    counts[:, 0] *= 20  # extreme hotspot on expert 0
    extra = 2
    placed = builder.balance_with_replicas(counts, EP, extra_per_rank=extra)
    local = E // EP + extra
    per_rank = E // EP
    for row, ranks in zip(counts, placed, strict=True):
        assert len(ranks) == EP
        assert all(len(held) == local and len(set(held)) == local for held in ranks)
        seen = {e for held in ranks for e in held}
        assert seen == set(range(E))
        reps = np.bincount([e for held in ranks for e in held], minlength=E)
        assert reps[0] == int(reps.max()) and reps[0] > 1
        linear = row.reshape(EP, per_rank).sum(1)
        balanced = np.array([sum(row[e] / reps[e] for e in held) for held in ranks])
        assert balanced.max() / balanced.mean() < linear.max() / linear.mean()

    files = tmp_path / "counts"
    files.mkdir()
    _write_counts(files / "routing-counts-dp0-pp0.npz", [0, 1], counts.astype(np.int64))
    out = tmp_path / "replicas.json"
    builder.main(
        [
            str(files),
            "-o",
            str(out),
            "--ep-size",
            str(EP),
            "--extra-per-rank",
            str(extra),
        ]
    )
    data = json.loads(out.read_text())
    assert data["extra_per_rank"] == extra
    placement = expert_placement.parse(data, str(out))
    assert placement.extra_per_rank == extra
    assert placement.num_slots() == EP * local
    assert placement.has_replicas(0) and placement.has_replicas(1)
    lines = capsys.readouterr().out.splitlines()
    assert sum("slots=" in line for line in lines) >= 2


def test_balance_with_replicas_two_hot_experts_ep2():
    counts = np.array([[100, 100, 1, 1]], dtype=np.int64)
    (ranks,) = builder.balance_with_replicas(counts, ep_size=2, extra_per_rank=1)
    assert all(len(held) == 3 and len(set(held)) == 3 for held in ranks)
    reps = np.bincount([e for held in ranks for e in held], minlength=4)
    assert reps.tolist() == [2, 2, 1, 1]
    linear = counts[0].reshape(2, 2).sum(1)
    balanced = np.array([sum(counts[0][e] / reps[e] for e in held) for held in ranks])
    assert balanced.max() / balanced.mean() < linear.max() / linear.mean()
