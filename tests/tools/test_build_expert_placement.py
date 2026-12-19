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
    np.savez(
        path,
        counts=np.asarray(counts, dtype=np.int64),
        layers=np.asarray(layers, dtype=np.int64),
    )


def test_balance_is_a_full_placement():
    counts = _skewed_counts()
    ranks = builder.balance(counts, EP)
    assert len(ranks) == EP and all(len(held) == E // EP for held in ranks)
    assert sorted(e for held in ranks for e in held) == list(range(E))
    # Each rank holds its experts in ascending order.
    assert all(held == sorted(held) for held in ranks)
    assert builder.balance(counts, EP) == ranks


def test_balance_evens_the_busiest_rank():
    counts = _skewed_counts(1)
    linear = counts.reshape(EP, -1).sum(1)
    balanced = _rank_loads(builder.balance(counts, EP), counts)
    assert linear.max() / linear.mean() > 2.0
    # The largest-first fill ends within one expert's count of the mean.
    assert balanced.max() - balanced.mean() <= counts.max()
    assert balanced.max() / balanced.mean() < 1.1
    np.testing.assert_allclose(balanced.sum(), counts.sum())


def test_balance_uniform_counts_and_bad_split():
    ranks = builder.balance(np.ones(64), 8)
    # Ties go to the lower expert id and the lower rank: round robin.
    assert ranks == [list(range(r, 64, 8)) for r in range(8)]
    with pytest.raises(ValueError, match="do not split"):
        builder.balance(np.ones(10), 4)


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


def test_cli_writes_a_table_placement_accepts(tmp_path, capsys):
    rng = np.random.default_rng(1)
    files = tmp_path / "counts"
    files.mkdir()
    rows = rng.integers(1, 1000, size=(2, 3, 64))
    for engine, counts in enumerate(rows):
        _write_counts(files / f"routing-counts-dp{engine}-pp0-a.npz", [1, 4, 9], counts)
    out = tmp_path / "placement.json"
    builder.main([str(files), str(out), "--ep-size", "8"])
    placement = expert_placement.parse(json.loads(out.read_text()), str(out))
    assert placement.experts == 64 and placement.shards == 8
    assert sorted(placement.layers) == [1, 4, 9]
    for layer, row in zip((1, 4, 9), rows.sum(0)):
        expected = tuple(tuple(held) for held in builder.balance(row, 8))
        assert placement.ranks(layer) == expected
    lines = capsys.readouterr().out.splitlines()
    assert sum("linear ->" in line for line in lines) == 3 and "wrote" in lines[-1]

    rows[:, 1] = 0
    for engine, counts in enumerate(rows):
        _write_counts(files / f"routing-counts-dp{engine}-pp0-a.npz", [1, 4, 9], counts)
    with pytest.raises(ValueError, match=r"no routes counted for 1 of 3 .*layer 4"):
        builder.main([str(files), str(out), "--ep-size", "8"])


def test_cli_refuses_mixed_expert_counts(tmp_path):
    _write_counts(tmp_path / "routing-counts-a.npz", [0], np.ones((1, 64)))
    _write_counts(tmp_path / "routing-counts-b.npz", [1], np.ones((1, 32)))
    with pytest.raises(ValueError, match="a table holds one"):
        builder.main([str(tmp_path), str(tmp_path / "out.json"), "--ep-size", "8"])
