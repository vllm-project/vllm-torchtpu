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
"""distributed/tp_all_reduce: the row groups it derives from device
coordinates, and that it stays out of the way with its flag off."""

import random

import jax
import numpy as np
import torch
from jax.sharding import PartitionSpec as P

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed import tp_all_reduce as bridge


def _grid_coords(xs=4, ys=4, cores=2, seed=0):
    """(coords, core) per rank for an xs x ys chip grid, ranks shuffled."""
    devices = [
        ((x, y, 0), c) for y in range(ys) for x in range(xs) for c in range(cores)
    ]
    random.Random(seed).shuffle(devices)
    return devices


def test_row_groups_follow_the_rows_of_the_chip_grid():
    seen = _grid_coords()
    groups = bridge.row_groups(seen)
    assert groups is not None and len(groups) == 4
    assert sorted(r for g in groups for r in g) == list(range(32))
    for y, group in enumerate(groups):
        assert len(group) == 8
        assert {seen[r][0][1] for r in group} == {y}
        # members ordered by (x, core)
        assert [(seen[r][0][0], seen[r][1]) for r in group] == sorted(
            (x, c) for x in range(4) for c in range(2)
        )


def test_nested_index_is_core_chip_row():
    seen = _grid_coords()
    index, sizes = bridge.nested_index(seen)
    assert sizes == (2, 4, 4)
    for rank, (core, chip, row) in enumerate(index):
        (x, y, _), c = seen[rank]
        assert (core, chip, row) == (c, x, y)
    assert bridge.nested_index([None] * 4) is None


def test_row_groups_refuse_what_they_cannot_split():
    assert bridge.row_groups([None] * 4) is None
    assert bridge.row_groups(_grid_coords(xs=4, ys=1)) is None  # one row
    uneven = _grid_coords(xs=2, ys=2, cores=1)[:3]
    assert bridge.row_groups(uneven) is None
    assert bridge.row_groups(_grid_coords(xs=1, ys=4, cores=1)) is None  # rows of one


def test_flag_off_arms_nothing(monkeypatch):
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE", raising=False)
    assert envs.TPU_TP_PALLAS_ALL_REDUCE == ""
    assert bridge.arm(8192, torch.device("cpu")) is False
    assert bridge._STATE == {}
    assert bridge._maybe_all_reduce(torch.zeros(16, 8192, dtype=torch.bfloat16)) is None


def test_rank_coords_fall_back_to_the_device_id(monkeypatch):
    from vllm_torchtpu.distributed import mesh_utils

    def no_module(name):
        raise RuntimeError("no tpu device module")

    monkeypatch.setattr(torch, "get_device_module", no_module)
    monkeypatch.setattr(torch, "tpu", None, raising=False)
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "4,4,1,2")
    monkeypatch.setattr(mesh_utils, "_get_tpu_global_device_id", lambda: 13)
    # Device 13: chip 6 (x 2, y 1), core 1.
    assert bridge._rank_coords() == ((2, 1, 0), 1, "device id")
    monkeypatch.delenv("TORCH_TPU_TOPOLOGY")
    assert bridge._rank_coords() is None


def test_op_output_specs_are_one_spec_per_output(monkeypatch):
    # torch_tpu zips the output specs with the outputs and broadcasts a bare
    # spec only when it is a tuple of axis names; one spec per output always
    # pairs the single output with P(AXIS).
    seen = {}

    class _Op:
        def register_fake(self, fn):
            pass

    def fake_jax_op(name, fn, **kwargs):
        seen.update(kwargs)
        return _Op()

    monkeypatch.setattr(bridge.pallas, "jax_op", fake_jax_op)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), (bridge.AXIS,))
    bridge._build_op(mesh, "tp_all_reduce_spec_test", lambda rows: None)
    specs = seen["output_partition_specs"]
    assert isinstance(specs, tuple) and len(specs) == 1
    assert specs[0] == P(bridge.AXIS)
