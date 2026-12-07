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
"""Model collectives on two independent roles of eight logical CPU devices."""

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.export
import numpy as np
import pytest
import torch
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from vllm_torchtpu.distributed.ici_communicator import (
    _ROLE_AXIS,
    IciDeviceCommunicator,
    _replica_groups,
    _sharded_collective,
)


def _check_collectives() -> None:
    devices = jax.devices("cpu")
    assert len(devices) == 16
    for start in (0, 8):
        # Physical device order can differ from the vLLM rank order.
        ranks = (0, 1, 4, 5, 6, 7, 2, 3)
        mesh = Mesh(np.array([devices[start + r] for r in ranks]), (_ROLE_AXIS,))
        sharding = NamedSharding(mesh, PartitionSpec(_ROLE_AXIS))
        data = np.arange(8 * 8 * 3).reshape(8, 8, 3).astype(np.float32) + start
        inputs = jax.device_put(data, sharding)
        for members in [(6, 7), (1, 3, 5, 7), tuple(range(8)), ranks]:
            groups = _replica_groups(members, 8)
            for kind in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"):
                collective = jax.jit(_sharded_collective(mesh, groups, kind))
                result = collective(inputs)
                assert result.sharding.device_set == set(mesh.devices)
                for group in groups:
                    shards = data[list(group)]
                    for index, rank in enumerate(group):
                        if kind == "all_reduce":
                            expected = shards.sum(0)
                        elif kind == "all_gather":
                            expected = np.concatenate(shards)
                        elif kind == "reduce_scatter":
                            expected = np.split(shards.sum(0), len(group))[index]
                        else:
                            expected = np.concatenate(
                                [np.split(shard, len(group))[index] for shard in shards]
                            )
                        np.testing.assert_array_equal(
                            np.asarray(result)[rank], expected
                        )
                exported = jax.export.export(collective, platforms=["tpu"])(inputs)
                assert exported.nr_devices == 8
                assert f"stablehlo.{kind}" in exported.mlir_module()

        for dtype in (np.int64, np.float64):
            wide = data.astype(dtype) + 2**40
            words = wide[..., None].view(np.int32)
            groups = _replica_groups((2, 3), 8)
            for kind in ("all_reduce", "reduce_scatter"):
                fn = _sharded_collective(mesh, groups, kind, np.dtype(dtype).name)
                result = np.asarray(jax.jit(fn)(jax.device_put(words, sharding)))
                decoded = result.view(dtype).squeeze(-1)
                for a, b in groups:
                    summed = wide[a] + wide[b]
                    expected = (
                        (summed, summed)
                        if kind == "all_reduce"
                        else np.split(summed, 2)
                    )
                    np.testing.assert_array_equal(decoded[[a, b]], expected)


def test_role_local_jax_collectives() -> None:
    # JAX fixes its available devices on the first backend access.
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "JAX_NUM_CPU_DEVICES": "16"}
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=env,
        check=True,
        timeout=180,
    )


def test_misordered_tp_group_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported ICI model group"):
        _replica_groups((2, 1), 8)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int64])
def test_role_collectives_in_symbolic_model_graph(monkeypatch, dtype) -> None:
    pytest.importorskip("torch_tpu")
    from torch.tpu import pallas
    from torch_tpu._internal.pallas._mock_device import _PallasDevice
    from vllm.distributed.parallel_state import GroupCoordinator

    from vllm_torchtpu.distributed.collectives import all_to_all
    from vllm_torchtpu.distributed.tpu_communicator import TpuDeviceCommunicator

    mesh = Mesh(
        np.array([_PallasDevice(id=i + 8, process_index=i) for i in range(8)]),
        (_ROLE_AXIS,),
    )
    monkeypatch.setattr(pallas, "get_pallas_mesh", lambda **kw: mesh)
    monkeypatch.setattr(
        TpuDeviceCommunicator, "__init__", lambda self: setattr(self, "ranks", [2, 3])
    )
    group = object.__new__(GroupCoordinator)
    group.device_communicator = IciDeviceCommunicator()
    group.world_size = 2
    group.use_custom_op_call = False

    class ModelStep(torch.nn.Module):
        def forward(self, x):
            reduced = group.all_reduce(x)
            gathered = group.all_gather(reduced, dim=-1)
            scattered = group.reduce_scatter(gathered, dim=-1)
            return all_to_all(scattered.movedim(-1, 0), group).movedim(0, -1)

    tokens = torch.export.Dim("tokens", min=2, max=8192)
    program = torch.export.export(
        ModelStep(),
        (torch.zeros(12, 4, dtype=dtype),),
        dynamic_shapes=({0: tokens},),
        strict=True,
    )
    code = program.graph_module.code
    for kind in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"):
        assert f"pallas.ici_{kind}" in code
    assert "_c10d" not in code
    assert program.range_constraints


if __name__ == "__main__":
    _check_collectives()
