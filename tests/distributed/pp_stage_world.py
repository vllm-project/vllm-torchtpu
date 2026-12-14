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
"""A fake torch.distributed world laid out as vLLM lays out PP x PCP x TP.

The groups are vLLM's `initialize_model_parallel` ones: the world is
`arange(world).reshape(-1, dp, pp, pcp, tp)` with DP 1, and each group is that
array with its axis moved last. `get_pallas_mesh` is torch_tpu's: the process
group's devices in group-rank order, reshaped to the mesh shape. Each rank sees
the world through `FakeWorld.install`.
"""

import dataclasses
from types import SimpleNamespace

import jax
import numpy as np
import torch
from vllm.distributed import parallel_state

from vllm_torchtpu.distributed import ep_mesh, mesh_utils, pcp

# Device ids of each rank in a TPU 4x4x1 slice of two-core chips (32 devices)
# under PP4 x PCP2 x TP4, as the stage placement put them: each stage is a row
# of four chips on two hosts, a host holds four consecutive device ids, and the
# hosts of a stage need not be in device order.
P800_DEVICE_IDS = (
    tuple(range(16, 24))
    + (28, 29, 30, 31, 24, 25, 26, 27)
    + (4, 5, 6, 7, 0, 1, 2, 3)
    + (12, 13, 14, 15, 8, 9, 10, 11)
)


@dataclasses.dataclass(frozen=True)
class FakeDevice:
    id: int
    process_index: int


class FakeProcessGroup:
    def __init__(self, ranks: tuple[int, ...]):
        self.ranks = ranks


class FakeWorld:
    """A world of pp x pcp x tp ranks with the given device id per rank."""

    def __init__(
        self,
        *,
        pp: int,
        pcp: int,
        tp: int,
        device_ids: tuple[int, ...],
        moe: bool = True,
    ):
        self.size = pp * pcp * tp
        assert len(device_ids) == self.size
        self.pp, self.pcp, self.tp = pp, pcp, tp
        self.device_ids = device_ids
        all_ranks = np.arange(self.size).reshape(-1, 1, pp, pcp, tp)
        self._groups = {
            "tp": all_ranks.reshape(-1, tp),
            "pcp": all_ranks.swapaxes(3, 4).reshape(-1, pcp),
            "pp": all_ranks.swapaxes(2, 4).reshape(-1, pp),
        }
        if moe:
            self._groups["ep"] = all_ranks.swapaxes(1, 2).reshape(-1, pcp * tp)
        self.pallas_calls: list[dict] = []

    def group(self, name: str, rank: int) -> SimpleNamespace | None:
        if name not in self._groups:
            return None
        ranks = next(
            tuple(int(r) for r in row) for row in self._groups[name] if rank in row
        )
        return SimpleNamespace(
            ranks=list(ranks),
            world_size=len(ranks),
            rank_in_group=ranks.index(rank),
            device_group=FakeProcessGroup(ranks),
            cpu_group=FakeProcessGroup(ranks),
            is_first_rank=ranks.index(rank) == 0,
            is_last_rank=ranks.index(rank) == len(ranks) - 1,
        )

    def stage_ranks(self, rank: int) -> tuple[int, ...]:
        stage_size = self.pcp * self.tp
        start = rank // stage_size * stage_size
        return tuple(range(start, start + stage_size))

    def get_pallas_mesh(self, axis_names, mesh_shape=None, process_group=None):
        self.pallas_calls.append(
            {
                "axis_names": tuple(axis_names),
                "mesh_shape": None if mesh_shape is None else tuple(mesh_shape),
                "process_group": process_group,
            }
        )
        ranks = (
            tuple(range(self.size)) if process_group is None else process_group.ranks
        )
        shape = (len(ranks),) if mesh_shape is None else tuple(mesh_shape)
        if int(np.prod(shape)) != len(ranks):
            raise ValueError(f"mesh shape {shape} does not match {len(ranks)} ranks")
        devices = [FakeDevice(self.device_ids[r], i) for i, r in enumerate(ranks)]
        return jax.sharding.Mesh(np.array(devices).reshape(shape), tuple(axis_names))

    def install(self, monkeypatch, rank: int) -> None:
        """Makes this process rank `rank` of the world, with empty mesh caches."""
        from torch_tpu._internal import pallas as pallas_module

        self.groups = {
            name: self.group(name, rank) for name in ("tp", "pcp", "pp", "ep")
        }

        def getter(name):
            def get():
                group = self.groups[name]
                assert group is not None, f"{name} group is not initialized"
                return group

            return get

        for name in self.groups:
            monkeypatch.setattr(parallel_state, f"get_{name}_group", getter(name))
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a: self.size)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda *a: rank)

        def collect(group, global_rank, device_id):
            assert self.device_ids[global_rank] == device_id
            return {r: self.device_ids[r] for r in group.ranks}

        for module in (mesh_utils, ep_mesh):
            monkeypatch.setattr(module, "_get_current_global_rank", lambda: rank)
            monkeypatch.setattr(
                module, "_get_tpu_global_device_id", lambda: self.device_ids[rank]
            )
            monkeypatch.setattr(module, "_collect_rank_to_device_id", collect)
        monkeypatch.setattr(ep_mesh, "get_dcp_world_size", lambda: 1)
        monkeypatch.setattr(pallas_module, "get_pallas_mesh", self.get_pallas_mesh)
        monkeypatch.setattr(mesh_utils, "_LAYOUT_CACHE", {})
        monkeypatch.setattr(pcp, "_MESH_CACHE", {})
        monkeypatch.setattr(ep_mesh, "_MESH_CACHE", {})
        self.pallas_calls.clear()


def mesh_ids(mesh) -> np.ndarray:
    """The mesh's device ids, in its shape."""
    return np.vectorize(lambda d: d.id)(mesh.devices)
