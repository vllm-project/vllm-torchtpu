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
"""`build_dp_tp_mesh` over real devices (DP = 2 x TP = 4, one 8-device host).

`test_dp_tp_mesh.py` fakes `get_pallas_mesh`. This builds the real mesh on
every rank, with row-major vLLM DP and TP groups and an EP group over the
whole world, and checks that mesh position `[d, t]` holds the device of
PyTorch rank `d * TP + t`, as gathered by `get_cp_group_layout`, and that the
build recorded that placement for the compile cache key. The shape is not
square, so a transposed mesh would fail.

Run on one host (8 devices: 4 chips x 2 cores, or 8 single-core chips).
"""

import argparse
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

REPO_ROOT = Path(__file__).resolve().parents[2]

DP = 2
TP = 4
WORLD_SIZE = DP * TP
# Under the per-PR multichip lane's pytest --timeout=600.
LAUNCH_TIMEOUT_SECONDS = 480


def _check(rank: int) -> dict:
    import torch
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import dp_tp_mesh
    from vllm_torchtpu.distributed.ep_mesh import ep_device_placement_key
    from vllm_torchtpu.distributed.mesh_utils import get_cp_group_layout

    world = parallel_state.get_world_group()
    backend = torch.distributed.get_backend(world.device_group)

    def group(ranks: list[list[int]], name: str):
        return parallel_state.init_model_parallel_group(
            ranks, world.local_rank, backend, group_name=name
        )

    # The serving layout: rank = dp_rank * TP + tp_rank, EP over the world.
    parallel_state._TP = group(
        [list(range(d * TP, (d + 1) * TP)) for d in range(DP)], "dp_tp_mesh_tp"
    )
    parallel_state._DP = group(
        [list(range(t, WORLD_SIZE, TP)) for t in range(TP)], "dp_tp_mesh_dp"
    )
    parallel_state._PP = group([[r] for r in range(WORLD_SIZE)], "dp_tp_mesh_pp")
    parallel_state._EP = group([list(range(WORLD_SIZE))], "dp_tp_mesh_ep")

    mesh = dp_tp_mesh.build_dp_tp_mesh()
    layout = get_cp_group_layout(world)
    return {
        "axis_names": list(mesh.axis_names),
        "shape": list(mesh.devices.shape),
        "mesh_device_ids": [int(d.id) for d in mesh.devices.flat],
        "grid_device_ids": [
            [int(mesh.devices[d, t].id) for t in range(TP)] for d in range(DP)
        ],
        "rank_device_ids": list(layout.device_ids),
        "placement_key": [
            [list(ranks), list(ids)] for ranks, ids in ep_device_placement_key()
        ],
        "cached": dp_tp_mesh.build_dp_tp_mesh() is mesh,
    }


def test_dp_tp_mesh_on_real_devices(tmp_path):
    result_dir = tmp_path / "dp_tp_mesh"
    result_dir.mkdir()
    from tests.distributed.tpu_test_utils import (
        launch_torchrun_workers,
        read_worker_results,
        torchrun_worker_env,
    )

    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        result_dir,
        world_size=WORLD_SIZE,
        env=torchrun_worker_env(WORLD_SIZE),
        cwd=REPO_ROOT,
        timeout=LAUNCH_TIMEOUT_SECONDS,
    )
    results = read_worker_results(result_dir, WORLD_SIZE, completed)
    rank_device_ids = results[0]["check"]["rank_device_ids"]
    assert len(set(rank_device_ids)) == WORLD_SIZE, rank_device_ids
    for r in results:
        check = r["check"]
        assert check["axis_names"] == ["dp", "tp"], (r["rank"], check)
        assert check["shape"] == [DP, TP], (r["rank"], check)
        # Every rank gathered the same rank -> device map ...
        assert check["rank_device_ids"] == rank_device_ids, (r["rank"], check)
        # ... and its mesh holds rank d * TP + t at [d, t].
        assert check["mesh_device_ids"] == rank_device_ids, (r["rank"], check)
        for d in range(DP):
            for t in range(TP):
                assert check["grid_device_ids"][d][t] == rank_device_ids[d * TP + t], (
                    r["rank"],
                    d,
                    t,
                    check,
                )
        assert check["placement_key"] == [[list(range(WORLD_SIZE)), rank_device_ids]], (
            r["rank"],
            check,
        )
        assert check["cached"], (r["rank"], check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        # Run as a script: the repo root is not on sys.path.
        sys.path.insert(0, str(REPO_ROOT))
        from tests.distributed.tpu_test_utils import run_torchrun_worker

        run_torchrun_worker(args.result_dir, _check)
