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
"""The small all-reduce bridge with the real op on 8 TPU workers (TP = EP = 8).

``prebuild`` arms the op over the real expert-parallel mesh, and ``all_reduce_or``
runs it in a compiled trace inside the warmup, with a fallback that raises.
Every worker's result is compared with the group's all-reduce and with the
float32 sum, and, on blocks whose sum depends on the order of the additions,
bit for bit with every other worker's. Run on one tpu7x host.
"""

import argparse
import hashlib
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

REPO_ROOT = Path(__file__).resolve().parents[3]

WORLD_SIZE = 8
HIDDEN = 4096
# One block per form at hidden 4096: one-shot (1, 4 rows), hier-halves (8),
# two-shot (16) and hier-2stage (32, 128).
ROWS = (1, 4, 8, 16, 32, 128)
LAUNCH_TIMEOUT_SECONDS = 480


def _block(rows: int, rank: int):
    """The bf16 [rows, HIDDEN] block worker ``rank`` contributes."""
    import torch

    generator = torch.Generator().manual_seed(1000 * rows + rank)
    return torch.randn((rows, HIDDEN), generator=generator).bfloat16()


def _cancelling_block(rows: int, rank: int):
    """Worker ``rank``'s bf16 [rows, HIDDEN] block of the kernel tests'
    ``cancelling_blocks``: their float32 sum depends on the order of the
    additions, so a per-core order gives some worker other bits."""
    import numpy as np
    import torch

    from tests.kernels.experimental.small_collectives.oracle import (
        cancelling_blocks,
    )

    blocks = cancelling_blocks((WORLD_SIZE, rows, HIDDEN), seed=rows)
    return torch.from_numpy(np.asarray(blocks[rank], np.float32)).bfloat16()


def _not_routed(x):
    raise AssertionError(f"{tuple(x.shape)} went to the group's all-reduce")


def _check(rank: int) -> dict:
    import torch
    from vllm.distributed import parallel_state

    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.layers.adapter import small_all_reduce_op as op

    world = parallel_state.get_world_group()
    backend = torch.distributed.get_backend(world.device_group)
    group = parallel_state.init_model_parallel_group(
        [list(range(WORLD_SIZE))], world.local_rank, backend, group_name="small_ar"
    )
    # The layout the option serves: the TP group is the expert-parallel group,
    # one DP engine (prebuild reads the DP group too).
    singletons = parallel_state.init_model_parallel_group(
        [[r] for r in range(WORLD_SIZE)], world.local_rank, backend, group_name="dp1"
    )
    parallel_state._EP = group
    parallel_state._TP = group
    parallel_state._DP = singletons
    config = SimpleNamespace(
        additional_config={"tpu_collectives": {"small_all_reduce": True}}
    )
    op.prebuild(config)
    out: dict = {"armed": op._AR_OP is not None}
    if not out["armed"]:
        return out

    def reduce(x):
        return op.all_reduce_or(x, op._MESH_RANKS, _not_routed)

    for rows in ROWS:
        key = str(rows)
        try:
            torch._dynamo.reset()
            compiled = torch.compile(
                reduce, backend="tpu", fullgraph=True, dynamic=False
            )
            with shape_variants.warmup():
                got = compiled(_block(rows, rank).to("tpu")).cpu()
                same = compiled(_cancelling_block(rows, rank).to("tpu")).cpu()
            want = group.all_reduce(_block(rows, rank).to("tpu")).cpu().float()
            exact = sum(_block(rows, r).float() for r in range(WORLD_SIZE))
            out[key] = {
                "shape": list(got.shape),
                "vs_f32": float((got.float() - exact).norm() / exact.norm()),
                "vs_group": float((got.float() - want).norm() / want.norm()),
                "bits": hashlib.sha256(same.view(torch.int16).numpy()).hexdigest(),
            }
        except Exception as exc:  # noqa: BLE001 - reported to the parent
            traceback.print_exc()
            out[key] = {"error": repr(exc)}
    return out


def test_small_all_reduce_on_real_collectives(tmp_path):
    from tests.distributed.tpu_test_utils import (
        launch_torchrun_workers,
        read_worker_results,
        torchrun_worker_env,
    )

    result_dir = tmp_path / "small_ar"
    result_dir.mkdir()
    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        result_dir,
        world_size=WORLD_SIZE,
        env=torchrun_worker_env(WORLD_SIZE),
        cwd=REPO_ROOT,
        timeout=LAUNCH_TIMEOUT_SECONDS,
    )
    results = read_worker_results(result_dir, WORLD_SIZE, completed)
    for r in results:
        check = r["check"]
        assert check["armed"], (r["rank"], check)
        for rows in ROWS:
            case = check[str(rows)]
            assert "error" not in case, (r["rank"], rows, case)
            assert case["shape"] == [rows, HIDDEN], (r["rank"], case)
            # One bf16 rounding of the sum (two for the hierarchical forms).
            assert case["vs_f32"] < 1e-2, (r["rank"], rows, case)
            assert case["vs_group"] < 2e-2, (r["rank"], rows, case)
    for rows in ROWS:
        bits = {r["check"][str(rows)]["bits"] for r in results}
        assert len(bits) == 1, f"{rows} rows: the workers' results differ"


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
