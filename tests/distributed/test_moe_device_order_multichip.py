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
"""TPU_MOE_DEVICE_ORDER_DISPATCH over real collectives (EP = DP = 8, one tpu7x
host, where local ranks 0..7 sit on devices [0, 1, 4, 5, 6, 7, 2, 3]).

The device-ordered group's all-gather must give the rank-ordered gather's
blocks, permuted to device order, bit for bit; and its combine reduce-scatter
must hand every rank what the rank-ordered combine of the rank-ordered blocks
hands it, eager and under `torch.compile`: bit for bit on the hierrs_tc op
built for device order (it reduces in the same device order as the rank-ordered
op), and to bf16 rounding on the groups' own reduce-scatters, which may sum in
another order.

Run on one host (4 chips x 2 cores = 8 ranks).
"""

import argparse
import sys
import traceback
from pathlib import Path

import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

REPO_ROOT = Path(__file__).resolve().parents[2]

WORLD_SIZE = 8
# (rows per rank, hidden) of the reduce-scatter input: a decode bucket and a
# prefill bucket's, at GLM-5.2's hidden size.
SHAPES = ((64 * WORLD_SIZE, 6144), (1024 * WORLD_SIZE, 6144))
GATHER_SHAPES = ((64, 1536), (1024, 1536))
LAUNCH_TIMEOUT_SECONDS = 480
# The groups' own reduce-scatters round a sum of 8 bf16 values, maybe in
# different orders.
MAX_REL_ERR_GROUP = 1e-2


def _check(rank: int) -> dict:
    import torch
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import hier_reduce_scatter as hrs
    from vllm_torchtpu.distributed import moe_device_order as mdo
    from vllm_torchtpu.distributed.ep_mesh import ep_sorted_gather_group

    world = parallel_state.get_world_group()
    backend = torch.distributed.get_backend(world.device_group)
    ep = parallel_state.init_model_parallel_group(
        [list(range(WORLD_SIZE))], world.local_rank, backend, group_name="mdo_ep"
    )
    # The serving layout the dispatch arms for: EP = DP = the whole world.
    parallel_state._EP = ep
    parallel_state._DP = ep

    out: dict = {"armed": mdo.arm_device_order_dispatch()}
    if not out["armed"]:
        return out
    out["hier_rs"] = hrs.prebuild_hier_reduce_scatter()
    _, positions = ep_sorted_gather_group()
    # Block p of a device-ordered gather holds EP rank order[p].
    order = sorted(range(WORLD_SIZE), key=lambda r: positions[r])
    out["order"] = order

    # The view is taken inside each function, as the MoE takes it inside the
    # traced forward.
    def gather(x):
        return mdo.device_order_view(ep).all_gather(x, dim=0)

    def combine_device(x):
        return hrs.moe_combine_reduce_scatter(mdo.device_order_view(ep), x)

    def combine_rank(x):
        return hrs.moe_combine_reduce_scatter(ep, x)

    for how in ("eager", "compiled"):
        fns = (gather, combine_device, combine_rank)
        if how == "compiled":
            fns = tuple(
                torch.compile(f, backend="tpu", fullgraph=True, dynamic=False)
                for f in fns
            )
        g_fn, cd_fn, cr_fn = fns
        for rows, words in GATHER_SHAPES:
            key = f"{how}/gather/{rows}x{words}"
            try:
                torch._dynamo.reset()
                gen = torch.Generator().manual_seed(rows + words)
                blocks = [
                    torch.randint(
                        -(2**31),
                        2**31 - 1,
                        (rows, words),
                        generator=gen,
                        dtype=torch.int32,
                    )
                    for _ in range(WORLD_SIZE)
                ]
                got = g_fn(blocks[rank].to("tpu")).cpu()
                want = torch.cat([blocks[r] for r in order])
                out[key] = {"exact": bool(torch.equal(got, want))}
            except Exception as exc:  # noqa: BLE001 - reported to the parent
                traceback.print_exc()
                out[key] = {"error": repr(exc)}
        for rows, hidden in SHAPES:
            key = f"{how}/combine/{rows}x{hidden}"
            try:
                torch._dynamo.reset()
                gen = torch.Generator().manual_seed(rows * 7919 + hidden)
                # Rank r's partial sums over every rank's tokens, rank order.
                parts = [
                    torch.randn(rows, hidden, generator=gen).to(torch.bfloat16)
                    for _ in range(WORLD_SIZE)
                ]
                block = rows // WORLD_SIZE
                x_rank = parts[rank]
                x_device = torch.cat(
                    [x_rank[r * block : (r + 1) * block] for r in order]
                )
                got = cd_fn(x_device.to("tpu")).cpu()
                want = cr_fn(x_rank.to("tpu")).cpu()
                out[key] = {
                    "exact": bool(torch.equal(got, want)),
                    "rel_err": float(
                        (got.float() - want.float()).norm() / want.float().norm()
                    ),
                    "shape": list(got.shape),
                }
            except Exception as exc:  # noqa: BLE001 - reported to the parent
                traceback.print_exc()
                out[key] = {"error": repr(exc)}
    return out


@pytest.mark.parametrize("hier_rs", ["off", "fp8"])
def test_device_order_dispatch_on_real_collectives(tmp_path, hier_rs):
    result_dir = tmp_path / "mdo"
    result_dir.mkdir()
    from tests.distributed.tpu_test_utils import (
        launch_torchrun_workers,
        read_worker_results,
        torchrun_worker_env,
    )

    env = torchrun_worker_env(WORLD_SIZE)
    env["TPU_MOE_DEVICE_ORDER_DISPATCH"] = "1"
    env["TPU_MOE_EP_HIER_RS"] = hier_rs
    if hier_rs == "fp8":
        # 8 devices need a static scale; inputs are N(0, 1).
        env["TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE"] = "16"
    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        result_dir,
        world_size=WORLD_SIZE,
        env=env,
        cwd=REPO_ROOT,
        timeout=LAUNCH_TIMEOUT_SECONDS,
    )
    results = read_worker_results(result_dir, WORLD_SIZE, completed)
    for r in results:
        check = r["check"]
        assert check["armed"], (r["rank"], check)
        assert check["hier_rs"] == (hier_rs != "off"), (r["rank"], check)
        # One tpu7x host enumerates its ranks out of device-id order.
        assert check["order"] != list(range(WORLD_SIZE)), check["order"]
        for how in ("eager", "compiled"):
            for rows, words in GATHER_SHAPES:
                case = check[f"{how}/gather/{rows}x{words}"]
                assert case.get("exact"), (r["rank"], how, rows, case)
            for rows, hidden in SHAPES:
                case = check[f"{how}/combine/{rows}x{hidden}"]
                assert "error" not in case, (r["rank"], how, rows, case)
                if hier_rs == "off":
                    assert case["rel_err"] < MAX_REL_ERR_GROUP, (r["rank"], case)
                else:
                    assert case["exact"], (r["rank"], how, rows, case)
                assert case["shape"] == [rows // WORLD_SIZE, hidden], case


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
