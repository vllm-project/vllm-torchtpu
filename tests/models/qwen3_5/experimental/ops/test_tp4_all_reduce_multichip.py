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
"""The hierarchical TP4 all-reduce over real collectives: DP 2 x TP 4 on one
host (4 chips x 2 cores = 8 ranks).

Installs the op as its model hooks give it, on vLLM groups built like the
serving DP / TP / EP groups, and checks that the TP group's all-reduce, eager
and under `torch.compile`, takes the op (vLLM's all-reduce raises) and gives
every rank the fixed-order sum `bf16(bf16(P0 + P1) + bf16(P2 + P3))` of its
TP group (XLA's all-reduce inside the op above the kernel's row limit), and
that setup refuses beside an EP mesh not in rank order."""

import argparse
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

REPO_ROOT = Path(__file__).resolve().parents[5]

WORLD_SIZE = 8
DP, TP = 2, 4
# (rows, hidden) the kernel serves, and one above its row limit (XLA inside the
# op).
KERNEL_SHAPES = ((16, 2048), (92, 8192))
XLA_SHAPES = ((300, 2048),)
# A sum of 4 bf16 values rounded to bf16, in XLA's order.
XLA_MAX_REL_ERR = 1e-2
# Under the per-PR multichip lane's pytest --timeout=600.
LAUNCH_TIMEOUT_SECONDS = 480


def _check(rank: int) -> dict:
    import torch
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import ep_mesh
    from vllm_torchtpu.distributed import tpu_communicator as comm
    from vllm_torchtpu.distributed.mesh_utils import get_cp_group_layout
    from vllm_torchtpu.models.qwen3_5.experimental.ops import tp4_all_reduce

    world = parallel_state.get_world_group()
    backend = torch.distributed.get_backend(world.device_group)

    def group(ranks, name):
        return parallel_state.init_model_parallel_group(
            ranks, world.local_rank, backend, group_name=name
        )

    # The serving layout: rank = dp_rank * TP + tp_rank, EP over every rank.
    ep = group([list(range(WORLD_SIZE))], "tp4_ar_ep")
    dp = group([[d * TP + t for d in range(DP)] for t in range(TP)], "tp4_ar_dp")
    tp = group([[d * TP + t for t in range(TP)] for d in range(DP)], "tp4_ar_tp")
    parallel_state._EP, parallel_state._DP, parallel_state._TP = ep, dp, tp

    device = torch.device("tpu")
    # EP steps the DP engines together.
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=DP, enable_expert_parallel=True
        ),
        model_config=SimpleNamespace(supports_multimodal_inputs=False),
    )
    # The op as the model hooks give it.
    hooks = tp4_all_reduce.Tp4AllReduceHooks()
    runner = SimpleNamespace(vllm_config=vllm_config)

    def install():
        return comm.install_model_all_reduce(
            torch.nn.Module(), vllm_config, device, hooks.get_model_all_reduce(runner)
        )

    out: dict = {
        "armed": install(),
        "communicator": type(tp.device_communicator).__name__,
    }
    if not out["armed"]:
        return out
    installed = comm._model_all_reduce
    assert installed is not None
    out["ranks"] = list(installed.ranks)
    impl = installed.impl
    assert isinstance(impl, tp4_all_reduce.Tp4HierAllReduce)
    op = impl._op
    kernel_calls = [0]

    def counted(x):
        kernel_calls[0] += 1
        return op(x)

    impl._op = counted

    def reduce(x):
        return tp.all_reduce(x)

    def no_fallback(communicator, x):
        raise AssertionError("fell back to vLLM's all-reduce")

    # The TP group's all-reduce falls back to vLLM's (the communicator's
    # base class) for a partial the op does not serve: raising there makes
    # every case below, eager or compiled, fail unless the op serves it.
    fallback = pytest.MonkeyPatch()
    fallback.setattr(comm.DeviceCommunicatorBase, "all_reduce", no_fallback)
    members = [rank // TP * TP + t for t in range(TP)]
    for how in ("eager", "compiled"):
        for rows, hidden in KERNEL_SHAPES + XLA_SHAPES:
            fn = reduce
            if how == "compiled":
                torch._dynamo.reset()
                fn = torch.compile(reduce, backend="tpu", fullgraph=True, dynamic=False)
            key = f"{how}/{rows}x{hidden}"
            try:
                # Every rank builds every rank's partial, for the references.
                gen = torch.Generator().manual_seed(rows * 7919 + hidden)
                partials = [
                    torch.randn(rows, hidden, generator=gen).to(torch.bfloat16)
                    for _ in range(WORLD_SIZE)
                ]
                p = [partials[m].float() for m in members]
                fixed = (p[0] + p[1]).bfloat16().float() + (p[2] + p[3]).bfloat16()
                fixed = fixed.bfloat16()
                exact = sum(p)
                before = kernel_calls[0]
                got = fn(partials[rank].to(device)).cpu()
                out[key] = {
                    "shape": list(got.shape),
                    "op_calls": kernel_calls[0] - before,
                    "bitwise_fixed_order": bool(
                        torch.equal(got.view(torch.int16), fixed.view(torch.int16))
                    ),
                    "rel_err": float((got.float() - exact).norm() / exact.norm()),
                }
            except Exception as exc:  # noqa: BLE001 - reported to the parent
                traceback.print_exc()
                out[key] = {"error": repr(exc)}
    fallback.undo()

    # Beside an EP mesh in another device order (ascending device id, which on
    # tpu7x is not rank order), no rank installs it.
    try:
        mesh = ep_mesh.build_ep_mesh()
        assert mesh is not None
        rank_order = get_cp_group_layout(world).device_ids
        # The built mesh's own device order, read off the mesh.
        out["ep_mesh_order"] = [int(d.id) for d in mesh.devices.flat]
        out["rank_order"] = list(rank_order)
        out["ep_mesh_order_reason"] = ep_mesh.ep_mesh_order_reason(rank_order)
        if out["ep_mesh_order"] != out["rank_order"]:
            out["armed_beside_ep_mesh"] = install()
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        traceback.print_exc()
        out["ep_mesh/error"] = repr(exc)
    return out


def test_tp4_hier_all_reduce_on_real_collectives(tmp_path):
    result_dir = tmp_path / "tp4_ar"
    result_dir.mkdir()
    from tests.distributed.tpu_test_utils import (
        launch_torchrun_workers,
        read_worker_results,
        torchrun_worker_env,
    )

    env = torchrun_worker_env(WORLD_SIZE)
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
        check, rank = r["check"], r["rank"]
        assert check["armed"], (rank, check)
        assert check["communicator"] == "TpuDeviceCommunicator", (rank, check)
        assert check["ranks"] == [rank // TP * TP + t for t in range(TP)], check
        for how in ("eager", "compiled"):
            for rows, hidden in KERNEL_SHAPES + XLA_SHAPES:
                case = check[f"{how}/{rows}x{hidden}"]
                assert "error" not in case, (rank, how, rows, hidden, case)
                assert case["shape"] == [rows, hidden], case
                if how == "eager":
                    # The TP group's all-reduce went through the op.
                    assert case["op_calls"] == 1, (rank, case)
                if (rows, hidden) in KERNEL_SHAPES:
                    assert case["bitwise_fixed_order"], (rank, how, case)
                else:
                    assert case["rel_err"] < XLA_MAX_REL_ERR, (rank, how, case)
        assert "ep_mesh/error" not in check, (rank, check)
        if check["ep_mesh_order"] != check["rank_order"]:
            assert check["ep_mesh_order_reason"] is not None, (rank, check)
            assert check["armed_beside_ep_mesh"] is False, (rank, check)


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
