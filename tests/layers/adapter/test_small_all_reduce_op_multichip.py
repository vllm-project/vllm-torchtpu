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
"""The small all-reduce bridge with the real kernel op on 8 TPU workers.

`test_small_all_reduce_op.py` replaces the op with a mock, and the kernel tests
in tests/kernels/experimental/small_collectives call the kernel from JAX. This
test runs the code between them: ``prebuild()`` builds the op over a real
expert-parallel mesh, and ``all_reduce_or()`` runs it in a compiled trace
inside ``shape_variants.warmup()``. Each worker holds different bf16 data. The
result on every worker is compared with XLA's all-reduce through
torch.distributed and with a float32 sum on the CPU.

On tpu7x the mesh is in device-id order, and local ranks 0 to 7 are devices
0, 1, 4, 5, 6, 7, 2, 3, so the mesh index of a worker is not its rank. A wrong
mesh index gives a wrong sum without an error, so the test also checks that
the mesh device at the worker's index is the worker's own device.

Run on one host with 8 TPU cores (tpu7x 2x2x1).
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

WORLD_SIZE = 8
HIDDEN = 4096
# On 8 cores at hidden 4096, form_for picks one-shot for 1 and 4 rows and
# two-shot for 16 and 32 rows, so both kernel forms run.
ROWS = (1, 4, 16, 32)
MAX_ROWS = 32
# Under the per-PR multichip lane's pytest --timeout=600, so this limit, not
# pytest's, ends a hung launch and the code below can stop the workers.
LAUNCH_TIMEOUT_SECONDS = 480


def _prepare_worker_env() -> dict[str, str]:
    try:
        from torch_tpu._internal.utils import hardware

        from tests.distributed.tpu_test_utils import prepare_tpu_environment
    except ImportError as exc:
        pytest.skip(f"TorchTPU is unavailable: {exc}")
    if hardware.get_tpu_device_count() < WORLD_SIZE:
        pytest.skip(f"requires {WORLD_SIZE} TPU devices")
    keys = (
        "TORCH_TPU_XPROF_SESSION_ID",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_TOPOLOGY",
        "TPU_WORKER_HOSTNAMES",
    )
    saved = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys[:-1]:
            os.environ.pop(key, None)
        # The 8 workers run on this one host. Some test hosts leave the
        # variable unset or set it to a warning text, and
        # set_tpu_launch_env() requires a list of hostnames.
        hosts = os.environ.get("TPU_WORKER_HOSTNAMES", "")
        if not hosts or " " in hosts:
            os.environ["TPU_WORKER_HOSTNAMES"] = "localhost"
        prepare_tpu_environment(world_size=WORLD_SIZE)
        env = os.environ.copy()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    env["TPU_SMALL_ALL_REDUCE_MAX_ROWS"] = str(MAX_ROWS)
    env["OMP_NUM_THREADS"] = "1"
    return env


def _block(rows, rank):
    """The bf16 [rows, HIDDEN] block that worker ``rank`` contributes."""
    import torch

    generator = torch.Generator().manual_seed(1000 * rows + rank)
    return torch.randn((rows, HIDDEN), generator=generator).bfloat16()


def _not_routed(x):
    raise AssertionError(f"{tuple(x.shape)} went to vLLM's all-reduce")


def _check(rank):
    import torch
    import torch.distributed as dist
    from torch_tpu._internal import compile as tpu_compile

    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
    from vllm_torchtpu.distributed.mesh_utils import _get_tpu_global_device_id
    from vllm_torchtpu.layers.adapter import small_all_reduce_op as op

    op.prebuild()
    assert op._AR_OP is not None, "prebuild() did not build the op"
    mesh_index = int(op._RANK.cpu()[0])
    mesh_ids = [int(d.id) for d in op._MESH.devices.flat]
    device_id = _get_tpu_global_device_id()
    assert op._MESH.shape[EP_AXIS_NAME] == WORLD_SIZE
    assert mesh_ids[mesh_index] == device_id, (
        f"rank {rank}: mesh index {mesh_index} is device "
        f"{mesh_ids[mesh_index]}, this worker is device {device_id}"
    )

    ranks = op._MESH_RANKS

    def reduce(x):
        # _not_routed fails the trace if the bridge does not take the kernel.
        return op.all_reduce_or(x, ranks, _not_routed)

    compiled = torch.compile(
        reduce, fullgraph=True, dynamic=False, backend=tpu_compile.TpuBackend()
    )
    errors = {}
    for rows in ROWS:
        x = _block(rows, rank).to("tpu")
        with shape_variants.warmup():
            actual = compiled(x).cpu().float()
        assert tuple(actual.shape) == (rows, HIDDEN), (
            f"rank {rank}, rows {rows}: shape {tuple(actual.shape)}"
        )
        xla = _block(rows, rank).to("tpu")
        dist.all_reduce(xla)
        xla = xla.cpu().float()
        exact = sum(_block(rows, r).float() for r in range(WORLD_SIZE))
        # The kernel sums in float32 and rounds once, so it is within one bf16
        # rounding of the exact sum. XLA's all-reduce may round each partial
        # sum to bf16, so the bound against it is wider.
        torch.testing.assert_close(
            actual, exact.bfloat16().float(), rtol=8e-3, atol=1e-2
        )
        torch.testing.assert_close(actual, xla, rtol=1.6e-2, atol=4e-2)
        errors[str(rows)] = float((actual - exact).abs().max())
    return {
        "mesh_index": mesh_index,
        "device_id": device_id,
        "max_abs_error": errors,
    }


def _run_worker(result_dir: Path) -> None:
    import torch
    import torch_tpu  # noqa: F401
    from torch import distributed as dist

    rank = int(os.environ["RANK"])
    result = {"rank": rank}
    try:
        dist.init_process_group(backend="tpu_dist")
        torch.empty((1,), device="tpu").cpu()
        from vllm.distributed import parallel_state

        parallel_state.init_distributed_environment(
            world_size=WORLD_SIZE,
            rank=rank,
            local_rank=rank,
            distributed_init_method="env://",
            backend="tpu_dist",
        )
        # The serving case the setting is for: the TP group is the
        # expert-parallel group (TP 8 with expert parallelism).
        for name in ("ep", "tp"):
            group = parallel_state.init_model_parallel_group(
                [list(range(WORLD_SIZE))],
                rank,
                "tpu_dist",
                group_name=name,
                use_device_communicator=False,
            )
            setattr(parallel_state, f"_{name.upper()}", group)
        result.update(_check(rank))
    except BaseException:
        result["error"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        (result_dir / f"rank_{rank}.json").write_text(
            json.dumps(result), encoding="utf-8"
        )
        if dist.is_initialized():
            dist.destroy_process_group()
    if "error" in result:
        raise SystemExit(1)


def test_kernel_op_matches_xla_all_reduce_on_every_rank(tmp_path):
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={WORLD_SIZE}",
        str(Path(__file__).resolve()),
        "--result-dir",
        str(tmp_path),
    ]
    log_path = tmp_path / "workers.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            env=_prepare_worker_env(),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            process.wait(timeout=LAUNCH_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            pytest.fail(
                f"small all-reduce workers timed out; see {log_path}\n"
                + log_path.read_text()[-12000:]
            )
    results = []
    for rank in range(WORLD_SIZE):
        path = tmp_path / f"rank_{rank}.json"
        results.append(
            json.loads(path.read_text())
            if path.exists()
            else {"rank": rank, "error": "missing worker result"}
        )
    errors = [result for result in results if "error" in result]
    assert process.returncode == 0 and not errors, (
        f"worker exit={process.returncode}, errors={errors}\n"
        + log_path.read_text()[-12000:]
    )
    print(json.dumps(results))
    assert sorted(result["mesh_index"] for result in results) == list(range(WORLD_SIZE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    _run_worker(parser.parse_args().result_dir)
