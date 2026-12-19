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
"""Host PLE transport preserves every bit across compiled TP boundaries.

The CPU consumer test guards input ownership. This test additionally catches
backend corruption in the H2D -> cloned graph argument -> collective path,
which CPU group mocks cannot exercise. No model checkpoint is required.
"""

import argparse
import contextlib
import datetime
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.tpu_test,
    pytest.mark.multichip,
    pytest.mark.spawns_tpu_workers,
]


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_host_ple_compiled_transport_preserves_checkpoint_bits(tp, tmp_path):
    def _run_attempt(attempt: int) -> tuple[int, str, Path]:
        attempt_dir = tmp_path / f"attempt_{attempt}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--tp",
            str(tp),
            "--out",
            str(attempt_dir),
        ]
        log_path = attempt_dir / "workers.log"
        with log_path.open("w", encoding="utf-8") as log:
            child = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                code = child.wait(timeout=600)
            except subprocess.TimeoutExpired:
                code = 124
            finally:
                # The workers run in their own session; reap the whole group.
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                # Same release wait as test_ple_multichip.py: SIGKILL returns
                # before the workers let go of the chips. Imported here because
                # this file also runs as the worker script.
                from tpu_release import wait_for_tpu_release

                wait_for_tpu_release()
        return code, log_path.read_text(errors="replace"), attempt_dir

    code, log_text, attempt_dir = _run_attempt(0)
    assert code == 0, log_text[-12000:]
    for rank in range(8):
        result = json.loads((attempt_dir / f"rank{rank}.json").read_text())
        assert result["checks"] == 48
        assert not result["errors"], result


def _worker(tp, out):
    import torch
    import torch_tpu  # noqa: F401
    from torch import distributed as dist

    torch._dynamo.config.cache_size_limit = max(
        torch._dynamo.config.cache_size_limit, 64
    )
    rank = int(os.environ["RANK"])
    dp, dp_rank = 8 // tp, rank // tp
    dist.init_process_group(backend="tpu_dist", timeout=datetime.timedelta(seconds=120))
    torch.empty(1, device="tpu").cpu()
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps
    from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbeddingMethod
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

    from vllm_torchtpu.models.qwen4_exp.experimental.parallel import PLEParallel
    from vllm_torchtpu.models.qwen4_exp.experimental.ple_storage import (
        HostPLETable,
    )

    ps.init_distributed_environment(
        world_size=8,
        rank=rank,
        local_rank=rank,
        distributed_init_method="env://",
        backend="tpu_dist",
    )
    ps._TP = ps.init_model_parallel_group(
        [list(range(d * tp, (d + 1) * tp)) for d in range(dp)],
        rank,
        "tpu_dist",
        group_name="tp",
    )
    ps._DP = ps.init_model_parallel_group(
        [list(range(t, 8, tp)) for t in range(tp)], rank, "tpu_dist", group_name="dp"
    )
    cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(cfg, [["LBNHC", "LBHNC"]])
    checks, errors = 0, []
    for dtype, carrier in [
        (torch.bfloat16, torch.int16),
        (torch.float8_e4m3fn, torch.uint8),
    ]:
        source = (
            torch.arange(8192, device="cpu")[:, None] * 71
            + torch.arange(160, device="cpu")[None, :]
        ).to(carrier)
        parallel = PLEParallel(ps.get_tp_group())
        method = Qwen4ExpPLEEmbeddingMethod.from_quant_config(
            None, "ple", "float8_e4m3fn" if dtype == torch.float8_e4m3fn else None
        )
        with set_current_vllm_config(cfg), set_default_torch_dtype(torch.bfloat16):
            table = HostPLETable(
                8192,
                160,
                embedding_method=method,
                padding_size=64,
                prefix="ple",
                parallel_group=ps.get_tp_group(),
            )
        assert (table.tp_rank, table.tp_size) == (
            parallel.rank,
            parallel.world_size,
        )
        shard_rows = (8192 + 12) // 13
        try:
            for shard in reversed(range(13)):
                weight = source[shard * shard_rows : (shard + 1) * shard_rows]
                table.weight_loader(
                    table.weight, weight.view(dtype), shard * shard_rows
                )
            if dtype == torch.float8_e4m3fn:
                table.get_parameter("weight_scale").data.fill_(0.25)
            table.to("tpu")
            table.finalize_weights()
            assert table.table.numel() == 0
            for slots in (1, 7, 8, 16, 64, 128):

                def consume(raw, parallel=parallel):
                    # Same ownership boundary as Qwen4ExpPLE.forward;
                    # the CPU test also checks that actual model entry.
                    return parallel.combine(raw.reshape(-1, 2560).clone())

                compiled = torch.compile(
                    consume, backend="tpu", fullgraph=True, dynamic=False
                )
                counts = (
                    [min(3, slots), 0, slots, 1, 0, slots, 1, 0][:dp],
                    [slots] + [0] * (dp - 1),
                    [0] * dp,
                    [slots] * dp,
                )
                for scenario, live in enumerate(counts):
                    ids = (
                        (
                            torch.arange(slots * 16, device="cpu").reshape(slots, 16)
                            * 193
                            + dp_rank * 1023
                        )
                        .remainder(8192)
                        .int()
                    )
                    if scenario == 3:
                        ids = 7168 + ids.remainder(1024)
                    ids[live[dp_rank] :] = -1
                    expected = torch.where(
                        (ids >= 0)[:, :, None], source[ids.clamp(min=0)], 0
                    )
                    raw = table.lookup_host(ids)
                    prepared_cpu = raw.reshape(-1, slots, 2560)
                    prepared = prepared_cpu.to("tpu")
                    actual = compiled(prepared).cpu().view(carrier)
                    checks += 1
                    if not torch.equal(
                        actual, expected.reshape(slots, 2560)
                    ) or not torch.equal(prepared.cpu(), prepared_cpu):
                        errors.append(
                            dict(
                                dtype=str(dtype),
                                slots=slots,
                                scenario=scenario,
                            )
                        )
        finally:
            torch._dynamo.reset()
            table.close()
    (out / f"rank{rank}.json").write_text(
        json.dumps(dict(rank=rank, checks=checks, errors=errors))
    )
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()
    assert not errors, errors


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        _worker(args.tp, args.out)
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from tests.distributed.tpu_test_utils import prepare_tpu_environment

    # Drop single-slice launch variables inherited from the CI step before
    # bootstrapping the 8-chip workers.
    for key in (
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_TOPOLOGY",
        "TORCH_TPU_XPROF_SESSION_ID",
        "MASTER_ADDR",
        "MASTER_PORT",
        "JOB_COMPLETION_INDEX",
        "TPU_VISIBLE_CHIPS",
        "TPU_VISIBLE_DEVICES",
    ):
        os.environ.pop(key, None)
    prepare_tpu_environment(world_size=8)
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=8",
        str(Path(__file__).resolve()),
        "--worker",
        "--tp",
        str(args.tp),
        "--out",
        str(args.out),
    ]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    _main()
