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
"""Verify Gemma 4's data-parallel encoder gather across 8 TPU ranks when some
ranks encode different workloads and the rest are idle."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pytest
import torch

from tests.distributed.tpu_test_utils import (
    launch_torchrun_workers,
    read_worker_results,
    run_torchrun_worker,
    torchrun_worker_env,
)

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

REPO_ROOT = Path(__file__).resolve().parents[3]
WORLD_SIZE = 8
HIDDEN = 128
TOKEN_COUNTS = (12, 5, 3)
# Stays under Buildkite's multichip lane pytest --timeout=600.
LAUNCH_TIMEOUT_SECONDS = 480


def _encode(index: int, num_tokens: int, device: str) -> torch.Tensor:
    """An encoder stand-in whose eager program differs per item: `index + 1`
    exact identity steps on small integers, so TPU and CPU agree bit for bit."""
    rows = torch.arange(num_tokens, device=device, dtype=torch.float32)[:, None]
    cols = torch.arange(HIDDEN, device=device, dtype=torch.float32)[None, :]
    x = rows * HIDDEN + cols + 1000.0 * (index + 1)
    for _ in range(index + 1):
        x = x * 2.0 - x
    return x


def _check(rank: int) -> dict[str, object]:
    from types import SimpleNamespace

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.distributed.parallel_state import initialize_model_parallel
    from vllm.model_executor.models import gemma4_mm

    from vllm_torchtpu.distributed.collectives import (
        isolated_all_gather,
        isolated_all_reduce,
    )
    from vllm_torchtpu.models.gemma4.patch import maybe_patch_gemma4_mm_dp_encoder

    del rank
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=WORLD_SIZE)
    # `None` means the patch applied; `False` would leave the plain collectives.
    assert (
        maybe_patch_gemma4_mm_dp_encoder(
            SimpleNamespace(architecture="Gemma4ForConditionalGeneration")
        )
        is None
    )
    assert gemma4_mm.tensor_model_parallel_all_reduce is isolated_all_reduce
    assert gemma4_mm.tensor_model_parallel_all_gather is isolated_all_gather

    group = parallel_state.get_tp_group()
    collectives: list[tuple[str, list[int]]] = []
    all_reduce, all_gather = group.all_reduce, group.all_gather

    def record_all_reduce(x):
        collectives.append(("all_reduce", list(x.shape)))
        return all_reduce(x)

    def record_all_gather(x, dim=-1):
        collectives.append(("all_gather", list(x.shape)))
        return all_gather(x, dim=dim)

    group.all_reduce, group.all_gather = record_all_reduce, record_all_gather

    # The attributes `_dp_execute_and_gather` reads from `self`.
    fake_self = SimpleNamespace(
        get_encoder_cudagraph_item_specs=lambda kw: [
            SimpleNamespace(input_size=4 * n) for n in kw["tokens"]
        ],
        select_encoder_cudagraph_items=lambda kw, idx: {
            "indices": list(idx),
            "tokens": [kw["tokens"][i] for i in idx],
        },
        parameters=lambda: iter([torch.empty(0, device="tpu")]),
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=HIDDEN)),
        model_dtype=torch.float32,
    )

    def process(local_kwargs):
        return [
            _encode(i, n, "tpu")
            for i, n in zip(
                local_kwargs["indices"], local_kwargs["tokens"], strict=True
            )
        ]

    with torch.inference_mode():
        outputs = gemma4_mm.Gemma4ForConditionalGeneration._dp_execute_and_gather(
            fake_self, {"tokens": list(TOKEN_COUNTS)}, process
        )
        outputs = [output.cpu() for output in outputs]

    return {
        "collectives": collectives,
        "shapes": [list(output.shape) for output in outputs],
        "max_abs_diff": [
            float((output - _encode(i, n, "cpu")).abs().max())
            for i, (output, n) in enumerate(zip(outputs, TOKEN_COUNTS, strict=True))
        ],
    }


def test_dp_execute_and_gather_pairs_encoding_and_idle_ranks(tmp_path: Path) -> None:
    result_dir = tmp_path / "gemma4_dp_encoder"
    result_dir.mkdir()
    env = torchrun_worker_env(WORLD_SIZE)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{pythonpath}" if pythonpath else str(REPO_ROOT)
    )
    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        result_dir,
        world_size=WORLD_SIZE,
        env=env,
        cwd=REPO_ROOT,
        timeout=LAUNCH_TIMEOUT_SECONDS,
    )
    for result in read_worker_results(result_dir, WORLD_SIZE, completed):
        check = result["check"]
        # One all-reduce of the per-item lengths, then one all-gather of every
        # rank's output padded to the largest (12 rows).
        assert check["collectives"] == [
            ["all_reduce", [len(TOKEN_COUNTS)]],
            ["all_gather", [max(TOKEN_COUNTS), HIDDEN]],
        ], result
        assert check["shapes"] == [[n, HIDDEN] for n in TOKEN_COUNTS], result
        assert check["max_abs_diff"] == [0.0] * len(TOKEN_COUNTS), result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        run_torchrun_worker(args.result_dir, _check)
