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
"""CPU unit tests for TPUWorker._init_compile_only_device."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu import envs


def _load_init_compile_only(monkeypatch: pytest.MonkeyPatch):
    tpu_worker_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "vllm_torchtpu"
        / "worker"
        / "tpu_worker.py"
    )
    source = tpu_worker_path.read_text()
    start = source.index("    def _init_compile_only_device(self) -> None:")
    end = source.index("\n    def init_device(self):")
    # Dedent 4 spaces so it compiles as a standalone function.
    fn_src = "\n".join(line[4:] for line in source[start:end].splitlines())

    calls: dict = {}

    def fake_init_dist(**kwargs):
        calls["init_dist"] = kwargs

    def fake_ensure_mp(**kwargs):
        calls["ensure_mp"] = kwargs

    ns = {
        "torch": torch,
        "envs": envs,
        "logger": SimpleNamespace(info=lambda *a, **kw: None),
        "set_current_vllm_config": lambda cfg: nullcontext(),
        "init_distributed_environment": fake_init_dist,
        "ensure_model_parallel_initialized": fake_ensure_mp,
        "TPUModelRunner": object,
    }
    exec(compile(fn_src, str(tpu_worker_path), "exec"), ns)
    return ns["_init_compile_only_device"], calls


def test_init_compile_only_device_uses_gloo_and_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_COMPILE_ONLY", "1")
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v6e-1")
    fn, calls = _load_init_compile_only(monkeypatch)

    worker = SimpleNamespace(
        rank=0,
        local_rank=0,
        devices=[],
        distributed_init_method="tcp://127.0.0.1:29500",
        vllm_config=SimpleNamespace(),
        parallel_config=SimpleNamespace(
            world_size=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        _build_model_runner=lambda: "mock_runner",
    )
    fn(worker)

    assert worker.devices == [torch.device("cpu")]
    assert worker.model_runner == "mock_runner"
    assert calls["init_dist"]["backend"] == "gloo"
    assert calls["init_dist"]["world_size"] == 1
    assert calls["ensure_mp"]["tensor_model_parallel_size"] == 1
