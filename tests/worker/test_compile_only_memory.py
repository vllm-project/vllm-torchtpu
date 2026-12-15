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
"""CPU unit tests for compile-only determine_available_memory and load_model."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_torchtpu import envs


def _load_determine_available_memory():
    tpu_worker_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "vllm_torchtpu"
        / "worker"
        / "tpu_worker.py"
    )
    source = tpu_worker_path.read_text()
    start = source.index("    def determine_available_memory(self) -> int:")
    end = source.index("        profile_skipped = self._kv_cache_size_pinned()")
    fn_src = "\n".join(line[4:] for line in source[start:end].splitlines())
    fn_src += "\n    raise AssertionError('should have returned early')\n"
    ns = {
        "envs": envs,
        "logger": SimpleNamespace(info=lambda *a, **kw: None),
    }
    exec(compile(fn_src, str(tpu_worker_path), "exec"), ns)
    return ns["determine_available_memory"]


def test_determine_available_memory_compile_only_skips_hbm_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_COMPILE_ONLY", "1")
    fn = _load_determine_available_memory()
    worker = SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=None,
            num_gpu_blocks_override=256,
        ),
        model_runner=SimpleNamespace(
            kv_cache_manager=SimpleNamespace(size_compact_mamba_kv_cache=lambda b: None)
        ),
    )
    assert fn(worker) == (1 << 30)
