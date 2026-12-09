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
"""The experimental tier's compile key registration hashes every MiniMax
source that defines a custom op (`jax_op(`), including those outside the
discovered `kernels/`, `ops/` and `adapter/` dirs."""

import re
from pathlib import Path

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.minimax_m3.experimental import compile_key


def test_registered_paths_cover_every_custom_op(monkeypatch):
    # Register into a fresh registry so the process-global one stays as it was.
    monkeypatch.setattr(tpu_compiler, "_MODEL_CACHE_KEY_PATHS", {})
    monkeypatch.setattr(tpu_compiler, "_MODEL_ENV_FACTORS", {})
    monkeypatch.setattr(tpu_compiler, "_COMPILE_HASH_COMPUTED", False)
    compile_key.register()

    source_root = Path(tpu_compiler.__file__).resolve().parents[2]
    hashed = {
        path.relative_to(source_root).as_posix()
        for path in tpu_compiler._iter_runtime_cache_key_files(source_root)
    }
    custom_ops = {
        path.relative_to(source_root).as_posix()
        for path in (source_root / "vllm_torchtpu/models/minimax_m3").rglob("*.py")
        if re.search(r"\bjax_op\s*\(", path.read_text())
    }
    assert custom_ops
    assert custom_ops <= hashed
