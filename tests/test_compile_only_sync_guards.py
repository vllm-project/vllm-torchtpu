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
"""CPU unit tests for compile-only synchronization guards."""

from pathlib import Path

import pytest

from vllm_torchtpu import envs


def _load_sync_fns():
    utils_path = (
        Path(__file__).resolve().parents[1] / "src" / "vllm_torchtpu" / "utils.py"
    )
    source = utils_path.read_text()
    start = source.index("def synchronize_device() -> None:")
    end = source.index("\n\n# Copied by `fresh_buffer`")
    from collections.abc import Sequence

    import torch

    ns = {"envs": envs, "torch": torch, "Sequence": Sequence}
    exec(compile(source[start:end], str(utils_path), "exec"), ns)
    return ns["synchronize_device"], ns["synchronize_tensors"]


def test_sync_helpers_are_noops_in_compile_only_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_COMPILE_ONLY", "1")
    sync_dev, sync_tensors = _load_sync_fns()
    # Neither should touch torch.accelerator or import torch_tpu._internal.sync.
    sync_dev()
    sync_tensors([])
