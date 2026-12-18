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
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from . import tpu_test_utils
from .tpu_test_utils import (
    prepare_tpu_environment,
    torchrun_worker_env,
    torchrun_worker_env_in_child,
)


def test_prepare_tpu_environment(monkeypatch):
    """Verify prepare_tpu_environment dispatches to
    torch.tpu.distributed.set_tpu_launch_env.
    """
    mock_set_tpu_launch_env = MagicMock()
    mock_dist = SimpleNamespace(set_tpu_launch_env=mock_set_tpu_launch_env)
    mock_tpu = SimpleNamespace(distributed=mock_dist)

    monkeypatch.setattr(torch, "tpu", mock_tpu, raising=False)

    prepare_tpu_environment(world_size=8)
    mock_set_tpu_launch_env.assert_called_once_with(nproc_per_node=8)


def test_torchrun_worker_env_skips_without_torch_tpu(monkeypatch):
    """A missing TorchTPU skips the test instead of failing it."""
    # A None entry makes `import torch_tpu` raise ImportError.
    monkeypatch.setitem(sys.modules, "torch_tpu", None)

    with pytest.raises(pytest.skip.Exception, match="TorchTPU is unavailable"):
        torchrun_worker_env(world_size=8)


def test_torchrun_worker_env_in_child_prepares_only_in_the_child(monkeypatch, tmp_path):
    """TorchTPU reuses the first launch values a process generated, so the
    pytest process must not prepare this world size's environment itself."""
    in_child = False

    def fake_prepare(world_size=None):
        assert in_child, "the pytest process prepared the environment"
        os.environ["TORCH_TPU_TOPOLOGY"] = f"{world_size} devices"

    def fake_isolated_process(target, *, timeout):
        nonlocal in_child
        in_child = True
        try:
            target()
        finally:
            in_child = False

    monkeypatch.setattr(tpu_test_utils, "prepare_tpu_environment", fake_prepare)
    monkeypatch.setattr(
        tpu_test_utils, "run_in_isolated_process", fake_isolated_process
    )
    monkeypatch.delenv("TORCH_TPU_TOPOLOGY", raising=False)
    monkeypatch.delenv("VLLM_USE_AOT_COMPILE", raising=False)
    monkeypatch.setenv("TPU_TEST_UTILS_INHERITED", "kept")

    env = torchrun_worker_env_in_child(2, tmp_path)

    assert env["TORCH_TPU_TOPOLOGY"] == "2 devices"
    assert env["VLLM_USE_AOT_COMPILE"] == "0"
    assert env["TPU_TEST_UTILS_INHERITED"] == "kept"
    assert "TORCH_TPU_TOPOLOGY" not in os.environ
    # The child writes its changes only, not the whole environment.
    assert all("kept" not in path.read_text() for path in tmp_path.iterdir())


@pytest.mark.parametrize("fail", [False, True])
def test_isolated_test_worker_flushes_dynamo_and_gc_before_return(monkeypatch, fail):
    """_isolated_test_worker resets Dynamo and collects cycles before exit."""
    import gc
    import queue
    import weakref

    resets = []
    monkeypatch.setattr(torch._dynamo, "reset", lambda: resets.append("reset"))

    class _Node:
        pass

    ref_holder: list[weakref.ref[_Node]] = []

    def target():
        a, b = _Node(), _Node()
        a.other = b  # type: ignore[attr-defined]
        b.other = a  # type: ignore[attr-defined]
        ref_holder.append(weakref.ref(a))
        if fail:
            raise RuntimeError("boom")

    results: queue.Queue = queue.Queue()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        tpu_test_utils._isolated_test_worker(target, results)
        assert resets == ["reset"]
        assert ref_holder[0]() is None
    finally:
        if was_enabled:
            gc.enable()
    status, _ = results.get_nowait()
    assert status == ("ERROR" if fail else "OK")
