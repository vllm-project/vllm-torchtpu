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
"""CPU unit tests for vllm_torchtpu.tools.precompile."""

import argparse
import os
import sys
import types
from types import SimpleNamespace

import pytest

from vllm_torchtpu.tools import precompile


def test_run_precompile_drives_worker_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class FakeWorker:
        def __init__(self, **kwargs):
            calls.append("init")
            self.vllm_config = kwargs["vllm_config"]

        def init_device(self):
            calls.append("init_device")

        def load_model(self):
            calls.append("load_model")

        def determine_available_memory(self):
            calls.append("determine_available_memory")
            return 1 << 30

        def get_kv_cache_spec(self):
            calls.append("get_kv_cache_spec")
            return {}

        def initialize_from_config(self, cfg):
            calls.append(f"initialize_from_config:{cfg.num_blocks}")

        def compile_or_warm_up_model(self):
            calls.append("compile_or_warm_up_model")
            return SimpleNamespace(language_model=0.1)

        def shutdown(self):
            calls.append("shutdown")

    class FakeParser(argparse.ArgumentParser):
        pass

    vllm_mod = types.ModuleType("vllm")
    arg_utils_mod = types.ModuleType("vllm.engine.arg_utils")
    arg_utils_mod.EngineArgs = SimpleNamespace(  # type: ignore[attr-defined]
        add_cli_args=lambda p: p.add_argument("--model", default="m"),
        from_cli_args=lambda a: SimpleNamespace(
            create_engine_config=lambda: SimpleNamespace(additional_config={})
        ),
    )
    argparse_mod = types.ModuleType("vllm.utils.argparse_utils")
    argparse_mod.FlexibleArgumentParser = FakeParser  # type: ignore[attr-defined]
    kv_utils_mod = types.ModuleType("vllm.v1.core.kv_cache_utils")
    kv_utils_mod.get_kv_cache_configs = (  # type: ignore[attr-defined]
        lambda cfg, specs, avails: [SimpleNamespace(num_blocks=64)]
    )
    tpu_platform_mod = types.ModuleType("vllm_torchtpu.platforms.tpu_platform")
    tpu_platform_mod.TpuPlatform = SimpleNamespace(  # type: ignore[attr-defined]
        check_and_update_config=lambda cfg: calls.append("check_and_update_config")
    )
    tpu_worker_mod = types.ModuleType("vllm_torchtpu.worker.tpu_worker")
    tpu_worker_mod.TPUWorker = FakeWorker  # type: ignore[attr-defined]

    vllm_logger_mod = types.ModuleType("vllm.logger")
    vllm_logger_mod.init_logger = (  # type: ignore[attr-defined]
        lambda name: SimpleNamespace(info=lambda *a, **kw: None)
    )
    vllm_plugins_mod = types.ModuleType("vllm.plugins")
    vllm_plugins_mod.load_general_plugins = lambda: None  # type: ignore[attr-defined]
    for name, mod in {
        "vllm": vllm_mod,
        "vllm.logger": vllm_logger_mod,
        "vllm.plugins": vllm_plugins_mod,
        "vllm.engine": types.ModuleType("vllm.engine"),
        "vllm.engine.arg_utils": arg_utils_mod,
        "vllm.utils": types.ModuleType("vllm.utils"),
        "vllm.utils.argparse_utils": argparse_mod,
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.core": types.ModuleType("vllm.v1.core"),
        "vllm.v1.core.kv_cache_utils": kv_utils_mod,
        "vllm_torchtpu.platforms": types.ModuleType("vllm_torchtpu.platforms"),
        "vllm_torchtpu.platforms.tpu_platform": tpu_platform_mod,
        "vllm_torchtpu.worker": types.ModuleType("vllm_torchtpu.worker"),
        "vllm_torchtpu.worker.tpu_worker": tpu_worker_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.delenv("VLLM_TPU_COMPILE_ONLY", raising=False)
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    precompile.run_precompile(["--model", "tiny", "--target-tpu", "v6e-8"])

    assert os.environ["VLLM_TPU_COMPILE_ONLY"] == "1"
    assert os.environ["TPU_ACCELERATOR_TYPE"] == "v6e-8"
    assert calls == [
        "check_and_update_config",
        "init",
        "init_device",
        "load_model",
        "determine_available_memory",
        "get_kv_cache_spec",
        "initialize_from_config:64",
        "compile_or_warm_up_model",
        "shutdown",
    ]
