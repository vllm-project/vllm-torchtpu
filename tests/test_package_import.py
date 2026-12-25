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
import subprocess
import sys


def _run_python(code: str, timeout: int = 60) -> None:
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert result.returncode == 0, result.stderr


def test_package_imports_before_vllm():
    _run_python("import vllm_torchtpu; import vllm")


def test_submodule_imports_before_vllm_initialization_completes():
    _run_python("import vllm_torchtpu.layers.adapter.quantization.fp8; import vllm")


def test_sitecustomize_wraps_startup_cli_env_setup_subprocess():
    _run_python(
        "from vllm.entrypoints.common.startup import cli_env_setup; "
        "assert getattr(cli_env_setup, '_experimental_rust_wrapped', False)"
    )


def test_sitecustomize_rust_cli_delegation_subprocess():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            "m",
            "--invalid-option-for-rvllm",
        ],
        capture_output=True,
        text=True,
        env={
            **dict(os.environ),
            "VLLM_TPU_EXPERIMENTAL_USE_RUST": "1",
            "VLLM_TPU_EXPERIMENTAL_RVLLM_BINARY": "/bin/true",
        },
        timeout=60,
    )
    assert result.returncode == 2, (result.stdout, result.stderr)
    assert "rvllm: error:" in result.stderr
