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
"""Unit tests for tools/check_torchtpu_internal_apis.py."""

import importlib.util
import pathlib

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "tools"
    / "check_torchtpu_internal_apis.py"
)
_spec = importlib.util.spec_from_file_location("check_torchtpu_internal_apis", _SCRIPT)
assert _spec is not None and _spec.loader is not None
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)


def _write(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_detects_internal_imports_private_attrs_deprecated_and_envs(
    tmp_path: pathlib.Path,
):
    _write(
        tmp_path / "src" / "a.py",
        (
            '"""Docstring mentioning TORCH_TPU_INTERNAL_IN_DOCSTRING."""\n'
            "import torch\n"
            "import torch as t\n"
            "from torch import tpu as tt\n"
            "import torch_tpu._internal.sync\n"
            "from torch_tpu._internal.pallas import jax_op, get_pallas_mesh\n"
            "from torch_tpu import _internal\n"
            "from torch.tpu import _secret_helper, set_device\n"
            "from torch.tpu.distributed import topology_aware_mesh\n"
            "from torch.tpu.pallas import _private_helper\n"
            "\n"
            "def f():\n"
            "    _ = torch.tpu._get_cache_stats()\n"
            "    _ = t.tpu._other_private()\n"
            "    _ = tt._via_alias()\n"
            "    # Deprecated torch.tpu.* aliases must be flagged:\n"
            "    _ = torch.tpu.current_device()\n"
            "    _ = tt.synchronize()\n"
            "    _ = set_device(0)\n"
            "    # String-based mocks must be flagged:\n"
            '    _ = "torch_tpu._internal.mocked"\n'
            "    # Dunders and non-deprecated public attrs must not be flagged:\n"
            "    _ = torch.tpu.__name__\n"
            "    _ = torch.tpu.is_initialized()\n"
            "    _ = topology_aware_mesh\n"
            "    _ = _private_helper\n"
            "    # Commented internal env/module mentions must also be flagged:\n"
            "    # TORCH_TPU_INTERNAL_IN_COMMENT\n"
            '    return "TORCH_TPU_INTERNAL_FOO"\n'
        ),
    )
    _write(
        tmp_path / "scripts" / "run.sh",
        ("# TORCH_TPU_INTERNAL_SH_COMMENT=1\nexport TORCH_TPU_INTERNAL_BAR=0\n"),
    )
    _write(
        tmp_path / "docs" / "guide.md",
        "Use `torch.tpu._clear_cache()` and `torch_tpu._internal.foo`.\n",
    )
    _write(
        tmp_path / "docker" / "Dockerfile",
        "ENV TORCH_TPU_INTERNAL_DOCKER_FLAG=1\n",
    )
    # Skipped dirs, excluded meta files, and binary files must be ignored.
    _write(
        tmp_path / ".venv" / "lib" / "ignored.py",
        "import torch_tpu._internal.ignored\n",
    )
    _write(
        tmp_path / ".pyrefly-baseline.json",
        '{"err": "torch_tpu._internal.ignored"}\n',
    )
    (tmp_path / "blob.bin").write_bytes(b"\xff\xfe\x00torch_tpu._internal.bin")

    got = checker.find_usages(tmp_path)
    assert got == [
        "docker/Dockerfile:TORCH_TPU_INTERNAL_DOCKER_FLAG",
        "docs/guide.md:torch.tpu._clear_cache",
        "docs/guide.md:torch_tpu._internal.foo",
        "scripts/run.sh:TORCH_TPU_INTERNAL_BAR",
        "scripts/run.sh:TORCH_TPU_INTERNAL_SH_COMMENT",
        "src/a.py:TORCH_TPU_INTERNAL_FOO",
        "src/a.py:TORCH_TPU_INTERNAL_IN_COMMENT",
        "src/a.py:TORCH_TPU_INTERNAL_IN_DOCSTRING",
        "src/a.py:torch.tpu._get_cache_stats",
        "src/a.py:torch.tpu._other_private",
        "src/a.py:torch.tpu._secret_helper",
        "src/a.py:torch.tpu._via_alias",
        "src/a.py:torch.tpu.current_device",
        "src/a.py:torch.tpu.pallas._private_helper",
        "src/a.py:torch.tpu.set_device",
        "src/a.py:torch.tpu.synchronize",
        "src/a.py:torch_tpu._internal",
        "src/a.py:torch_tpu._internal.mocked",
        "src/a.py:torch_tpu._internal.pallas.get_pallas_mesh",
        "src/a.py:torch_tpu._internal.pallas.jax_op",
        "src/a.py:torch_tpu._internal.sync",
    ]


def test_ratchet_passes_fails_on_new_and_fails_on_stale(
    tmp_path: pathlib.Path, monkeypatch
):
    _write(tmp_path / "src" / "a.py", "from torch_tpu._internal import pallas\n")
    baseline = tmp_path / "baseline.txt"
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "BASELINE_PATH", baseline)

    # --update writes baseline and returns 0.
    assert checker.main(["--update"]) == 0

    # Matching tree passes.
    assert checker.main([]) == 0

    # New internal usage fails.
    _write(tmp_path / "src" / "b.py", "from torch_tpu._internal import sync\n")
    assert checker.main([]) == 1

    # Removing both leaves a stale baseline entry, which also fails.
    (tmp_path / "src" / "b.py").unlink()
    _write(tmp_path / "src" / "a.py", "from torch.tpu import pallas\n")
    assert checker.main([]) == 1
