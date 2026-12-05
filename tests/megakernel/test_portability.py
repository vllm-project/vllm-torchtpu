# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Portability AST guard for `vllm_torchtpu.megakernel`.

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``tests/megakernel/test_portability.py``, guarding the kernel files and the
vLLM-free interface files instead of the declarative library."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from vllm_torchtpu import megakernel

pytestmark = pytest.mark.cpu_test

ROOT = Path(megakernel.__file__).resolve().parent
# Imported by kernels (they are JAX/Pallas only) besides the stdlib and
# their own family's kernels.
KERNEL_IMPORTS = {"jax", "numpy", "ml_dtypes"}
# The interface the standalone tools share with serving: no vLLM.
VLLM_FREE = {"backend.py", "config.py", "program.py"}


def _kernel_files() -> list[Path]:
    return sorted(ROOT.glob("*/kernels/**/*.py"))


def _imports(path: Path):
    """``(line, module, level)`` of every import in ``path``, at any depth."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name, 0
        elif isinstance(node, ast.ImportFrom):
            yield node.lineno, node.module or "", node.level


def _dynamic_imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            if name in {"__import__", "import_module"}:
                yield node.lineno, name


def test_kernels_import_only_jax_numpy_and_their_familys_kernels():
    files = _kernel_files()
    assert files
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        kernels = f"vllm_torchtpu.megakernel.{rel.split('/')[0]}.kernels"
        for line, module, level in _imports(path):
            root = module.split(".")[0]
            allowed = (
                level > 0
                or root in sys.stdlib_module_names | KERNEL_IMPORTS
                or module == kernels
                or module.startswith(f"{kernels}.")
            )
            assert allowed, (
                f"{rel}:{line} imports {module!r}; megakernel kernels import only "
                f"the stdlib, {sorted(KERNEL_IMPORTS)} and {kernels}"
            )
            assert not (module == "jax._src" or module.startswith("jax._src.")), (
                f"{rel}:{line} imports private JAX API {module!r}"
            )
        for line, name in _dynamic_imports(path):
            raise AssertionError(f"{rel}:{line} calls dynamic import {name!r}")


def test_interface_files_import_no_vllm():
    for rel in sorted(VLLM_FREE):
        for line, module, _ in _imports(ROOT / rel):
            assert module.split(".")[0] != "vllm", (
                f"{rel}:{line} imports {module!r}: the standalone tools use "
                "this file without vLLM"
            )
