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
"""Tests for _patch_jax_pallas_fori_lowering in vllm_torchtpu.env_override."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

from vllm_torchtpu.env_override import _patch_jax_pallas_fori_lowering


def _install_fake_lowering(monkeypatch, tmp_path: Path, body: str) -> types.ModuleType:
    mod_path = tmp_path / "fake_lowering.py"
    mod_path.write_text(body, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        "jax._src.pallas.mosaic.lowering", mod_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    jax_pkg = types.ModuleType("jax")
    src_pkg = types.ModuleType("jax._src")
    pallas_pkg = types.ModuleType("jax._src.pallas")
    mosaic_pkg = types.ModuleType("jax._src.pallas.mosaic")
    jax_pkg._src = src_pkg
    src_pkg.pallas = pallas_pkg
    pallas_pkg.mosaic = mosaic_pkg
    mosaic_pkg.lowering = mod

    for name, value in (
        ("jax", jax_pkg),
        ("jax._src", src_pkg),
        ("jax._src.pallas", pallas_pkg),
        ("jax._src.pallas.mosaic", mosaic_pkg),
        ("jax._src.pallas.mosaic.lowering", mod),
    ):
        monkeypatch.setitem(sys.modules, name, value)
    return mod


def test_fori_patch_rewrites_and_is_idempotent(monkeypatch, tmp_path: Path) -> None:
    """Rewrites dynamic remainder guard on unroll=1, sets sentinel, stays idempotent."""
    mod = _install_fake_lowering(
        monkeypatch,
        tmp_path,
        (
            "def _lower_jaxpr_to_for_loop(has_static, has_dynamic_remainder, unroll):\n"
            "    if has_static:\n"
            "        return 'static'\n"
            "    elif has_dynamic_remainder:\n"
            "        return 'dynamic'\n"
            "    return 'none'\n"
        ),
    )
    assert mod._lower_jaxpr_to_for_loop(False, True, 1) == "dynamic"

    _patch_jax_pallas_fori_lowering()
    patched = mod._lower_jaxpr_to_for_loop
    assert getattr(mod, "_torchtpu_fori_patch_applied", False) is True
    assert patched(False, True, 1) == "none"
    assert patched(False, True, 2) == "dynamic"
    assert patched(True, True, 1) == "static"

    _patch_jax_pallas_fori_lowering()
    assert mod._lower_jaxpr_to_for_loop is patched


def test_fori_patch_noop_without_needle(monkeypatch, tmp_path: Path) -> None:
    """Leaves lowering untouched without sentinel when upstream needle is absent."""
    mod = _install_fake_lowering(
        monkeypatch,
        tmp_path,
        "def _lower_jaxpr_to_for_loop(unroll):\n    return unroll\n",
    )
    orig = mod._lower_jaxpr_to_for_loop

    _patch_jax_pallas_fori_lowering()
    assert mod._lower_jaxpr_to_for_loop is orig
    assert getattr(mod, "_torchtpu_fori_patch_applied", False) is False
