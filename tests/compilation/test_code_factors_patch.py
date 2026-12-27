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
"""Tests for filtering synthetic `<...>` filenames from vLLM compile `code_hash`."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from vllm.compilation import backends, caching, decorators
from vllm.config.utils import hash_factors

from vllm_torchtpu import patch_registry
from vllm_torchtpu.compilation.code_factors_patch import (
    patch_vllm_filter_virtual_code_factors,
)


@pytest.fixture
def restore_code_factors(monkeypatch):
    """Restore `caching.get_code_factors` and `backends.get_code_factors` after test."""
    orig_caching = caching.get_code_factors
    orig_backends = backends.get_code_factors
    # Unwrap in case an earlier test in the same process already installed the patch.
    raw = getattr(orig_caching, "__wrapped__", orig_caching)
    monkeypatch.setattr(caching, "get_code_factors", raw)
    monkeypatch.setattr(backends, "get_code_factors", raw)
    yield raw
    monkeypatch.setattr(caching, "get_code_factors", orig_caching)
    monkeypatch.setattr(backends, "get_code_factors", orig_backends)


def test_virtual_paths_cause_hash_drift_before_patch_and_match_after(
    tmp_path, restore_code_factors
):
    """Cold trace with `<string>` vs warm AOT reload without it: fails before patch,
    matches identically after patch, and updates both `caching` and `backends`."""
    real_file = tmp_path / "model.py"
    real_file.write_text("def forward(x): return x + 1\n")

    cold_files = {
        real_file,
        Path("<string>"),
        Path("<frozen importlib._bootstrap>"),
        Path("<eval_with_key>.0"),
    }
    warm_files = {real_file}

    # Regression check: without the patch, cold and warm produce different hashes.
    cold_hash_unpatched = hash_factors(
        {"files": backends.get_code_factors(caching.read_code_files(cold_files))}
    )
    warm_hash_unpatched = hash_factors(
        {"files": backends.get_code_factors(caching.read_code_files(warm_files))}
    )
    assert cold_hash_unpatched != warm_hash_unpatched

    # Apply patch (and verify idempotency on second call).
    patch_vllm_filter_virtual_code_factors()
    patched_fn = caching.get_code_factors
    assert backends.get_code_factors is patched_fn
    patch_vllm_filter_virtual_code_factors()
    assert caching.get_code_factors is patched_fn
    assert backends.get_code_factors is patched_fn

    cold_factors = backends.get_code_factors(caching.read_code_files(cold_files))
    warm_factors = backends.get_code_factors(caching.read_code_files(warm_files))
    assert cold_factors == warm_factors
    assert len(cold_factors) == 1
    assert cold_factors[0]["path"] == str(real_file)
    assert "hash" in cold_factors[0]

    cold_hash = hash_factors({"files": cold_factors})
    warm_hash = hash_factors({"files": warm_factors})
    assert cold_hash == warm_hash


def test_real_source_edit_still_invalidates_code_hash_and_aot_verify(
    tmp_path, monkeypatch, restore_code_factors
):
    """Modifying a real tracked source file still changes `code_hash` and fails
    `_verify_source_unchanged`."""
    real_file = tmp_path / "tracked_mod.py"
    orig_src = "VALUE = 1\n"
    real_file.write_text(orig_src)
    missing_real_file = tmp_path / "deleted.py"

    patch_vllm_filter_virtual_code_factors()

    before = caching.get_code_factors(caching.read_code_files({real_file}))
    # Real unreadable files remain represented (without hash) as upstream expects.
    with_missing = caching.get_code_factors(
        caching.read_code_files({real_file, missing_real_file, Path("<string>")})
    )
    assert [e["path"] for e in with_missing] == sorted(
        [str(real_file), str(missing_real_file)]
    )

    # Simulate warm `_verify_source_unchanged` passing before edit.
    fake_mod_name = "_test_tracked_mod_virtual_patch"
    monkeypatch.setitem(
        decorators.sys.modules,
        fake_mod_name,
        SimpleNamespace(__file__=str(real_file)),
    )
    monkeypatch.setattr(decorators.inspect, "getfile", lambda mod: mod.__file__)
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(traced_files=set())
    )
    source_info = SimpleNamespace(
        inlined_sources=[SimpleNamespace(module=fake_mod_name, content=orig_src)]
    )
    decorators._verify_source_unchanged(source_info, vllm_config)
    assert vllm_config.compilation_config.traced_files == {real_file}

    # Edit the real source file: both code_hash and _verify_source_unchanged
    # must detect the change.
    real_file.write_text("VALUE = 2\n")
    after = caching.get_code_factors(caching.read_code_files({real_file}))
    assert before != after
    assert hash_factors({"files": before}) != hash_factors({"files": after})

    with pytest.raises(RuntimeError, match="Source code has changed"):
        decorators._verify_source_unchanged(source_info, vllm_config)


def test_patch_registry_registers_code_factors_patch_with_refresh(
    monkeypatch, restore_code_factors
):
    """Patch is registered independently in `patch_registry` with late refresh."""
    target = (
        "vllm_torchtpu.compilation.code_factors_patch:"
        "patch_vllm_filter_virtual_code_factors"
    )
    entry = next(p for p in patch_registry.PATCHES if p.target == target)
    assert entry.stages == ("platform_activation", "worker_init")
    assert entry.refresh == target

    # Simulate late import of `backends` re-binding the unpatched function:
    # calling the refresh callback must rebind `backends.get_code_factors`
    # without wrapping `caching.get_code_factors` a second time.
    patch_vllm_filter_virtual_code_factors()
    patched_fn = caching.get_code_factors
    monkeypatch.setattr(backends, "get_code_factors", restore_code_factors)
    patch_vllm_filter_virtual_code_factors()
    assert caching.get_code_factors is patched_fn
    assert backends.get_code_factors is patched_fn
