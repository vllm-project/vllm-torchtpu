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
"""A warm AOT load hashes the traced-file list its cold compile hashed."""

import json
import os
from types import SimpleNamespace

import pytest
from vllm.compilation import decorators
from vllm.compilation.backends import VllmBackend

from vllm_torchtpu.compilation import aot_traced_files
from vllm_torchtpu.compilation.aot_traced_files import (
    patch_vllm_aot_traced_files,
    read_traced_files,
    traced_files_path,
)

COLD = {"/src/model.py", "/src/layers.py", "/src/attention.py"}
INLINED = {"/src/model.py", "/src/layers/__init__.py"}


def _config(local_cache_dir: str) -> SimpleNamespace:
    return SimpleNamespace(
        compilation_config=SimpleNamespace(
            local_cache_dir=local_cache_dir, traced_files=set()
        ),
        parallel_config=SimpleNamespace(rank=3, data_parallel_index=0),
    )


@pytest.fixture
def hashed(monkeypatch):
    """Patch over stub originals; returns the traced sets the backend hashed."""
    hashed_sets: list[set[str]] = []

    def backend_call(self, graph, example_inputs):
        hashed_sets.append(set(self.compilation_config.traced_files))
        self.compilation_config.traced_files.clear()

    def verify(source_info, vllm_config):
        # Like vLLM: the files are added before the checksum is compared.
        vllm_config.compilation_config.traced_files.update(INLINED)
        if source_info == "changed":
            raise RuntimeError("source changed")

    def try_load(model, aot_compilation_path):
        try:
            decorators._verify_source_unchanged(source_info, model.vllm_config)
            VllmBackend.__call__(model, None, [])
        except RuntimeError:
            return None
        return "loaded"

    source_info = "unchanged"
    monkeypatch.setattr(VllmBackend, "__call__", backend_call)
    monkeypatch.setattr(decorators, "_verify_source_unchanged", verify)
    monkeypatch.setattr(decorators, "_try_load_aot_compiled_fn", try_load)
    patch_vllm_aot_traced_files()

    def set_source(value: str) -> None:
        nonlocal source_info
        source_info = value

    return hashed_sets, set_source


def _aot_dir(tmp_path) -> str:
    return str(tmp_path / "torch_compile_cache" / "torch_aot_compile" / "abc123")


def _cold_compile(aot_dir: str) -> None:
    config = _config(aot_dir)
    config.compilation_config.traced_files.update(COLD)
    backend = SimpleNamespace(
        vllm_config=config, compilation_config=config.compilation_config
    )
    VllmBackend.__call__(backend, None, [])


def test_warm_load_hashes_the_cold_list(tmp_path, hashed):
    hashed_sets, _ = hashed
    aot_dir = _aot_dir(tmp_path)
    _cold_compile(aot_dir)
    model_path = os.path.join(aot_dir, "rank_3_0", "model")
    assert read_traced_files(model_path) == sorted(COLD)

    warm = _config(aot_dir)
    model = SimpleNamespace(
        vllm_config=warm, compilation_config=warm.compilation_config
    )
    assert decorators._try_load_aot_compiled_fn(model, model_path) == "loaded"
    assert hashed_sets == [COLD, COLD]
    # The warm load does not rewrite the cold list.
    assert read_traced_files(model_path) == sorted(COLD)


def test_failed_load_restores_the_traced_set(tmp_path, hashed):
    hashed_sets, set_source = hashed
    aot_dir = _aot_dir(tmp_path)
    _cold_compile(aot_dir)
    set_source("changed")
    warm = _config(aot_dir)
    warm.compilation_config.traced_files.add("/src/earlier.py")
    model = SimpleNamespace(
        vllm_config=warm, compilation_config=warm.compilation_config
    )
    path = os.path.join(aot_dir, "rank_3_0", "model")
    assert decorators._try_load_aot_compiled_fn(model, path) is None
    assert warm.compilation_config.traced_files == {"/src/earlier.py"}
    assert hashed_sets == [COLD]


@pytest.mark.parametrize("content", [None, "{not json", json.dumps({"a": 1})])
def test_absent_or_unreadable_list_keeps_the_inlined_set(tmp_path, hashed, content):
    hashed_sets, _ = hashed
    aot_dir = _aot_dir(tmp_path)
    path = os.path.join(aot_dir, "rank_3_0", "model")
    if content is not None:
        os.makedirs(os.path.dirname(path))
        with open(traced_files_path(path), "w") as f:
            f.write(content)
    warm = _config(aot_dir)
    model = SimpleNamespace(
        vllm_config=warm, compilation_config=warm.compilation_config
    )
    assert decorators._try_load_aot_compiled_fn(model, path) == "loaded"
    assert hashed_sets == [INLINED]


def test_backend_outside_the_aot_dir_writes_nothing(tmp_path, hashed):
    piecewise = tmp_path / "torch_compile_cache" / "1f8038196d" / "rank_3_0"
    _cold_compile(str(piecewise))
    assert not list(tmp_path.rglob("*.traced_files.json"))


def test_patch_is_idempotent(hashed):
    patched = decorators._try_load_aot_compiled_fn
    patch_vllm_aot_traced_files()
    assert decorators._try_load_aot_compiled_fn is patched
    assert aot_traced_files._LOADING_PATH.get() is None
