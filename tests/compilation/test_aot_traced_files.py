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
"""A warm AOT load hashes the traced-file list its cold compile hashed, and
only a list that covers every source file of the artifact."""

import json
import os
from pathlib import Path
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


@pytest.fixture
def sources(request, tmp_path):
    """Readable source files: the cold set and the artifact's inlined subset.

    The entries are strings, as vLLM 0.29 records them, unless the test asks
    for ``Path`` (later vLLM versions) through indirect parametrization."""
    kind = getattr(request, "param", str)
    src = tmp_path / "src"
    src.mkdir()
    paths = {}
    for name in ("model", "layers", "attention", "helpers"):
        f = src / f"{name}.py"
        f.write_text(f"# {name}\n")
        paths[name] = kind(str(f))
    cold = set(paths.values())
    inlined = {paths["model"], paths["layers"]}
    return cold, inlined


@pytest.fixture
def run(monkeypatch, tmp_path, sources):
    """Patch over stub originals that follow vLLM's order of calls."""
    cold, inlined = sources
    hashed: list[set[str]] = []
    state = {"source": "unchanged"}

    def backend_call(self, graph, example_inputs):
        hashed.append(set(self.compilation_config.traced_files))
        self.compilation_config.traced_files.clear()

    def verify(source_info, vllm_config):
        # Like vLLM: the files are added before the checksum is compared.
        vllm_config.compilation_config.traced_files.update(inlined)
        if source_info == "changed":
            raise RuntimeError("source changed")
        if source_info == "explode":
            raise ValueError("unexpected failure inside the load")

    def try_load(model, aot_compilation_path):
        if not os.path.exists(aot_compilation_path):
            return None
        try:
            decorators._verify_source_unchanged(state["source"], model.vllm_config)
            VllmBackend.__call__(model, None, [])
        except RuntimeError:
            return None
        return "loaded"

    monkeypatch.setattr(VllmBackend, "__call__", backend_call)
    monkeypatch.setattr(decorators, "_verify_source_unchanged", verify)
    monkeypatch.setattr(decorators, "_try_load_aot_compiled_fn", try_load)
    patch_vllm_aot_traced_files()
    # A missed load from an earlier test in this thread must not carry over.
    aot_traced_files._COLD_PATH.set(None)

    aot_dir = str(tmp_path / "torch_compile_cache" / "torch_aot_compile" / "abc123")
    path = os.path.join(aot_dir, "rank_3_0", "model")

    def model(traced=()):
        compilation_config = SimpleNamespace(
            local_cache_dir=aot_dir, traced_files=set(traced)
        )
        config = SimpleNamespace(compilation_config=compilation_config)
        return SimpleNamespace(
            vllm_config=config, compilation_config=compilation_config
        )

    def cold_compile():
        """vLLM's cold call: the load misses, the backend compiles, the
        artifact is saved."""
        m = model()
        assert decorators._try_load_aot_compiled_fn(m, path) is None
        m.compilation_config.traced_files.update(cold)
        VllmBackend.__call__(m, None, [])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()

    def warm_load(traced=()):
        return decorators._try_load_aot_compiled_fn(model(traced), path)

    yield SimpleNamespace(
        hashed=hashed,
        state=state,
        path=path,
        model=model,
        cold_compile=cold_compile,
        warm_load=warm_load,
        cold=cold,
        inlined=inlined,
    )
    # A test that ends after a missed load must not hand its path to the next.
    aot_traced_files._COLD_PATH.set(None)


def test_warm_load_hashes_the_cold_list(run):
    run.cold_compile()
    assert read_traced_files(run.path) == sorted(run.cold)
    mtime = os.stat(traced_files_path(run.path)).st_mtime_ns
    assert run.warm_load() == "loaded"
    assert run.hashed == [run.cold, run.cold]
    # The load does not rewrite the list.
    assert os.stat(traced_files_path(run.path)).st_mtime_ns == mtime


def test_failed_load_restores_the_traced_set(run):
    run.cold_compile()
    run.state["source"] = "changed"
    m = run.model({"/earlier.py"})
    assert decorators._try_load_aot_compiled_fn(m, run.path) is None
    assert m.compilation_config.traced_files == {"/earlier.py"}
    assert run.hashed == [run.cold]


def _write_list(path, content):
    with open(traced_files_path(path), "w") as f:
        f.write(content)


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        json.dumps({"a": 1}),
        json.dumps([]),
        json.dumps([1, 2]),
        "MISSING_INLINED",
        "UNREADABLE",
    ],
)
def test_unusable_list_hashes_the_artifact_sources(run, content):
    run.cold_compile()
    if content == "MISSING_INLINED":
        content = json.dumps(sorted(run.cold - {next(iter(run.inlined))}))
    elif content == "UNREADABLE":
        content = json.dumps(sorted(run.cold | {"/nonexistent/other.py"}))
    _write_list(run.path, content)
    assert run.warm_load() == "loaded"
    assert run.hashed[-1] == run.inlined


def test_no_list_without_a_missed_load(run):
    # With the compile cache off vLLM never tries a load, so nothing is saved.
    m = run.model(run.cold)
    VllmBackend.__call__(m, None, [])
    assert read_traced_files(run.path) is None


def test_another_models_compile_does_not_take_the_list(run):
    m = run.model()
    assert decorators._try_load_aot_compiled_fn(m, run.path) is None
    other = run.model(run.cold)
    other.compilation_config.local_cache_dir = "/cache/torch_compile_cache/1f80/r0"
    VllmBackend.__call__(other, None, [])
    assert read_traced_files(run.path) is None


def test_patch_is_idempotent(run):
    patched = decorators._try_load_aot_compiled_fn
    patch_vllm_aot_traced_files()
    assert decorators._try_load_aot_compiled_fn is patched
    assert aot_traced_files._LOADING_PATH.get() is None


@pytest.mark.parametrize("sources", [Path], indirect=True)
def test_path_entries_are_saved_as_strings_and_replayed_as_paths(run):
    """Later vLLM versions record ``Path`` objects: the list is saved as
    strings, the coverage check still matches, and the replayed set holds
    ``Path`` objects again."""
    run.cold_compile()
    assert read_traced_files(run.path) == sorted(str(p) for p in run.cold)
    assert run.warm_load() == "loaded"
    assert run.hashed == [run.cold, run.cold]
    assert all(isinstance(p, Path) for p in run.hashed[-1])


def test_a_failed_save_does_not_fail_the_compile(run, monkeypatch):
    """Any error while saving the list (not just OSError) is logged and the
    compile goes on; the next warm load then hashes today's set."""

    def boom(path, files):
        raise TypeError("not serializable")

    monkeypatch.setattr(aot_traced_files, "write_traced_files", boom)
    run.cold_compile()
    assert read_traced_files(run.path) is None
    assert run.hashed == [run.cold]
    assert run.warm_load() == "loaded"
    assert run.hashed[-1] == run.inlined


def test_a_string_entry_does_not_block_the_replay(run):
    """Dynamo records generated code as "<string>"; it has no file to read, so
    it does not make the list unusable."""
    run.cold_compile()
    _write_list(run.path, json.dumps(sorted(run.cold | {"<string>"})))
    assert run.warm_load() == "loaded"
    assert run.hashed[-1] == run.cold | {"<string>"}


def test_a_load_that_raises_restores_the_traced_set(run):
    """An unexpected error inside the load still restores the traced set it
    started with, and the error reaches the caller."""
    run.cold_compile()
    run.state["source"] = "explode"
    m = run.model({"/earlier.py"})
    with pytest.raises(ValueError):
        decorators._try_load_aot_compiled_fn(m, run.path)
    assert m.compilation_config.traced_files == {"/earlier.py"}


@pytest.mark.parametrize("present", [False, True])
def test_a_missing_or_unreadable_list_is_logged(run, monkeypatch, present):
    """When there is no usable list the load hashes the artifact's sources, and
    says so: absent, or present but unreadable."""
    run.cold_compile()
    if present:
        _write_list(run.path, "{not json")
    else:
        os.unlink(traced_files_path(run.path))
    logged = []
    monkeypatch.setattr(
        aot_traced_files.logger, "info", lambda msg, *args: logged.append(msg % args)
    )
    assert run.warm_load() == "loaded"
    assert run.hashed[-1] == run.inlined
    reason = "unreadable or not a list of paths" if present else "absent"
    assert any(m.startswith("Not hashing") and f"({reason})" in m for m in logged), (
        logged
    )
