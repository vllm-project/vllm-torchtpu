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
"""q38 STARTUP-4: the TPU artifact store at Silky Arora's #3207 revision
cc5b7d1563 in this form: the additional_config `tpu_artifact_store` switch (env
alias TPU_ARTIFACT_STORE) read in compute_hash, the store root from
VLLM_CACHE_ROOT and only under <VLLM_CACHE_ROOT>/torch_compile_cache
(f16e01a75b), no store for symbolic inputs (6dbc633fef), the stale-artifact
relink in load, the per-attempt temp name with the store on. Adapted from her
TestTpuArtifactStore cases; the key-off cases pin the parent form's code.
Run under Q38_FORM=<living form>; skipped on a form without the delta port."""

import importlib.util
import os
from types import SimpleNamespace

import pytest

_spec = importlib.util.find_spec("vllm_torchtpu.compilation.tpu_compiler")
if _spec is None or "def compile_keyed(" not in open(_spec.origin).read():
    pytest.skip("q38 STARTUP-4 delta port absent from this form", allow_module_level=True)

import torch
from vllm.config.utils import Range

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(tpu_compiler, "_ARTIFACT_STORE_ON", False)
    monkeypatch.delenv("TPU_ARTIFACT_STORE", raising=False)
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    monkeypatch.delenv("VLLM_TPU_Q38_STARTUP_RELOAD_SAVED", raising=False)


def _vcfg(extra=None, tpu_hash="tpu1", config_hash="cfg1"):
    return SimpleNamespace(
        additional_config=extra, tpu_hash=tpu_hash, compute_hash=lambda: config_hash
    )


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "vllm"
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(root))
    monkeypatch.setattr(
        tpu_compiler, "compute_tpu_compilation_hash", lambda cfg: cfg.tpu_hash
    )
    compiled, replayed = [], []

    class Compiled:
        def __call__(self, *args):
            return ("compiled",)

        def serialize(self):
            return f"entry-{len(compiled)}"

    monkeypatch.setattr(
        tpu_compiler, "_tpu_backend", lambda g, i: compiled.append(g) or Compiled()
    )
    monkeypatch.setattr(
        tpu_compiler,
        "_deserialize_entry",
        lambda e: replayed.append(e) or (lambda *a: (e,)),
    )

    def compile(
        extra=None,
        vllm_hash="hashA",
        tier="torch_compile_cache",
        inputs=None,
        tpu_hash="tpu1",
        rank="rank_0_0",
    ):
        compiler = TpuCompilerAdaptor()
        compiler.compute_hash(_vcfg(extra, tpu_hash=tpu_hash))
        compiler.initialize_cache(cache_dir=str(root / tier / vllm_hash / rank / "backbone"))
        graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
        fn, handle = compiler.compile(
            graph,
            [torch.zeros(8, 4)] if inputs is None else inputs,
            {},
            Range(start=8, end=8),
            key="artifact_compile_range_8_8_subgraph_0",
        )
        return compiler, fn, handle

    return SimpleNamespace(
        compile=compile, compiled=compiled, replayed=replayed, root=root,
        store=root / "tpu_artifact_store",
    )


@pytest.mark.parametrize(
    "extra, env, want",
    [
        (None, None, False),
        ({}, "1", True),
        ({"tpu_artifact_store": True}, None, True),
        ({"tpu_artifact_store": False}, "1", False),
        ({"tpu_artifact_store": True}, "0", True),
    ],
)
def test_switch_and_env_alias(monkeypatch, extra, env, want):
    if env is not None:
        monkeypatch.setenv("TPU_ARTIFACT_STORE", env)
    assert tpu_compiler.artifact_store_enabled(_vcfg(extra)) is want


@pytest.mark.parametrize("bad", ["true", 1, None])
def test_a_non_bool_switch_is_refused(bad):
    with pytest.raises(ValueError, match="tpu_artifact_store"):
        tpu_compiler.artifact_store_enabled(_vcfg({"tpu_artifact_store": bad}))


def test_disable_compile_cache_keeps_the_store_off(monkeypatch):
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    monkeypatch.setattr(tpu_compiler, "compute_tpu_compilation_hash", lambda cfg: "t")
    compiler = TpuCompilerAdaptor()
    compiler.compute_hash(_vcfg({"tpu_artifact_store": True}))
    assert compiler._store_enabled is False and compiler._config_hash is None
    assert tpu_compiler._ARTIFACT_STORE_ON is False


@pytest.mark.parametrize("route", ["config", "env"])
def test_a_new_vllm_cache_dir_replays_from_the_store(store, monkeypatch, route):
    extra = {"tpu_artifact_store": True} if route == "config" else None
    if route == "env":
        monkeypatch.setenv("TPU_ARTIFACT_STORE", "1")
    _, _, first = store.compile(extra, vllm_hash="hashA")
    _, fn, handle = store.compile(extra, vllm_hash="hashB")

    assert len(store.compiled) == 1
    assert store.replayed == ["entry-1"]
    assert fn() == "entry-1"
    assert os.path.samefile(handle[1], first[1])
    (entry,) = os.listdir(store.store)
    assert os.path.samefile(store.store / entry, first[1])


def test_store_off_compiles_under_a_new_vllm_cache_dir(store):
    store.compile(None, vllm_hash="hashA")
    store.compile({"tpu_artifact_store": False}, vllm_hash="hashB")

    assert len(store.compiled) == 2
    assert store.replayed == []
    assert not store.store.exists()


def test_the_profile_cache_does_not_use_the_store(store):
    on = {"tpu_artifact_store": True}
    store.compile(on, tier="profile_cache", vllm_hash="p1")
    store.compile(on, tier="profile_cache", vllm_hash="p2")

    assert len(store.compiled) == 2
    assert not store.store.exists()


def test_a_cache_dir_outside_vllm_cache_root_does_not_use_the_store(store):
    on = {"tpu_artifact_store": True}
    store.compile(on, tier="elsewhere", vllm_hash="e1")
    store.compile(on, tier="elsewhere", vllm_hash="e2")

    assert len(store.compiled) == 2
    assert not store.store.exists()


def test_symbolic_inputs_do_not_use_the_store(store, monkeypatch):
    compiler = TpuCompilerAdaptor()
    compiler.compute_hash(_vcfg({"tpu_artifact_store": True}))
    compiler.initialize_cache(
        cache_dir=str(store.root / "torch_compile_cache" / "h" / "rank_0_0" / "backbone")
    )
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    sym = ShapeEnv().create_unbacked_symint()
    graph = torch.fx.symbolic_trace(lambda x: x + 1)
    assert compiler._store_path("k", graph, [sym], False, "fp") is None
    assert compiler._store_path("k", graph, [torch.zeros(2)], False, "fp") is not None


def test_a_stale_artifact_recompiled_in_load_is_relinked_into_the_store(store):
    on = {"tpu_artifact_store": True}
    compiler, _, handle = store.compile(on, vllm_hash="hashA")
    (entry,) = os.listdir(store.store)
    with open(handle[1], "wb") as f:
        f.write(b"stale")
    os.unlink(store.store / entry)
    os.link(handle[1], store.store / entry)

    compiler.load(
        handle,
        torch.fx.symbolic_trace(lambda x: x * 2 + 1),
        [torch.zeros(8, 4)],
        0,
        Range(start=8, end=8),
    )
    assert len(store.compiled) == 2
    assert os.path.samefile(store.store / entry, handle[1])
    with open(store.store / entry, "rb") as f:
        assert f.read() != b"stale"


def test_store_off_load_does_not_touch_a_store(store):
    compiler, _, handle = store.compile(None, vllm_hash="hashA")
    with open(handle[1], "wb") as f:
        f.write(b"stale")
    compiler.load(
        handle,
        torch.fx.symbolic_trace(lambda x: x * 2 + 1),
        [torch.zeros(8, 4)],
        0,
        Range(start=8, end=8),
    )
    assert len(store.compiled) == 2
    assert not store.store.exists()


@pytest.mark.parametrize("on", [False, True], ids=["store-off", "store-on"])
def test_save_handle_temp_name(tmp_path, monkeypatch, on):
    """Off: the parent's `<path>.tmp`; on: a per-attempt unique name."""
    names = []
    real_replace = os.replace

    def spy_replace(src, dst):
        names.append(str(src))
        return real_replace(src, dst)

    compiler = TpuCompilerAdaptor()
    compiler._store_enabled = on
    graph = torch.fx.symbolic_trace(lambda x: x + 1)
    path = str(tmp_path / "artifact")
    monkeypatch.setattr(tpu_compiler.os, "replace", spy_replace)
    for _ in range(2):
        assert compiler._save_handle("k", path, "entry", graph, False, None)
    monkeypatch.setattr(tpu_compiler.os, "replace", real_replace)
    if on:
        assert len(set(names)) == 2 and all(n.endswith(".tmp") for n in names)
        assert path + ".tmp" not in names
    else:
        assert names == [path + ".tmp", path + ".tmp"]
    assert os.listdir(tmp_path) == ["artifact"]


def test_link_artifact_takes_the_store_code_once_compute_hash_saw_the_config(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tpu_compiler, "compute_tpu_compilation_hash", lambda cfg: "t")
    src = tmp_path / "src"
    src.write_bytes(b"artifact")
    dst = tmp_path / "store" / "entry"
    for _ in range(2):
        assert TpuCompilerAdaptor._link_artifact(str(src), str(dst))
    pid_tmp = f"{os.path.basename(dst)}.{os.getpid()}.tmp"
    assert sorted(os.listdir(dst.parent)) == sorted(["entry", pid_tmp])

    TpuCompilerAdaptor().compute_hash(_vcfg({"tpu_artifact_store": True}))
    assert tpu_compiler._ARTIFACT_STORE_ON is True
    os.unlink(dst.parent / pid_tmp)
    for _ in range(3):
        assert TpuCompilerAdaptor._link_artifact(str(src), str(dst))
    assert os.listdir(dst.parent) == ["entry"]
