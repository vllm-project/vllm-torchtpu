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
"""q38 STARTUP-1: #3371 (run a fresh bucket from its saved artifact) behind
VLLM_TPU_Q38_STARTUP_RELOAD_SAVED and the content-addressed artifact store
behind TPU_ARTIFACT_STORE, both default off. Adapted from Silky Arora's tests in
tests/compilation/test_tpu_compiler.py (3eb4fb554c, ce07c15852); each
behaviour test sets its key, and the key-off tests pin the parent form's
behaviour (no reload, no config hash, the pid-named temp file).

q38 STARTUP-4 (delta port of #3207 cc5b7d1563): the adaptor decides the store in
compute_hash (additional_config tpu_artifact_store, env alias TPU_ARTIFACT_STORE)
and keeps it under <VLLM_CACHE_ROOT>/torch_compile_cache only, so
TestArtifactStore sets VLLM_CACHE_ROOT and the adaptor's switch from the alias;
every test starts with the process-wide store flag off."""

import importlib.util
import os
import weakref
from types import SimpleNamespace

import pytest

if importlib.util.find_spec("vllm_torchtpu.executors.worker_spawn") is None:
    pytest.skip("q38 STARTUP-1 port absent from this form", allow_module_level=True)

RELOAD = "VLLM_TPU_Q38_STARTUP_RELOAD_SAVED"


@pytest.fixture(autouse=True)
def _store_flag_off(monkeypatch):
    """q38 STARTUP-4: compute_hash with the store on sets a process-wide flag
    (read by the static _link_artifact); reset it around every test."""
    from vllm_torchtpu.compilation import tpu_compiler

    if hasattr(tpu_compiler, "_ARTIFACT_STORE_ON"):
        monkeypatch.setattr(tpu_compiler, "_ARTIFACT_STORE_ON", False)


def _peer_compilers(tmp_path, monkeypatch, n=2, peer_replay="1", reload="1"):
    """Compilers for local ranks 0..n-1 of one host, with a fake backend that
    records which ranks really compiled (copied from the head's
    TestTpuCompilerCache._peer_compilers) plus the reload key."""
    import torch
    from vllm.config.utils import Range

    from vllm_torchtpu.compilation import tpu_compiler
    from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", peer_replay)
    monkeypatch.delenv("TPU_ARTIFACT_STORE", raising=False)
    if reload is None:
        monkeypatch.delenv(RELOAD, raising=False)
    else:
        monkeypatch.setenv(RELOAD, reload)
    compiled, replayed = [], []

    class Compiled:
        def __init__(self, rank):
            self.rank = rank

        def __call__(self, *args):
            return (self.rank,)

        def serialize(self):
            return f"entry-from-rank-{self.rank}"

    def compilers():
        for rank in range(n):
            compiler = TpuCompilerAdaptor()
            compiler.initialize_cache(
                cache_dir=str(tmp_path / "hash" / f"rank_{rank}_0" / "backbone")
            )
            compiler.rank = rank
            yield compiler

    current = {}

    def fake_backend(graph, example_inputs):
        compiled.append(current["rank"])
        return Compiled(current["rank"])

    def fake_deserialize(entry):
        replayed.append(entry)
        return lambda *args: (entry,)

    monkeypatch.setattr(tpu_compiler, "_tpu_backend", fake_backend)
    monkeypatch.setattr(tpu_compiler, "_deserialize_entry", fake_deserialize)
    monkeypatch.setattr(tpu_compiler, "_PEER_POLL_S", 0.01)

    def compile(compiler, graph=None):
        current["rank"] = compiler.rank
        if graph is None:
            graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
        return compiler.compile(
            graph, [], {}, Range(start=1, end=4096), key="artifact_bucket"
        )

    return list(compilers()), compile, compiled, replayed


@pytest.mark.parametrize("reload", [None, "0"], ids=["unset", "zero"])
def test_key_off_replays_a_peer_artifact_like_the_parent(
    tmp_path, monkeypatch, reload
):
    """The head's test_a_peer_artifact_is_replayed_instead_of_compiled: off,
    the compiling rank does not reload what it saved."""
    (a, b), compile, compiled, replayed = _peer_compilers(
        tmp_path, monkeypatch, reload=reload
    )
    compile(a)
    fn, handle = compile(b)

    assert compiled == [0]
    assert replayed == ["entry-from-rank-0"]
    assert fn() == "entry-from-rank-0"


def test_key_off_runs_the_in_process_result(tmp_path, monkeypatch):
    (a,), compile, compiled, replayed = _peer_compilers(
        tmp_path, monkeypatch, n=1, peer_replay="0", reload=None
    )
    fn, handle = compile(a)

    assert compiled == [0]
    assert replayed == []
    assert fn() == 0
    assert handle is not None


def test_key_on_each_compiling_rank_reloads_its_artifact(tmp_path, monkeypatch):
    (a, b), compile, compiled, replayed = _peer_compilers(tmp_path, monkeypatch)
    compile(a)
    fn, handle = compile(b)

    assert compiled == [0]
    assert replayed == ["entry-from-rank-0", "entry-from-rank-0"]
    assert fn() == "entry-from-rank-0"


def test_a_compiled_bucket_runs_from_its_saved_artifact(tmp_path, monkeypatch):
    from vllm_torchtpu.compilation import tpu_compiler

    (a,), compile, compiled, replayed = _peer_compilers(
        tmp_path, monkeypatch, n=1, peer_replay="0"
    )
    built = []
    real_backend = tpu_compiler._tpu_backend

    def backend(graph, example_inputs):
        result = real_backend(graph, example_inputs)
        built.append(weakref.ref(result))
        return result

    monkeypatch.setattr(tpu_compiler, "_tpu_backend", backend)
    fn, handle = compile(a)

    assert compiled == [0]
    assert replayed == ["entry-from-rank-0"]
    assert fn() == "entry-from-rank-0"
    assert handle is not None
    assert built[0]() is None


def test_a_stale_artifact_recompiled_in_load_runs_from_the_new_one(
    tmp_path, monkeypatch
):
    import torch
    from vllm.config.utils import Range

    from vllm_torchtpu.compilation import tpu_compiler

    (a,), compile, compiled, replayed = _peer_compilers(
        tmp_path, monkeypatch, n=1, peer_replay="0"
    )
    _, handle = compile(a)
    with open(handle[1], "wb") as f:
        f.write(b"stale")

    built = []
    real_backend = tpu_compiler._tpu_backend

    def backend(graph, example_inputs):
        result = real_backend(graph, example_inputs)
        built.append(weakref.ref(result))
        return result

    monkeypatch.setattr(tpu_compiler, "_tpu_backend", backend)
    fn = a.load(
        handle,
        torch.fx.symbolic_trace(lambda x: x * 2 + 1),
        [],
        0,
        Range(start=1, end=4096),
    )

    assert compiled == [0, 0]
    assert fn() == "entry-from-rank-0"
    assert replayed[-1] == "entry-from-rank-0"
    assert built[0]() is None


def test_key_off_load_self_heal_keeps_the_in_process_result(tmp_path, monkeypatch):
    """Off: `load`'s self-heal recompiles and re-saves a stale artifact, then
    runs the in-process result (the parent's code): nothing is reloaded."""
    import torch
    from vllm.config.utils import Range

    (a,), compile, compiled, replayed = _peer_compilers(
        tmp_path, monkeypatch, n=1, peer_replay="0", reload=None
    )
    _, handle = compile(a)
    with open(handle[1], "wb") as f:
        f.write(b"stale")
    fn = a.load(
        handle,
        torch.fx.symbolic_trace(lambda x: x * 2 + 1),
        [],
        0,
        Range(start=1, end=4096),
    )

    assert compiled == [0, 0]
    assert replayed == []
    assert fn() == 0
    with open(handle[1], "rb") as f:
        assert f.read() != b"stale"


def test_the_in_process_result_is_kept_when_the_reload_fails(tmp_path, monkeypatch):
    from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

    (a,), compile, compiled, replayed = _peer_compilers(
        tmp_path, monkeypatch, n=1, peer_replay="0"
    )
    monkeypatch.setattr(TpuCompilerAdaptor, "_replay", lambda *args, **kw: None)
    fn, handle = compile(a)

    assert compiled == [0]
    assert fn() == 0
    assert handle is not None


def test_nothing_is_reloaded_without_a_saved_artifact(tmp_path, monkeypatch):
    from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

    (a,), compile, compiled, replayed = _peer_compilers(
        tmp_path, monkeypatch, n=1, peer_replay="0"
    )
    monkeypatch.setattr(TpuCompilerAdaptor, "_save_handle", lambda *a, **k: False)
    fn, handle = compile(a)

    assert compiled == [0]
    assert replayed == []
    assert fn() == 0
    assert handle is None


def test_a_helper_adaptor_never_reloads(tmp_path, monkeypatch):
    """reload_saved = False (the helper cache's adaptors) wins over the key."""
    (a,), compile, compiled, replayed = _peer_compilers(
        tmp_path, monkeypatch, n=1, peer_replay="0"
    )
    a.reload_saved = False
    fn, handle = compile(a)

    assert replayed == []
    assert fn() == 0


class TestArtifactStore:
    """Silky's TestTpuArtifactStore, run with the reload key on as on her
    branch (a fresh bucket's reload is not a store replay)."""

    @staticmethod
    def _setup(tmp_path, monkeypatch, store="1"):
        import torch

        from vllm_torchtpu.compilation import tpu_compiler

        monkeypatch.setenv("TPU_ARTIFACT_STORE", store)
        monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
        monkeypatch.setenv(RELOAD, "1")
        compiled, replayed = [], []
        reload_pending = []

        class Compiled:
            def __call__(self, *args):
                return ("compiled",)

            def serialize(self):
                return f"entry-{len(compiled)}"

        def fake_backend(graph, example_inputs):
            compiled.append(graph)
            reload_pending.append(True)
            return Compiled()

        def fake_deserialize(entry):
            if reload_pending:
                reload_pending.pop()
            else:
                replayed.append(entry)
            return lambda *args: (entry,)

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", fake_backend)
        monkeypatch.setattr(tpu_compiler, "_deserialize_entry", fake_deserialize)
        root = tmp_path / "vllm"
        monkeypatch.setenv("VLLM_CACHE_ROOT", str(root))

        def compile(
            vllm_hash="hashA",
            tpu_hash="tpu1",
            graph=None,
            inputs=None,
            key="artifact_compile_range_8_8_subgraph_0",
            config_hash="cfg1",
            rank="rank_0_0",
        ):
            from vllm.config.utils import Range

            from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

            compiler = TpuCompilerAdaptor()
            compiler.initialize_cache(
                cache_dir=str(
                    root / "torch_compile_cache" / vllm_hash / rank / "backbone"
                )
            )
            compiler._tpu_hash = tpu_hash
            compiler._config_hash = config_hash
            # q38 STARTUP-4: the switch compute_hash would set, from the env
            # alias as it is now (a test may flip it between compiles).
            compiler._store_enabled = tpu_compiler.artifact_store_enabled(
                SimpleNamespace(additional_config=None)
            )
            if graph is None:
                graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
            if inputs is None:
                inputs = [torch.zeros(8, 4)]
            fn, handle = compiler.compile(
                graph, inputs, {}, Range(start=8, end=8), key=key
            )
            return compiler, fn, handle

        return compile, compiled, replayed, root / "tpu_artifact_store"

    def test_a_new_vllm_cache_dir_replays_from_the_store(self, tmp_path, monkeypatch):
        compile, compiled, replayed, store = self._setup(tmp_path, monkeypatch)
        _, _, first = compile(vllm_hash="hashA")
        compiler, fn, handle = compile(vllm_hash="hashB")

        assert len(compiled) == 1
        assert replayed == ["entry-1"]
        assert fn() == "entry-1"
        assert os.path.samefile(handle[1], first[1])
        assert len(os.listdir(store)) == 1
        assert os.path.samefile(os.path.join(store, os.listdir(store)[0]), first[1])

    @pytest.mark.parametrize(
        "change", ["tpu_hash", "config_hash", "graph", "inputs", "key"]
    )
    def test_anything_that_decides_the_program_misses_the_store(
        self, tmp_path, monkeypatch, change
    ):
        import torch

        compile, compiled, replayed, _ = self._setup(tmp_path, monkeypatch)
        compile(vllm_hash="hashA")
        changed = {
            "tpu_hash": {"tpu_hash": "tpu2"},
            "graph": {"graph": torch.fx.symbolic_trace(lambda x: x * 3 + 1)},
            "inputs": {"inputs": [torch.zeros(16, 4)]},
            "key": {"key": "artifact_compile_range_16_16_subgraph_0"},
            "config_hash": {"config_hash": "cfg2"},
        }[change]
        compile(vllm_hash="hashB", **changed)

        assert len(compiled) == 2
        assert replayed == []

    def test_store_off_compiles_under_a_new_vllm_cache_dir(self, tmp_path, monkeypatch):
        compile, compiled, replayed, store = self._setup(
            tmp_path, monkeypatch, store="0"
        )
        compile(vllm_hash="hashA")
        compile(vllm_hash="hashB")

        assert len(compiled) == 2
        assert replayed == []
        assert not store.exists()

    def test_no_store_without_the_tpu_hash(self, tmp_path, monkeypatch):
        compile, compiled, _, store = self._setup(tmp_path, monkeypatch)
        compile(vllm_hash="hashA", tpu_hash=None)
        compile(vllm_hash="hashB", tpu_hash=None)

        assert len(compiled) == 2
        assert not store.exists()

    def test_no_store_without_the_config_hash(self, tmp_path, monkeypatch):
        compile, compiled, _, store = self._setup(tmp_path, monkeypatch)
        compile(vllm_hash="hashA", config_hash=None)
        compile(vllm_hash="hashB", config_hash=None)

        assert len(compiled) == 2
        assert not store.exists()

    def test_a_peer_replayed_bucket_is_linked_into_the_store(
        self, tmp_path, monkeypatch
    ):
        compile, compiled, replayed, store = self._setup(
            tmp_path, monkeypatch, store="0"
        )
        monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "1")
        _, _, peer = compile(vllm_hash="hashA", rank="rank_1_0")
        assert not store.exists()

        monkeypatch.setenv("TPU_ARTIFACT_STORE", "1")
        compile(vllm_hash="hashA", rank="rank_0_0")
        assert len(compiled) == 1
        assert replayed == ["entry-1"]
        (entry,) = os.listdir(store)
        assert os.path.samefile(os.path.join(store, entry), peer[1])

        compile(vllm_hash="hashB", rank="rank_0_0")
        assert len(compiled) == 1
        assert replayed == ["entry-1", "entry-1"]


@pytest.mark.parametrize("store", ["1", None], ids=["store-on", "store-off"])
def test_compute_hash_records_the_config_hash_only_with_the_store(
    monkeypatch, store
):
    from types import SimpleNamespace

    from vllm_torchtpu.compilation import tpu_compiler

    if store is None:
        monkeypatch.delenv("TPU_ARTIFACT_STORE", raising=False)
    else:
        monkeypatch.setenv("TPU_ARTIFACT_STORE", store)
    monkeypatch.setattr(
        tpu_compiler, "compute_tpu_compilation_hash", lambda config: "tpu1"
    )
    calls = []
    config = SimpleNamespace(compute_hash=lambda: calls.append(1) or "cfg1")
    compiler = tpu_compiler.TpuCompilerAdaptor()

    assert compiler.compute_hash(config) == "tpu1"
    assert compiler._tpu_hash == "tpu1"
    if store:
        assert compiler._config_hash == "cfg1" and calls == [1]
    else:
        assert compiler._config_hash is None and calls == []


def test_link_artifact_uses_a_unique_temp_name_with_the_store(tmp_path, monkeypatch):
    from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

    monkeypatch.setenv("TPU_ARTIFACT_STORE", "1")
    src = tmp_path / "src"
    src.write_bytes(b"artifact")
    temps = []
    real_link = os.link

    def link(a, b):
        temps.append(b)
        real_link(a, b)

    monkeypatch.setattr(os, "link", link)
    dst = tmp_path / "store" / "entry"
    assert TpuCompilerAdaptor._link_artifact(str(src), str(dst))
    dst.unlink()
    assert TpuCompilerAdaptor._link_artifact(str(src), str(dst))

    assert len(set(temps)) == 2
    assert dst.read_bytes() == b"artifact"
    assert os.listdir(dst.parent) == ["entry"]


def test_relinking_the_same_file_leaves_no_temp_file_with_the_store(
    tmp_path, monkeypatch
):
    from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

    monkeypatch.setenv("TPU_ARTIFACT_STORE", "1")
    src = tmp_path / "src"
    src.write_bytes(b"artifact")
    dst = tmp_path / "store" / "entry"
    for _ in range(3):
        assert TpuCompilerAdaptor._link_artifact(str(src), str(dst))

    assert os.path.samefile(src, dst)
    assert os.listdir(dst.parent) == ["entry"]


def test_link_artifact_store_off_is_the_parents_code(tmp_path, monkeypatch):
    """Off: the pid-named temp file, and relinking one file keeps that temp
    name next to it (rename(2) onto the same inode), exactly as the parent."""
    from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

    monkeypatch.delenv("TPU_ARTIFACT_STORE", raising=False)
    src = tmp_path / "src"
    src.write_bytes(b"artifact")
    temps = []
    real_link = os.link

    def link(a, b):
        temps.append(b)
        real_link(a, b)

    monkeypatch.setattr(os, "link", link)
    dst = tmp_path / "store" / "entry"
    for _ in range(2):
        assert TpuCompilerAdaptor._link_artifact(str(src), str(dst))

    pid_tmp = f"{dst}.{os.getpid()}.tmp"
    assert temps == [pid_tmp, pid_tmp]
    assert sorted(os.listdir(dst.parent)) == sorted(["entry", os.path.basename(pid_tmp)])
