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
"""q38 STARTUP-4: the helper compile cache switch of Silky Arora's #3425
revision 9ca649bee4 in this form: additional_config `helper_compile_cache`
(bool) with the env alias TPU_HELPER_COMPILE_CACHE, configure in
initialize_from_config, compile_keyed, and the helper cache dir digest
(tpu_compilation_cache_subdir: vLLM's own AOT factors, no KV size, no trace
ordinal). Adapted from her test_helper_cache_switch_and_worker_gate.
Run under Q38_FORM=<living form>; skipped on a form without the delta port."""

import importlib.util
from types import SimpleNamespace

import pytest

_spec = importlib.util.find_spec("vllm_torchtpu.compilation.tpu_compiler")
if _spec is None or "def compile_keyed(" not in open(_spec.origin).read():
    pytest.skip("q38 STARTUP-4 delta port absent from this form", allow_module_level=True)

import torch

from vllm_torchtpu.compilation import helper_cache, tpu_compiler


def _cfg(extra):
    return SimpleNamespace(additional_config=extra)


@pytest.mark.parametrize(
    "extra, env, want",
    [
        ({}, None, False),
        (None, None, False),
        ({}, "0", False),
        ({}, "1", True),
        ({"helper_compile_cache": True}, None, True),
        ({"helper_compile_cache": False}, "1", False),
        ({"helper_compile_cache": True}, "0", True),
    ],
)
def test_switch_and_env_alias(monkeypatch, extra, env, want):
    """The config key decides when present; otherwise the env alias."""
    if env is None:
        monkeypatch.delenv("TPU_HELPER_COMPILE_CACHE", raising=False)
    else:
        monkeypatch.setenv("TPU_HELPER_COMPILE_CACHE", env)
    assert helper_cache.helper_compile_cache_enabled(_cfg(extra)) is want


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_a_non_bool_switch_is_refused(bad):
    with pytest.raises(ValueError, match="helper_compile_cache"):
        helper_cache.helper_compile_cache_enabled(_cfg({"helper_compile_cache": bad}))


def test_configure_if_enabled_honours_disable_compile_cache(monkeypatch):
    configured = []
    monkeypatch.setattr(helper_cache, "configure", lambda cfg: configured.append(cfg))
    monkeypatch.setenv("TPU_HELPER_COMPILE_CACHE", "1")
    for enabled, disable_cache, expected in (
        (False, False, False),
        (False, True, False),
        (True, True, False),
        (True, False, True),
    ):
        configured.clear()
        monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1" if disable_cache else "0")
        cfg = _cfg({"helper_compile_cache": enabled})
        assert helper_cache.configure_if_enabled(cfg) is expected
        assert len(configured) == (1 if expected else 0)
    configured.clear()
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    assert helper_cache.configure_if_enabled(_cfg({})) is True
    assert len(configured) == 1


def test_config_key_without_the_env_key_stays_off(monkeypatch):
    """STARTUP-4 v2: the decorators are STARTUP-1's (routed only by the env key,
    at import), so the config key alone warns and configures nothing."""
    configured, warned = [], []
    monkeypatch.setattr(helper_cache, "configure", lambda cfg: configured.append(cfg))
    monkeypatch.setattr(
        helper_cache.logger, "warning_once", lambda msg, *a, **k: warned.append(msg)
    )
    monkeypatch.delenv("TPU_HELPER_COMPILE_CACHE", raising=False)
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    assert helper_cache.configure_if_enabled(_cfg({"helper_compile_cache": True})) is False
    assert configured == []
    assert len(warned) == 1 and "TPU_HELPER_COMPILE_CACHE is unset" in warned[0]


def test_the_worker_configures_before_the_kv_cache(monkeypatch):
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    events = []
    monkeypatch.setattr(
        helper_cache,
        "configure_if_enabled",
        lambda cfg: events.append(("configure", cfg)) or True,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.ensure_kv_transfer_initialized",
        lambda *args: events.append(("kv_transfer",)),
    )
    cfg = _cfg({"helper_compile_cache": True})
    worker = SimpleNamespace(
        vllm_config=cfg,
        cache_config=SimpleNamespace(num_gpu_blocks=None),
        model_runner=SimpleNamespace(
            initialize_kv_cache=lambda kc: events.append(("init_kv", kc.num_blocks))
        ),
    )
    TPUWorker.initialize_from_config(worker, SimpleNamespace(num_blocks=64))
    assert events == [("configure", cfg), ("kv_transfer",), ("init_kv", 64)]
    assert worker.cache_config.num_gpu_blocks == 64


def test_default_off_the_worker_configures_nothing(monkeypatch):
    """Keys unset: initialize_from_config leaves the helper cache unconfigured."""
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    monkeypatch.delenv("TPU_HELPER_COMPILE_CACHE", raising=False)
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.ensure_kv_transfer_initialized",
        lambda *args: None,
    )
    helper_cache.reset()
    worker = SimpleNamespace(
        vllm_config=_cfg({}),
        cache_config=SimpleNamespace(num_gpu_blocks=None),
        model_runner=SimpleNamespace(initialize_kv_cache=lambda kc: None),
    )
    TPUWorker.initialize_from_config(worker, SimpleNamespace(num_blocks=8))
    assert helper_cache._cache_root is None


def test_upstream_aot_factors_come_from_the_tpu_patch_closure(monkeypatch):
    """The form's __init__ patch is left as is; the helper digest still uses
    vLLM's own factors, not the patch's TPU hash and trace ordinal."""
    from vllm.compilation import caching

    from vllm_torchtpu import _patch_vllm_aot_compile_cache_key

    def upstream_factors(_):
        return ["upstream"]

    monkeypatch.setattr(caching, "aot_compile_hash_factors", upstream_factors)
    _patch_vllm_aot_compile_cache_key()
    assert caching.aot_compile_hash_factors is not upstream_factors
    assert tpu_compiler._upstream_aot_compile_hash_factors() is upstream_factors


def test_a_patch_without_original_is_refused(monkeypatch):
    from vllm.compilation import caching

    def patched(_):
        return []

    patched._tpu_compiler_hash_patch = True
    monkeypatch.setattr(caching, "aot_compile_hash_factors", patched)
    with pytest.raises(RuntimeError, match="original"):
        tpu_compiler._upstream_aot_compile_hash_factors()


def test_helper_digest_ignores_the_trace_ordinal_and_kv_size(tmp_path, monkeypatch):
    from vllm.compilation import caching

    from vllm_torchtpu import _patch_vllm_aot_compile_cache_key
    from vllm_torchtpu.compilation import shape_variants

    monkeypatch.setattr(caching, "aot_compile_hash_factors", lambda cfg: [cfg.vh])
    _patch_vllm_aot_compile_cache_key()
    seen_kv = []
    monkeypatch.setattr(
        tpu_compiler,
        "compute_tpu_compilation_hash",
        lambda cfg, *, include_kv=True: seen_kv.append(include_kv)
        or (f"tpu-{cfg.kv}" if include_kv else "tpu"),
    )

    def cfg(vh="v1", kv=1):
        return SimpleNamespace(
            vh=vh, kv=kv, compilation_config=SimpleNamespace(cache_dir=str(tmp_path))
        )

    tags = iter(["", "trace-1", "trace-7"])
    monkeypatch.setattr(shape_variants, "aot_cache_tag", lambda: next(tags, ""))
    a = tpu_compiler.tpu_compilation_cache_subdir(cfg(), "tpu_helper_cache", include_kv=False)
    b = tpu_compiler.tpu_compilation_cache_subdir(cfg(kv=9), "tpu_helper_cache", include_kv=False)
    c = tpu_compiler.tpu_compilation_cache_subdir(cfg(vh="v2"), "tpu_helper_cache", include_kv=False)
    assert a == b != c
    assert a.startswith(str(tmp_path / "tpu_helper_cache") + "/")
    assert set(seen_kv) == {False}


def test_compile_keyed_memoizes_and_skips_shape_variants(tmp_path, monkeypatch):
    compiled, replayed, remembered = [], [], []

    class Compiled:
        def __call__(self, *args):
            return ("compiled",)

        def serialize(self):
            return "entry"

    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    monkeypatch.setattr(
        tpu_compiler, "_tpu_backend", lambda g, i: compiled.append(g) or Compiled()
    )
    monkeypatch.setattr(
        tpu_compiler,
        "_deserialize_entry",
        lambda e: replayed.append(e) or (lambda *a: (e,)),
    )
    monkeypatch.setattr(
        tpu_compiler.shape_variants, "remember", lambda *a, **k: remembered.append(a)
    )
    helper_cache.reset()
    graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
    adaptor = tpu_compiler.TpuCompilerAdaptor()
    adaptor.initialize_cache(cache_dir=str(tmp_path / "rank_0_0" / "sample"))
    first = adaptor.compile_keyed(graph, [torch.zeros(2)], "helper_k")
    again = tpu_compiler.TpuCompilerAdaptor()
    again.initialize_cache(cache_dir=str(tmp_path / "rank_0_0" / "sample"))
    assert again.compile_keyed(graph, [torch.zeros(2)], "helper_k") is first
    assert len(compiled) == 1 and replayed == [] and remembered == []
    assert (tmp_path / "rank_0_0" / "sample" / "helper_k").exists()
    helper_cache.reset()
    fresh = tpu_compiler.TpuCompilerAdaptor()
    fresh.initialize_cache(cache_dir=str(tmp_path / "rank_0_0" / "sample"))
    assert fresh.compile_keyed(graph, [torch.zeros(2)], "helper_k")() == "entry"
    assert len(compiled) == 1 and replayed == ["entry"]
    assert not (tmp_path / "tpu_artifact_store").exists()
    helper_cache.reset()


def test_compile_keyed_without_a_cache_dir_compiles_and_saves_nothing(monkeypatch):
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    saves = []
    monkeypatch.setattr(tpu_compiler, "_tpu_backend", lambda g, i: (lambda *a: (1,)))
    monkeypatch.setattr(
        tpu_compiler.TpuCompilerAdaptor,
        "_save_handle",
        lambda *a, **k: saves.append(a) or True,
    )
    helper_cache.reset()
    adaptor = tpu_compiler.TpuCompilerAdaptor()
    fn = adaptor.compile_keyed(
        torch.fx.symbolic_trace(lambda x: x + 1), [torch.zeros(2)], "helper_n"
    )
    assert fn() == 1 and saves == []
    helper_cache.reset()
