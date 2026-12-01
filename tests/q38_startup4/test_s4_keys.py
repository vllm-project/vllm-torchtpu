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
"""q38 STARTUP-4: the two switches of Silky Arora's revised #3425 / #3207
(additional_config `helper_compile_cache` / `tpu_artifact_store`, env aliases
TPU_HELPER_COMPILE_CACHE / TPU_ARTIFACT_STORE, default off) never reach a
compile key: on or off, via env or via additional_config.

The config route is held out of VllmConfig.compute_hash (the AOT key and vLLM's
piecewise cache dir) by HASH_IGNORED_ADDITIONAL_CONFIG_KEYS; the env route by
_TPU_COMPILE_ENV_IGNORED; neither reaches compute_tpu_compilation_hash. The
premise tests show the carve-out is what does it (the unpatched hash moves).
Adapted from tests/compilation/test_additional_config_hash_patch.py (the stub).
Run under Q38_FORM=<living form>; skipped on a form without the delta port."""

import importlib.util
from types import SimpleNamespace

import pytest

_spec = importlib.util.find_spec("vllm_torchtpu.compilation.tpu_compiler")
if _spec is None or "def compile_keyed(" not in open(_spec.origin).read():
    pytest.skip("q38 STARTUP-4 delta port absent from this form", allow_module_level=True)

from vllm.config import VllmConfig

from vllm_torchtpu import _patch_vllm_config_hash_ignore_diagnostics
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.runner.utils import (
    HASH_IGNORED_ADDITIONAL_CONFIG_KEYS,
    HELPER_COMPILE_CACHE_KEY,
    TPU_ARTIFACT_STORE_KEY,
)

ENV_KEYS = ("TPU_HELPER_COMPILE_CACHE", "TPU_ARTIFACT_STORE")
CONFIGS = (
    None,
    {},
    {HELPER_COMPILE_CACHE_KEY: True},
    {HELPER_COMPILE_CACHE_KEY: False},
    {TPU_ARTIFACT_STORE_KEY: True},
    {TPU_ARTIFACT_STORE_KEY: False},
    {HELPER_COMPILE_CACHE_KEY: True, TPU_ARTIFACT_STORE_KEY: True},
)
_PATCH_STAMPS = ("_tpu_additional_config_hash_patch", "_tpu_upstream_compute_hash")


def _upstream_compute_hash():
    return (
        getattr(VllmConfig, "_tpu_upstream_compute_hash", None)
        or VllmConfig.__dict__["compute_hash"]
    )


class _StubVllmConfig:
    """What compute_hash() reads off a VllmConfig (see
    tests/compilation/test_additional_config_hash_patch.py)."""

    def __init__(self, additional_config=None):
        self.additional_config = additional_config
        self.observability_config = SimpleNamespace(compute_hash=lambda: "observability")
        self.aux_output_config = SimpleNamespace(compute_hash=lambda: "aux_output")

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return None


@pytest.fixture
def patched_compute_hash(monkeypatch):
    monkeypatch.setattr(VllmConfig, "compute_hash", _upstream_compute_hash())
    for stamp in _PATCH_STAMPS:
        monkeypatch.delattr(VllmConfig, stamp, raising=False)
    _patch_vllm_config_hash_ignore_diagnostics()
    yield VllmConfig.compute_hash
    for stamp in _PATCH_STAMPS:
        if stamp in VllmConfig.__dict__:
            delattr(VllmConfig, stamp)


@pytest.fixture(autouse=True)
def _versions(monkeypatch):
    """As the DEV-0 probe: a package the image lacks reads 'absent' (same on
    both sides of every comparison here)."""
    import importlib.metadata as md

    real = md.version

    def version(name):
        try:
            return real(name)
        except md.PackageNotFoundError:
            return "absent"

    monkeypatch.setattr(
        tpu_compiler,
        "importlib_metadata",
        SimpleNamespace(version=version, PackageNotFoundError=md.PackageNotFoundError),
    )


def _tpu_config(additional_config=None):
    """The probe config of the DEV-0 kits (head tests' _config defaults)."""
    return SimpleNamespace(
        additional_config=additional_config,
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.9,
            num_gpu_blocks=1024,
            num_gpu_blocks_override=None,
            enable_prefix_caching=False,
            mamba_cache_mode="none",
        ),
        model_config=SimpleNamespace(max_model_len=4096),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=16),
        parallel_config=SimpleNamespace(data_parallel_size=1),
        speculative_config=None,
    )


def test_both_switches_are_hash_ignored():
    assert HELPER_COMPILE_CACHE_KEY == "helper_compile_cache"
    assert TPU_ARTIFACT_STORE_KEY == "tpu_artifact_store"
    assert HELPER_COMPILE_CACHE_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert TPU_ARTIFACT_STORE_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


@pytest.mark.parametrize("key", [HELPER_COMPILE_CACHE_KEY, TPU_ARTIFACT_STORE_KEY])
def test_premise_the_unpatched_hash_moves_with_each_switch(key):
    """Without the carve-out, setting either switch would move every key."""
    upstream = _upstream_compute_hash()
    assert upstream(_StubVllmConfig({key: True})) != upstream(_StubVllmConfig())


@pytest.mark.parametrize("env_on", [False, True], ids=["env-off", "env-on"])
def test_config_hash_is_the_same_for_every_switch_setting(
    patched_compute_hash, monkeypatch, env_on
):
    for key in ENV_KEYS:
        if env_on:
            monkeypatch.setenv(key, "1")
        else:
            monkeypatch.delenv(key, raising=False)
    hashes = {patched_compute_hash(_StubVllmConfig(c)) for c in CONFIGS}
    assert len(hashes) == 1


def test_other_keys_still_move_the_config_hash(patched_compute_hash):
    assert patched_compute_hash(
        _StubVllmConfig({HELPER_COMPILE_CACHE_KEY: True, "some_plugin_knob": 1})
    ) != patched_compute_hash(
        _StubVllmConfig({HELPER_COMPILE_CACHE_KEY: True, "some_plugin_knob": 2})
    )


def test_env_aliases_stay_out_of_the_env_factors(monkeypatch):
    for key in ENV_KEYS:
        assert key in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        monkeypatch.delenv(key, raising=False)
    off = tpu_compiler._tpu_compile_env_factors()
    for key in ENV_KEYS:
        monkeypatch.setenv(key, "1")
    assert tpu_compiler._tpu_compile_env_factors() == off


def test_the_tpu_hash_ignores_both_switches_and_both_aliases(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    base = tpu_compiler.compute_tpu_compilation_hash(_tpu_config())
    seen = {base}
    for env_on in (False, True):
        for key in ENV_KEYS:
            if env_on:
                monkeypatch.setenv(key, "1")
        for config in CONFIGS:
            seen.add(tpu_compiler.compute_tpu_compilation_hash(_tpu_config(config)))
    assert seen == {base}


def test_include_kv_default_is_the_old_hash_and_false_drops_only_kv_size():
    cfg = _tpu_config()
    assert tpu_compiler.compute_tpu_compilation_hash(
        cfg
    ) == tpu_compiler.compute_tpu_compilation_hash(cfg, include_kv=True)
    other_kv = _tpu_config()
    other_kv.cache_config.num_gpu_blocks = 2048
    other_kv.cache_config.gpu_memory_utilization = 0.95
    assert tpu_compiler.compute_tpu_compilation_hash(
        cfg
    ) != tpu_compiler.compute_tpu_compilation_hash(other_kv)
    assert tpu_compiler.compute_tpu_compilation_hash(
        cfg, include_kv=False
    ) == tpu_compiler.compute_tpu_compilation_hash(other_kv, include_kv=False)
    other_mode = _tpu_config()
    other_mode.cache_config.mamba_cache_mode = "all"
    assert tpu_compiler.compute_tpu_compilation_hash(
        cfg, include_kv=False
    ) != tpu_compiler.compute_tpu_compilation_hash(other_mode, include_kv=False)


def test_the_adaptor_hash_ignores_both_switches(monkeypatch):
    """TpuCompilerAdaptor.compute_hash (vLLM's compiler hash): the same value
    for the store off, on via env and on via additional_config."""
    monkeypatch.setattr(tpu_compiler, "_ARTIFACT_STORE_ON", False)
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    calls = []

    def config(extra):
        cfg = _tpu_config(extra)
        cfg.compute_hash = lambda: calls.append(1) or "cfg"
        return cfg

    off = tpu_compiler.TpuCompilerAdaptor()
    assert off.compute_hash(config(None)) == off._tpu_hash
    assert off._store_enabled is False and off._config_hash is None and calls == []
    on_cfg = tpu_compiler.TpuCompilerAdaptor()
    assert on_cfg.compute_hash(config({TPU_ARTIFACT_STORE_KEY: True})) == off._tpu_hash
    assert on_cfg._store_enabled is True and on_cfg._config_hash == "cfg"
    monkeypatch.setenv("TPU_ARTIFACT_STORE", "1")
    on_env = tpu_compiler.TpuCompilerAdaptor()
    assert on_env.compute_hash(config(None)) == off._tpu_hash
    assert on_env._store_enabled is True
