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
"""CPU unit tests for VLLM_TPU_PLAN_FEATURES_CACHE (experimental/plan.py).

With the switch on, `plan.value` serves the bound plan's features from a cache
keyed on the bound plan and config-override objects and on the raw
REFERENCE_ENV values. These tests require the cached dict to equal a fresh
`features()` rebuild on the real env sets (the R0 / rebased car's, sheet A's
served decode env, and our parity car's), on defaults and on an all-non-default
set, bound and unbound; a re-bind, a config-override change or any
REFERENCE_ENV change must rebuild it; a cache hit must parse nothing; the
switch off must keep the old path.
"""

import os
from types import SimpleNamespace as NS

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.qwen4_exp.experimental import plan

# REFERENCE_ENV values of real car envs (the 18 REFERENCE_ENV names each sets;
# every other REFERENCE_ENV name is unset there):
# R0 = the rebased tree's car env (kit rbmb1d_k2 b_s4.refenv.env),
# SHEET_A = sheet A's served decode env (kit rbmb1d_k2 a_s4.refenv.env),
# PARITY_QM = our parity car's env (kit rbwb2d_v1 armc_s4.refenv.env).
R0_ENV = {
    "QWEN4_EXP_MAX_POOL_BYTES": "49392123904",
    "VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR": "1",
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": "1",
    "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE": "1",
    "VLLM_TPU_QSA_DECODE_FAST_FETCH": "1",
    "VLLM_TPU_QSA_DECODE_LEAN_FETCH": "1",
    "VLLM_TPU_QSA_DECODE_RPA_BKV": "512",
    "VLLM_TPU_QSA_DECODE_RPA_LANES": "4",
    "VLLM_TPU_QSA_DECODE_RPA_MAX_QUERIES": "128",
    "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE": "1",
    "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK": "1024",
    "VLLM_TPU_QSA_DECODE_SLOT_READ": "1",
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": "1",
    "VLLM_TPU_QSA_MAIN_KV_DCP": "4",
    "VLLM_TPU_QSA_MTP_KV_DCP": "1",
    "VLLM_TPU_QSA_RING_DMA_BATCH": "32",
    "VLLM_TPU_QSA_RING_SELECT": "1",
    "VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL": "1",
}
SHEET_A_ENV = {
    "QWEN4_EXP_MAX_POOL_BYTES": "49392123904",
    "VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR": "1",
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": "1",
    "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE": "1",
    "VLLM_TPU_QSA_DECODE_FAST_FETCH": "1",
    "VLLM_TPU_QSA_DECODE_LEAN_FETCH": "1",
    "VLLM_TPU_QSA_DECODE_RPA_BKV": "512",
    "VLLM_TPU_QSA_DECODE_RPA_LANES": "4",
    "VLLM_TPU_QSA_DECODE_RPA_MAX_QUERIES": "128",
    "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE": "1",
    "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK": "1024",
    "VLLM_TPU_QSA_DECODE_SLOT_READ": "1",
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": "1",
    "VLLM_TPU_QSA_MAIN_KV_DCP": "4",
    "VLLM_TPU_QSA_MTP_KV_DCP": "1",
    "VLLM_TPU_QSA_RING_DMA_BATCH": "32",
    "VLLM_TPU_QSA_RING_SELECT": "1",
    "VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL": "1",
}
PARITY_QM_ENV = {
    "QWEN4_EXP_MAX_POOL_BYTES": "49392123904",
    "VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR": "1",
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": "1",
    "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE": "1",
    "VLLM_TPU_QSA_DECODE_FAST_FETCH": "1",
    "VLLM_TPU_QSA_DECODE_LEAN_FETCH": "1",
    "VLLM_TPU_QSA_DECODE_RPA_BKV": "512",
    "VLLM_TPU_QSA_DECODE_RPA_LANES": "4",
    "VLLM_TPU_QSA_DECODE_RPA_MAX_QUERIES": "128",
    "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE": "1",
    "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK": "1024",
    "VLLM_TPU_QSA_DECODE_SLOT_READ": "1",
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": "1",
    "VLLM_TPU_QSA_MAIN_KV_DCP": "4",
    "VLLM_TPU_QSA_MTP_KV_DCP": "1",
    "VLLM_TPU_QSA_RING_DMA_BATCH": "32",
    "VLLM_TPU_QSA_RING_SELECT": "1",
    "VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL": "1",
}


def _all_non_default() -> dict[str, str]:
    out = {}
    for name, (kind, default) in plan.REFERENCE_ENV.items():
        if kind == plan._BOOL:
            out[name] = "0" if default else "1"
        elif kind == plan._OPT_INT:
            out[name] = "3"
        else:
            out[name] = str(int(default) + 7)
    return out


ENV_SETS = {
    "defaults": {},
    "r0": R0_ENV,
    "sheet_a": SHEET_A_ENV,
    "parity_qm": PARITY_QM_ENV,
    "all_non_default": _all_non_default(),
}


def _config(profile=None, *, max_num_seqs=32, gpu_util=0.92):
    additional = {} if profile is None else {"model_plan": {"profile": profile}}
    return NS(
        additional_config=additional,
        scheduler_config=NS(max_num_seqs=max_num_seqs),
        cache_config=NS(gpu_memory_utilization=gpu_util),
    )


@pytest.fixture
def cache_on(monkeypatch):
    monkeypatch.setattr(plan, "_FEATURES_CACHE_ON", [True])
    monkeypatch.setattr(plan, "_features_cache", [None, None, None, None])
    monkeypatch.setattr(plan, "configure_kernels", lambda p=None: None)
    for name in plan.REFERENCE_ENV:
        monkeypatch.delenv(name, raising=False)
    plan.unbind()
    yield
    plan.unbind()


def _count_parses(monkeypatch):
    calls = []
    orig = plan._parse_reference_env

    def counting(name, kind, default):
        calls.append(name)
        return orig(name, kind, default)

    monkeypatch.setattr(plan, "_parse_reference_env", counting)
    return calls


def test_flag_default_off_and_compile_ignored(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_PLAN_FEATURES_CACHE", raising=False)
    assert "VLLM_TPU_PLAN_FEATURES_CACHE" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert envs.VLLM_TPU_PLAN_FEATURES_CACHE is False
    assert plan._FEATURES_CACHE_ON == [False]


@pytest.mark.parametrize("bound", ["unbound", "small", "served"])
@pytest.mark.parametrize("env_set", sorted(ENV_SETS))
def test_cache_equals_fresh_rebuild_on_real_env_sets(monkeypatch, cache_on, env_set, bound):
    for name, raw in ENV_SETS[env_set].items():
        monkeypatch.setenv(name, raw)
    if bound == "small":
        plan.bind(_config(max_num_seqs=16))
    elif bound == "served":
        plan.bind(_config())
    fresh = plan.features()
    assert plan._cached_features() == fresh
    for _ in range(2):  # the second pass is served from the cache
        for name, val in fresh.items():
            assert plan.value(name) == val
    assert plan._cached_features() == plan.features()


def test_cache_hit_parses_nothing(monkeypatch, cache_on):
    calls = _count_parses(monkeypatch)
    plan.value("VLLM_TPU_QSA_DECODE_RPA_BKV")
    assert len(calls) == len(plan.REFERENCE_ENV)
    del calls[:]
    for _ in range(4):
        plan.value("VLLM_TPU_QSA_DECODE_RPA_BKV")
    assert calls == []


def test_switch_off_keeps_the_old_path(monkeypatch, cache_on):
    monkeypatch.setattr(plan, "_FEATURES_CACHE_ON", [False])
    calls = _count_parses(monkeypatch)
    plan.value("VLLM_TPU_QSA_DECODE_RPA_BKV")
    plan.value("VLLM_TPU_QSA_DECODE_RPA_BKV")
    assert len(calls) == 2 * len(plan.REFERENCE_ENV)


def test_env_change_rebuilds(monkeypatch, cache_on):
    name = "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK"
    assert plan.value(name) == 256
    monkeypatch.setenv(name, "1024")
    assert plan.value(name) == 1024
    monkeypatch.setenv(name, "")
    assert plan.value(name) == 256
    monkeypatch.setenv("VLLM_TPU_QSA_DECODE_FAST_FETCH", "maybe")
    with pytest.raises(ValueError, match="VLLM_TPU_QSA_DECODE_FAST_FETCH"):
        plan.value(name)


def test_rebind_and_unbind_rebuild(monkeypatch, cache_on):
    unbound = plan.features()
    assert plan._cached_features() == unbound
    plan.bind(_config(max_num_seqs=16))
    small = plan.features()
    assert plan._cached_features() == small
    plan.bind(_config())
    served = plan.features()
    assert served != unbound
    assert plan._cached_features() == served
    for name, val in served.items():
        assert plan.value(name) == val
    plan.unbind()
    assert plan._cached_features() == unbound


def test_bound_plan_change_rebuilds(monkeypatch, cache_on):
    # bind() replaces the plan and the overrides together; change the plan alone
    # (unbound -> a bound plan switches the plain base to the served one).
    unbound = plan.features()
    assert plan._cached_features() == unbound
    monkeypatch.setattr(plan, "_bound", plan.resolve_plan(_config()))
    served = plan.features()
    assert served != unbound
    assert plan._cached_features() == served


def test_config_override_change_rebuilds(monkeypatch, cache_on):
    plan.bind(_config())
    assert plan.value("PLE_CPU_OFFLOAD") is False
    # Replace the overrides alone (the fixture's unbind() resets them).
    plan._bound_config_overrides = {"PLE_CPU_OFFLOAD": True}
    assert plan.value("PLE_CPU_OFFLOAD") is True


def test_fingerprint_follows_environ(monkeypatch, cache_on):
    base = plan._reference_env_fingerprint()
    monkeypatch.setenv("VLLM_TPU_QSA_RING_SELECT", "1")
    changed = plan._reference_env_fingerprint()
    assert changed != base
    monkeypatch.setattr(plan, "_REFERENCE_ENV_KEYS", None)
    assert plan._reference_env_fingerprint() == tuple(
        os.environ.get(n) for n in plan.REFERENCE_ENV
    )
