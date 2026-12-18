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
"""The experimental model plan: profiles, variants, default snapshot, no switches."""

import json
import pathlib
import re
from types import SimpleNamespace as NS

import pytest

from vllm_torchtpu.models.qwen4_exp.experimental import plan
from vllm_torchtpu.models.qwen4_exp.experimental.profiles import (
    DEFAULT_PROFILE,
    PROFILES,
)
from vllm_torchtpu.models.qwen4_exp.experimental.variants import VARIANTS

E = pathlib.Path(plan.__file__).parent
SNAPSHOT = E / "validation" / "plan_snapshot.json"


def _config(profile=None, *, max_num_seqs=32, gpu_util=0.92):
    additional = {} if profile is None else {"model_plan": {"profile": profile}}
    return NS(
        additional_config=additional,
        scheduler_config=NS(max_num_seqs=max_num_seqs),
        cache_config=NS(gpu_memory_utilization=gpu_util),
    )


def test_every_profile_pins_every_slot_with_known_variants():
    assert DEFAULT_PROFILE in PROFILES
    for name, slots in PROFILES.items():
        assert set(slots) == set(VARIANTS), name
        for slot, choices in slots.items():
            assert choices and set(choices) <= set(VARIANTS[slot]), (name, slot)


def test_unbound_plan_names_a_variant_of_every_slot(monkeypatch):
    monkeypatch.setattr(plan, "_bound", None)
    monkeypatch.setattr(plan, "_bound_config_overrides", {})
    assert set(plan.UNBOUND_PLAN) == set(VARIANTS)
    assert plan.features()["QWEN4_EXP_PACK_MAIN_KV"] is False  # plain, unbound
    for slot, name in plan.UNBOUND_PLAN.items():
        assert name in VARIANTS[slot], slot


def test_every_variant_feature_set_is_complete_per_slot():
    for slot, variants in VARIANTS.items():
        keys = {frozenset(v.features) for v in variants.values()}
        assert len(keys) == 1, slot


@pytest.mark.parametrize("module", sorted(plan.KERNEL_OPTIONS))
def test_every_kernel_option_module_imports_and_takes_its_features(module):
    import importlib

    try:
        mod = importlib.import_module(module, plan.__package__)
    except ModuleNotFoundError as e:
        # The series adds the plan before the kernels and ops it names; an
        # option whose own module is not in the tree yet is checked once it is.
        full = importlib.util.resolve_name(module, plan.__package__)
        if e.name is not None and full.startswith(e.name):
            pytest.skip(f"{full} is not in this tree yet")
        raise
    feats = plan.features()
    mod.configure(**{k: feats[f] for k, f in plan.KERNEL_OPTIONS[module].items()})


def test_default_plan_matches_snapshot():
    snap = json.loads(SNAPSHOT.read_text())
    c = snap["config"]
    got = {
        name: plan.resolve_plan(
            _config(
                name,
                max_num_seqs=c["max_num_seqs"],
                gpu_util=c["gpu_memory_utilization"],
            )
        )
        for name in PROFILES
    }
    assert got == snap["plans"], "update validation/plan_snapshot.json with the PR"
    assert plan.resolve_plan(_config()) == snap["plans"][DEFAULT_PROFILE]


def test_profile_selection_and_eligibility():
    small = plan.resolve_plan(_config(max_num_seqs=16, gpu_util=0.95))
    assert small["decode_batch"] == "small"
    assert small["pool_budget"] == "auto"
    assert plan.resolve_plan(_config("agentx-c48"))["c48_stack"] == "on"
    assert set(PROFILES) == {"agentx-mixed-256k", "agentx-c48"}
    with pytest.raises(ValueError):
        plan.resolve_plan(_config("nope"))
    with pytest.raises(ValueError):
        plan.profile_name(NS(additional_config={"model_plan": {"x": 1}}))


def test_bind_sets_value_and_kernel_options(monkeypatch):
    configured = []
    monkeypatch.setattr(plan, "configure_kernels", configured.append)
    try:
        small = plan.bind(_config(max_num_seqs=16))
        assert configured == [small]
        assert plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 0
        served = plan.bind(_config())
        assert configured == [small, served]
        # Served reference semantics: unset -> its default, set -> the value.
        assert plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 0
        monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "2")
        assert plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 2
        assert plan.value("QWEN4_EXP_PACK_MAIN_KV") is True
        assert plan.compile_key_factors() == {
            "model_plan": served,
            "model_plan_features": plan.features(served),
        }
    finally:
        plan.unbind()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 256), ("", 256), ("1024", 1024)],
)
def test_reference_env_features_follow_its_parse(monkeypatch, raw, expected):
    name = "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK"
    if raw is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw)
    assert plan.features()[name] == expected
    assert plan.features(plan.resolve_plan(_config()))[name] == expected


def test_reference_env_bool_rejects_typos(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_QSA_DECODE_FAST_FETCH", "maybe")
    with pytest.raises(ValueError, match="VLLM_TPU_QSA_DECODE_FAST_FETCH"):
        plan.features()


def test_ple_cpu_offload_follows_the_engram_config(monkeypatch):
    monkeypatch.setattr(plan, "configure_kernels", lambda p=None: None)
    cfg = _config()
    try:
        plan.bind(cfg)
        assert plan.value("PLE_CPU_OFFLOAD") is False
        cfg.additional_config["qwen4_exp"] = {"engram_config": {"cpu_offload": True}}
        plan.bind(cfg)
        assert plan.value("PLE_CPU_OFFLOAD") is True
    finally:
        plan.unbind()


def test_value_matches_features_and_avoids_full_env_scan(monkeypatch):
    monkeypatch.setattr(plan, "configure_kernels", lambda p=None: None)
    try:
        # Unbound: value(k) == features()[k] for every feature.
        unbound_feats = plan.features()
        for k, expected in unbound_feats.items():
            assert plan.value(k) == expected, k
        with pytest.raises(KeyError):
            plan.value("NO_SUCH_FEATURE")

        # Bound: value(k) == features()[k] for every feature.
        plan.bind(_config())
        bound_feats = plan.features()
        for k, expected in bound_feats.items():
            assert plan.value(k) == expected, k

        # Hot-path static lookup must not parse any REFERENCE_ENV entries.
        parsed: list[str] = []
        orig_parse = plan._parse_reference_env

        def spy(name, kind, default):
            parsed.append(name)
            return orig_parse(name, kind, default)

        monkeypatch.setattr(plan, "_parse_reference_env", spy)
        assert (
            plan.value("VLLM_TPU_QWEN4_NGRAM_WINDOW")
            == bound_feats["VLLM_TPU_QWEN4_NGRAM_WINDOW"]
        )
        assert (
            plan.value("VLLM_TPU_QWEN4_FUSED_PREP")
            == bound_feats["VLLM_TPU_QWEN4_FUSED_PREP"]
        )
        assert parsed == []

        # Single REFERENCE_ENV lookup parses only that key.
        monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "4")
        assert plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 4
        assert parsed == ["VLLM_TPU_QSA_MAIN_KV_DCP"]

        # freeze_reads caches REFERENCE_ENV parses on first read.
        parsed.clear()
        monkeypatch.setattr(plan, "_frozen", False)
        monkeypatch.setattr(plan, "_frozen_ref_values", {})
        plan.freeze_reads()
        assert plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 4
        monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "2")
        assert plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 4
        assert parsed == ["VLLM_TPU_QSA_MAIN_KV_DCP"]
    finally:
        plan.unbind()
        monkeypatch.setattr(plan, "_frozen", False)
        monkeypatch.setattr(plan, "_frozen_ref_values", {})


def test_compile_key_tells_bound_from_unbound(monkeypatch):
    """A bound plan whose variant names equal `UNBOUND_PLAN` still serves the
    always-served features, so its compile key differs."""
    monkeypatch.setattr(plan, "configure_kernels", lambda p=None: None)
    unbound = plan.compile_key_factors()
    try:
        bound = plan.bind(_config(max_num_seqs=16, gpu_util=0.95))
        assert bound == plan.UNBOUND_PLAN
        assert plan.compile_key_factors()["model_plan"] == unbound["model_plan"]
        assert plan.compile_key_factors() != unbound
    finally:
        plan.unbind()


def test_configure_kernels_hands_each_module_its_features(monkeypatch):
    import sys
    import types

    received = {}
    module = types.ModuleType("fake_kernel")
    module.configure = lambda **options: received.update(options)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, f"{plan.__package__}.fake_kernel", module)
    monkeypatch.setattr(
        plan,
        "KERNEL_OPTIONS",
        {
            ".fake_kernel": {
                "DCP": "VLLM_TPU_QSA_MAIN_KV_DCP",
                "PACK": "QWEN4_EXP_PACK_MAIN_KV",
            }
        },
    )
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "2")
    served = plan.resolve_plan(_config())
    plan.configure_kernels(served)
    feats = plan.features(served)
    assert received == {
        "DCP": feats["VLLM_TPU_QSA_MAIN_KV_DCP"],
        "PACK": feats["QWEN4_EXP_PACK_MAIN_KV"],
    }
    assert received == {"DCP": 2, "PACK": True}


# Reads that stay, each a deployment / platform fact, not an optimization switch.
_ALLOWED = {
    "plan.py": "the model_plan profile and the served reference flags",
    "envs.py": "the served reference flags, parsed as the reference does",
    "config.py": "tpu_cpu_pinning / KV budget pin additional_config defaults",
    "hyperconnection.py": "LIBTPU_INIT_ARGS SparseCore AG offload guard",
    "sequence_parallel.py": "LIBTPU_INIT_ARGS SparseCore collective offload guard",
    "model.py": "qwen4_exp HC prefill tiles in additional_config (served recipe)",
    "mtp.py": "qwen4_exp HC prefill tiles in additional_config (served recipe)",
    "attention.py": "qwen4_exp qsa_prefill_bound_stab in additional_config",
    "moe_decode.py": "arms under the shared FUSED_MOE_DECODE_KERNEL switch",
    "hooks.py": "registers envs.freeze_reads as a shared envs freeze hook",
    "runner/runner.py": "OMP_NUM_THREADS as vLLM leaves it (WARM_SERVING_THREADS)",
    "kernels/streamindex_topk/streamindex_topk.py": "Raiden GLM admission helper",
    "spec_decode/eagle3.py": "MK draft fused loop needs MOE_FUSED_EP_SORTED_GATHER",
    "pd_connector.py": "shared Raiden transport and deployment flags",
    "pd_manifest.py": "cross-build Raiden fingerprint override",
}
# The megakernel library and runtime keep the served reference's MK knob reads
# (each marked `experimental-env-read`) and additional_config megakernel keys.
_ALLOWED_DIRS = {"megakernel/": "the served reference's megakernel knobs"}
# The served reference's own flags are read through this directory's `envs`
# module (code moved into experimental keeps its env reads on this branch);
# the shared env modules and raw environment reads stay out.
_SWITCH = re.compile(
    r"os\.environ|os\.getenv|\bgetenv\(|vllm_torchtpu import envs\b"
    r"|vllm_torchtpu\.envs\b|vllm\.envs|additional_config"
)


def test_experimental_reads_no_global_switches():
    offenders = []
    for path in sorted(E.rglob("*.py")):
        rel = path.relative_to(E).as_posix()
        if rel in _ALLOWED or rel.startswith(tuple(_ALLOWED_DIRS)):
            continue
        for i, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#", 1)[0]
            if _SWITCH.search(code):
                offenders.append(f"{rel}:{i}: {line.strip()}")
    assert not offenders, "\n".join(offenders)
